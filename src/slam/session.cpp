/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "bounded_image_writer.hpp"
#include "calibration.hpp"
#include "capture_motion.hpp"
#include "colmap_export.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "cuda/depth_fusion.cuh"
#include "cuda/learned_depth_refine.cuh"
#include "depth.hpp"
#include "depth_orientation.hpp"
#include "engine/camera_model.hpp"
#include "engine/slam_engine.hpp"
#include "gpmf_metadata.hpp"
#include "gpu_service.hpp"
#include "gravity_estimator.hpp"
#include "image_sequence.hpp"
#include "lidar_inertial_slam.hpp"
#include "preprocessing/lens_views.hpp"
#include "preview.hpp"
#include "recording_calibration.hpp"
#include "rig_depth_schedule.hpp"
#include "rig_session.hpp"
#include "sift_matcher.hpp"
#include "sky_mask_tracker.hpp"
#include "submap_merge.hpp"
#include "tensor_sift.hpp"
#include "tersus_mvp_s1.hpp"
#include "tracker.hpp"
#include "vi_metric_align.hpp"
#include "video.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <core/camera_types.h>
#include <core/crash_handler.hpp>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/nn/models/anycalib_default.hpp>
#include <core/nn/models/da3_default.hpp>
#include <core/path_utils.hpp>
#include <core/progress.hpp>
#include <core/slam_capture_path.hpp>
#include <core/tensor/internal/cuda_stream_context.hpp>
#include <core/tensor/internal/memory_pool.hpp>
#include <core/uuid.hpp>
#include <cuda_runtime.h>
#include <deque>
#include <format>
#include <fstream>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <slam/capture_source.hpp>
#if defined(__linux__)
#include <pthread.h>
#endif
#include <set>
#include <slam/session.hpp>
#include <stdexcept>
#include <stop_token>
#include <tbb/task_arena.h>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define LFS_NVTX_PUSH(name) nvtxRangePushA(name)
#define LFS_NVTX_POP()      nvtxRangePop()
#else
#define LFS_NVTX_PUSH(name) ((void)0)
#define LFS_NVTX_POP()      ((void)0)
#endif

namespace lfs::slam {
    namespace {
        void trimHostHeapToOs() noexcept {
#if defined(__GLIBC__)
            malloc_trim(0);
#endif
        }
        struct NvtxRange {
            explicit NvtxRange(const char* name) { LFS_NVTX_PUSH(name); }
            ~NvtxRange() { LFS_NVTX_POP(); }
            NvtxRange(const NvtxRange&) = delete;
            NvtxRange& operator=(const NvtxRange&) = delete;
        };
        void set_thread_name(const char* name) {
#if defined(__linux__)
            pthread_setname_np(pthread_self(), name);
#else
            (void)name;
#endif
        }
        struct SessionWorkerControl {
            std::mutex mutex;
            std::condition_variable_any condition;
            std::condition_variable join_cv;
            std::jthread worker;
            std::thread::id worker_tid{};
            bool starting = false;
            bool joining = false;
            bool cancel_pending_start = false;
        };

        std::mutex& activeSessionControlsMutex() {
            static std::mutex m;
            return m;
        }

        std::vector<std::weak_ptr<SessionWorkerControl>>& activeSessionControls() {
            static std::vector<std::weak_ptr<SessionWorkerControl>> controls;
            return controls;
        }

        std::atomic<bool>& slamProcessTeardownRequested() {
            static std::atomic<bool> flag{false};
            return flag;
        }

        void stopSessionWorkerControl(const std::shared_ptr<SessionWorkerControl>& control) {
            if (!control)
                return;
            const auto self_tid = std::this_thread::get_id();
            std::unique_lock lock(control->mutex);
            while (control->starting || control->joining) {
                if (control->starting)
                    control->cancel_pending_start = true;
                if (control->worker_tid == self_tid ||
                    (control->worker.joinable() && control->worker.get_id() == self_tid)) {
                    if (control->worker.joinable())
                        control->worker.request_stop();
                    control->condition.notify_all();
                    return;
                }
                control->join_cv.wait(lock, [&] { return !control->starting && !control->joining; });
            }
            if (!control->worker.joinable())
                return;
            control->worker.request_stop();
            control->condition.notify_all();
            if (control->worker.get_id() == self_tid || control->worker_tid == self_tid)
                return;
            control->worker_tid = control->worker.get_id();
            std::jthread to_join = std::move(control->worker);
            control->joining = true;
            lock.unlock();
            try {
                to_join.join();
            } catch (...) {
                lock.lock();
                control->worker_tid = std::thread::id{};
                control->joining = false;
                control->join_cv.notify_all();
                throw;
            }
            lock.lock();
            control->worker_tid = std::thread::id{};
            control->joining = false;
            control->join_cv.notify_all();
        }

        void stopAllActiveSlamSessions() noexcept {
            slamProcessTeardownRequested().store(true, std::memory_order_release);
            try {
                std::vector<std::shared_ptr<SessionWorkerControl>> live;
                {
                    std::lock_guard lock(activeSessionControlsMutex());
                    auto& controls = activeSessionControls();
                    live.reserve(controls.size());
                    std::erase_if(controls, [&](const std::weak_ptr<SessionWorkerControl>& weak) {
                        if (auto locked = weak.lock()) {
                            live.push_back(std::move(locked));
                            return false;
                        }
                        return true;
                    });
                }
                for (const auto& control : live) {
                    try {
                        stopSessionWorkerControl(control);
                    } catch (...) {
                        // LFS-CENSUS-OK(empty-catch): GPU pre-shutdown hooks must not escape.
                    }
                }
            } catch (...) {
                // LFS-CENSUS-OK(empty-catch): GPU pre-shutdown hooks must not escape on allocation failure.
            }
        }

        void registerSlamSessionControl(const std::shared_ptr<SessionWorkerControl>& control) {
            static std::once_flag hook_once;
            std::call_once(hook_once, [] {
                core::register_gpu_pre_shutdown_hook(&stopAllActiveSlamSessions);
            });
            std::lock_guard lock(activeSessionControlsMutex());
            auto& controls = activeSessionControls();
            std::erase_if(controls, [](const std::weak_ptr<SessionWorkerControl>& weak) { return weak.expired(); });
            controls.emplace_back(control);
        }

        using Clock = std::chrono::steady_clock;
        uint64_t ns(Clock::time_point time = Clock::now()) {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
        }
        double seconds(Clock::time_point begin) { return std::chrono::duration<double>(Clock::now() - begin).count(); }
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
    struct Session::Impl {
        mutable std::mutex mutex;
        std::shared_ptr<SessionWorkerControl> worker_control = std::make_shared<SessionWorkerControl>();
        std::condition_variable_any& condition = worker_control->condition;
        std::atomic<bool> paused{false};
        std::atomic<int> followed_submap_index{-1};
        std::atomic<uint64_t> follow_change_seq{0};
        std::mutex follow_handler_mutex;
        std::function<void(int)> completed_follow_handler;
        std::shared_ptr<const Snapshot> latest = std::make_shared<Snapshot>();
        std::shared_ptr<const Snapshot> depth_result;
        std::shared_ptr<const std::vector<CameraSample>> published_depth_cameras;
        uint64_t published_depth_cameras_bulk_rev = UINT64_MAX;
        std::vector<FrameTiming> timings;
        std::deque<LiveCameraUpdate> viewport_poses;
        size_t viewport_queue_overflows = 0;
        std::atomic<int> final_drain_signal{0};
        std::atomic<uint64_t> final_drain_interrupt_ns{0};
        std::atomic<uint64_t> source_epoch_ns{0};
        uint64_t pause_started_ns = 0;
        std::atomic<uint64_t> source_pause_total_ns{0};
        size_t depth_updates = 0, stale_depth_results = 0, depth_pending = 0;
        size_t learned_depth_refinement_attempts = 0, learned_depth_refinement_skipped = 0;
        size_t depth_dependency_version_matches = 0, depth_dependency_version_failures = 0;
        uint64_t last_completed_depth_map_version = 0;
        uint64_t consumed_surface_revision = 0, consumed_surface_ns = 0;
        std::string depth_failure;
        ThroughputTracker throughput;
        KeptMediaCursor throughput_cursor;
        std::vector<io::CaptureSpan> throughput_kept;
        bool throughput_started = false;
        double throughput_source_fps = 0.0;
        uint64_t throughput_last_frames = 0;
        double throughput_last_timestamp = -1.0;
        bool throughput_kept_initialized = false;
        std::filesystem::path owned_temp_staging_dir;
        mutable std::mutex sharpness_cache_mutex;
        mutable std::unordered_map<uint32_t, float> sharpness_cache;
        mutable std::mutex sharpness_compute_mutex;
        mutable std::condition_variable_any sharpness_compute_cv;
        mutable bool sharpness_computing = false;
        mutable std::mutex sharpness_progress_mutex;
        mutable std::vector<const DatasetExportProgress*> sharpness_progress_waiters;

        struct SharpnessComputeGuard {
            const Impl* impl = nullptr;
            bool locked = false;
            SharpnessComputeGuard(const Impl* i, const std::stop_token& stop) : impl(i) {
                std::unique_lock lock(impl->sharpness_compute_mutex);
                impl->sharpness_compute_cv.wait(lock, stop, [&] { return !impl->sharpness_computing; });
                if (stop.stop_requested())
                    throw core::OperationCancelled();
                impl->sharpness_computing = true;
                locked = true;
            }
            ~SharpnessComputeGuard() {
                if (!locked || !impl)
                    return;
                {
                    std::lock_guard lock(impl->sharpness_compute_mutex);
                    impl->sharpness_computing = false;
                }
                impl->sharpness_compute_cv.notify_one();
            }
            SharpnessComputeGuard(const SharpnessComputeGuard&) = delete;
            SharpnessComputeGuard& operator=(const SharpnessComputeGuard&) = delete;
        };

        struct SharpnessProgressGuard {
            const Impl* impl = nullptr;
            const DatasetExportProgress* cb = nullptr;
            SharpnessProgressGuard(const Impl* i, const DatasetExportProgress* c) : impl(i), cb(c) {
                if (impl && cb && *cb) {
                    std::lock_guard lock(impl->sharpness_progress_mutex);
                    impl->sharpness_progress_waiters.push_back(cb);
                }
            }
            ~SharpnessProgressGuard() {
                if (impl && cb && *cb) {
                    std::lock_guard lock(impl->sharpness_progress_mutex);
                    auto& w = impl->sharpness_progress_waiters;
                    w.erase(std::remove(w.begin(), w.end(), cb), w.end());
                }
            }
            SharpnessProgressGuard(const SharpnessProgressGuard&) = delete;
            SharpnessProgressGuard& operator=(const SharpnessProgressGuard&) = delete;
        };

        void broadcastSharpnessProgress(const DatasetExportPhase phase, const size_t done, const size_t total) const {
            std::lock_guard lock(sharpness_progress_mutex);
            for (const auto* cb : sharpness_progress_waiters) {
                if (cb && *cb)
                    (*cb)(phase, done, total);
            }
        }

        std::pair<DatasetFrameProposal, std::unordered_map<uint32_t, float>> runCachedProposal(
            const Snapshot& state,
            const DatasetFrameSelectionOptions& options,
            const DatasetExportProgress& progress = {},
            const std::stop_token stop = {}) const {
            if (stop.stop_requested())
                throw core::OperationCancelled();
            SharpnessProgressGuard guard(this, progress ? &progress : nullptr);
            SharpnessComputeGuard compute_guard(this, stop);
            if (stop.stop_requested())
                throw core::OperationCancelled();
            std::unordered_map<uint32_t, float> cache_copy;
            {
                std::lock_guard cache_lock(sharpness_cache_mutex);
                cache_copy = sharpness_cache;
            }
            const DatasetExportProgress fanout =
                [this](const DatasetExportPhase phase, const size_t done, const size_t total) {
                    broadcastSharpnessProgress(phase, done, total);
                };
            auto proposal = lfs::slam::proposeDatasetKeyframes(state, options, &cache_copy, fanout, stop);
            if (stop.stop_requested())
                throw core::OperationCancelled();
            if (!cache_copy.empty()) {
                std::lock_guard cache_lock(sharpness_cache_mutex);
                for (const auto& [k, v] : cache_copy)
                    sharpness_cache.emplace(k, v);
            }
            return {std::move(proposal), std::move(cache_copy)};
        }
        std::function<void()> on_update;
        Options last_options;
        Clock::time_point last_preview{};
        static constexpr double preview_publish_interval = 0.016;

        void cleanupOwnedTempStagingDir() noexcept {
            if (owned_temp_staging_dir.empty())
                return;
            std::error_code ec;
            lfs::core::native_fs::remove_all(owned_temp_staging_dir, ec);
            owned_temp_staging_dir.clear();
        }

        // Publish copies the snapshot under mutex. The decoder used to take
        // that same mutex on every pair just to observe paused=false. Seq_cst
        // loads of paused and source_pause_total_ns match the post-unlock view
        // of the locked path: a pause stored after this check still applies to
        // the next pair, which is already the behavior of a pause arriving
        // between the locked wait and decodeNext. Take the mutex only when a
        // pause is actually asserted or an epoch shift is pending.
        template <typename ShiftEpoch>
        void waitWhilePaused(std::stop_token stop, uint64_t& applied_pause_ns, ShiftEpoch&& shift_epoch,
                             std::atomic_bool* finish = nullptr) {
            const auto finish_requested = [&] {
                return finish != nullptr && finish->load(std::memory_order_seq_cst);
            };
            if (!paused.load(std::memory_order_seq_cst) &&
                source_pause_total_ns.load(std::memory_order_seq_cst) <= applied_pause_ns &&
                !finish_requested())
                return;
            std::unique_lock lock(mutex);
            condition.wait(lock, stop, [&] {
                return finish_requested() || !paused.load(std::memory_order_seq_cst);
            });
            const uint64_t total = source_pause_total_ns.load(std::memory_order_seq_cst);
            if (total > applied_pause_ns) {
                shift_epoch(total - applied_pause_ns);
                source_epoch_ns.fetch_add(total - applied_pause_ns, std::memory_order_seq_cst);
                applied_pause_ns = total;
            }
        }
        void waitWhilePaused(std::stop_token stop) {
            if (!paused.load(std::memory_order_seq_cst))
                return;
            std::unique_lock lock(mutex);
            condition.wait(lock, stop, [&] { return !paused.load(std::memory_order_seq_cst); });
        }

        void mergeDepth(Snapshot& snapshot) {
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
        void updateThroughputLocked(Snapshot& snapshot) {
            if (!throughput_started) {
                const double source_fps =
                    (std::isfinite(throughput_source_fps) && throughput_source_fps > 0.0)
                        ? throughput_source_fps
                        : ((std::isfinite(last_options.target_fps) && last_options.target_fps > 0.0)
                               ? last_options.target_fps
                               : 30.0);
                throughput.onStart(source_fps, 0.0);
                throughput_started = true;
            } else if (std::isfinite(throughput_source_fps) && throughput_source_fps > 0.0) {
                throughput.setSourceFps(throughput_source_fps);
            }
            if (!throughput_kept_initialized && std::isfinite(snapshot.duration) && snapshot.duration > 0.0) {
                throughput_kept = last_options.range.keptSegments(snapshot.duration);
                double target_media = KeptMediaCursor::duration(throughput_kept);
                if (!(target_media > 0.0))
                    target_media = snapshot.duration;
                if (last_options.maximum_frames > 0 && last_options.target_fps > 0.0)
                    target_media = std::min(target_media, double(last_options.maximum_frames) / last_options.target_fps);
                throughput.setTargetMedia(target_media);
                throughput_kept_initialized = true;
            }
            const bool is_lidar = snapshot.lidar_rmse_m > 0.0 || snapshot.visual_points.is_valid();
            std::string unit = "frames";
            if (snapshot.phase == SlamPhase::Colorizing)
                unit = "views";
            else if (is_lidar)
                unit = "scans";
            else if (snapshot.lens_count >= 2 && !snapshot.equirectangular)
                unit = "pairs";
            throughput.onStageChange(static_cast<int>(snapshot.phase));
            throughput.setRateUnit(unit);
            if (snapshot.phase == SlamPhase::Colorizing && snapshot.depth_total > 0) {
                throughput.onStageItems(snapshot.depth_views, snapshot.depth_total);
            } else if (snapshot.frames > throughput_last_frames) {
                const uint64_t delta_frames = snapshot.frames - throughput_last_frames;
                throughput_last_frames = snapshot.frames;
                double delta_media = 0.0;
                if (std::isfinite(snapshot.timestamp) && snapshot.timestamp >= 0.0) {
                    if (!throughput_kept.empty()) {
                        delta_media = throughput_cursor.advance(throughput_kept, snapshot.timestamp);
                    } else if (throughput_last_timestamp >= 0.0 && snapshot.timestamp > throughput_last_timestamp) {
                        delta_media = snapshot.timestamp - throughput_last_timestamp;
                    }
                    throughput_last_timestamp = snapshot.timestamp;
                }
                throughput.onFrameProcessed(delta_media, delta_frames);
            }
            if (!snapshot.running || snapshot.phase == SlamPhase::Finished ||
                snapshot.phase == SlamPhase::Stopped || snapshot.phase == SlamPhase::Error) {
                if (snapshot.phase == SlamPhase::Finished && std::isfinite(snapshot.duration) &&
                    snapshot.duration > 0.0 && !throughput_kept.empty()) {
                    const double rem = throughput_cursor.advance(throughput_kept, snapshot.duration);
                    if (rem > 0.0)
                        throughput.onFrameProcessed(rem, 0);
                }
                throughput.onFinish();
            }
            snapshot.throughput = throughput.snapshot();
        }
        std::function<void()> publishNoNotify(Snapshot& snapshot, FrameTiming* timing = nullptr) {
            const auto began = Clock::now();
            std::unique_lock lock(mutex);
            snapshot.gravity_leveling = last_options.gravity_leveling;
            if (timing)
                timing->session_lock_wait_ms = seconds(began) * 1000;
            mergeDepth(snapshot);
            updateThroughputLocked(snapshot);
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
            const bool live_lightweight_copy =
                snapshot.phase != SlamPhase::Finished && snapshot.phase != SlamPhase::Stopped;
            std::vector<CameraSample> saved_depth_cameras;
            std::vector<ObservationLink> saved_observation_links;
            std::shared_ptr<const std::vector<CameraSample>> saved_depth_cameras_shared;
            if (live_lightweight_copy) {
                if (!snapshot.observation_links.empty())
                    saved_observation_links = std::move(snapshot.observation_links);
                if (!snapshot.depth_cameras.empty()) {
                    if (!published_depth_cameras || snapshot.bulk_revision != published_depth_cameras_bulk_rev) {
                        published_depth_cameras =
                            std::make_shared<std::vector<CameraSample>>(snapshot.depth_cameras);
                        published_depth_cameras_bulk_rev = snapshot.bulk_revision;
                    }
                    saved_depth_cameras_shared = std::move(snapshot.depth_cameras_shared);
                    snapshot.depth_cameras_shared = published_depth_cameras;
                    saved_depth_cameras = std::move(snapshot.depth_cameras);
                }
            } else {
                snapshot.depth_cameras_shared.reset();
            }
            auto next = std::make_shared<Snapshot>(snapshot);
            if (live_lightweight_copy) {
                if (!saved_depth_cameras.empty()) {
                    snapshot.depth_cameras = std::move(saved_depth_cameras);
                    snapshot.depth_cameras_shared = std::move(saved_depth_cameras_shared);
                }
                if (!saved_observation_links.empty())
                    snapshot.observation_links = std::move(saved_observation_links);
            }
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
        void publish(Snapshot& snapshot, FrameTiming* timing = nullptr) {
            if (auto notify = publishNoNotify(snapshot, timing))
                notify();
        }
        void recordTiming(FrameTiming timing) {
            const auto began = Clock::now();
            std::lock_guard lock(mutex);
            timing.session_lock_wait_ms = seconds(began) * 1000;
            if (throughput_started && timing.frame > throughput_last_frames) {
                const uint64_t delta_frames = timing.frame - throughput_last_frames;
                throughput_last_frames = timing.frame;
                double delta_media = 0.0;
                if (std::isfinite(timing.source_timestamp) && timing.source_timestamp >= 0.0) {
                    if (!throughput_kept.empty()) {
                        delta_media = throughput_cursor.advance(throughput_kept, timing.source_timestamp);
                    } else if (throughput_last_timestamp >= 0.0 && timing.source_timestamp > throughput_last_timestamp) {
                        delta_media = timing.source_timestamp - throughput_last_timestamp;
                    }
                    throughput_last_timestamp = timing.source_timestamp;
                }
                throughput.onFrameProcessed(delta_media, delta_frames);
            }
            timings.push_back(std::move(timing));
        }
        void acceptDepth(Snapshot result, const DepthStepDiagnostics& diag, double selected_time) {
            std::unique_lock lock(mutex);
            result.depth_surface_compatible_map_version = diag.surface_compatible_map_version;
            const auto surface_map_version = result.depth_map_version;
            bool compatible_with_latest = diag.surface_map_version_compatible &&
                                          diag.surface_compatible_map_version != 0 && diag.surface_compatible_map_version == latest->map_version;
            // A bulk snapshot can advance while fusion is finishing, including
            // changes to unrelated keyframes. Prove the completed surface's
            // complete frozen inputs against this exact publication target;
            // never authorize an old cloud using its epoch tag alone.
            const bool publication_dependency_check = result.depth_point_count &&
                                                      !diag.surface_stale_for_map_version && !compatible_with_latest &&
                                                      bool(diag.surface_dependency_certificate);
            const bool publication_dependency_match = publication_dependency_check &&
                                                      depthSurfaceDependenciesMatch(result, *latest, *diag.surface_dependency_certificate);
            const bool warp_mismatch =
                result.depth_point_count && result.depth_warp_epoch != latest->map_warp_epoch;
            compatible_with_latest = !warp_mismatch && (compatible_with_latest || publication_dependency_match);
            result.depth_surface_map_version_compatible = compatible_with_latest;
            result.depth_surface_compatible_map_version = compatible_with_latest ? latest->map_version : 0;
            result.depth_surface_stale = diag.surface_stale_for_map_version || warp_mismatch ||
                                         (result.depth_point_count && surface_map_version != latest->map_version && !compatible_with_latest);
            const bool surface_stale = result.depth_surface_stale;
            const bool stale = diag.map_version != latest->map_version;
            const bool older = depth_result && diag.map_version < last_completed_depth_map_version;
            const bool changed = !older && result.depth_points.is_valid() &&
                                 (!depth_result || !depth_result->depth_points.is_valid() ||
                                  result.depth_points.ptr<float>() != depth_result->depth_points.ptr<float>());
            if (stale)
                ++stale_depth_results;
            learned_depth_refinement_attempts += diag.learned_depth_refinement_attempts;
            learned_depth_refinement_skipped += diag.learned_depth_refinement_skipped;
            if (diag.surface_dependency_version_match || publication_dependency_match)
                ++depth_dependency_version_matches;
            if (diag.surface_dependency_version_failure || (publication_dependency_check && !publication_dependency_match))
                ++depth_dependency_version_failures;
            if (!older) {
                if (!diag.fusion_failure.empty())
                    depth_failure = diag.fusion_failure;
                else if (changed && !surface_stale) {
                    depth_failure.clear();
                    result.depth_error.clear();
                }
                if (!depth_failure.empty())
                    result.depth_error = depth_failure;
                if (changed)
                    ++depth_updates;
                result.depth_completed_ns = changed ? ns() : (depth_result ? depth_result->depth_completed_ns : 0);
                result.depth_source_timestamp = changed ? selected_time : (depth_result ? depth_result->depth_source_timestamp : 0);
                result.depth_work_source_timestamp = selected_time;
                result.depth_revision = depth_updates;
                last_completed_depth_map_version = diag.map_version;
                depth_result = std::make_shared<Snapshot>(std::move(result));
                auto updated = std::make_shared<Snapshot>(*latest);
                mergeDepth(*updated);
                ++updated->revision;
                latest = std::move(updated);
            }
            lock.unlock();
            if (on_update)
                on_update();
        }
        struct DepthWorker {
            struct Job {
                Snapshot state;
                double selected_time = 0;
                bool drain = false;
                bool admit = true;
            };
            Impl& owner;
            std::stop_token stop;
            std::stop_source processing_stop;
            std::optional<Clock::time_point> final_drain_started;
            double final_drain_budget = 0;
            std::unique_ptr<DepthProcessor> processor;
            cudaStream_t depth_stream = nullptr;
            int depth_device = -1;
            std::filesystem::path weights;
            std::mutex mutex;
            std::condition_variable_any condition;
            std::optional<Job> pending;
            std::set<uint32_t> admitted;
            std::set<uint32_t> inferred_view_ids;
            std::set<uint32_t> accepted_view_ids;
            std::set<uint32_t> holdout_accepted_view_ids;
            struct AnchorSplitCacheEntry {
                const void* own_ptr = nullptr;
                size_t own_rows = 0;
                const void* proj_ptr = nullptr;
                uint64_t map_version = 0;
                uint64_t pose_revision = 0;
                DepthAnchorSplit split;
            };
            std::unordered_map<uint32_t, AnchorSplitCacheEntry> anchor_split_cache;
            DepthAnchorSplit cachedAnchorSplit(const CameraSample& c) {
                if (!c.depth_rectified)
                    return {};
                const void* own_ptr = c.depth_anchors.is_valid() ? c.depth_anchors.data_ptr() : nullptr;
                const size_t own_rows = (c.depth_anchors.is_valid() && c.depth_anchors.ndim() >= 1)
                                            ? c.depth_anchors.shape()[0]
                                            : 0;
                const void* proj_ptr = c.projected_depth_anchors.get();
                auto& entry = anchor_split_cache[c.id];
                if (entry.own_ptr != own_ptr || entry.own_rows != own_rows || entry.proj_ptr != proj_ptr ||
                    entry.map_version != c.map_version || entry.pose_revision != c.pose_revision ||
                    (entry.split.fit == 0 && entry.split.holdout == 0 && (own_rows > 0 || proj_ptr != nullptr))) {
                    entry.own_ptr = own_ptr;
                    entry.own_rows = own_rows;
                    entry.proj_ptr = proj_ptr;
                    entry.map_version = c.map_version;
                    entry.pose_revision = c.pose_revision;
                    entry.split = depthAnchorSplit(c);
                }
                return entry.split;
            }
            static size_t countWithinWindow(const std::vector<double>& sorted_times, double timestamp, double half_window) {
                const auto lo = std::lower_bound(sorted_times.begin(), sorted_times.end(), timestamp - half_window);
                const auto hi = std::upper_bound(sorted_times.begin(), sorted_times.end(), timestamp + half_window);
                return static_cast<size_t>(hi - lo);
            }
            RigDepthAdmissionCamera makeAdmissionCamera(const CameraSample& c,
                                                        const std::unordered_set<uint32_t>& holdout_pairs,
                                                        const std::vector<double>& holdout_times) {
                const bool anchors = depthCameraHasAdmissionAnchors(c);
                const bool image = depthCameraHasAdmissionImage(c);
                bool gate_supply = true;
                bool sibling_calibrated = false;
                if (c.depth_rectified && anchors && image) {
                    const auto split = cachedAnchorSplit(c);
                    gate_supply = split.fit >= 64 && split.holdout >= 16;
                    sibling_calibrated =
                        (split.fit + split.holdout) >= kDepthRigSparseMinTotal &&
                        (holdout_pairs.contains(c.id / 12) ||
                         countWithinWindow(holdout_times, c.timestamp, kDepthRigSparsePeerWindowSeconds) >=
                             kDepthRigSparseMinPeers);
                }
                return {c.id, c.timestamp, c.depth_view_index, c.depth_rectified, anchors, image,
                        c.periodic_depth_sample, gate_supply, sibling_calibrated, c.center, c.rotation[2]};
            }
            std::jthread thread;
            bool active = false, closing = false, last_pop_added = false, initialized = false;
            bool last_step_progress = false;
            bool last_required_pending = false, last_process_succeeded = false;
            std::string initialization_error;
            double last_admitted_time = -1;
            std::map<unsigned, double> rig_last_admitted_time;
            static constexpr double kRigDrainMinGapSeconds = 0.5;
            double drain_gap_scale = 1.0;
            bool prefer_provenance_admission = false;
            uint64_t last_submitted_version = 0;
            size_t depth_loop_generation = 0;
            std::array<uint32_t, 2> revisit_depth_pair{UINT32_MAX, UINT32_MAX};
            Clock::time_point last_refusion{};
            bool learned_depth_refinement = true;
            int learned_depth_refinement_sources = 5;
            bool learned_depth_refinement_diverse = true;
            bool learned_depth_refinement_pyramid = false;
            std::string surface_policy = "balanced";
            SurfaceConsolidationMode surface_consolidation = SurfaceConsolidationMode::On;
            std::string depth_calibration = "scale";
            std::string depth_view_gate = "permissive";
            int depth_tokens = core::nn::models::kDa3ProductionTokens;
            DepthWorker(Impl& o, const Options& options, std::stop_token token)
                : owner(o),
                  stop(token),
                  weights(options.depth_weights) {
                depth_calibration = options.depth_calibration;
                depth_view_gate = options.depth_view_gate;
                depth_tokens = options.depth_tokens;
                surface_consolidation = options.surface_consolidation;
                learned_depth_refinement = options.learned_depth_refinement;
                learned_depth_refinement_sources = options.learned_depth_refinement_sources;
                learned_depth_refinement_diverse = options.learned_depth_refinement_diverse;
                learned_depth_refinement_pyramid = options.learned_depth_refinement_pyramid;
                surface_policy = options.surface_policy;
                if (learned_depth_refinement_sources < 2 || learned_depth_refinement_sources > 8)
                    throw std::invalid_argument("learned_depth_refinement_sources must be between 2 and 8");
                thread = std::jthread([this] { run(); });
                std::unique_lock lock(mutex);
                condition.wait(lock, stop, [&] { return initialized; });
                if (!initialized || !initialization_error.empty()) {
                    const auto error = initialization_error.empty() ? "Depth startup cancelled" : initialization_error;
                    lock.unlock();
                    close();
                    throw std::runtime_error(error);
                }
            }
            ~DepthWorker() { close(); }
            void close() {
                {
                    std::lock_guard lock(mutex);
                    closing = true;
                }
                condition.notify_all();
                if (thread.joinable())
                    thread.join();
            }
            void rehome_snapshot_tensors(Snapshot& snapshot) {
                const auto rehome = [&](core::Tensor& tensor) {
                    if (tensor.is_valid() && tensor.device() == core::Device::CUDA && tensor.stream() == depth_stream)
                        tensor.set_stream(nullptr);
                };
                rehome(snapshot.depth_points);
                rehome(snapshot.depth_colors);
                rehome(snapshot.depth_normals);
                rehome(snapshot.depth_reflectivity);
                rehome(snapshot.visual_points);
                rehome(snapshot.visual_colors);
            }
            void rehome_published_tensors() {
                std::lock_guard lock(owner.mutex);
                // This is a fallback for a stop/exception after processing but
                // before the outbound snapshot was rehomed. Normal results are
                // rehomed before acceptDepth() publishes them.
                const auto rehome = [&](const Snapshot& snapshot) {
                    auto& writable = const_cast<Snapshot&>(snapshot);
                    rehome_snapshot_tensors(writable);
                };
                if (owner.depth_result)
                    rehome(*owner.depth_result);
                if (owner.latest)
                    rehome(*owner.latest);
            }
            void teardown_cuda() noexcept {
                const auto stream = depth_stream;
                if (!stream) {
                    try {
                        processor.reset();
                    } catch (...) {
                        // LFS-CENSUS-OK(empty-catch): noexcept CUDA stream teardown
                    }
                    return;
                }
                // release_stream() repairs allocator metadata, but it cannot
                // update the stream stored in a live Tensor state. Rehome all
                // published result states while the stream handle is valid.
                try {
                    core::CUDAStreamGuard stream_guard(stream);
                    try {
                        rehome_published_tensors();
                    } catch (...) {
                        // LFS-CENSUS-OK(empty-catch): noexcept CUDA stream teardown
                    }
                    try {
                        processor.reset();
                    } catch (...) {
                        // LFS-CENSUS-OK(empty-catch): noexcept CUDA stream teardown
                    }
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): noexcept CUDA stream teardown
                    try {
                        processor.reset();
                    } catch (...) {
                        // LFS-CENSUS-OK(empty-catch): noexcept CUDA stream teardown
                    }
                }
                try {
                    core::CudaMemoryPool::instance().release_stream(stream);
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): noexcept CUDA stream teardown
                }
                // A failed first pass must not leave a live Tensor state with
                // the soon-to-be-destroyed handle. release_stream() retires
                // the synchronized handle; set_stream(nullptr) can then
                // update the state without probing that retired stream.
                try {
                    rehome_published_tensors();
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): noexcept CUDA stream teardown
                }
                (void)cudaStreamDestroy(stream);
                depth_stream = nullptr;
            }
            bool enqueue(const Snapshot& input, bool drain = false, bool admit = true) {
                std::lock_guard lock(mutex);
                if (closing)
                    return false;
                // Keep one newest coherent bulk snapshot. A pending job is
                // replaceable; the active job is never overwritten.

                pending = Job{input, input.timestamp, drain, admit};
                {
                    std::lock_guard owner_lock(owner.mutex);
                    owner.depth_pending = (pending ? 1 : 0) + (active ? 1 : 0);
                }
                condition.notify_all();
                return true;
            }
            void waitIdle(const std::function<void()>& poll = {}) {
                std::unique_lock lock(mutex);
                const auto done = [&] { return closing || stop.stop_requested() || (!pending && !active); };
                if (!poll) {
                    condition.wait(lock, stop, done);
                    return;
                }
                while (!done()) {
                    lock.unlock();
                    poll();
                    lock.lock();
                    condition.wait_for(lock, stop, std::chrono::milliseconds(20), done);
                }
                lock.unlock();
                poll();
            }
            size_t mono_capacity = std::numeric_limits<size_t>::max();
            static constexpr double kMonoDrainMinGapSeconds = 0.25;
            double depthAdmissionGap(const Snapshot& snapshot) const {
                const double effective_duration =
                    (owner.last_options.maximum_frames && owner.last_options.target_fps > 0)
                        ? std::min(snapshot.duration > 0 ? snapshot.duration : 1e9,
                                   double(owner.last_options.maximum_frames) / owner.last_options.target_fps)
                        : snapshot.duration;
                if (snapshot.lens_count != 2)
                    return std::max(kMonoDrainMinGapSeconds, kDepthAdmissionGapSeconds * drain_gap_scale);
                return std::max(kRigDrainMinGapSeconds, std::max(1.50, effective_duration / 60.) * drain_gap_scale);
            }
            void drain(const Snapshot& input, double budget) {
                NvtxRange drain_range("depth.final_drain");
                if (!std::isfinite(budget) || budget < 0)
                    throw std::invalid_argument("Final drain budget must be finite and nonnegative");
                Clock::time_point began;
                {
                    std::lock_guard lock(mutex);
                    began = Clock::now();
                    final_drain_started = began;
                    final_drain_budget = budget;
                    drain_gap_scale = 1.0;
                    if (pending)
                        pending->admit = false;
                }
                const auto poll = [&] {
                    const int signal = owner.final_drain_signal.load();
                    const auto interrupt_ns = owner.final_drain_interrupt_ns.load();
                    if (signal && ns() - interrupt_ns >= 30'000'000'000ULL)
                        processing_stop.request_stop();
                };
                const auto required = [&] {
                    do {
                        if (!enqueue(input, false, false))
                            return false;
                        waitIdle(poll);
                        std::lock_guard lock(mutex);
                        if (closing || stop.stop_requested() || processing_stop.stop_requested() || !last_process_succeeded)
                            return false;
                        if (!last_required_pending)
                            return true;
                        if (!last_step_progress)
                            return false;
                    } while (true);
                };
                poll();
                bool ready = required();
                poll();
                // Do not let one-time model download or initialization inside required() consume
                // the post-tracking depth admission budget.
                {
                    std::lock_guard lock(mutex);
                    began = Clock::now();
                    final_drain_started = began;
                }
                while (ready && !stop.stop_requested() && !processing_stop.stop_requested() && !owner.final_drain_signal.load()) {
                    if (budget > 0 && seconds(began) >= budget)
                        break;
                    if (!enqueue(input, false, true))
                        break;
                    waitIdle(poll);
                    std::lock_guard lock(mutex);
                    if (!last_process_succeeded)
                        break;
                    if (!last_pop_added) {
                        const bool mono_can_relax =
                            input.lens_count != 2 &&
                            depthAdmissionGap(input) > kMonoDrainMinGapSeconds + 1e-6;
                        const bool rig_can_relax =
                            input.lens_count == 2 &&
                            depthAdmissionGap(input) > kRigDrainMinGapSeconds;
                        if (!mono_can_relax && !rig_can_relax)
                            break;
                        drain_gap_scale *= 0.5;
                    }
                }
                bool required_pending;
                {
                    std::lock_guard lock(mutex);
                    required_pending = last_required_pending && last_step_progress;
                }
                if (required_pending && !stop.stop_requested() && !processing_stop.stop_requested())
                    ready = required();
                poll();
                if (!stop.stop_requested()) {
                    enqueue(input, true, false);
                    waitIdle(poll);
                }
                poll();
            }
            void run() {
                set_thread_name("lfs-depth");
                std::stop_callback cancel_processing(stop, [this] { processing_stop.request_stop(); });
                try {
                    if (cudaGetDevice(&depth_device) != cudaSuccess)
                        throw std::runtime_error("Depth worker could not query the CUDA device");
                    if (cudaSetDevice(depth_device) != cudaSuccess)
                        throw std::runtime_error("Depth worker could not select the CUDA device");
                    int least_priority = 0, greatest_priority = 0;
                    const bool have_priority =
                        cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority) == cudaSuccess;
                    auto status = have_priority
                                      ? cudaStreamCreateWithPriority(&depth_stream, cudaStreamNonBlocking, least_priority)
                                      : cudaStreamCreateWithFlags(&depth_stream, cudaStreamNonBlocking);
                    if (have_priority && status != cudaSuccess)
                        status = cudaStreamCreateWithFlags(&depth_stream, cudaStreamNonBlocking);
                    if (status != cudaSuccess)
                        throw std::runtime_error(std::format("Depth worker stream creation failed: {}",
                                                             cudaGetErrorString(status)));
                    // CUDA model construction and destruction stay on the
                    // worker thread that performs inference/fusion. Loading
                    // under the guard gives DA3 weights the same home stream
                    // as its first forward pass.
                    {
                        core::CUDAStreamGuard stream_guard(depth_stream);
                        processor = std::make_unique<DepthProcessor>(weights, surface_policy, surface_consolidation);
                    }
                } catch (const std::exception& error) {
                    LOG_ERROR("Depth worker initialization failed: {}", error.what());
                    teardown_cuda();
                    {
                        std::lock_guard lock(mutex);
                        initialization_error = error.what();
                        initialized = true;
                        closing = true;
                    }
                    condition.notify_all();
                    return;
                } catch (...) {
                    LOG_ERROR("Depth worker initialization failed with unknown exception");
                    teardown_cuda();
                    {
                        std::lock_guard lock(mutex);
                        initialization_error = "unknown depth model initialization failure";
                        initialized = true;
                        closing = true;
                    }
                    condition.notify_all();
                    return;
                }
                {
                    std::lock_guard lock(mutex);
                    initialized = true;
                }
                condition.notify_all();
                uint64_t cached_links_rev = UINT64_MAX;
                size_t cached_links_size = 0;
                uint64_t cached_links_head_id = 0;
                uint64_t cached_links_tail_id = 0;
                std::vector<RigDepthAdmissionLink> cached_admission_links;
                std::vector<DepthPairProvenance> cached_pair_provenance;
                const auto ensure_link_caches = [&](const Snapshot& snap) {
                    const auto& links = snap.observation_links;
                    const uint64_t head_id = links.empty() ? 0 : links.front().observation_id;
                    const uint64_t tail_id = links.empty() ? 0 : links.back().observation_id;
                    if (cached_links_rev == snap.bulk_revision && cached_links_size == links.size() &&
                        cached_links_head_id == head_id && cached_links_tail_id == tail_id) {
                        return;
                    }
                    cached_links_rev = snap.bulk_revision;
                    cached_links_size = links.size();
                    cached_links_head_id = head_id;
                    cached_links_tail_id = tail_id;
                    cached_admission_links.clear();
                    cached_admission_links.reserve(links.size());
                    cached_pair_provenance.clear();
                    cached_pair_provenance.reserve(links.size());
                    for (const auto& link : links) {
                        cached_admission_links.push_back({link.keyframe_a, link.keyframe_b,
                                                          link.origin == ObservationOrigin::Sequential,
                                                          link.origin == ObservationOrigin::Loop,
                                                          link.empirical_weight});
                        DepthPairProvenance pair;
                        pair.keyframe_a = link.keyframe_a;
                        pair.keyframe_b = link.keyframe_b;
                        pair.chain_id_a = link.chain_id_a;
                        pair.chain_id_b = link.chain_id_b;
                        pair.observation_id = link.observation_id;
                        pair.track_id = link.track_id;
                        pair.empirical_weight = link.empirical_weight;
                        if (link.origin == ObservationOrigin::Sequential) {
                            pair.edge_class = DepthObservationClass::ProvenSequential;
                            pair.provenance = DepthEdgeProvenance::RootSequentialTrack;
                        } else if (link.origin == ObservationOrigin::Loop) {
                            pair.edge_class = DepthObservationClass::ProvenLoop;
                            pair.provenance = DepthEdgeProvenance::RootLoopObservation;
                        } else if (link.origin == ObservationOrigin::LocalGeometry) {
                            pair.edge_class = DepthObservationClass::LocalGeometry;
                            pair.provenance = DepthEdgeProvenance::RootLocalGeometry;
                        } else {
                            continue;
                        }
                        cached_pair_provenance.push_back(pair);
                    }
                };
                for (;;) {
                    Job job;
                    bool leftover_drain = false;
                    bool process_succeeded = false;
                    size_t admitted_this_pop = 0;
                    DepthStepDiagnostics diag;
                    {
                        std::unique_lock lock(mutex);
                        condition.wait(lock, stop, [&] { return closing || stop.stop_requested() || pending.has_value(); });
                        if (stop.stop_requested()) {
                            pending.reset();
                            break;
                        }
                        if (closing && !pending)
                            break;
                        if (!pending)
                            continue;
                        job = std::move(*pending);
                        pending.reset();
                        active = true;
                        const double gap = depthAdmissionGap(job.state);
                        last_pop_added = false;
                        admitted_this_pop = 0;
                        leftover_drain = !job.drain && bool(final_drain_started);
                        if (!job.drain && job.admit && !owner.final_drain_signal.load() &&
                            (!final_drain_started || final_drain_budget == 0 || seconds(*final_drain_started) < final_drain_budget)) {
                            // A current verified revisit can need one older depth anchor.
                            // Admit one missing camera per lens per pop so a paired
                            // inventory keeps both lenses in the same worker step.
                            std::unordered_map<uint32_t, const CameraSample*> cameras_by_id;
                            for (const auto& c : depthCameraSamples(job.state))
                                cameras_by_id[c.id] = &c;
                            if (job.state.loop_closures != depth_loop_generation) {
                                depth_loop_generation = job.state.loop_closures;
                                revisit_depth_pair = {UINT32_MAX, UINT32_MAX};
                                struct Pair {
                                    uint32_t a = 0, b = 0;
                                    double information = 0;
                                    size_t existing = 0;
                                };
                                std::unordered_map<uint64_t, Pair> pairs;
                                for (const auto& link : job.state.observation_links) {
                                    if (link.origin != ObservationOrigin::Loop || !(link.empirical_weight > 0))
                                        continue;
                                    const auto ia = cameras_by_id.find(link.keyframe_a), ib = cameras_by_id.find(link.keyframe_b);
                                    if (ia == cameras_by_id.end() || ib == cameras_by_id.end())
                                        continue;
                                    const auto* a = ia->second;
                                    const auto* b = ib->second;
                                    if (std::max(a->timestamp, b->timestamp) < job.state.timestamp - 3.0)
                                        continue;
                                    if (!a->depth_anchors.is_valid() || !b->depth_anchors.is_valid())
                                        continue;
                                    const auto lo = std::min(a->id, b->id), hi = std::max(a->id, b->id);
                                    auto& pair = pairs[(uint64_t(lo) << 32) | hi];
                                    pair.a = lo;
                                    pair.b = hi;
                                    pair.existing = size_t(admitted.contains(lo)) + size_t(admitted.contains(hi));
                                    pair.information += double(link.empirical_weight) * link.empirical_weight;
                                }
                                if (!pairs.empty()) {
                                    const auto best = std::max_element(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
                                        if (a.second.existing != b.second.existing)
                                            return a.second.existing < b.second.existing;
                                        if (a.second.information != b.second.information)
                                            return a.second.information < b.second.information;
                                        return a.first > b.first;
                                    });
                                    revisit_depth_pair = {best->second.a, best->second.b};
                                }
                            }
                            std::vector<RigDepthAdmissionCamera> admission_cameras;
                            admission_cameras.reserve(depthCameraSamples(job.state).size() + job.state.cameras.size());
                            ensure_link_caches(job.state);
                            std::unordered_set<uint32_t> holdout_pairs;
                            std::vector<double> holdout_times;
                            holdout_pairs.reserve(holdout_accepted_view_ids.size());
                            for (const auto id : holdout_accepted_view_ids)
                                holdout_pairs.insert(id / 12);
                            for (const auto& c : depthCameraSamples(job.state))
                                if (c.depth_rectified && holdout_accepted_view_ids.contains(c.id))
                                    holdout_times.push_back(c.timestamp);
                            std::sort(holdout_times.begin(), holdout_times.end());
                            for (const auto& c : depthCameraSamples(job.state))
                                admission_cameras.push_back(makeAdmissionCamera(c, holdout_pairs, holdout_times));
                            NvtxRange admit_range("depth.admit");
                            const int live_slots = job.state.lens_count == 2 ? 6 : 2;
                            const int admission_slots =
                                leftover_drain ? int(kDepthDrainInferencesPerStep) : live_slots;
                            const bool mono = job.state.lens_count == 1;
                            if (mono)
                                std::erase_if(admitted, [&](uint32_t id) { return !cameras_by_id.contains(id); });
                            for (int slot = 0; slot < admission_slots; ++slot) {
                                auto pick = rigSelectDepthAdmission(admission_cameras, admitted, cached_admission_links,
                                                                    revisit_depth_pair[0], revisit_depth_pair[1], gap, last_admitted_time, rig_last_admitted_time,
                                                                    prefer_provenance_admission, job.state.depth_admission_keyframes);
                                if (mono && admitted.size() >= kDepthWorkingNeighborhood &&
                                    (pick.kind != RigDepthAdmissionKind::VerifiedRevisitEndpoint || admitted.size() >= mono_capacity)) {
                                    const auto coverage = monoCoveragePick(admission_cameras, admitted, mono_capacity, gap);
                                    if (coverage.add != UINT32_MAX) {
                                        if (coverage.retire != UINT32_MAX)
                                            admitted.erase(coverage.retire);
                                        pick = {coverage.add, RigDepthAdmissionKind::TemporalSpacing, "coverage", true};
                                    } else if (admitted.size() >= mono_capacity) {
                                        break;
                                    }
                                }
                                if (pick.kind == RigDepthAdmissionKind::None)
                                    break;
                                const auto it = cameras_by_id.find(pick.id);
                                if (it == cameras_by_id.end())
                                    break;
                                const CameraSample* candidate = it->second;
                                if (!candidate || owner.final_drain_signal.load() ||
                                    (final_drain_started && final_drain_budget != 0 &&
                                     seconds(*final_drain_started) >= final_drain_budget))
                                    break;
                                admitted.insert(candidate->id);
                                prefer_provenance_admission = pick.kind != RigDepthAdmissionKind::ActualProvenanceEndpoint;
                                if (pick.updates_periodic_spacing)
                                    last_admitted_time = std::max(last_admitted_time, candidate->timestamp);
                                if (candidate->depth_rectified && pick.updates_periodic_spacing) {
                                    auto [slot, inserted] = rig_last_admitted_time.try_emplace(
                                        candidate->depth_view_index, candidate->timestamp);
                                    slot->second = std::max(slot->second, candidate->timestamp);
                                }
                                job.selected_time = candidate->timestamp;
                                last_pop_added = true;
                                ++admitted_this_pop;
                            }
                        }
                        {
                            std::lock_guard owner_lock(owner.mutex);
                            owner.depth_pending = (pending ? 1 : 0) + 1;
                        }
                    }
                    try {
                        DepthStepRequest request;
                        request.map_version = job.state.map_version;
                        request.depth_tokens = depth_tokens;
                        request.max_new_inferences =
                            (leftover_drain || job.drain) ? kDepthDrainInferencesPerStep
                                                          : std::max(size_t(1), admitted_this_pop);
                        request.working_neighborhood = kDepthWorkingNeighborhood;
                        request.drain = job.drain;
                        request.views_preselected = true;
                        // Selection controls expensive depth inference. Other
                        // calibrated images remain independent support for
                        // image matching and the published surface certificate.
                        request.inference_view_ids.emplace(admitted.begin(), admitted.end());
                        request.learned_depth_refinement = learned_depth_refinement && !leftover_drain;
                        request.learned_depth_refinement_sources = learned_depth_refinement_sources;
                        request.learned_depth_refinement_diverse = learned_depth_refinement_diverse;
                        request.learned_depth_refinement_pyramid = learned_depth_refinement_pyramid;
                        request.allow_full_refusion = job.drain;
                        request.defer_fusion = leftover_drain;
                        request.depth_calibration = depth_calibration;
                        request.depth_view_gate = depth_view_gate;
                        if (owner.last_options.maximum_frames)
                            request.processed_capture_span = std::max(0.0, job.state.timestamp);
                        for (const auto& c : depthCameraSamples(job.state))
                            if (c.image_rgb.is_valid() && (!request.inference_view_ids || request.inference_view_ids->contains(c.id)))
                                request.images.push_back({c.id, c.image_rgb});
                        ensure_link_caches(job.state);
                        request.pair_provenance = cached_pair_provenance;
                        double status_publication_seconds = 0;
                        size_t status_publications = 0;
                        const auto publish_depth_status = [&] {
                            const auto started = Clock::now();
                            std::shared_ptr<const Snapshot> updated;
                            {
                                std::lock_guard owner_lock(owner.mutex);
                                auto next = std::make_shared<Snapshot>(*owner.latest);
                                copyDepthStatus(*next, job.state);
                                next->depth_pending_views = owner.depth_pending;
                                owner.updateThroughputLocked(*next);
                                next->revision = owner.latest->revision + 1;
                                next->paused = owner.paused;
                                updated = std::move(next);
                                owner.latest = updated;
                            }
                            if (owner.on_update)
                                owner.on_update();
                            status_publication_seconds += std::chrono::duration<double>(Clock::now() - started).count();
                            ++status_publications;
                        };
                        {
                            core::CUDAStreamGuard stream_guard(depth_stream);
                            diag = processor->process(job.state, request, processing_stop.get_token(), publish_depth_status);
                            diag.depth_status_publication_seconds = status_publication_seconds;
                            diag.depth_status_publications = status_publications;
                            // Fusion synchronizes before returning its result.
                            // Rehome the shallow outbound handles before
                            // acceptDepth() publishes them to readers that may
                            // outlive this worker and its stream.
                            rehome_snapshot_tensors(job.state);
                        }
                        if (diag.fusion_rebuilt)
                            last_refusion = Clock::now();
                        owner.acceptDepth(std::move(job.state), diag, job.selected_time);
                        process_succeeded = true;
                    } catch (const std::exception& error) {
                        rehome_snapshot_tensors(job.state);
                        LOG_ERROR("Depth worker step failed: {}", error.what());
                        std::lock_guard owner_lock(owner.mutex);
                        owner.depth_failure = error.what();
                        auto updated = std::make_shared<Snapshot>(*owner.latest);
                        updated->depth_error = error.what();
                        ++updated->revision;
                        owner.latest = std::move(updated);
                    } catch (...) {
                        rehome_snapshot_tensors(job.state);
                        LOG_ERROR("Depth worker step failed with unknown exception");
                        std::lock_guard owner_lock(owner.mutex);
                        owner.depth_failure = "unknown depth worker failure";
                    }
                    {
                        std::lock_guard lock(mutex);
                        if (process_succeeded) {
                            // DepthProcessor compresses cold planes at the high water mark.
                            // Bound the remaining inventory by measured host cost per view.
                            if (diag.memory.cached_views && diag.memory.total_bytes) {
                                const size_t bytes_per_view = diag.memory.total_bytes / diag.memory.cached_views;
                                mono_capacity = std::max(kDepthWorkingNeighborhood,
                                                         kDepthHostMemoryHighWaterBytes / std::max<size_t>(1, bytes_per_view));
                            }
                            for (const auto& view : diag.views) {
                                inferred_view_ids.insert(view.keyframe_id);
                                if (view.affine_accepted) {
                                    accepted_view_ids.insert(view.keyframe_id);
                                    if (view.calibrated_with_holdout)
                                        holdout_accepted_view_ids.insert(view.keyframe_id);
                                } else if (view.affine_recomputed) {
                                    accepted_view_ids.erase(view.keyframe_id);
                                    holdout_accepted_view_ids.erase(view.keyframe_id);
                                }
                            }
                        }
                        active = false;
                        last_process_succeeded = process_succeeded && diag.fusion_failure.empty();
                        last_required_pending = process_succeeded &&
                                                (diag.inferences_this_step > 0 || diag.views_deferred > 0);
                        last_step_progress = process_succeeded &&
                                             (diag.inferences_this_step > 0 || diag.views_deferred == 0);
                        std::lock_guard owner_lock(owner.mutex);
                        owner.depth_pending = pending ? 1 : 0;
                    }
                    condition.notify_all();
                }
                teardown_cuda();
            }
        };
        void runRig(const Options& requested_options, const RecordingMetadata& metadata, Snapshot& state, std::stop_token stop, Clock::time_point started) {
            Options options = requested_options;
            // Dual-fisheye rigs extract features per lens; scale the default per-lens extrema
            // budget so total 360-degree features stay ~5000-6500 while preserving full native
            // resolution SIFT repeatability (downscaling fisheye SIFT increases lost stretches).
            if (options.sift_filter_max_extrema == 4000) {
                options.sift_filter_max_extrema = 2500;
                applyTrackingBudget(options);
            }
            state.lens_count = 2;
            state.phase = SlamPhase::Opening;
            state.startup_progress = 0.03;
            state.state = "Opening rig";
            state.message = "Reading camera streams and calibration";
            publish(state);
            std::mutex startup_state_mutex;
            const auto on_startup_progress = [&](const SelfCalibProgress& update) {
                std::lock_guard lock(startup_state_mutex);
                if (!update.state.empty())
                    state.state = update.state;
                if (!update.message.empty())
                    state.message = update.message;
                state.startup_progress = std::max(
                    state.startup_progress, std::clamp(update.progress, 0.0, 1.0));
                if (update.preview_left.is_valid()) {
                    state.preview = update.preview_left;
                    ++state.preview_revision_left;
                    state.has_preview_source_frame_left = false;
                }
                if (update.preview_right.is_valid()) {
                    state.preview_right = update.preview_right;
                    ++state.preview_revision_right;
                    state.has_preview_source_frame_right = false;
                }
                publish(state);
            };
            std::optional<RigTrackingPipeline> pipeline;
            pipeline.emplace(options, metadata, stop, on_startup_progress);
            if (const double fps = pipeline->sourceFrameRate(); std::isfinite(fps) && fps > 0.0) {
                std::lock_guard lock(mutex);
                throughput_source_fps = fps;
                if (throughput_started)
                    throughput.setSourceFps(fps);
            }
            // Declare before the worker so its thread joins before cleanup even on exceptions.
            struct DepthRgbCleanup {
                std::filesystem::path directory;
                ~DepthRgbCleanup() {
                    if (!directory.empty()) {
                        std::error_code error;
                        lfs::core::native_fs::remove_all(directory, error);
                    }
                }
            } depth_rgb_cleanup;
            std::unique_ptr<DepthWorker> depth;
            if (!options.no_dense && !options.depth_weights.empty() && options.progressive_depth) {
                state.state = "Loading depth";
                state.message = "Loading depth estimation model";
                state.depth_message = "Loading DA3METRIC-LARGE for calibrated rig views";
                state.startup_progress = 0.96;
                publish(state);
                depth = std::make_unique<DepthWorker>(*this, options, stop);
            }
            const double initial_seek_time =
                options.start_timestamp > 0.0 ? options.start_timestamp : std::max(0.0, options.range.in_time);
            state.progress_start_time = initial_seek_time;
            state.progress_end_time = options.range.out_time;
            state.phase = SlamPhase::Initializing;
            state.state = "Initializing";
            state.message = "Tracking initial keyframes...";
            state.startup_progress = 0.98;
            publish(state);
            uint64_t submitted_bulk = UINT64_MAX;
            const auto epoch =
                Clock::now() -
                std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(initial_seek_time));
            pipeline->setSourceEpoch(epoch);
            {
                std::lock_guard lock(mutex);
                source_epoch_ns.store(ns(epoch), std::memory_order_relaxed);
                if (paused.load(std::memory_order_relaxed))
                    pause_started_ns = ns();
            }
            state.startup_seconds = seconds(started);
            const size_t decode_queue_capacity =
                std::clamp<size_t>(options.pipeline_queue_capacity, 1, 4);
            const size_t feature_queue_capacity = std::min<size_t>(2, decode_queue_capacity);
            std::mutex queue_mutex;
            std::condition_variable_any queue_condition;
            std::deque<PreparedRigFrame> decode_queue, feature_queue;
            std::atomic_bool finish_decode = false;
            bool decoded_all = false, extracted_all = false;
            std::exception_ptr pipeline_error;
            const bool overlap_features = options.feature_overlap;
            // Buffer decoded pairs without extending speculative feature extraction.
            std::jthread decoder([&] {
                try {
                    uint64_t applied_pause_ns = 0;
                    for (;;) {
                        {
                            std::unique_lock lock(queue_mutex);
                            queue_condition.wait(lock, stop, [&] {
                                return finish_decode || decode_queue.size() < decode_queue_capacity;
                            });
                            if (finish_decode || stop.stop_requested())
                                break;
                        }
                        waitWhilePaused(stop, applied_pause_ns, [&](uint64_t delta) { pipeline->shiftSourceEpoch(std::chrono::nanoseconds(delta)); }, &finish_decode);
                        if (finish_decode || stop.stop_requested())
                            break;
                        PreparedRigFrame prepared;
                        if (!pipeline->decodeNext(prepared))
                            break;
                        prepared.timing.source_available_ns =
                            source_epoch_ns.load(std::memory_order_relaxed) + uint64_t(prepared.frame.timestamp * 1e9);
                        {
                            std::lock_guard lock(queue_mutex);
                            if (finish_decode)
                                break;
                            decode_queue.push_back(std::move(prepared));
                        }
                        queue_condition.notify_all();
                    }
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): exception captured via std::current_exception() and rethrown on tracking thread
                    std::lock_guard lock(queue_mutex);
                    if (!pipeline_error)
                        pipeline_error = std::current_exception();
                }
                {
                    std::lock_guard lock(queue_mutex);
                    decoded_all = true;
                }
                queue_condition.notify_all();
                condition.notify_all();
            });
            std::jthread extractor([&] {
                pinVideoWorkerIfConfigured();
                try {
                    for (;;) {
                        PreparedRigFrame prepared;
                        {
                            std::unique_lock lock(queue_mutex);
                            queue_condition.wait(lock, stop, [&] {
                                return finish_decode ||
                                       (feature_queue.size() < feature_queue_capacity && !decode_queue.empty()) ||
                                       (decoded_all && decode_queue.empty());
                            });
                            if (finish_decode || stop.stop_requested())
                                break;
                            if (decode_queue.empty())
                                break;
                            prepared = std::move(decode_queue.front());
                            decode_queue.pop_front();
                        }
                        queue_condition.notify_all();
                        if (overlap_features && !pipeline->canSkipEagerFeatures())
                            pipeline->extractFeatures(prepared);
                        {
                            std::lock_guard lock(queue_mutex);
                            if (finish_decode)
                                break;
                            feature_queue.push_back(std::move(prepared));
                        }
                        queue_condition.notify_all();
                    }
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): exception captured via std::current_exception() and rethrown on tracking thread
                    std::lock_guard lock(queue_mutex);
                    if (!pipeline_error)
                        pipeline_error = std::current_exception();
                    finish_decode = true;
                }
                {
                    std::lock_guard lock(queue_mutex);
                    extracted_all = true;
                }
                queue_condition.notify_all();
                condition.notify_all();
            });
            struct RigPipelineGuard {
                std::jthread& decoder;
                std::jthread& extractor;
                std::atomic_bool& finish;
                std::mutex& queue_mutex;
                std::condition_variable_any& queue_condition;
                std::mutex& session_mutex;
                std::condition_variable_any& session_condition;
                void join() {
                    finish = true;
                    {
                        std::lock_guard lock(queue_mutex);
                    }
                    queue_condition.notify_all();
                    {
                        std::lock_guard lock(session_mutex);
                    }
                    session_condition.notify_all();
                    if (decoder.joinable())
                        decoder.join();
                    if (extractor.joinable())
                        extractor.join();
                }
                ~RigPipelineGuard() { join(); }
            } pipeline_guard{decoder, extractor, finish_decode, queue_mutex, queue_condition, mutex, condition};
            while (!stop.stop_requested()) {
                waitWhilePaused(stop);
                if (stop.stop_requested())
                    break;
                PreparedRigFrame prepared;
                std::exception_ptr error;
                size_t waiting = 0;
                bool exhausted = false;
                {
                    std::unique_lock lock(queue_mutex);
                    queue_condition.wait(lock, stop, [&] { return extracted_all || !feature_queue.empty(); });
                    if (feature_queue.empty()) {
                        error = pipeline_error;
                        exhausted = true;
                    } else {
                        waiting = decode_queue.size() + feature_queue.size();
                        state.waiting_selected_frames = waiting;
                        state.peak_waiting_selected_frames = std::max(state.peak_waiting_selected_frames, waiting);
                        prepared = std::move(feature_queue.front());
                        feature_queue.pop_front();
                    }
                }
                queue_condition.notify_all();
                if (error)
                    std::rethrow_exception(error);
                if (exhausted)
                    break;
                FrameTiming timing;
                const bool publish_snapshot = pipeline->process(std::move(prepared), state, timing);
                state.phase = state.state == "Tracking" ? SlamPhase::Tracking : SlamPhase::Initializing;
                state.reprojection_median_px = state.rmse;
                state.startup_progress = 1.0;
                timing.waiting_selected_frames = waiting;
                state.source_available_ns = timing.source_available_ns;
                if (publish_snapshot)
                    publish(state, &timing);
                else
                    recordTiming(std::move(timing));
                if (depth && state.bulk_revision != submitted_bulk)
                    if (depth->enqueue(state))
                        submitted_bulk = state.bulk_revision;
            }
            pipeline_guard.join();
            pipeline->releaseDecodeResources();
            SlamGpuService::instance().releaseSift();
            const auto drain_begin = Clock::now();
            state.phase = SlamPhase::Refining;
            state.state = "Refining";
            state.message = "Finishing map optimization";
            publish(state);
            pipeline->finish(state, [&] { publish(state); });
            publish(state);
            // Release SLAM map/tracker/engine allocations and return freed arenas to the OS
            // before final depth consolidation, keeping spilled RGB views until depth finishes.
            depth_rgb_cleanup.directory = pipeline->detachDepthRgbDirectory();
            pipeline.reset();
            trimHostHeapToOs();
            if (!stop.stop_requested() && depth) {
                state.phase = SlamPhase::Colorizing;
                state.state = "Draining depth";
                state.message = state.depth_message.empty() ? "Estimating leftover depth views..." : state.depth_message;
                publish(state);
                const auto depth_begin = Clock::now();
                depth->drain(state, options.final_drain_budget_seconds);
                state.state = "Colorizing";
                state.final_depth_drain_seconds = seconds(depth_begin);
                publish(state);
            } else if (!stop.stop_requested() && !options.no_dense && !options.depth_weights.empty()) {
                state.phase = SlamPhase::Colorizing;
                state.state = "Adding depth";
                publish(state);
                const auto depth_begin = Clock::now();
                try {
                    addDepthDetail(state, options.depth_weights, stop, [&] { publish(state); }, options.depth_tokens);
                } catch (const std::exception& error) {
                    LOG_ERROR("Rig depth detail pass failed: {}", error.what());
                    state.depth_error = error.what();
                }
                state.final_depth_drain_seconds = seconds(depth_begin);
                state.state = "Colorizing";
            }
            if (depth) {
                depth->close();
                depth.reset();
                trimHostHeapToOs();
            }
            state.required_drain_seconds = seconds(drain_begin);
            {
                std::lock_guard lock(mutex);
                paused = false;
            }
            state.preview = {};
            state.preview_right = {};
            state.preview_ref = {};
            state.preview_ref_right = {};
            state.phase = stop.stop_requested() ? SlamPhase::Stopped : SlamPhase::Finished;
            state.reprojection_median_px = state.rmse;
            state.message = stop.stop_requested()
                                ? "Rig tracking stopped"
                                : (state.video_count > 1 ? std::format("{} videos finished", state.video_count)
                                                         : "Video finished");
        }
        void runMultiCameraRig(const Options& requested_options,
                               const std::vector<std::filesystem::path>& clip_paths,
                               const MultiCameraRigOptions& raw_rig_opts,
                               Snapshot& state,
                               const std::stop_token stop,
                               const Clock::time_point started,
                               const std::optional<ClipTimelineEntry>& panorama_clip = std::nullopt) {
            Options options = requested_options;
            options.resolveDepthDefaults();
            applyTrackingBudget(options);
            const bool panorama = panorama_clip.has_value();
            state.equirectangular = panorama;
            if (!panorama && (raw_rig_opts.sensors.size() < 2 || clip_paths.size() < raw_rig_opts.sensors.size()))
                throw std::invalid_argument("Multi-camera rigid rig requires one video stream per calibrated sensor");

            std::vector<size_t> panorama_selection;
            if (panorama) {
                auto range = options.range;
                using io::CaptureDensityMode;
                const auto supports_density = [](const CaptureDensityMode density) {
                    return density == CaptureDensityMode::All || density == CaptureDensityMode::EveryNth ||
                           density == CaptureDensityMode::Fps;
                };
                if (!range.clip_density.empty()) {
                    if (range.clip_density.size() != 1 || range.clip_density.front().first != 0)
                        throw std::invalid_argument(LOC("capture.err_panorama_density"));
                    const auto [mode, parameter] = range.resolvedClipDensity(0);
                    range.density = mode;
                    if (mode == CaptureDensityMode::EveryNth)
                        range.every_n = static_cast<int>(std::lround(std::clamp(
                            parameter, 1.0, static_cast<double>(std::numeric_limits<int>::max()))));
                    else if (mode == CaptureDensityMode::Fps)
                        range.target_fps = parameter;
                    range.clip_density.clear();
                    range.clip_density_param.clear();
                }
                if (!supports_density(range.density))
                    throw std::invalid_argument(LOC("capture.err_panorama_density"));
                panorama_selection = range.selectFrameIndices(panorama_clip->frame_times);
                if (panorama_selection.empty())
                    throw std::invalid_argument(LOC("capture.err_slam_empty_range"));
            }

            VideoOptions vopts;
            vopts.decoder = options.decoder == "software" ? VideoDecoder::Software
                            : options.decoder == "nvdec"  ? VideoDecoder::NVDEC
                                                          : VideoDecoder::Auto;
            vopts.allow_cpu_fallback = options.decoder != "nvdec";
            vopts.color_matrix = options.color_matrix == "bt709"   ? VideoColorMatrix::BT709
                                 : options.color_matrix == "bt601" ? VideoColorMatrix::BT601
                                                                   : VideoColorMatrix::SoftwareDefault;
            vopts.causal_replay = options.realtime;
            vopts.sequence_fps = std::max(1.0, options.target_fps);
            vopts.color = options.color;
            vopts.resolved_colors = state.resolved_video_colors;

            MultiCameraRigOptions scaled_rig = raw_rig_opts;
            preprocessing::LensCamera panorama_camera;
            std::vector<preprocessing::LensFace> panorama_faces;
            std::vector<std::unique_ptr<Video>> videos;
            double min_duration = std::numeric_limits<double>::infinity();
            if (panorama) {
                vopts.video_stream_index = panorama_clip->stream_indices.front();
                vopts.use_demux_timeline = true;
                vopts.retain_cpu_preview = false;
                vopts.read_motion_metadata = false;
                const int max_face_size = options.processing_width / 2;
                auto v = std::make_unique<Video>(clip_paths.front(), 4 * max_face_size, stop, vopts);
                {
                    const auto diag = v->diagnostics();
                    recordResolvedVideoStream(
                        state.resolved_video_colors, clip_paths.front(),
                        diag.video_stream_index, diag.resolved_color);
                }
                const int face_size = std::max(1, std::min(max_face_size, v->width() / 4));
                panorama_camera.projection.model = static_cast<int>(core::CameraModelType::EQUIRECTANGULAR);
                panorama_camera.width = v->width();
                panorama_camera.height = v->height();
                panorama_faces = preprocessing::plan_lens_faces(panorama_camera, face_size);
                scaled_rig.source = "Equirectangular";
                for (const auto& face : panorama_faces) {
                    MultiCameraRigSensor sensor;
                    auto& cal = sensor.calibration;
                    cal.width = cal.height = face.size;
                    cal.fx = cal.fy = face.focal;
                    cal.cx = cal.cy = (face.size - 1) * 0.5;
                    for (int row = 0; row < 3; ++row)
                        for (int col = 0; col < 3; ++col)
                            sensor.R_sr(row, col) = face.rotation[3 * row + col];
                    scaled_rig.sensors.push_back(std::move(sensor));
                }
                min_duration = panorama_clip->duration;
                videos.push_back(std::move(v));
                if (!options.work_directory.empty() &&
                    (options.camera_image_directory.empty() ||
                     options.camera_image_directory == options.work_directory / "images"))
                    options.camera_image_directory = options.work_directory / "panorama_views";
                if (options.camera_image_directory.empty()) {
                    const auto directory = core::native_fs::temp_directory_path() /
                                           ("lfs_slam_panorama_" + core::generate_uuid_v4().to_string());
                    core::native_fs::create_directory(directory);
                    owned_temp_staging_dir = directory;
                    options.camera_image_directory = directory;
                }
            } else {
                videos.reserve(scaled_rig.sensors.size());
                for (size_t s = 0; s < scaled_rig.sensors.size(); ++s) {
                    auto v = std::make_unique<Video>(clip_paths[s], options.processing_width, stop, vopts);
                    const auto diag = v->diagnostics();
                    recordResolvedVideoStream(
                        state.resolved_video_colors, clip_paths[s],
                        diag.video_stream_index, diag.resolved_color);
                    scaled_rig.sensors[s].calibration =
                        scaled_rig.sensors[s].calibration.scaled(v->width(), v->height());
                    if (v->duration() > 0.0)
                        min_duration = std::min(min_duration, v->duration());
                    videos.push_back(std::move(v));
                }
            }
            const size_t n_cams = scaled_rig.sensors.size();
            std::vector<int> video_stream_indices(videos.size(), -1);
            for (size_t i = 0; i < videos.size(); ++i) {
                if (videos[i])
                    video_stream_indices[i] = videos[i]->diagnostics().video_stream_index;
            }
            const double rig_duration = std::isfinite(min_duration) ? min_duration : 0.0;
            const auto cam_model = engine::CameraModel::fromMultiCameraRig(scaled_rig);

            // Inspect embedded GPMF (`gpmd`) telemetry across all rig streams for automatic
            // gyroscope time synchronization, sub-frame rotation compensation, IMU prior, and gravity.
            std::vector<std::optional<GpmfMetadata>> gpmfs(n_cams);
            std::vector<double> frame_period_s(n_cams, 1.0 / 30.0);
            for (size_t s = 0; !panorama && s < n_cams; ++s) {
                gpmfs[s] = readGpmfMetadata(clip_paths[s], stop);
                if (gpmfs[s] && gpmfs[s]->video_fps > 1.0 && std::isfinite(gpmfs[s]->video_fps))
                    frame_period_s[s] = 1.0 / gpmfs[s]->video_fps;
            }
            const GpmfRigSync gpmf_sync = synchronizeGpmfRig(gpmfs);
            if (gpmf_sync.valid) {
                LOG_INFO("Multi-camera rig: {}", gpmf_sync.summary);
                constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
                for (size_t s = 1; s < n_cams; ++s) {
                    const Eigen::Matrix3d R_cal_s0 = cam_model.R_sr(unsigned(s)) * cam_model.R_sr(0).transpose();
                    const double cal_diff_deg =
                        Eigen::AngleAxisd(gpmf_sync.R_s_from_ref[s] * R_cal_s0.transpose()).angle() * kRadToDeg;
                    LOG_INFO("  cam[{}] '{}' offset={:+.4f}s ({:+.2f} frames), gyro_corr={:.4f}, "
                             "gyro_vs_rig_rot_err={:.2f} deg, grav_med={:.2f} deg",
                             s, core::path_to_utf8(clip_paths[s].filename()), gpmf_sync.offsets_s[s],
                             gpmf_sync.offsets_s[s] / frame_period_s[s], gpmf_sync.correlation[s], cal_diff_deg,
                             gpmf_sync.gravity_median_deg[s]);
                }
            }

            CaptureMotion rig_motion(options.use_orientation);
            GravityEstimator rig_gravity;
            bool rig_gravity_stabilized = false;
            if (gpmfs[0] && gpmfs[0]->recognized) {
                const auto gpmf0 = std::make_shared<const GpmfMetadata>(*gpmfs[0]);
                const Eigen::Matrix3d R_rig_from_cam0 = cam_model.R_sr(0).transpose();
                rig_motion.setGpmfSource(gpmf0, R_rig_from_cam0, 0.0);
                const auto insert_rig_grav = [&](const double t_s, const Eigen::Vector3d& g_cam0) {
                    const double n = g_cam0.norm();
                    if (!std::isfinite(t_s) || !g_cam0.allFinite() || !(n > 0.5))
                        return;
                    const Eigen::Vector3d g_rig = R_rig_from_cam0 * (g_cam0 / n);
                    rig_gravity.down_camera[t_s] = glm::dvec3(g_rig.x(), g_rig.y(), g_rig.z());
                };
                if (!gpmf0->gravity.empty()) {
                    for (const auto& gs : gpmf0->gravity)
                        insert_rig_grav(gs.time_s, gs.value);
                } else if (gpmf0->accelerometer.size() >= 20) {
                    const double t0 = gpmf0->accelerometer.front().time_s;
                    const double t1 = gpmf0->accelerometer.back().time_s;
                    for (double t = t0; t <= t1 + 1e-6; t += 0.1) {
                        if (const auto g = gpmf0->gravityAt(t))
                            insert_rig_grav(t, *g);
                    }
                }
                if (!rig_gravity.down_camera.empty()) {
                    rig_gravity_stabilized = !gpmf0->stabilization_off;
                    rig_gravity.source = "Embedded GPMF telemetry gravity";
                }
            }

            state.lens_count = static_cast<unsigned>(n_cams);
            state.lens_inliers.assign(n_cams, 0);
            state.calibration_source = scaled_rig.source;
            state.duration = rig_duration;
            state.phase = SlamPhase::Initializing;
            state.state = "Initializing";
            state.message = std::format("Initializing {}-camera rigid rig", n_cams);
            state.startup_progress = 1.0;
            state.startup_seconds = seconds(started);
            publish(state);

            engine::EngineConfig ecfg;
            ecfg.enable_loop_closure = true;
            ecfg.deterministic_ordered_mapping = options.deterministic_ordered_mapping;
            ecfg.allow_load_shedding = options.realtime && !ecfg.deterministic_ordered_mapping;
            ecfg.final_global_ba_budget_seconds = options.final_sparse_ba_budget_seconds;
            ecfg.enable_soft_rig_refinement = !panorama;
            engine::SlamEngine eng(cam_model, ecfg, stop);
            TensorSift sift;
            SkyMaskTracker rig_sky_tracker(
                SkyMaskConfig{
                    .enabled = options.ignore_sky,
                    .cache_only = true,
                    .expected_lens_count = std::max<size_t>(1, n_cams),
                    .weights = options.depth_weights,
                },
                stop);
            uint64_t rig_sky_warp_epoch = 0;

            const double step_s = 1.0 / std::max(1.0, options.target_fps);
            double next_t = std::max(0.0, options.start_timestamp);
            if (panorama) {
                next_t = std::max(next_t, panorama_clip->frame_times[panorama_selection.front()]);
                state.progress_start_time = next_t;
                state.progress_end_time = options.range.out_time;
            }
            if (gpmf_sync.valid) {
                double min_common_start = 0.0;
                for (size_t s = 0; s < n_cams; ++s)
                    min_common_start = std::max(min_common_start, gpmf_sync.offsets_s[s]);
                next_t = std::max(next_t, min_common_start);
                for (size_t s = 0; s < n_cams; ++s) {
                    const double local_start = std::max(0.0, next_t - gpmf_sync.offsets_s[s]);
                    if (local_start > 0.5)
                        videos[s]->seek(local_start);
                }
            } else if (next_t > 0.05 && (!panorama || !options.realtime)) {
                for (auto& v : videos) {
                    if (panorama)
                        v->seekForTarget(-1.0, next_t);
                    else
                        v->seek(next_t);
                }
            }

            if (!options.camera_image_directory.empty()) {
                lfs::core::native_fs::create_directories(options.camera_image_directory);
            }
            std::optional<BoundedImageWriter> rig_jpeg_writer;
            if ((!panorama || options.save_camera_images) && !options.camera_image_directory.empty()) {
                rig_jpeg_writer.emplace(2, 16, 92);
            }
            struct RigKfSensorMeta {
                std::filesystem::path image_path;
                std::filesystem::path source_image_path;
                std::filesystem::path source_mask_path;
                core::Tensor valid_mask;
                core::Tensor auto_valid_mask;
                int64_t source_pts = std::numeric_limits<int64_t>::min();
                double source_local_timestamp = 0.0;
                int source_image_width = 0;
                int source_image_height = 0;
                size_t source_frame_index = 0;
            };
            std::unordered_map<uint64_t, std::vector<RigKfSensorMeta>> saved_kf_meta;
            std::unordered_map<uint64_t, std::vector<RigKfSensorMeta>> saved_frame_meta;
            std::vector<core::Tensor> last_saved_frame_masks(n_cams);
            size_t pair_idx = 0;
            size_t next_panorama_selection = 0;
            struct PanoramaFrame {
                double timestamp;
                int64_t pts;
                size_t source_index;
            };
            std::vector<PanoramaFrame> panorama_frames;
            Clock::time_point last_bulk{};
            Clock::time_point last_rig_preview{};
            std::vector<VideoFrame> frames(n_cams);
            std::vector<bool> has_cached_frame(n_cams, false);

            // Precompute overlapping stereo camera pairs from calibrated intrinsics & extrinsics
            // once per rig so surround/disjoint sensors never pay O(N^2) GPU matching cost.
            struct StereoPairCandidate {
                unsigned s1 = 0;
                unsigned s2 = 0;
                double baseline = 0.0;
            };
            std::vector<StereoPairCandidate> eligible_stereo_pairs;
            {
                constexpr std::array<double, 5> kTestDepths = {0.5, 1.5, 5.0, 20.0, 100.0};
                auto pair_has_fov_overlap = [&](const unsigned sa, const unsigned sb) -> bool {
                    const auto check_dir = [&](const unsigned src, const unsigned dst) -> bool {
                        const int sw = cam_model.width(src);
                        const int sh = cam_model.height(src);
                        if (sw <= 0 || sh <= 0)
                            return false;
                        const Eigen::Vector3d orig = cam_model.sensorOriginInRig(src);
                        const Eigen::Matrix3d R_rs = cam_model.R_sr(src).transpose();
                        for (int gy = 0; gy < 5; ++gy) {
                            const double v = (double(gy) + 0.5) * double(sh) / 5.0;
                            for (int gx = 0; gx < 7; ++gx) {
                                const double u = (double(gx) + 0.5) * double(sw) / 7.0;
                                const auto b = cam_model.unprojectSensor(src, {u, v});
                                if (!b)
                                    continue;
                                const Eigen::Vector3d dir = (R_rs * (*b)).normalized();
                                for (const double d : kTestDepths) {
                                    Eigen::Vector2d uv_dst;
                                    if (cam_model.projectRig(dst, orig + d * dir, uv_dst, true))
                                        return true;
                                }
                            }
                        }
                        return false;
                    };
                    return check_dir(sa, sb) || check_dir(sb, sa);
                };
                for (unsigned s1 = 0; s1 < n_cams; ++s1) {
                    if (!cam_model.usesSensor(s1))
                        continue;
                    for (unsigned s2 = s1 + 1; s2 < n_cams; ++s2) {
                        if (!cam_model.usesSensor(s2))
                            continue;
                        const double b = cam_model.baseline(s1, s2);
                        if (b <= 1e-4)
                            continue;
                        if (pair_has_fov_overlap(s1, s2))
                            eligible_stereo_pairs.push_back({s1, s2, b});
                    }
                }
                std::stable_sort(eligible_stereo_pairs.begin(), eligible_stereo_pairs.end(),
                                 [](const StereoPairCandidate& a, const StereoPairCandidate& b) {
                                     return a.baseline > b.baseline;
                                 });
            }

            auto export_rig_state = [&](const bool force_publish) {
                const auto now = Clock::now();
                if (!force_publish && last_bulk != Clock::time_point{} &&
                    seconds(last_bulk) < options.bulk_publish_interval)
                    return;
                last_bulk = now;

                // Snapshot compact raw map state under map.mutex, then perform all bulk tensor
                // construction, CameraSample assembly, reprojection projection, and gravity
                // alignment OUTSIDE map.mutex so background mapping & loop closure never stall.
                const engine::CameraModel cur_cam = eng.camera();
                struct LmSnap {
                    Eigen::Vector3d pos;
                    std::array<float, 3> color;
                    Eigen::Vector3d mean_normal;
                    int32_t track_len = 0;
                    float max_parallax_deg = 0.0f;
                };
                struct KfSnap {
                    uint32_t id = 0;
                    uint64_t frame_id = 0;
                    double timestamp = 0.0;
                    float sharpness = -1.0f;
                    uint32_t spanning_root = UINT32_MAX;
                    uint8_t mono_camera_index = 0;
                    engine::SE3 pose_cw;
                    std::vector<engine::SE3> sensor_poses_cw;
                    std::vector<Eigen::Matrix3d> sensor_subframe_R;
                };
                struct TrajSnap {
                    uint64_t frame_id = 0;
                    double timestamp = 0.0;
                    float sharpness = -1.0f;
                    bool starts_segment = false;
                    bool pruned = false;
                    engine::SE3 pose_cw;
                    std::vector<engine::SE3> sensor_poses_cw;
                    std::vector<Eigen::Matrix3d> sensor_subframe_R;
                };
                struct ReprojObsSnap {
                    Eigen::Vector3d lm_pos;
                    size_t kf_snap_idx = 0;
                    Eigen::Vector2d pixel;
                    uint8_t sensor = 0;
                };

                uint64_t snap_map_version = 0;
                uint64_t snap_warp_epoch = 0;
                size_t snap_num_kfs = 0;
                std::vector<LmSnap> lm_snaps;
                std::vector<KfSnap> kf_snaps;
                std::vector<TrajSnap> traj_snaps;
                std::vector<ReprojObsSnap> reproj_snaps;

                {
                    auto& map = eng.map();
                    std::lock_guard lock(map.mutex);
                    snap_map_version = map.geometry_version;
                    snap_warp_epoch = map.warp_epoch;
                    snap_num_kfs = map.numKeyframes();

                    lm_snaps.reserve(map.landmarks.size());
                    for (const auto& [id, lm] : map.landmarks) {
                        (void)id;
                        if (!lm || lm->erased || !lm->position.allFinite())
                            continue;
                        lm_snaps.push_back({lm->position, lm->color, lm->mean_normal,
                                            int32_t(std::min<size_t>(lm->observations.size(), size_t(INT32_MAX))),
                                            lm->max_parallax_deg});
                    }

                    std::unordered_map<uint32_t, size_t> kf_id_to_snap;
                    kf_snaps.reserve(map.keyframe_order.size());
                    kf_id_to_snap.reserve(map.keyframe_order.size());
                    for (const uint32_t kid : map.keyframe_order) {
                        const auto kf = map.getKeyframe(kid);
                        if (!kf || kf->erased)
                            continue;
                        kf_id_to_snap[kf->id] = kf_snaps.size();
                        kf_snaps.push_back({kf->id, kf->frame_id, kf->timestamp, kf->sharpness,
                                            kf->spanning_root, kf->mono_camera_index, kf->pose_cw,
                                            kf->sensor_poses_cw, kf->sensor_subframe_R});
                    }

                    const auto resolved_poses = map.resolveTrajectoryPoses();
                    traj_snaps.reserve(map.trajectory.size());
                    for (size_t ti = 0; ti < map.trajectory.size(); ++ti) {
                        const auto& rec = map.trajectory[ti];
                        traj_snaps.push_back({rec.frame_id, rec.timestamp, rec.sharpness,
                                              rec.starts_segment, rec.pruned, resolved_poses[ti],
                                              rec.sensor_poses_cw, rec.sensor_subframe_R});
                    }

                    if (force_publish) {
                        reproj_snaps.reserve(map.landmarks.size() * 2);
                        for (const auto& [lid, lm] : map.landmarks) {
                            (void)lid;
                            if (!lm || lm->erased || !lm->position.allFinite())
                                continue;
                            for (const auto& [okf_id, oidx] : lm->observations) {
                                const auto ksit = kf_id_to_snap.find(okf_id);
                                if (ksit == kf_id_to_snap.end())
                                    continue;
                                const auto okf = map.getKeyframe(okf_id);
                                if (!okf || okf->erased || oidx >= okf->observations.size())
                                    continue;
                                const auto& obs = okf->observations[oidx];
                                reproj_snaps.push_back({lm->position, ksit->second, obs.pixel, obs.sensor});
                            }
                        }
                    }
                }

                state.map_version = snap_map_version;
                state.map_warp_epoch = snap_warp_epoch;
                ++state.bulk_revision;

                const size_t n_pts = lm_snaps.size();
                state.map_points = n_pts;
                state.points = core::Tensor::empty({n_pts, 3}, core::Device::CPU);
                state.colors = core::Tensor::empty({n_pts, 3}, core::Device::CPU);
                state.point_normals = core::Tensor::empty({n_pts, 3}, core::Device::CPU);
                state.point_track_lengths = core::Tensor::empty({n_pts}, core::Device::CPU, core::DataType::Int32);
                state.point_parallax_deg = core::Tensor::empty({n_pts}, core::Device::CPU);
                if (n_pts > 0) {
                    float* p_dst = state.points.ptr<float>();
                    float* c_dst = state.colors.ptr<float>();
                    float* n_dst = state.point_normals.ptr<float>();
                    int32_t* t_dst = state.point_track_lengths.ptr<int32_t>();
                    float* par_dst = state.point_parallax_deg.ptr<float>();
                    for (size_t i = 0; i < n_pts; ++i) {
                        const auto& lm = lm_snaps[i];
                        p_dst[i * 3 + 0] = float(lm.pos.x());
                        p_dst[i * 3 + 1] = float(lm.pos.y());
                        p_dst[i * 3 + 2] = float(lm.pos.z());
                        c_dst[i * 3 + 0] = lm.color[0];
                        c_dst[i * 3 + 1] = lm.color[1];
                        c_dst[i * 3 + 2] = lm.color[2];
                        if (lm.mean_normal.allFinite() && lm.mean_normal.squaredNorm() > 1e-8) {
                            const Eigen::Vector3d out_n = (-lm.mean_normal).normalized();
                            n_dst[i * 3 + 0] = float(out_n.x());
                            n_dst[i * 3 + 1] = float(out_n.y());
                            n_dst[i * 3 + 2] = float(out_n.z());
                        } else {
                            n_dst[i * 3 + 0] = 0.0f;
                            n_dst[i * 3 + 1] = 0.0f;
                            n_dst[i * 3 + 2] = 0.0f;
                        }
                        t_dst[i] = lm.track_len;
                        par_dst[i] = lm.max_parallax_deg;
                    }
                }

                auto build_sensor_sample = [&](const uint32_t sample_id,
                                               const uint64_t frame_id,
                                               const unsigned s,
                                               const double timestamp,
                                               const float sharpness,
                                               const bool is_kf,
                                               const uint32_t spanning_root,
                                               const engine::SE3& pose_sw,
                                               const RigKfSensorMeta* smeta) {
                    const Eigen::Matrix3d R_wc_s = pose_sw.R.transpose();
                    const Eigen::Vector3d c_s = pose_sw.center();
                    const Calibration& cal = cur_cam.multiCameraSensorCalibration(s);
                    CameraSample cs;
                    cs.id = sample_id;
                    cs.pair_index = panorama ? panorama_frames.at(frame_id).source_index : frame_id;
                    cs.lens_index = s;
                    cs.source_video_index = panorama ? 0 : s;
                    if (!panorama) {
                        cs.source_video_path = clip_paths[s];
                        if (s < video_stream_indices.size())
                            cs.video_stream_index = video_stream_indices[s];
                    }
                    cs.timestamp = timestamp;
                    cs.sharpness = sharpness;
                    cs.is_slam_keyframe = is_kf;
                    cs.spanning_root_id = spanning_root;
                    cs.map_version = state.map_version;
                    cs.image_width = cal.width;
                    cs.image_height = cal.height;
                    cs.fx = cal.fx;
                    cs.fy = cal.fy;
                    cs.cx = cal.cx;
                    cs.cy = cal.cy;
                    const int col_w = (smeta && smeta->source_image_width > 0)
                                          ? smeta->source_image_width
                                          : (panorama ? cal.width : videos[s]->sourceWidth());
                    const int col_h = (smeta && smeta->source_image_height > 0)
                                          ? smeta->source_image_height
                                          : (panorama ? cal.height : videos[s]->sourceHeight());
                    const int target_w = col_w > 0 ? col_w : cal.width;
                    const int target_h = col_h > 0 ? col_h : cal.height;
                    const double sx = cal.width > 0 ? double(target_w) / double(cal.width) : 1.0;
                    const double sy = cal.height > 0 ? double(target_h) / double(cal.height) : 1.0;
                    cs.colmap_width = target_w;
                    cs.colmap_height = target_h;
                    if (cal.model == Calibration::Model::Fisheye) {
                        cs.colmap_model_id = 5;
                        cs.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                            cal.k[0], cal.k[1], cal.k[2], cal.k[3]};
                    } else if (cal.model == Calibration::Model::RadialTangential) {
                        if (std::abs(cal.k[2]) > 1e-12) {
                            cs.colmap_model_id = 6;
                            cs.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                                cal.k[0], cal.k[1], cal.p1, cal.p2, cal.k[2], 0.0, 0.0, 0.0};
                        } else {
                            cs.colmap_model_id = 4;
                            cs.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                                cal.k[0], cal.k[1], cal.p1, cal.p2};
                        }
                    } else {
                        cs.colmap_model_id = 1;
                        cs.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy};
                    }
                    for (int col = 0; col < 3; ++col)
                        for (int row = 0; row < 3; ++row)
                            cs.rotation[col][row] = R_wc_s(row, col);
                    cs.center = {c_s.x(), c_s.y(), c_s.z()};
                    if (smeta) {
                        cs.image_path = smeta->image_path;
                        cs.source_image_path = smeta->source_image_path;
                        cs.source_mask_path = smeta->source_mask_path;
                        cs.source_pts = smeta->source_pts;
                        cs.source_local_timestamp = smeta->source_local_timestamp;
                        if (panorama)
                            cs.source_frame_index = smeta->source_frame_index;
                        cs.source_image_width = target_w;
                        cs.source_image_height = target_h;
                        if (smeta->valid_mask.is_valid())
                            cs.native_valid_mask = smeta->valid_mask;
                    }
                    return cs;
                };

                state.cameras.clear();
                state.cameras.reserve(kf_snaps.size() * n_cams);
                std::unordered_map<uint64_t, const KfSnap*> kf_by_frame;
                kf_by_frame.reserve(kf_snaps.size());
                for (const auto& kf : kf_snaps) {
                    kf_by_frame[kf.frame_id] = &kf;
                    const auto meta_it = saved_kf_meta.find(kf.frame_id);
                    const auto fmeta_it = saved_frame_meta.find(kf.frame_id);
                    for (unsigned s = 0; s < n_cams; ++s) {
                        if (!cur_cam.usesSensor(s))
                            continue;
                        const engine::SE3 pose_sw =
                            (s < kf.sensor_poses_cw.size() && kf.sensor_poses_cw[s].R.allFinite() &&
                             kf.sensor_poses_cw[s].t.allFinite())
                                ? kf.sensor_poses_cw[s]
                            : (s < kf.sensor_subframe_R.size() && kf.sensor_subframe_R[s].allFinite())
                                ? engine::SE3{kf.sensor_subframe_R[s] * cur_cam.R_sr(s) * kf.pose_cw.R,
                                              kf.sensor_subframe_R[s] *
                                                  (cur_cam.R_sr(s) * kf.pose_cw.t + cur_cam.t_sr(s))}
                                : engine::SE3{cur_cam.R_sr(s) * kf.pose_cw.R,
                                              cur_cam.R_sr(s) * kf.pose_cw.t + cur_cam.t_sr(s)};
                        const RigKfSensorMeta* smeta =
                            (meta_it != saved_kf_meta.end() && s < meta_it->second.size())
                                ? &meta_it->second[s]
                                : ((fmeta_it != saved_frame_meta.end() && s < fmeta_it->second.size())
                                       ? &fmeta_it->second[s]
                                       : nullptr);
                        state.cameras.push_back(build_sensor_sample(
                            uint32_t(kf.id * n_cams + s), kf.frame_id, s, kf.timestamp, kf.sharpness,
                            true, kf.spanning_root, pose_sw, smeta));
                    }
                }
                state.keyframes = snap_num_kfs;

                state.trajectory.clear();
                state.trajectory.reserve(traj_snaps.size());
                if (force_publish && !panorama) {
                    state.tracked_rig_cameras.clear();
                    state.tracked_rig_cameras.reserve(traj_snaps.size() * n_cams);
                }
                bool pending_segment_break = false;
                for (size_t ti = 0; ti < traj_snaps.size(); ++ti) {
                    const auto& rec = traj_snaps[ti];
                    if (rec.pruned) {
                        pending_segment_break = pending_segment_break || rec.starts_segment;
                        continue;
                    }
                    const auto& pose = rec.pose_cw;
                    const Eigen::Matrix3d R_wc = pose.R.transpose();
                    const Eigen::Vector3d c = pose.center();
                    CameraSample tc;
                    tc.id = uint32_t(rec.frame_id);
                    tc.timestamp = rec.timestamp;
                    tc.sharpness = rec.sharpness;
                    tc.starts_segment = pending_segment_break || rec.starts_segment;
                    pending_segment_break = false;
                    for (int col = 0; col < 3; ++col)
                        for (int row = 0; row < 3; ++row)
                            tc.rotation[col][row] = R_wc(row, col);
                    tc.center = {c.x(), c.y(), c.z()};
                    state.trajectory.push_back(std::move(tc));

                    if (force_publish && !panorama) {
                        const auto kfit = kf_by_frame.find(rec.frame_id);
                        const KfSnap* kf = (kfit != kf_by_frame.end()) ? kfit->second : nullptr;
                        const auto kf_meta_it = kf ? saved_kf_meta.find(rec.frame_id) : saved_kf_meta.end();
                        const auto fr_meta_it = saved_frame_meta.find(rec.frame_id);
                        for (unsigned s = 0; s < n_cams; ++s) {
                            if (!cur_cam.usesSensor(s))
                                continue;
                            const RigKfSensorMeta* smeta =
                                (kf && kf_meta_it != saved_kf_meta.end() && s < kf_meta_it->second.size())
                                    ? &kf_meta_it->second[s]
                                    : ((fr_meta_it != saved_frame_meta.end() && s < fr_meta_it->second.size())
                                           ? &fr_meta_it->second[s]
                                           : nullptr);
                            if (!smeta)
                                continue;
                            engine::SE3 pose_sw;
                            if (kf && s < kf->sensor_poses_cw.size() && kf->sensor_poses_cw[s].R.allFinite() &&
                                kf->sensor_poses_cw[s].t.allFinite()) {
                                pose_sw = kf->sensor_poses_cw[s];
                            } else if (s < rec.sensor_poses_cw.size() && rec.sensor_poses_cw[s].R.allFinite() &&
                                       rec.sensor_poses_cw[s].t.allFinite()) {
                                pose_sw = rec.sensor_poses_cw[s];
                            } else if (s < rec.sensor_subframe_R.size() && rec.sensor_subframe_R[s].allFinite()) {
                                pose_sw = engine::SE3{rec.sensor_subframe_R[s] * cur_cam.R_sr(s) * pose.R,
                                                      rec.sensor_subframe_R[s] *
                                                          (cur_cam.R_sr(s) * pose.t + cur_cam.t_sr(s))};
                            } else {
                                pose_sw = engine::SE3{cur_cam.R_sr(s) * pose.R,
                                                      cur_cam.R_sr(s) * pose.t + cur_cam.t_sr(s)};
                            }
                            const uint32_t sid =
                                kf ? uint32_t(kf->id * n_cams + s)
                                   : (0x80000000u | (static_cast<uint32_t>(ti * n_cams + s) & 0x7FFFFFFFu));
                            state.tracked_rig_cameras.push_back(build_sensor_sample(
                                sid, rec.frame_id, s, rec.timestamp,
                                kf ? kf->sharpness : rec.sharpness, kf != nullptr,
                                kf ? kf->spanning_root : UINT32_MAX, pose_sw, smeta));
                        }
                    }
                }
                state.tracked_frames = state.trajectory.size();
                if (force_publish) {
                    std::vector<double> reproj_errs;
                    reproj_errs.reserve(reproj_snaps.size());
                    double sq_sum = 0.0;
                    for (const auto& ro : reproj_snaps) {
                        const auto& okf = kf_snaps[ro.kf_snap_idx];
                        const unsigned s = cur_cam.effectiveSensor(ro.sensor, okf.mono_camera_index);
                        Eigen::Vector2d uv;
                        const bool ok =
                            (s < okf.sensor_poses_cw.size() && okf.sensor_poses_cw[s].R.allFinite() &&
                             okf.sensor_poses_cw[s].t.allFinite())
                                ? cur_cam.projectSensor(s, okf.sensor_poses_cw[s] * ro.lm_pos, uv, false)
                                : cur_cam.projectRig(s, okf.pose_cw * ro.lm_pos, uv, false);
                        if (ok) {
                            const double e = (uv - ro.pixel).norm();
                            if (std::isfinite(e) && e < 50.0) {
                                reproj_errs.push_back(e);
                                sq_sum += e * e;
                            }
                        }
                    }
                    if (!reproj_errs.empty()) {
                        const double rms_px = std::sqrt(sq_sum / double(reproj_errs.size()));
                        const size_t mid = reproj_errs.size() / 2;
                        std::nth_element(reproj_errs.begin(), reproj_errs.begin() + std::ptrdiff_t(mid),
                                         reproj_errs.end());
                        const double med_px = reproj_errs[mid];
                        state.rmse = med_px;
                        state.reprojection_median_px = med_px;
                        state.reprojection_rms_px = rms_px;
                        state.image_rmse = med_px;
                    }
                }
                if (force_publish || !state.gravity_alignment.available) {
                    const auto traj_samples = state.trajectorySamples();
                    auto imu_grav = rig_gravity.estimate(traj_samples);
                    imu_grav.stabilized_imu = rig_gravity_stabilized;
                    if (imu_grav.available && !imu_grav.stabilized_imu) {
                        state.gravity_alignment = imu_grav;
                    } else {
                        const auto visual_grav = estimateVisualGravityFromPoses(traj_samples);
                        if (visual_grav.available)
                            state.gravity_alignment = visual_grav;
                    }
                }
            };

            AutoDynamicMasker auto_masker;
            std::vector<core::Tensor> panorama_auto_masks(n_cams);
            uint64_t panorama_pause_ns = 0;
            if (panorama && options.realtime) {
                const auto epoch = Clock::now() -
                                   std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(next_t));
                videos.front()->setSourceEpoch(epoch);
                std::lock_guard lock(mutex);
                source_epoch_ns.store(ns(epoch), std::memory_order_relaxed);
                if (paused.load(std::memory_order_relaxed))
                    pause_started_ns = ns();
            }
            while (!stop.stop_requested()) {
                if (panorama && options.realtime) {
                    waitWhilePaused(stop, panorama_pause_ns, [&](uint64_t delta) {
                        videos.front()->shiftSourceEpoch(std::chrono::nanoseconds(delta));
                    });
                } else {
                    waitWhilePaused(stop);
                }
                if (stop.stop_requested())
                    break;
                if (options.maximum_frames > 0 && pair_idx >= options.maximum_frames)
                    break;

                size_t source_frame_index = pair_idx;
                if (panorama) {
                    VideoFrame source;
                    const auto& times = panorama_clip->frame_times;
                    while (next_panorama_selection < panorama_selection.size() &&
                           times[panorama_selection[next_panorama_selection]] + 1e-6 < next_t)
                        ++next_panorama_selection;
                    if (next_panorama_selection == panorama_selection.size())
                        break;
                    source_frame_index = panorama_selection[next_panorama_selection];
                    const double target = times[source_frame_index];
                    if (!videos.front()->next(source, target - 1e-6)) {
                        if (!stop.stop_requested())
                            throw std::runtime_error(LOC("capture.err_panorama_timeline"));
                        break;
                    }
                    const double timestamp = source.timestamp;
                    if (std::abs(target - timestamp) > 1e-6)
                        throw std::runtime_error(LOC("capture.err_panorama_timeline"));
                    ++next_panorama_selection;
                    panorama_frames.push_back({timestamp, source.source_pts, source_frame_index});
                    if (options.capture_masks && options.capture_masks->hasExternalMasksForLens(0)) {
                        source.mask = options.capture_masks->composeNativeValidMask(
                            0, source_frame_index, panorama_camera.width, panorama_camera.height, source.mask);
                    }
                    if (source.rgb.ndim() != 3 || source.rgb.dtype() != core::DataType::UInt8 ||
                        source.rgb.size(0) != static_cast<size_t>(panorama_camera.height) ||
                        source.rgb.size(1) != static_cast<size_t>(panorama_camera.width) || source.rgb.size(2) != 3)
                        throw std::runtime_error(LOC("capture.err_frame_preview_unavailable"));
                    const auto stream = core::getCurrentCUDAStream();
                    const auto rgb = (source.rgb.device() == core::Device::CUDA
                                          ? source.rgb
                                          : source.rgb.to(core::Device::CUDA, stream))
                                         .contiguous();
                    const auto mask = source.mask.is_valid()
                                          ? source.mask.to(core::Device::CUDA, stream).contiguous()
                                          : core::Tensor{};
                    const auto face_extent = static_cast<size_t>(panorama_faces.front().size);
                    auto projected_masks = mask.is_valid()
                                               ? core::Tensor::empty({n_cams, face_extent, face_extent},
                                                                     core::Device::CUDA, core::DataType::UInt8)
                                               : core::Tensor{};
                    if (projected_masks.is_valid())
                        projected_masks.set_stream(stream);
                    for (size_t s = 0; s < n_cams; ++s) {
                        const auto& face = panorama_faces[s];
                        const auto size = static_cast<size_t>(face.size);
                        auto& view = frames[s];
                        view.timestamp = timestamp;
                        view.source_pts = source.source_pts;
                        view.source_image_width = view.source_image_height = face.size;
                        view.rgb = core::Tensor::empty({size, size, 3}, core::Device::CUDA, core::DataType::UInt8);
                        auto face_mask = projected_masks.is_valid() ? projected_masks.slice(0, s, s + 1).squeeze(0) : core::Tensor{};
                        view.rgb.set_stream(stream);
                        preprocessing::sample_lens_face_u8(
                            rgb.ptr<uint8_t>(), mask.is_valid() ? mask.ptr<uint8_t>() : nullptr,
                            panorama_camera, face, view.rgb.ptr<uint8_t>(),
                            face_mask.is_valid() ? face_mask.ptr<uint8_t>() : nullptr, stream);
                        view.mask = {};
                    }
                    if (projected_masks.is_valid()) {
                        const auto masks_cpu = projected_masks.cpu();
                        for (size_t s = 0; s < n_cams; ++s)
                            frames[s].mask = masks_cpu.slice(0, s, s + 1).squeeze(0);
                    }
                } else {
                    bool all_ok = true;
                    if (gpmf_sync.valid) {
                        if (!videos[0]->next(frames[0], next_t)) {
                            all_ok = false;
                        } else {
                            has_cached_frame[0] = true;
                            const double t_common = frames[0].timestamp;
                            for (size_t s = 1; s < n_cams; ++s) {
                                const double t_ref_local_s = t_common - gpmf_sync.offsets_s[s];
                                if (t_ref_local_s < -0.5 * frame_period_s[s]) {
                                    all_ok = false;
                                    break;
                                }
                                if (has_cached_frame[s] &&
                                    std::abs(frames[s].timestamp - t_ref_local_s) <= 0.50 * frame_period_s[s]) {
                                    continue;
                                }
                                const double target_min_s = std::max(0.0, t_ref_local_s - 0.49 * frame_period_s[s]);
                                if (!videos[s]->next(frames[s], target_min_s)) {
                                    all_ok = false;
                                    break;
                                }
                                has_cached_frame[s] = true;
                            }
                        }
                    } else {
                        for (size_t s = 0; s < n_cams; ++s) {
                            if (!videos[s]->next(frames[s], next_t)) {
                                all_ok = false;
                                break;
                            }
                        }
                    }
                    if (!all_ok)
                        break;
                }
                const double frame_ts = frames[0].timestamp;
                next_t = frame_ts + step_s - 0.001;

                engine::FrameData fd;
                fd.frame_id = pair_idx;
                fd.timestamp = frame_ts;
                fd.ensureGridCount(n_cams);
                fd.motion = rig_motion.frame(frame_ts);
                fd.sensor_subframe_R.assign(n_cams, Eigen::Matrix3d::Identity());
                if (gpmf_sync.valid) {
                    for (size_t s = 1; s < n_cams; ++s) {
                        if (!gpmfs[s])
                            continue;
                        const double t_ref_local_s = frame_ts - gpmf_sync.offsets_s[s];
                        const double dt_s = frames[s].timestamp - t_ref_local_s;
                        if (std::abs(dt_s) >= 1e-4 && std::abs(dt_s) <= 0.15) {
                            if (const auto dR = gpmfs[s]->integrateRotation(t_ref_local_s, frames[s].timestamp)) {
                                if (dR->allFinite())
                                    fd.sensor_subframe_R[s] = *dR;
                            }
                        }
                    }
                }

                std::vector<std::vector<uint8_t>> sensor_descs(n_cams);
                std::vector<std::vector<uint32_t>> sensor_obs_indices(n_cams);

                std::vector<const core::Tensor*> batch_imgs(n_cams, nullptr);
                for (unsigned s = 0; s < n_cams; ++s) {
                    if (!cam_model.usesSensor(s))
                        continue;
                    auto& vf = frames[s];
                    if (!panorama && options.capture_masks && options.capture_masks->hasExternalMasksForLens(s) &&
                        vf.rgb.is_valid() && vf.rgb.ndim() >= 2) {
                        vf.mask = options.capture_masks->composeNativeValidMask(
                            s, pair_idx, int(vf.rgb.shape()[1]), int(vf.rgb.shape()[0]), vf.mask);
                    }
                    if (options.auto_dynamic_mask && vf.rgb.is_valid()) {
                        vf.mask = auto_masker.processFrame(s, vf.rgb, vf.mask,
                                                           panorama ? &panorama_auto_masks[s] : nullptr);
                    }
                    if (vf.rgb.is_valid())
                        batch_imgs[s] = &vf.rgb;
                }
                std::vector<std::vector<Keypoint>> batch_kps;
                std::vector<DescriptorMatrix> batch_descs;
                sift.extractBatch(batch_imgs, batch_kps, batch_descs, true);

                double sharp_sum = 0.0;
                int sharp_count = 0;
                const uint64_t rig_pre_warp = eng.mapWarpEpoch();
                if (rig_pre_warp != rig_sky_warp_epoch) {
                    rig_sky_tracker.invalidateAllReferences();
                    rig_sky_warp_epoch = rig_pre_warp;
                }
                const auto& rig_prev_curr = eng.currentFrame();
                const bool rig_sky_initialized = (state.keyframes >= 2) || rig_prev_curr.pose_valid;
                const std::optional<Eigen::Matrix3d> rig_R_est =
                    eng.predictCurrentRotation(fd.timestamp, fd.clip_id, fd.motion);
                std::vector<uint8_t> rig_sky_probed_before(n_cams, uint8_t{0});
                for (unsigned s = 0; s < n_cams; ++s) {
                    if (!cam_model.usesSensor(s) || !batch_imgs[s])
                        continue;
                    auto& vf = frames[s];
                    const auto& kps = batch_kps[s];
                    const auto& descs = batch_descs[s];

                    const core::Tensor cpu_rgb =
                        vf.preview_rgb.is_valid() ? vf.preview_rgb.cpu().contiguous()
                                                  : vf.rgb.cpu().contiguous();
                    const bool has_rgb = cpu_rgb.is_valid() && cpu_rgb.ndim() == 3 &&
                                         cpu_rgb.shape()[2] == 3 &&
                                         cpu_rgb.dtype() == core::DataType::UInt8 &&
                                         cpu_rgb.shape()[0] > 0 && cpu_rgb.shape()[1] > 0;
                    const int rw = has_rgb ? int(cpu_rgb.shape()[1]) : 0;
                    const int rh = has_rgb ? int(cpu_rgb.shape()[0]) : 0;
                    const uint8_t* rptr = has_rgb ? cpu_rgb.ptr<uint8_t>() : nullptr;
                    {
                        const core::Tensor& sharp_src =
                            (!panorama && vf.rgb.is_valid() && vf.rgb.ndim() == 3 && vf.rgb.shape()[2] == 3 &&
                             vf.rgb.dtype() == core::DataType::UInt8 &&
                             vf.rgb.shape()[1] >= 3 && vf.rgb.shape()[0] >= 3)
                                ? vf.rgb
                                : cpu_rgb;
                        if (sharp_src.is_valid() && sharp_src.ndim() == 3 && sharp_src.shape()[2] == 3 &&
                            sharp_src.dtype() == core::DataType::UInt8 &&
                            sharp_src.shape()[1] >= 3 && sharp_src.shape()[0] >= 3) {
                            const float score = computeOpticalSharpness(sharp_src);
                            if (std::isfinite(score) && score >= 0.0f) {
                                sharp_sum += double(score);
                                ++sharp_count;
                            }
                        }
                    }
                    const bool has_mask = vf.mask.is_valid() && vf.mask.ndim() == 2 &&
                                          vf.mask.dtype() == core::DataType::UInt8 &&
                                          vf.mask.shape()[0] > 0 && vf.mask.shape()[1] > 0;
                    const int mw = has_mask ? int(vf.mask.shape()[1]) : 0;
                    const int mh = has_mask ? int(vf.mask.shape()[0]) : 0;
                    const uint8_t* mptr = has_mask ? vf.mask.ptr<uint8_t>() : nullptr;

                    const Calibration& cal = scaled_rig.sensors[s].calibration;
                    const Eigen::Vector3d origin_rig = cam_model.sensorOriginInRig(s);
                    const Eigen::Matrix3d R_rs = cam_model.R_sr(s).transpose();
                    const Eigen::Matrix3d R_sub_inv = fd.sensor_subframe_R[s].transpose();
                    const std::optional<Eigen::Matrix3d> R_sensor_est =
                        rig_R_est
                            ? std::optional<Eigen::Matrix3d>(fd.sensor_subframe_R[s] * cam_model.R_sr(s) * (*rig_R_est))
                            : std::nullopt;
                    if (rig_sky_tracker.enabled() &&
                        rig_sky_tracker.shouldProbe(s, rig_sky_initialized, /*is_new_keyframe=*/false,
                                                    fd.timestamp, pair_idx, R_sensor_est)) {
                        const core::Tensor& probe_rgb = has_rgb ? cpu_rgb : vf.rgb;
                        if (probe_rgb.is_valid()) {
                            rig_sky_probed_before[s] = rig_sky_tracker.probeFrame(
                                                           s, probe_rgb, cal.width, cal.height, vf.display_rotation,
                                                           fd.timestamp, pair_idx, R_sensor_est)
                                                           ? uint8_t{1}
                                                           : uint8_t{0};
                        }
                    }

                    struct RigCand {
                        size_t raw_idx = 0;
                        Eigen::Vector3d bearing = Eigen::Vector3d::UnitZ();
                    };
                    std::vector<RigCand> candidates;
                    candidates.reserve(kps.size());
                    for (size_t i = 0; i < kps.size(); ++i) {
                        if (mptr && cal.width > 0 && cal.height > 0) {
                            const int mx = std::clamp(
                                int(std::lround((kps[i].pt.x + 0.5) * double(mw) / double(cal.width) - 0.5)),
                                0, mw - 1);
                            const int my = std::clamp(
                                int(std::lround((kps[i].pt.y + 0.5) * double(mh) / double(cal.height) - 0.5)),
                                0, mh - 1);
                            if (!maskSquareClear(mptr, mw, mh, mx, my, 7)) {
                                if (panorama)
                                    ++state.masked_keypoints_rejected;
                                continue;
                            }
                        }
                        const auto b = cam_model.unprojectSensor(s, {kps[i].pt.x, kps[i].pt.y});
                        if (!b)
                            continue;
                        candidates.push_back({i, *b});
                    }
                    std::vector<uint8_t> sky_keep;
                    if (rig_sky_tracker.hasActiveSkyMask(s) && !candidates.empty()) {
                        std::vector<Eigen::Vector3d> bearings;
                        bearings.reserve(candidates.size());
                        for (const auto& c : candidates)
                            bearings.push_back(c.bearing);
                        const auto sky_res = rig_sky_tracker.filterBearings(
                            s, bearings, R_sensor_est, cam_model, s);
                        if (sky_res.rejected_count > 0 && !sky_res.fallback_triggered) {
                            rig_sky_tracker.recordRejections(sky_res.rejected_count);
                            sky_keep = sky_res.keep;
                        }
                    }

                    for (size_t ci = 0; ci < candidates.size(); ++ci) {
                        if (!sky_keep.empty() && !sky_keep[ci])
                            continue;
                        const size_t i = candidates[ci].raw_idx;
                        const Eigen::Vector3d& b = candidates[ci].bearing;
                        engine::Observation obs;
                        obs.pixel = {kps[i].pt.x, kps[i].pt.y};
                        obs.bearing_sensor = b;
                        obs.rig_origin = origin_rig;
                        obs.rig_dir = (R_rs * (R_sub_inv * b)).normalized();
                        obs.sigma_px = 1.0f + 0.15f * float(std::clamp(kps[i].octave, 0, 8));
                        obs.angle_deg = kps[i].angle;
                        obs.octave = kps[i].octave;
                        obs.sensor = static_cast<uint8_t>(s);
                        obs.physical_group = uint32_t(kps[i].class_id >= 0 ? kps[i].class_id : int(i));
                        obs.raw_index = uint32_t(i);
                        if (rptr && cal.width > 0 && cal.height > 0) {
                            const int px = std::clamp(int(kps[i].pt.x * rw / cal.width), 0, rw - 1);
                            const int py = std::clamp(int(kps[i].pt.y * rh / cal.height), 0, rh - 1);
                            const uint8_t* c = rptr + 3 * (size_t(py) * size_t(rw) + size_t(px));
                            obs.color = {c[0] / 255.0f, c[1] / 255.0f, c[2] / 255.0f};
                        }
                        const uint32_t obs_idx = static_cast<uint32_t>(fd.observations.size());
                        fd.observations.push_back(obs);
                        const uint8_t* row = descs.uint8Row(i);
                        fd.descriptors.insert(fd.descriptors.end(), row, row + kRootSiftDim);
                        sensor_obs_indices[s].push_back(obs_idx);
                        sensor_descs[s].insert(sensor_descs[s].end(), row, row + kRootSiftDim);
                    }
                    fd.grids[s].build(fd.observations, s, cal.width, cal.height);
                }
                state.sky_masked_keypoints = rig_sky_tracker.totalRejectedKeypoints();
                state.sky_fraction = rig_sky_tracker.lastSkyFraction();
                if (sharp_count > 0)
                    fd.sharpness = float(sharp_sum / double(sharp_count));

                // Cross-sensor stereo matching across precomputed overlapping sensor pairs ordered
                // by descending baseline. Skip on confidently tracked non-keyframe candidates;
                // SlamEngine populates stereo partners lazily inside insertKeyframe() on keyframes.
                if (!eng.isTrackingConfidently() && !eligible_stereo_pairs.empty()) {
                    std::vector<DescriptorBatchItem> stereo_items;
                    std::vector<DescriptorBatchPair> stereo_pairs;
                    std::vector<std::pair<unsigned, unsigned>> stereo_sensors;
                    std::vector<int> sensor_item_idx(n_cams, -1);
                    for (const auto& pc : eligible_stereo_pairs) {
                        const unsigned s1 = pc.s1;
                        const unsigned s2 = pc.s2;
                        if (sensor_obs_indices[s1].empty() || sensor_obs_indices[s2].empty())
                            continue;
                        if (sensor_item_idx[s1] < 0) {
                            sensor_item_idx[s1] = int(stereo_items.size());
                            stereo_items.push_back({sensor_descs[s1], uint32_t(sensor_obs_indices[s1].size())});
                        }
                        if (sensor_item_idx[s2] < 0) {
                            sensor_item_idx[s2] = int(stereo_items.size());
                            stereo_items.push_back({sensor_descs[s2], uint32_t(sensor_obs_indices[s2].size())});
                        }
                        stereo_pairs.push_back({uint32_t(sensor_item_idx[s1]), uint32_t(sensor_item_idx[s2])});
                        stereo_sensors.emplace_back(s1, s2);
                    }
                    if (!stereo_pairs.empty()) {
                        SiftMatchConfig scfg;
                        scfg.max_ratio = 0.78f;
                        scfg.max_distance = 0.72f;
                        scfg.cross_check = true;
                        scfg.min_num_matches = 4;
                        const auto stereo_matches = matchSiftGpuBatch(stereo_items, stereo_pairs, scfg);
                        const engine::SE3 id_pose;
                        for (size_t p = 0; p < stereo_matches.size(); ++p) {
                            const auto [s1, s2] = stereo_sensors[p];
                            for (const auto& [m1, m2] : stereo_matches[p]) {
                                const uint32_t o1_idx = sensor_obs_indices[s1][size_t(m1)];
                                const uint32_t o2_idx = sensor_obs_indices[s2][size_t(m2)];
                                auto& o1 = fd.observations[o1_idx];
                                auto& o2 = fd.observations[o2_idx];
                                if (o1.stereo_partner >= 0 || o2.stereo_partner >= 0)
                                    continue;
                                const auto tri = engine::triangulateRigObservations(
                                    id_pose, o1.rig_origin, o1.rig_dir,
                                    id_pose, o2.rig_origin, o2.rig_dir);
                                if (!tri.valid)
                                    continue;
                                const Eigen::Vector3d p_s1 =
                                    fd.sensor_subframe_R[s1] *
                                    (cam_model.R_sr(s1) * tri.position + cam_model.t_sr(s1));
                                const Eigen::Vector3d p_s2 =
                                    fd.sensor_subframe_R[s2] *
                                    (cam_model.R_sr(s2) * tri.position + cam_model.t_sr(s2));
                                Eigen::Vector2d uv1, uv2;
                                if (!cam_model.projectSensor(s1, p_s1, uv1, true) ||
                                    !cam_model.projectSensor(s2, p_s2, uv2, true))
                                    continue;
                                if ((uv1 - o1.pixel).squaredNorm() <= 6.25 &&
                                    (uv2 - o2.pixel).squaredNorm() <= 6.25) {
                                    o1.stereo_partner = int32_t(o2_idx);
                                    o2.stereo_partner = int32_t(o1_idx);
                                }
                            }
                        }
                    }
                }

                {
                    auto& frame_meta = saved_frame_meta[pair_idx];
                    frame_meta.resize(n_cams);
                    for (unsigned s = 0; s < n_cams; ++s) {
                        if (!cam_model.usesSensor(s))
                            continue;
                        auto& fm = frame_meta[s];
                        fm.source_image_path = frames[s].source_image_path;
                        fm.source_mask_path = frames[s].source_mask_path;
                        fm.source_pts = frames[s].source_pts;
                        fm.source_local_timestamp = frames[s].timestamp;
                        fm.source_image_width = frames[s].source_image_width;
                        fm.source_image_height = frames[s].source_image_height;
                        fm.source_frame_index = source_frame_index;
                        if (!panorama && frames[s].mask.is_valid()) {
                            const core::Tensor cur_mask = frames[s].mask.cpu().contiguous();
                            auto& prev_mask = last_saved_frame_masks[s];
                            const bool same_as_prev =
                                prev_mask.is_valid() && prev_mask.dtype() == cur_mask.dtype() &&
                                prev_mask.shape() == cur_mask.shape() && prev_mask.bytes() == cur_mask.bytes() &&
                                std::memcmp(prev_mask.ptr<uint8_t>(), cur_mask.ptr<uint8_t>(), prev_mask.bytes()) == 0;
                            if (!same_as_prev)
                                prev_mask = cur_mask.clone();
                            fm.valid_mask = prev_mask;
                        }
                    }
                }
                const auto tm = eng.processFrame(fd);
                if (rig_sky_tracker.enabled()) {
                    const uint64_t post_warp = eng.mapWarpEpoch();
                    const bool warped = (post_warp != rig_sky_warp_epoch);
                    rig_sky_warp_epoch = post_warp;
                    if (tm.status == engine::TrackingStatus::Lost) {
                        rig_sky_tracker.invalidateAllReferences();
                    } else if (tm.pose_valid) {
                        if (tm.inserted_keyframe)
                            rig_sky_tracker.notifyKeyframeInserted();
                        for (unsigned s = 0; s < n_cams; ++s) {
                            if (!cam_model.usesSensor(s) || !batch_imgs[s])
                                continue;
                            if (warped && !rig_sky_probed_before[s])
                                rig_sky_tracker.invalidateReference(s);
                            const Eigen::Matrix3d exact_R =
                                fd.sensor_subframe_R[s] * cam_model.R_sr(s) * tm.pose_cw.R;
                            if (tm.inserted_keyframe && !rig_sky_probed_before[s] &&
                                rig_sky_tracker.shouldProbe(s, true, /*is_new_keyframe=*/true,
                                                            fd.timestamp, pair_idx, exact_R)) {
                                const core::Tensor& probe_rgb =
                                    frames[s].preview_rgb.is_valid() ? frames[s].preview_rgb : frames[s].rgb;
                                if (probe_rgb.is_valid()) {
                                    const Calibration& cal = scaled_rig.sensors[s].calibration;
                                    (void)rig_sky_tracker.probeFrame(
                                        s, probe_rgb, cal.width, cal.height, frames[s].display_rotation,
                                        fd.timestamp, pair_idx, exact_R);
                                }
                            } else if (rig_sky_probed_before[s]) {
                                rig_sky_tracker.updateReferenceRotation(s, exact_R);
                            }
                        }
                    }
                    state.sky_fraction = rig_sky_tracker.lastSkyFraction();
                }
                rig_motion.observe(fd.motion, tm.pose_cw.R,
                                   tm.pose_valid && tm.status == engine::TrackingStatus::Tracking);
                state.orientation_status = rig_motion.status();
                if (tm.imu_prior_used)
                    ++state.orientation_predictions;
                if (tm.inserted_keyframe) {
                    const auto& frame_meta_ref = saved_frame_meta[pair_idx];
                    auto& meta_for_kf = saved_kf_meta[pair_idx];
                    meta_for_kf.resize(n_cams);
                    for (unsigned s = 0; s < n_cams; ++s) {
                        if (!cam_model.usesSensor(s))
                            continue;
                        auto& sm = meta_for_kf[s];
                        sm.source_image_path = frames[s].source_image_path;
                        sm.source_mask_path = frames[s].source_mask_path;
                        sm.source_pts = frames[s].source_pts;
                        sm.source_local_timestamp = frames[s].timestamp;
                        sm.source_image_width = frames[s].source_image_width;
                        sm.source_image_height = frames[s].source_image_height;
                        sm.source_frame_index = source_frame_index;
                        if (!panorama && s < frame_meta_ref.size() && frame_meta_ref[s].valid_mask.is_valid())
                            sm.valid_mask = frame_meta_ref[s].valid_mask;
                        else if (!panorama && frames[s].mask.is_valid())
                            sm.valid_mask = frames[s].mask.clone();
                        if (panorama)
                            sm.auto_valid_mask = panorama_auto_masks[s];
                        // Panorama exports generate native views at completion. Only save
                        // provisional JPEGs asynchronously for callers requesting snapshots during tracking.
                        if (rig_jpeg_writer && frames[s].rgb.is_valid()) {
                            const auto img_path =
                                options.camera_image_directory /
                                std::format("rig_cam{:02}_frame_{:012}.jpg", s, std::llround(frame_ts * 1e6));
                            try {
                                core::Tensor rgb_cpu = (frames[s].rgb.device() == core::Device::CPU)
                                                           ? frames[s].rgb.contiguous().clone()
                                                           : frames[s].rgb.cpu().contiguous();
                                rig_jpeg_writer->push(img_path, std::move(rgb_cpu));
                                sm.image_path = img_path;
                            } catch (const std::exception& e) {
                                LOG_WARN("Multi-camera rig JPEG save failed for {}: {}", core::path_to_utf8(img_path), e.what());
                            }
                        }
                    }
                }

                if (options.render_live_preview &&
                    (last_rig_preview == Clock::time_point{} || seconds(last_rig_preview) >= preview_publish_interval)) {
                    last_rig_preview = Clock::now();
                    const auto pick_preview = [](const VideoFrame& f) -> core::Tensor {
                        if (f.preview_rgb.is_valid())
                            return f.preview_rgb.cpu().contiguous();
                        return f.rgb.is_valid() ? f.rgb.cpu().contiguous() : core::Tensor{};
                    };
                    if (n_cams >= 1) {
                        state.preview = pick_preview(frames[0]);
                        if (state.preview.is_valid())
                            ++state.preview_revision_left;
                    }
                    if (n_cams >= 2) {
                        state.preview_right = pick_preview(frames[1]);
                        if (state.preview_right.is_valid())
                            ++state.preview_revision_right;
                    }
                }

                ++pair_idx;
                state.frames = pair_idx;
                state.timestamp = frame_ts;
                state.features = tm.features;
                state.inliers = tm.inliers;
                state.lens_inliers = tm.sensor_inliers;
                state.rmse = tm.rmse_px;
                state.reprojection_median_px = tm.rmse_px;
                state.image_rmse = tm.rmse_px;
                state.phase = tm.pose_valid ? SlamPhase::Tracking : SlamPhase::Initializing;
                state.state = tm.pose_valid ? "Tracking" : "Initializing";
                if (!tm.pose_valid && tm.status == engine::TrackingStatus::Initializing) {
                    switch (tm.init_status) {
                    case engine::InitStatus::WaitingForFeatures:
                        state.message = "Waiting for a sharper, textured frame…";
                        break;
                    case engine::InitStatus::RefPromotedSharper:
                        state.message = "Sharper start frame found — updating anchor…";
                        break;
                    case engine::InitStatus::WaitingForSharperCommit:
                        state.message = "Waiting for a sharper frame to lock map…";
                        break;
                    case engine::InitStatus::WaitingForMotion:
                        state.message = tm.init_sharp_promotions > 0
                                            ? "Sharp start frame locked — move sideways to establish depth"
                                            : "Move sideways to establish depth";
                        break;
                    case engine::InitStatus::Initialized:
                    case engine::InitStatus::None:
                        state.message = "Move sideways to establish depth";
                        break;
                    }
                } else {
                    state.message = std::format("{}-camera rig: {} inliers across {} lenses", n_cams, tm.inliers, n_cams);
                }
                export_rig_state(false);
                publish(state);
            }

            if (rig_jpeg_writer)
                rig_jpeg_writer->finish();
            if (panorama && pair_idx == 0 && !stop.stop_requested())
                throw std::invalid_argument(LOC("capture.err_slam_empty_range"));
            if (!stop.stop_requested()) {
                state.phase = SlamPhase::Refining;
                state.state = "Refining";
                publish(state);
                const auto ba_begin = Clock::now();
                state.final_ba_attempted = true;
                const auto ba_stats = eng.finish(
                    [&] {
                        export_rig_state(true);
                        publish(state);
                    },
                    {}, {},
                    [&](const std::string_view stage_msg) {
                        state.message = std::string(stage_msg);
                        publish(state);
                    });
                state.final_ba_seconds = seconds(ba_begin);
                state.final_ba_applied = ba_stats.applied;
                state.final_ba_iterations = ba_stats.iterations;
                state.final_ba_initial_cost = ba_stats.initial_cost;
                state.final_ba_final_cost = ba_stats.final_cost;
                state.final_ba_status = ba_stats.applied ? "applied" : "skipped";
            }
            rig_sky_tracker.release();
            if (!videos.empty()) {
                VideoCounterTotals totals;
                bool hw_active = true;
                bool cpu_fallback = false;
                bool any_video = false;
                for (const auto& v : videos) {
                    if (!v)
                        continue;
                    any_video = true;
                    const auto diag = v->diagnostics();
                    totals.absorb(diag);
                    hw_active = hw_active && diag.hardware_active;
                    cpu_fallback = cpu_fallback || diag.cpu_fallback;
                }
                state.decoded_source_frames = totals.decoded_frames;
                state.hardware_frames = totals.hardware_frames;
                state.software_frames = totals.cpu_frames;
                state.color_converted_frames = totals.color_converted_frames;
                state.hw_to_cpu_transfers = totals.hw_to_cpu_transfers;
                state.hdr_tonemap_init_seconds = totals.hdr_tonemap_init_seconds;
                state.hdr_tonemap_seconds = totals.hdr_tonemap_seconds;
                state.hdr_tonemap_readback_seconds = totals.hdr_tonemap_readback_seconds;
                state.color_conversion_backend = totals.color_conversion_backend;
                state.hardware_decode = any_video && hw_active;
                state.decoder_fallback = cpu_fallback;
            }
            if (panorama && !stop.stop_requested()) {
                auto source_camera = panorama_camera;
                source_camera.width = videos.front()->sourceWidth();
                source_camera.height = videos.front()->sourceHeight();
                const int face_size = std::max(1, std::min(source_camera.width / 4, source_camera.height / 2));
                const auto source_faces = preprocessing::plan_lens_faces(source_camera, face_size);
                std::vector<NativeFrameRequest> requests;
                {
                    const auto& map = eng.map();
                    std::lock_guard lock(map.mutex);
                    for (const uint32_t kid : map.keyframe_order) {
                        const auto kf = map.getKeyframe(kid);
                        if (!kf || kf->erased)
                            continue;
                        const auto& source = panorama_frames.at(kf->frame_id);
                        requests.push_back({kf->frame_id, source.timestamp, source.pts, /*exact_timestamp=*/true});
                    }
                }
                const auto expected = requests.size();
                size_t emitted = 0;
                BoundedImageWriter writer(4, 8, 95);
                const auto previous_message = state.message;
                auto last_progress = Clock::time_point{};
                videos.clear();
                extractNativeVideoFrames(
                    clip_paths.front(), vopts.video_stream_index, vopts.color_matrix, std::move(requests),
                    [&](const uint64_t frame_id, const core::Tensor& source_rgb) {
                        if (stop.stop_requested())
                            return;
                        if (source_rgb.ndim() != 3 || source_rgb.size(0) != size_t(source_camera.height) ||
                            source_rgb.size(1) != size_t(source_camera.width) || source_rgb.size(2) != 3)
                            throw std::runtime_error(LOC("capture.err_frame_preview_unavailable"));
                        const auto& source = panorama_frames.at(frame_id);
                        auto& samples = saved_kf_meta[frame_id];
                        samples.resize(n_cams);
                        const auto stream = core::getCurrentCUDAStream();
                        const auto rgb = (source_rgb.device() == core::Device::CUDA
                                              ? source_rgb
                                              : source_rgb.to(core::Device::CUDA, stream))
                                             .contiguous();
                        core::Tensor native_mask;
                        if (options.capture_masks && options.capture_masks->hasExternalMasksForLens(0)) {
                            native_mask = options.capture_masks->composeNativeValidMask(
                                0, source.source_index, source_camera.width, source_camera.height, {});
                        }
                        const auto mask = native_mask.is_valid()
                                              ? native_mask.to(core::Device::CUDA, stream).contiguous()
                                              : core::Tensor{};
                        const size_t size = size_t(face_size);
                        auto face_rgb = core::Tensor::empty({size, size, 3}, core::Device::CUDA, core::DataType::UInt8);
                        auto face_mask = mask.is_valid()
                                             ? core::Tensor::empty({size, size}, core::Device::CUDA, core::DataType::UInt8)
                                             : core::Tensor{};
                        for (size_t s = 0; s < samples.size(); ++s) {
                            if (!cam_model.usesSensor(s))
                                continue;
                            preprocessing::sample_lens_face_u8(
                                rgb.ptr<uint8_t>(), mask.is_valid() ? mask.ptr<uint8_t>() : nullptr,
                                source_camera, source_faces.at(s), face_rgb.ptr<uint8_t>(),
                                face_mask.is_valid() ? face_mask.ptr<uint8_t>() : nullptr, stream);
                            auto& sample = samples[s];
                            const auto name = std::format("panorama_{:012}_face_{:02}", frame_id, s);
                            auto image_path = options.camera_image_directory / (name + ".jpg");
                            writer.push(image_path, face_rgb.cpu());
                            std::filesystem::path mask_path;
                            auto output_mask = face_mask.is_valid() ? face_mask.cpu() : core::Tensor{};
                            if (sample.auto_valid_mask.is_valid()) {
                                CaptureMaskSpec tracked;
                                tracked.static_lens_valid_mask[0] = std::move(sample.auto_valid_mask);
                                output_mask = tracked.composeNativeValidMask(0, 0, face_size, face_size, output_mask);
                            }
                            if (output_mask.is_valid()) {
                                mask_path = options.camera_image_directory / (name + "_mask.png");
                                writer.push(mask_path, output_mask.unsqueeze(2));
                            }
                            sample.source_image_path = std::move(image_path);
                            sample.source_mask_path = std::move(mask_path);
                            sample.source_image_width = sample.source_image_height = face_size;
                            sample.source_frame_index = source.source_index;
                            sample.source_local_timestamp = source.timestamp;
                            sample.source_pts = source.pts;
                            sample.valid_mask = {};
                        }
                        ++emitted;
                        const auto now = Clock::now();
                        if (emitted == expected || now - last_progress >= std::chrono::milliseconds(250)) {
                            state.message = std::format("{} {}/{}", LOC("capture.dataset_exporting"), emitted, expected);
                            publish(state);
                            last_progress = now;
                        }
                    },
                    stop, /*reuse_identical_requests=*/false, /*keep_decoded_device=*/true,
                    options.color, state.resolved_video_colors);
                writer.finish();
                writer.rethrowIfError();
                state.message = previous_message;
                if (emitted != expected && !stop.stop_requested())
                    throw std::runtime_error(LOC("capture.err_frame_preview_unavailable"));
            }
            export_rig_state(true);
            state.preview = {};
            state.preview_right = {};
            state.preview_ref = {};
            state.preview_ref_right = {};
            state.phase = stop.stop_requested() ? SlamPhase::Stopped : SlamPhase::Finished;
            state.message = stop.stop_requested()
                                ? "Rig tracking stopped"
                                : std::format("{}-camera rigid rig finished ({} keyframes)", n_cams, state.keyframes);
        }
        void run(const Options& requested, const std::optional<MultiCameraRigOptions>& multi_rig,
                 const std::filesystem::path& configured_camera_directory, const std::stop_token stop) {
            Options options = requested;
            set_thread_name("lfs-tracking");
            const auto started = Clock::now();
            Snapshot state;
            state.tracking_color = options.color;
            struct SessionGpuCacheReleaseGuard {
                ~SessionGpuCacheReleaseGuard() noexcept {
                    releaseSiftMatcherGpuCache();
                    releaseLearnedDepthRefineGpuCache();
                }
            } gpu_cache_release_guard;
            state.running = true;
            state.phase = SlamPhase::Opening;
            state.state = "Opening";
            state.message = "Opening video and camera metadata";
            publish(state);
            bool parallel_submap_entered = false;
            bool parallel_merged_finalized = false;
            auto clear_parallel_state_fields = [&](const bool clear_geometry) {
                state.parallel_submap_active = false;
                state.followed_submap_index = -1;
                state.requested_submap_index = -1;
                state.followed_submap_label.clear();
                state.followed_submap_state.clear();
                state.followed_submap_loop_closures = 0;
                state.followed_submap_loop_arcs.clear();
                state.followed_submap_timeline.reset();
                state.followed_submap_timestamp = 0.0;
                state.followed_submap_duration = 0.0;
                state.live_camera_is_ghost = false;
                state.active_tracked_landmarks.clear();
                state.preview = {};
                state.preview_right = {};
                state.preview_ref = {};
                state.preview_ref_right = {};
                state.has_preview_source_frame_left = false;
                state.has_preview_source_frame_right = false;
                ++state.preview_revision_left;
                ++state.preview_ref_revision_left;
                if (clear_geometry) {
                    state.submap_workers.clear();
                    state.points = {};
                    state.colors = {};
                    state.point_normals = {};
                    state.point_track_lengths = {};
                    state.point_parallax_deg = {};
                    state.map_points = 0;
                    state.cameras.clear();
                    state.trajectory.clear();
                    state.trajectory_history.reset();
                    state.keyframes = 0;
                    state.display_rotation = 0;
                    ++state.map_version;
                    ++state.map_warp_epoch;
                    ++state.bulk_revision;
                }
            };
            GravityAlignment flight_gravity;
            auto finish_run = [&]() {
                // Output only. Never steer depth fusion or replace a measured
                // orientation, a GPS alignment or a dense surface estimate.
                if (state.phase == SlamPhase::Finished && !stop.stop_requested() && flight_gravity.available &&
                    (state.gravity_alignment.source == GravitySource::None ||
                     state.gravity_alignment.source == GravitySource::VisualTrajectory)) {
                    flight_gravity.status = LOC("capture.flight_height_alignment");
                    state.gravity_alignment = std::move(flight_gravity);
                }
                releaseSiftMatcherGpuCache();
                releaseLearnedDepthRefineGpuCache();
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
                if (parallel_submap_entered) {
                    clear_parallel_state_fields(/*clear_geometry=*/!parallel_merged_finalized);
                    parallel_submap_entered = false;
                }
                {
                    std::lock_guard lock(mutex);
                    paused = false;
                }
                publish(state);
            };
            try {
                cleanupOwnedTempStagingDir();
                std::vector<std::filesystem::path> clip_paths;
                if (!options.videos.empty()) {
                    clip_paths = options.videos;
                } else {
                    std::error_code ec;
                    if (lfs::core::native_fs::is_directory(options.video, ec) && !isLidarRigCapture(options.video)) {
                        auto discovered = lfs::core::discover_slam_video_files(options.video);
                        if (!discovered.empty())
                            clip_paths = std::move(discovered);
                    }
                    if (clip_paths.empty())
                        clip_paths.push_back(options.video);
                }
                options.video = clip_paths.front();
                if (clip_paths.size() > 1)
                    options.videos = clip_paths;
                state.source_video_paths = clip_paths;
                state.video_count = clip_paths.size();
                state.active_video_index = 0;

                const auto metadata =
                    clip_paths.size() > 1
                        ? readMultiVideoMetadata(clip_paths, options.camera_vendor, stop)
                        : readRecordingMetadata(options.video, options.camera_vendor, stop, options.packed_fisheye,
                                                options.assume_equirectangular);
                state.resolved_video_colors = std::make_shared<const io::video::VideoStreamColorTable>(
                    io::video::buildVideoStreamColorTable(metadata.stream_hdr_formats, options.color));
                if (state.resolved_video_colors) {
                    const VideoDecoder preflight_decoder =
                        options.decoder == "software" ? VideoDecoder::Software
                        : options.decoder == "nvdec"  ? VideoDecoder::NVDEC
                                                      : VideoDecoder::Auto;
                    preflightVideoColorStreams(
                        *state.resolved_video_colors, stop, preflight_decoder, options.decoder != "nvdec");
                }
                if (clip_paths.size() > 1 && metadata.report.contains("video_paths") &&
                    metadata.report.at("video_paths").is_array()) {
                    std::vector<std::filesystem::path> valid_paths;
                    valid_paths.reserve(metadata.report.at("video_paths").size());
                    for (const auto& entry : metadata.report.at("video_paths")) {
                        if (entry.is_string())
                            valid_paths.push_back(core::utf8_to_path(entry.get<std::string>()));
                    }
                    if (!valid_paths.empty() && valid_paths.size() != clip_paths.size()) {
                        LOG_INFO("Multi-video SLAM using {} usable video(s) ({} skipped)",
                                 valid_paths.size(), clip_paths.size() - valid_paths.size());
                        clip_paths = std::move(valid_paths);
                        options.video = clip_paths.front();
                        options.videos = clip_paths.size() > 1 ? clip_paths : std::vector<std::filesystem::path>{};
                        state.source_video_paths = clip_paths;
                        state.video_count = clip_paths.size();
                    }
                }
                if (!metadata.report.value("spherical_projection", std::string{}).empty()) {
                    if (!metadata.report.value("equirectangular_tracking", false))
                        throw std::invalid_argument(metadata.report.at("status").get<std::string>());
                    if (!options.calibration.empty())
                        throw std::invalid_argument(LOC("capture.err_panorama_source"));
                    std::span<const double> times;
                    if (options.capture_source) {
                        const int stream = metadata.report.at("video_tracks").at(0).at("stream_index").get<int>();
                        times = options.capture_source->panoramaFrameTimes(clip_paths.front(), stream);
                        if (times.empty())
                            throw std::invalid_argument(LOC("capture.err_panorama_timeline"));
                    }
                    auto timeline = resolveClipTimeline(metadata.report, clip_paths, options.target_fps, stop, times);
                    // Tracking-only setup can clear the ordinary JPEG staging path.
                    // Panorama exports still need durable storage for their native views.
                    if (options.camera_image_directory.empty() && options.work_directory.empty())
                        options.camera_image_directory = configured_camera_directory;
                    runMultiCameraRig(options, clip_paths, {}, state, stop, started, std::move(timeline.front()));
                    finish_run();
                    return;
                }
                if (multi_rig) {
                    if (metadata.report.value("input_kind", std::string{}) != "multi_video" ||
                        !metadata.report.contains("video_tracks") ||
                        metadata.report.at("video_tracks").size() != 1)
                        throw std::invalid_argument(LOC("capture.err_rig_source"));
                    LOG_INFO("Running synchronized {}-camera rigid rig SLAM ({})",
                             multi_rig->sensors.size(), multi_rig->source);
                    runMultiCameraRig(options, clip_paths, *multi_rig, state, stop, started);
                    finish_run();
                    return;
                }
                if (metadata.report.value("input_kind", std::string{}) == "lidar_rig_mcap") {
                    runLidarInertialSession(
                        options, metadata, state, stop, started,
                        [this](Snapshot& s) { publish(s); },
                        [this](std::stop_token st) { waitWhilePaused(st); },
                        &owned_temp_staging_dir);
                    finish_run();
                    return;
                }
                const bool is_hybrid_multi_video =
                    metadata.report.value("input_kind", std::string{}) == "multi_video_hybrid";
                if (!is_hybrid_multi_video && metadata.report.at("video_tracks").size() == 2) {
                    runRig(options, metadata, state, stop, started);
                    finish_run();
                    return;
                }
                if (is_hybrid_multi_video)
                    state.has_hybrid_clips = true;
                options.resolveDepthDefaults();
                const auto initial_timeline =
                    resolveClipTimeline(metadata.report, clip_paths, std::max(1.0, options.target_fps));
                std::vector<SourceFrameClock> original_clocks(clip_paths.size(), {0, std::max(1.0, options.target_fps)});
                for (size_t i = 0; i < initial_timeline.size() && i < original_clocks.size(); ++i)
                    original_clocks[i] = {initial_timeline[i].start_frame, initial_timeline[i].fps};
                std::vector<size_t> clip_order(clip_paths.size());
                for (size_t i = 0; i < clip_paths.size(); ++i)
                    clip_order[i] = i;
                if (clip_paths.size() > 1 && options.auto_order_clips && !is_hybrid_multi_video && !stop.stop_requested()) {
                    state.message = std::format("Pre-scanning {} clips for overlap and camera grouping", clip_paths.size());
                    publish(state);
                    auto prescan_inputs =
                        buildClipPreScanInputs(clip_paths, options, stop, 3, state.resolved_video_colors);
                    if (const auto clips = metadata.report.find("clips");
                        clips != metadata.report.end() && clips->is_array() && clips->size() == prescan_inputs.size()) {
                        for (size_t i = 0; i < prescan_inputs.size(); ++i)
                            prescan_inputs[i].take_clock_shift_s = clips->at(i).value("take_clock_shift_s", 0.0);
                    }
                    const auto prescan = preScanClips(prescan_inputs);
                    if (prescan.ordered_indices.size() == clip_paths.size()) {
                        std::vector<std::filesystem::path> reordered;
                        reordered.reserve(clip_paths.size());
                        for (const size_t idx : prescan.ordered_indices)
                            reordered.push_back(clip_paths[idx]);
                        clip_order = prescan.ordered_indices;
                        clip_paths = std::move(reordered);
                        options.videos = clip_paths;
                        options.video = clip_paths.front();
                        state.source_video_paths = clip_paths;
                        LOG_INFO("Multi-video pre-scan ordered {} clips ({} overlap edges, {} simultaneous groups)",
                                 clip_paths.size(), prescan.overlap_edges.size(), prescan.simultaneous_groups.size());
                    }
                }
                VideoOptions video_options;
                video_options.decoder = options.decoder == "software" ? VideoDecoder::Software : options.decoder == "nvdec" ? VideoDecoder::NVDEC
                                                                                                                            : VideoDecoder::Auto;
                video_options.allow_cpu_fallback = options.decoder != "nvdec";
                video_options.color_matrix = options.color_matrix == "bt709" ? VideoColorMatrix::BT709 : options.color_matrix == "bt601" ? VideoColorMatrix::BT601
                                                                                                                                         : VideoColorMatrix::SoftwareDefault;
                video_options.causal_replay = options.realtime;
                video_options.sequence_fps = options.target_fps;
                video_options.color = options.color;
                video_options.resolved_colors = state.resolved_video_colors;
                // Capture GPU-resized high-res luma during live tracking for single-camera mono videos
                // so finalization can run keyframe-only high-res SIFT refinement without a second video decode.
                if (options.final_sparse_ba_budget_seconds > 0.0 && !metadata.vi_mcap)
                    video_options.native_luma_max_width = 3200;

                const auto refreshed_metadata =
                    (clip_paths.size() > 1 && options.auto_order_clips && !is_hybrid_multi_video)
                        ? readMultiVideoMetadata(clip_paths, options.camera_vendor, stop)
                        : metadata;
                if (clip_paths.size() > 1 && options.auto_order_clips && !is_hybrid_multi_video) {
                    state.resolved_video_colors = std::make_shared<const io::video::VideoStreamColorTable>(
                        io::video::buildVideoStreamColorTable(refreshed_metadata.stream_hdr_formats, options.color));
                    video_options.resolved_colors = state.resolved_video_colors;
                }
                const double mono_seq_fps =
                    (std::isfinite(options.target_fps) && options.target_fps > 0.0) ? options.target_fps : 30.0;
                const auto timeline = resolveClipTimeline(refreshed_metadata.report, clip_paths, mono_seq_fps);
                std::vector<double> probed_offsets(clip_paths.size(), 0.0);
                std::vector<SourceFrameClock> clip_clocks(clip_paths.size(), {0, mono_seq_fps});
                double total_duration = 0.0;
                const std::string refreshed_input_kind = refreshed_metadata.report.value("input_kind", std::string{});
                const bool mono_image_sequence = (refreshed_input_kind == "image_sequence");
                for (size_t i = 0; i < timeline.size(); ++i) {
                    probed_offsets[i] = mono_image_sequence ? total_duration : timeline[i].start_time;
                    const size_t orig_idx = i < clip_order.size() ? clip_order[i] : i;
                    const SourceFrameClock base_clock =
                        orig_idx < original_clocks.size()
                            ? original_clocks[orig_idx]
                            : SourceFrameClock{timeline[i].start_frame, timeline[i].fps};
                    clip_clocks[i] = mono_image_sequence
                                         ? SourceFrameClock{base_clock.start_frame, mono_seq_fps}
                                         : base_clock;
                    const double clip_dur = mono_image_sequence
                                                ? double(timeline[i].frame_count) / mono_seq_fps
                                                : timeline[i].duration;
                    total_duration += clip_dur;
                }
                if (options.capture_masks &&
                    (options.capture_masks->hasExternalMasksForLens(0) ||
                     options.capture_masks->hasExternalMasksForLens(1) ||
                     options.capture_masks->hasAutomaticMasks())) {
                    state.capture_masks = options.capture_masks;
                    state.source_clocks = clip_clocks;
                }
                state.clip_take_group_indices.clear();
                state.clip_take_labels.clear();
                if (refreshed_metadata.report.contains("clips") && refreshed_metadata.report.at("clips").is_array()) {
                    const auto& cjson = refreshed_metadata.report.at("clips");
                    state.clip_take_group_indices.reserve(cjson.size());
                    state.clip_take_labels.reserve(cjson.size());
                    for (const auto& cj : cjson) {
                        const int gidx = cj.value("take_group_index", -1);
                        state.clip_take_group_indices.push_back(gidx);
                        const std::string slabel = cj.value("take_start_label", std::string{});
                        if (gidx >= 0) {
                            state.clip_take_labels.push_back(
                                slabel.empty() ? std::format("Group {}", gidx + 1)
                                               : std::format("Group {} · {}", gidx + 1, slabel));
                        } else {
                            state.clip_take_labels.emplace_back();
                        }
                    }
                }
                const bool has_valid_clip_timeline = clip_paths.size() > 1 && total_duration > 0.0;
                {
                    std::string device_label = mono_image_sequence ? "Image sequence" : "Monocular capture";
                    if (!refreshed_metadata.dji_osmo.empty() && !refreshed_metadata.dji_osmo.front().product.empty()) {
                        device_label = refreshed_metadata.dji_osmo.front().product;
                    } else if (refreshed_metadata.insta360 && refreshed_metadata.insta360->maker &&
                               !refreshed_metadata.insta360->maker->camera_type.empty()) {
                        device_label = refreshed_metadata.insta360->maker->camera_type;
                    } else if (refreshed_metadata.gpmf && !refreshed_metadata.gpmf->device_name.empty()) {
                        device_label = refreshed_metadata.gpmf->device_name;
                    }

                    std::string color_desc;
                    for (const auto& [_, src_color] : refreshed_metadata.stream_hdr_formats) {
                        if (!src_color.log_profile.empty()) {
                            color_desc = src_color.log_profile;
                            if (options.color.mode != io::video::VideoColorMode::Original)
                                color_desc += " [LUT]";
                            break;
                        }
                        if (src_color.hdr_format != io::HdrFormat::SDR && src_color.hdr_format != io::HdrFormat::UNKNOWN) {
                            color_desc = std::string(io::hdrFormatLabel(src_color.hdr_format));
                            break;
                        }
                    }

                    double readout_s = 0.0;
                    if (refreshed_metadata.dji_osmo_telemetry &&
                        std::isfinite(refreshed_metadata.dji_osmo_telemetry->sensor_readout_seconds) &&
                        refreshed_metadata.dji_osmo_telemetry->sensor_readout_seconds > 1e-4 &&
                        refreshed_metadata.dji_osmo_telemetry->sensor_readout_seconds <= 0.10) {
                        readout_s = refreshed_metadata.dji_osmo_telemetry->sensor_readout_seconds;
                    }
                    for (const auto& om : refreshed_metadata.dji_osmo) {
                        if (!(readout_s > 0.0) && om.has_sensor_readout_seconds &&
                            std::isfinite(om.sensor_readout_seconds) &&
                            om.sensor_readout_seconds > 1e-4 && om.sensor_readout_seconds <= 0.10) {
                            readout_s = om.sensor_readout_seconds;
                        }
                    }

                    std::string meta_parts;
                    if (!color_desc.empty())
                        meta_parts += std::format(", color={}", color_desc);
                    if (refreshed_metadata.dji_osmo_telemetry && refreshed_metadata.dji_osmo_telemetry->usableImu()) {
                        meta_parts += refreshed_metadata.dji_osmo_telemetry->imu_rate_hz > 1.0
                                          ? std::format(", IMU={:.0f}Hz", refreshed_metadata.dji_osmo_telemetry->imu_rate_hz)
                                          : ", IMU=yes";
                    } else if ((refreshed_metadata.gpmf && (refreshed_metadata.gpmf->usableImu() || refreshed_metadata.gpmf->usableGyro())) ||
                               (refreshed_metadata.insta360 && !refreshed_metadata.insta360->imu.samples.empty())) {
                        meta_parts += ", IMU=yes";
                    }
                    if (refreshed_metadata.dji_osmo_telemetry && refreshed_metadata.dji_osmo_telemetry->usableExposure()) {
                        meta_parts += std::format(", EXIF={} frames", refreshed_metadata.dji_osmo_telemetry->exposure.size());
                    }
                    if (readout_s > 0.0)
                        meta_parts += std::format(", readout={:.2f}ms", readout_s * 1000.0);

                    const int first_w = !timeline.empty() ? timeline.front().width : 0;
                    const int first_h = !timeline.empty() ? timeline.front().height : 0;
                    const double first_fps = !timeline.empty() ? timeline.front().fps : mono_seq_fps;
                    LOG_INFO("Capture: {} ({} clip{}, {}x{} @ {:.2f} fps, {:.1f}s{})",
                             device_label,
                             clip_paths.size(),
                             clip_paths.size() == 1 ? "" : "s",
                             first_w, first_h, first_fps, total_duration, meta_parts);
                }

                // Parallel submap tracking across 2..4 workers sharing SlamGpuService for offline
                // multi-video sets, hybrid 360+mono captures, or explicitly split long recordings.
                const int requested_parallel_workers =
                    is_hybrid_multi_video
                        ? (options.parallel_submap_workers == 0
                               ? static_cast<int>(std::min<size_t>(4, clip_paths.size()))
                               : std::clamp(options.parallel_submap_workers, 1, 4))
                        : submapWorkers(clip_paths.size(), total_duration, options.range, options.realtime,
                                        options.parallel_submap_workers, options.start_timestamp);
                std::vector<VideoChunkPlan> chunks;
                if ((requested_parallel_workers >= 2 || is_hybrid_multi_video) && !stop.stop_requested()) {
                    if (clip_paths.size() >= 2) {
                        chunks.reserve(clip_paths.size());
                        const auto clips_it = refreshed_metadata.report.find("clips");
                        const bool has_clip_meta =
                            clips_it != refreshed_metadata.report.end() && clips_it->is_array();
                        for (size_t i = 0; i < clip_paths.size(); ++i) {
                            VideoChunkPlan plan{
                                i, i, clip_paths[i], 0.0, 0.0, probed_offsets[i], 0.0, 0.0};
                            plan.clip_label = core::path_to_utf8(clip_paths[i].filename());
                            if (has_clip_meta && i < clips_it->size() && (*clips_it)[i].is_object())
                                plan.track_count = std::max<size_t>(1, (*clips_it)[i].value("track_count", size_t(1)));
                            if (i < state.clip_take_group_indices.size())
                                plan.take_group_index = state.clip_take_group_indices[i];
                            if (i < state.clip_take_labels.size())
                                plan.take_label = state.clip_take_labels[i];
                            chunks.push_back(std::move(plan));
                        }
                    } else {
                        chunks = planOverlappingChunks(clip_paths.front(), total_duration, requested_parallel_workers, 3.0);
                        for (size_t i = 0; i < chunks.size(); ++i) {
                            chunks[i].clip_label = std::format("Segment {}", i + 1);
                        }
                    }
                    size_t remaining = options.maximum_frames;
                    for (auto& chunk : chunks) {
                        chunk.clock = clip_clocks[chunk.clip_index];
                        if (!options.maximum_frames)
                            continue;
                        const size_t samples = chunk.estimatedSamples(timeline[chunk.clip_index].frame_count, options.target_fps);
                        if (samples > remaining) {
                            LOG_INFO("Tracking in recording order to respect the {} frame limit", options.maximum_frames);
                            chunks.clear();
                            break;
                        }
                        remaining -= samples;
                    }
                }
                if (!chunks.empty() && !stop.stop_requested()) {
                    parallel_submap_entered = true;
                    state.duration = total_duration;
                    state.phase = SlamPhase::Tracking;
                    state.state = "Tracking";
                    state.parallel_submap_active = true;
                    state.followed_submap_index = -1;
                    state.requested_submap_index = followed_submap_index.load(std::memory_order_relaxed);
                    state.message = std::format("Tracking {} submaps across {} workers",
                                                chunks.size(), std::min<size_t>(size_t(requested_parallel_workers), chunks.size()));
                    state.startup_progress = 1.0;
                    publish(state);

                    std::mutex parallel_state_mutex;
                    int last_preview_chunk = -2;
                    ParallelPreviewPublishGuard preview_guard;
                    ParallelSubmapLiveCallbacks live_cb;
                    live_cb.preview_enabled = options.render_live_preview;
                    live_cb.get_followed_submap = [this]() {
                        return followed_submap_index.load(std::memory_order_relaxed);
                    };
                    live_cb.get_follow_change_seq = [this]() {
                        return follow_change_seq.load(std::memory_order_relaxed);
                    };
                    live_cb.set_completed_follow_handler = [this](std::function<void(int)> handler) {
                        std::lock_guard lock(follow_handler_mutex);
                        completed_follow_handler = std::move(handler);
                    };
                    if (options.render_live_preview) {
                        live_cb.on_live_preview = [&](const int chunk_idx, const int requested_chunk,
                                                      const std::string& follow_label,
                                                      const Snapshot& worker_snap,
                                                      const uint64_t follow_gen,
                                                      const uint64_t preview_seq) {
                            std::function<void()> notify;
                            {
                                std::lock_guard lock(parallel_state_mutex);
                                if (!preview_guard.acceptPreview(follow_gen, preview_seq))
                                    return;
                                const bool switched = (chunk_idx != last_preview_chunk);
                                last_preview_chunk = chunk_idx;
                                state.parallel_submap_active = true;
                                state.followed_submap_index = chunk_idx;
                                state.requested_submap_index = requested_chunk;
                                state.followed_submap_label = follow_label;
                                state.followed_submap_state = worker_snap.state;
                                state.followed_submap_loop_closures = worker_snap.loop_closures;
                                state.followed_submap_loop_arcs = worker_snap.loop_arcs;
                                state.followed_submap_timeline = worker_snap.followed_submap_timeline;
                                state.followed_submap_timestamp = worker_snap.timestamp;
                                state.followed_submap_duration = worker_snap.duration;
                                state.live_camera_is_ghost = worker_snap.live_camera_is_ghost;
                                state.active_tracked_landmarks = worker_snap.active_tracked_landmarks;
                                state.active_video_index = worker_snap.active_video_index;
                                state.image_width = worker_snap.image_width;
                                state.image_height = worker_snap.image_height;
                                state.fx = worker_snap.fx;
                                state.fy = worker_snap.fy;
                                state.cx = worker_snap.cx;
                                state.cy = worker_snap.cy;
                                state.fisheye = worker_snap.fisheye;
                                state.radial_distortion = worker_snap.radial_distortion;
                                state.tangential_distortion = worker_snap.tangential_distortion;
                                state.centered_principal_point = worker_snap.centered_principal_point;
                                state.lens_count = worker_snap.lens_count > 0 ? worker_snap.lens_count : 1;
                                state.display_rotation = worker_snap.display_rotation;
                                state.points = worker_snap.points;
                                state.colors = worker_snap.colors;
                                state.point_normals = worker_snap.point_normals;
                                state.point_track_lengths = worker_snap.point_track_lengths;
                                state.point_parallax_deg = worker_snap.point_parallax_deg;
                                state.map_points = worker_snap.map_points;
                                state.cameras = worker_snap.cameras;
                                state.trajectory = worker_snap.trajectory;
                                state.trajectory_history.reset();
                                state.keyframes = worker_snap.keyframes;
                                state.features = worker_snap.features;
                                state.inliers = worker_snap.inliers;
                                state.rmse = worker_snap.rmse;
                                state.reprojection_median_px = worker_snap.reprojection_median_px;
                                state.image_rmse = worker_snap.image_rmse;
                                state.sky_masked_keypoints = worker_snap.sky_masked_keypoints;
                                state.sky_fraction = worker_snap.sky_fraction;
                                state.lens_features = worker_snap.lens_features;
                                state.lens_inliers = worker_snap.lens_inliers;
                                state.preview_source_frame_left = worker_snap.preview_source_frame_left;
                                state.has_preview_source_frame_left = worker_snap.has_preview_source_frame_left;
                                state.preview_source_lens_left = worker_snap.preview_source_lens_left;
                                state.preview_source_frame_right = worker_snap.preview_source_frame_right;
                                state.has_preview_source_frame_right = worker_snap.has_preview_source_frame_right;
                                state.preview_source_lens_right = worker_snap.preview_source_lens_right;
                                if (worker_snap.preview.is_valid()) {
                                    state.preview = worker_snap.preview;
                                    ++state.preview_revision_left;
                                }
                                if (worker_snap.preview_right.is_valid()) {
                                    state.preview_right = worker_snap.preview_right;
                                    ++state.preview_revision_right;
                                } else if (state.lens_count == 1) {
                                    state.preview_right = {};
                                }
                                if (worker_snap.preview_ref.is_valid()) {
                                    state.preview_ref = worker_snap.preview_ref;
                                    ++state.preview_ref_revision_left;
                                }
                                if (worker_snap.preview_ref_right.is_valid()) {
                                    state.preview_ref_right = worker_snap.preview_ref_right;
                                    ++state.preview_ref_revision_right;
                                } else if (state.lens_count == 1) {
                                    state.preview_ref_right = {};
                                }
                                state.map_version = state.map_version + 1;
                                if (switched)
                                    ++state.map_warp_epoch;
                                ++state.bulk_revision;
                                notify = publishNoNotify(state);
                            }
                            if (notify)
                                notify();
                        };
                    }
                    live_cb.on_status = [&](const std::vector<SubmapWorkerStatus>& worker_statuses,
                                            const int displayed_chunk,
                                            const int requested_chunk,
                                            const std::string& displayed_label,
                                            const double overall_progress,
                                            const std::string& msg,
                                            const uint64_t follow_gen,
                                            const uint64_t status_seq) {
                        std::function<void()> notify;
                        {
                            std::lock_guard lock(parallel_state_mutex);
                            if (!preview_guard.acceptStatus(follow_gen, status_seq))
                                return;
                            state.parallel_submap_active = true;
                            state.submap_workers = worker_statuses;
                            if (follow_gen >= preview_guard.max_follow_generation) {
                                state.requested_submap_index = requested_chunk;
                                if (!options.render_live_preview) {
                                    state.followed_submap_index = displayed_chunk;
                                    state.followed_submap_label = displayed_label;
                                }
                            }
                            if (!msg.empty())
                                state.message = msg;
                            state.timestamp = total_duration * std::clamp(overall_progress, 0.0, 1.0);
                            size_t sum_frames = 0;
                            for (const auto& ws : worker_statuses)
                                sum_frames += ws.frames_processed;
                            state.frames = sum_frames;
                            notify = publishNoNotify(state);
                        }
                        if (notify)
                            notify();
                    };
                    live_cb.on_merge_report = [&](const SubmapMergeReport& rep) {
                        std::lock_guard lock(parallel_state_mutex);
                        state.submap_merge_summary.valid = true;
                        state.submap_merge_summary.submaps_total = rep.submaps_total;
                        state.submap_merge_summary.submaps_merged = rep.submaps_merged;
                        state.submap_merge_summary.submaps_disconnected = rep.submaps_disconnected;
                        state.submap_merge_summary.submaps_empty = rep.submaps_empty;
                        state.submap_merge_summary.submaps_failed = rep.submaps_failed;
                        state.submap_merge_summary.submaps_cancelled = rep.submaps_cancelled;
                        state.submap_merge_summary.disconnected_clip_names = rep.disconnected_chunk_labels;
                        state.submap_merge_summary.empty_clip_names = rep.empty_chunk_labels;
                        state.submap_merge_summary.failed_clip_names = rep.failed_chunk_labels;
                    };

                    const auto par = runParallelSubmapTracking(
                        chunks, options, requested_parallel_workers, stop,
                        [&](const size_t done, const size_t total, const std::string& msg) {
                            std::function<void()> notify;
                            {
                                std::lock_guard lock(parallel_state_mutex);
                                state.message = msg;
                                state.timestamp = total_duration * (double(done) / double(std::max<size_t>(1, total)));
                                notify = publishNoNotify(state);
                            }
                            if (notify)
                                notify();
                        },
                        state.resolved_video_colors, &live_cb);
                    if (par.merge_report.submaps_disconnected > 0) {
                        LOG_WARN("Parallel submap merge left {} disconnected submap(s) without visual seam overlap",
                                 par.merge_report.submaps_disconnected);
                    }
                    const bool parallel_has_map = par.merged_map && par.merged_map->numKeyframes() > 0;
                    if (parallel_has_map || stop.stop_requested()) {
                        state.source_color_matrix = options.color_matrix;
                        if (parallel_has_map && options.use_orientation && !par.gps_metric_report.valid &&
                            par.merge_report.submaps_disconnected == 0) {
                            if (auto flight = estimateFlightAlignment(*par.merged_map, par.merged_camera, refreshed_metadata, stop)) {
                                std::lock_guard lock(par.merged_map->mutex);
                                par.merged_map->rescaleWorld(flight->meters_per_unit);
                                flight_gravity = std::move(flight->gravity);
                            }
                        }
                        populateSnapshotFromMergedMap(par, state);
                        parallel_merged_finalized = parallel_has_map;
                        publish(state);

                        const bool needs_upright =
                            !state.gravity_alignment.available && (!par.merged_camera.isRig() || par.has_hybrid_clips);
                        if (!stop.stop_requested() && !options.no_dense && !options.depth_weights.empty()) {
                            state.phase = SlamPhase::Colorizing;
                            state.state = "Adding depth";
                            publish(state);
                            const auto drain_begin = Clock::now();
                            try {
                                addDepthDetail(state, options.depth_weights, stop, [&] { publish(state); }, options.depth_tokens);
                            } catch (const std::exception& error) {
                                LOG_ERROR("Parallel submap depth pass failed: {}", error.what());
                                state.depth_error = error.what();
                            }
                            state.final_depth_drain_seconds = seconds(drain_begin);
                            state.state = "Colorizing";
                        }
                        // Resolve the output orientation after depth so it cannot steer surface fusion.
                        if (needs_upright && !stop.stop_requested()) {
                            const auto visual = estimateGravityFromLevelHorizons(
                                state.trajectory, state.display_rotation, state.gravity_alignment);
                            if (visual.available)
                                state.gravity_alignment = visual;
                        }
                        clear_parallel_state_fields(/*clear_geometry=*/!parallel_has_map);
                        state.phase = stop.stop_requested() ? SlamPhase::Stopped : SlamPhase::Finished;
                        // Worker progress reserves the end of the parallel timeline for merging.
                        if (state.phase == SlamPhase::Finished)
                            state.timestamp = total_duration;
                        state.message = stop.stop_requested()
                                            ? "Tracking stopped"
                                            : std::format("Merged {} submaps ({} fused landmarks)",
                                                          par.merge_report.submaps_merged,
                                                          par.merge_report.landmarks_fused);
                        finish_run();
                        return;
                    }
                    clear_parallel_state_fields(/*clear_geometry=*/true);
                    // Parallel progress is provisional. The sequential tracker uses frames as its next frame ID.
                    state.frames = 0;
                    state.timestamp = 0.0;
                    state.active_video_index = 0;
                    state.phase = SlamPhase::Opening;
                    state.state = "Opening";
                    state.startup_progress = 0.0;
                    state.message.clear();
                    // Discard the followed worker's metrics and intrinsics before opening the first clip.
                    state.features = state.inliers = 0;
                    state.sky_masked_keypoints = 0;
                    state.sky_fraction = 0.0f;
                    state.rmse = state.image_rmse = state.reprojection_median_px = 0.0;
                    state.lens_features = state.lens_inliers = {0, 0};
                    state.image_width = state.image_height = 0;
                    state.fx = state.fy = state.cx = state.cy = 0.0;
                    state.fisheye = state.centered_principal_point = false;
                    state.radial_distortion = {};
                    state.tangential_distortion = {};
                    state.preview_source_frame_left = 0;
                    state.preview_source_lens_left = 0;
                    parallel_submap_entered = false;
                    publish(state);
                    LOG_WARN("Parallel submap tracking produced no usable map; falling back to sequential tracking");
                }

                const double initial_seek_time =
                    options.start_timestamp > 0.0 ? options.start_timestamp : std::max(0.0, options.range.in_time);
                size_t start_clip_idx = 0;
                if (has_valid_clip_timeline) {
                    while (start_clip_idx + 1 < clip_paths.size() &&
                           probed_offsets[start_clip_idx + 1] > probed_offsets[start_clip_idx] &&
                           initial_seek_time >= probed_offsets[start_clip_idx + 1]) {
                        ++start_clip_idx;
                    }
                }

                auto active_video = std::make_unique<Video>(
                    clip_paths[start_clip_idx], options.processing_width, stop, video_options);
                {
                    const auto diag = active_video->diagnostics();
                    recordResolvedVideoStream(
                        state.resolved_video_colors, clip_paths[start_clip_idx],
                        diag.video_stream_index, diag.resolved_color);
                    video_options.resolved_colors = state.resolved_video_colors;
                }
                const double initial_local_seek = std::max(0.0, initial_seek_time - probed_offsets[start_clip_idx]);
                if (initial_local_seek > 0.0 && !options.realtime)
                    active_video->seek(initial_local_seek);
                std::unordered_map<size_t, std::optional<AutoCircularFisheyeProbeResult>> clip_fisheye_probes;
                std::unordered_map<size_t, std::optional<Calibration>> clip_insta360_fisheye_probes;
                auto probe_clip_fisheye = [&](size_t idx, const Calibration& fallback_cal,
                                              int trk_w, int trk_h)
                    -> const std::optional<AutoCircularFisheyeProbeResult>& {
                    auto [it, inserted] = clip_fisheye_probes.try_emplace(idx);
                    if (inserted && options.calibration.empty()) {
                        it->second = probeVideoAutoCircularFisheye(
                            clip_paths[idx], video_options, fallback_cal, trk_w, trk_h, stop);
                    }
                    return it->second;
                };
                auto probe_clip_insta360_fisheye = [&](size_t idx, const Calibration& pinhole_base)
                    -> const std::optional<Calibration>& {
                    auto [it, inserted] = clip_insta360_fisheye_probes.try_emplace(idx);
                    if (inserted && options.calibration.empty() &&
                        pinhole_base.source.starts_with("Automatic pinhole")) {
                        if (auto verified = verifyInsta360SingleLensFisheyeForVideo(
                                clip_paths[idx], video_options, pinhole_base, stop)) {
                            it->second = verified->calibration;
                        }
                    }
                    return it->second;
                };

                auto probe_anycalib_auto_pinhole = [&](size_t idx, Calibration& cal) {
                    if (!options.calibration.empty() || stop.stop_requested())
                        return;
                    if (!cal.source.starts_with("Automatic pinhole") || cal.isAutoCircularFisheye())
                        return;
                    if (cal.width < 64 || cal.height < 64)
                        return;
                    // AnyCalib is trained for aspect ratios in [0.5, 2.0] and center-crops wider
                    // panoramas/strips, discarding peripheral perspective cues needed for focal estimation.
                    const double aspect =
                        std::max(double(cal.width) / double(cal.height), double(cal.height) / double(cal.width));
                    if (aspect > 2.15)
                        return;
                    std::filesystem::path calib_weights = options.calib_weights;
                    if (calib_weights.empty())
                        calib_weights = core::nn::models::defaultAnyCalibWeightsPath();
                    std::error_code wec;
                    if (calib_weights.empty() || !core::native_fs::is_regular_file(calib_weights, wec))
                        return;

                    try {
                        VideoOptions probe_opts = video_options;
                        probe_opts.causal_replay = false;
                        probe_opts.source_epoch = {};
                        probe_opts.retain_cpu_preview = false;
                        probe_opts.color = io::video::VideoColorOptions::original();
                        probe_opts.resolved_colors.reset();
                        probe_opts.resolved_color_override.reset();
                        probe_opts.read_motion_metadata = false;
                        probe_opts.metadata_callback = {};

                        Video probe(clip_paths[idx], /*max_width=*/512, stop, probe_opts);
                        const int probe_w = probe.width();
                        const int probe_h = probe.height();
                        if (probe_w < 64 || probe_h < 64)
                            return;

                        std::vector<VideoFrame> sample_frames;
                        sample_frames.reserve(5);
                        VideoFrame vf;
                        if (probe.next(vf, 0.0) && vf.rgb.is_valid())
                            sample_frames.push_back(std::move(vf));
                        const double dur = probe.duration();
                        if (!stop.stop_requested() && std::isfinite(dur) && dur > 1.5) {
                            for (const double frac : {0.20, 0.40, 0.60, 0.80}) {
                                if (stop.stop_requested())
                                    break;
                                try {
                                    const double target_t = dur * frac;
                                    probe.seek(target_t);
                                    VideoFrame sf;
                                    if (probe.next(sf, std::max(0.0, target_t - 0.1)) && sf.rgb.is_valid())
                                        sample_frames.push_back(std::move(sf));
                                } catch (const std::exception& error) {
                                    LOG_DEBUG("Video probe seek failed during auto-calibration sampling: {}", error.what());
                                    break;
                                } catch (...) {
                                    LOG_DEBUG("Video probe seek failed with unknown exception during auto-calibration sampling");
                                    break;
                                }
                            }
                        }
                        if (sample_frames.empty())
                            return;

                        std::vector<core::Tensor> probe_chw_frames;
                        probe_chw_frames.reserve(sample_frames.size());
                        for (const auto& sf : sample_frames) {
                            if (stop.stop_requested())
                                break;
                            core::Tensor rgb_cpu =
                                sf.rgb.device() == core::Device::CPU ? sf.rgb.contiguous() : sf.rgb.to(core::Device::CPU).contiguous();
                            if (rgb_cpu.ndim() != 3 || rgb_cpu.shape()[2] != 3 || rgb_cpu.dtype() != core::DataType::UInt8)
                                continue;
                            const int h = static_cast<int>(rgb_cpu.shape()[0]);
                            const int w = static_cast<int>(rgb_cpu.shape()[1]);
                            if (w < 64 || h < 64)
                                continue;
                            const unsigned quarter = depthQuarterTurnsForDisplayRotation(sf.display_rotation);
                            const glm::ivec2 rot_sz = depthRotatedSize(w, h, quarter);
                            const int rot_w = rot_sz.x;
                            const int rot_h = rot_sz.y;
                            auto chw = core::Tensor::empty(
                                core::TensorShape{3, static_cast<size_t>(rot_h), static_cast<size_t>(rot_w)},
                                core::Device::CPU, core::DataType::Float32);
                            const auto* src = rgb_cpu.ptr<uint8_t>();
                            float* dst = chw.ptr<float>();
                            const size_t plane = static_cast<size_t>(rot_w) * static_cast<size_t>(rot_h);
                            constexpr float kInv255 = 1.0f / 255.0f;
                            for (int y = 0; y < h; ++y) {
                                for (int x = 0; x < w; ++x) {
                                    const size_t si = (static_cast<size_t>(y) * size_t(w) + size_t(x)) * 3;
                                    const size_t di = (quarter == 0)
                                                          ? (static_cast<size_t>(y) * size_t(w) + size_t(x))
                                                          : depthRotatedPixel(x, y, w, h, quarter);
                                    dst[di] = float(src[si + 0]) * kInv255;
                                    dst[plane + di] = float(src[si + 1]) * kInv255;
                                    dst[2 * plane + di] = float(src[si + 2]) * kInv255;
                                }
                            }
                            probe_chw_frames.push_back(std::move(chw));
                        }
                        if (probe_chw_frames.empty())
                            return;

                        const auto est = SlamGpuService::instance().estimateCalibration(
                            CalibProbeRequest{calib_weights, std::move(probe_chw_frames),
                                              /*fix_principal_point=*/clip_paths.size() != 1,
                                              stop,
                                              {}});
                        if (est.valid && std::isfinite(est.focal_over_diag)) {
                            const double diag = std::hypot(double(cal.width), double(cal.height));
                            const double f_med = est.focal_over_diag * diag;
                            if (std::isfinite(f_med) && f_med >= 0.25 * diag && f_med <= 2.5 * diag) {
                                const double old_f = cal.fx;
                                cal.fx = f_med;
                                cal.fy = f_med;
                                if (est.offset_x != 0 || est.offset_y != 0) {
                                    float dx = float(est.offset_x), dy = float(est.offset_y);
                                    depthOriginalVectorBasis(dx, dy, depthQuarterTurnsForDisplayRotation(sample_frames.front().display_rotation));
                                    cal.cx = (0.5 + dx) * cal.width;
                                    cal.cy = (0.5 + dy) * cal.height;
                                    cal.centered_principal_point = false;
                                }
                                if (est.has_radial_prior && std::isfinite(est.radial_k1)) {
                                    cal.model = Calibration::Model::RadialTangential;
                                    cal.k[0] = est.radial_k1;
                                }
                                cal.source =
                                    "Automatic pinhole estimate (AnyCalib focal prior; provide calibration JSON for exact intrinsics)";
                                LOG_INFO("AnyCalib auto-pinhole focal prior ({}x{}, {} view(s)): f {:.1f} -> {:.1f} px, k1={:.3f} (hFoV {:.1f} deg, rms {:.2f} deg)",
                                         cal.width, cal.height, est.views_used, old_f, f_med,
                                         est.has_radial_prior ? est.radial_k1 : 0.0,
                                         2.0 * std::atan(0.5 * double(cal.width) / f_med) * (180.0 / 3.14159265358979323846),
                                         est.rms_angular_error_deg);
                            }
                        }
                    } catch (const std::exception& e) {
                        LOG_DEBUG("AnyCalib auto-pinhole focal probe skipped: {}", e.what());
                    }
                };

                auto calibration = loadCalibration(
                    clip_paths[start_clip_idx], options.calibration,
                    active_video->sourceWidth(), active_video->sourceHeight(), options.camera_vendor, stop);
                core::Tensor initial_tracking_aperture_mask;
                core::Tensor initial_native_aperture_mask;
                if (const auto& fisheye_probe = probe_clip_fisheye(
                        start_clip_idx, calibration, active_video->width(), active_video->height())) {
                    calibration = fisheye_probe->calibration;
                    initial_tracking_aperture_mask = fisheye_probe->tracking_mask;
                    initial_native_aperture_mask = fisheye_probe->native_mask;
                } else {
                    probe_anycalib_auto_pinhole(start_clip_idx, calibration);
                    if (const auto& verified = probe_clip_insta360_fisheye(start_clip_idx, calibration)) {
                        calibration = *verified;
                    }
                }
                state.calibration_source = calibration.source;
                state.centered_principal_point = calibration.centered_principal_point;
                state.source_video_path = clip_paths[start_clip_idx];
                state.active_video_index = static_cast<uint32_t>(start_clip_idx);
                state.source_color_matrix = options.color_matrix;
                state.source_image_width = active_video->sourceWidth();
                state.source_image_height = active_video->sourceHeight();
                state.duration = total_duration > 0.0 ? total_duration : active_video->duration();
                state.state = "Opening";
                state.message = "Preparing GPU SIFT and place recognition";
                state.startup_progress = 0.45;
                publish(state);
                Tracker tracker(calibration.scaled(active_video->width(), active_video->height()),
                                options, stop, &refreshed_metadata);
                if (initial_tracking_aperture_mask.is_valid() || initial_native_aperture_mask.is_valid()) {
                    tracker.setApertureMasks(static_cast<uint32_t>(start_clip_idx),
                                             std::move(initial_tracking_aperture_mask),
                                             std::move(initial_native_aperture_mask));
                }
                if (start_clip_idx > 0) {
                    tracker.beginNewClip(static_cast<uint32_t>(start_clip_idx), nullptr, probed_offsets[start_clip_idx]);
                }
                std::unique_ptr<DepthWorker> depth;
                if (!options.no_dense && !options.depth_weights.empty() && options.progressive_depth) {
                    state.state = "Loading depth";
                    state.message = "Loading depth estimation model";
                    state.depth_message = "Loading DA3METRIC-LARGE";
                    state.startup_progress = 0.80;
                    publish(state);
                    depth = std::make_unique<DepthWorker>(*this, options, stop);
                }
                state.progress_start_time = initial_seek_time;
                state.progress_end_time = options.range.out_time;
                state.phase = SlamPhase::Initializing;
                state.state = "Initializing";
                state.message = "Tracking initial keyframes...";
                state.startup_progress = 0.96;
                publish(state);
                Clock::time_point current_epoch =
                    Clock::now() -
                    std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(initial_seek_time));
                active_video->setSourceEpoch(
                    current_epoch + std::chrono::duration_cast<Clock::duration>(
                                        std::chrono::duration<double>(probed_offsets[start_clip_idx])));
                {
                    std::lock_guard lock(mutex);
                    source_epoch_ns.store(ns(current_epoch), std::memory_order_relaxed);
                    if (paused.load(std::memory_order_relaxed))
                        pause_started_ns = ns();
                }
                state.startup_seconds = seconds(started);
                struct QueuedFrame {
                    VideoFrame frame;
                    std::shared_ptr<PreparedSlamFeatures> features;
                    uint64_t decoded_ns = 0, available_ns = 0, feature_started_ns = 0, features_ready_ns = 0;
                    bool starts_new_clip = false;
                    uint32_t clip_id = 0;
                    double clip_time_offset = 0.0;
                    std::optional<Calibration> clip_calibration;
                    core::Tensor clip_tracking_aperture_mask;
                    core::Tensor clip_native_valid_mask;
                    VideoCounterTotals completed_counters;
                    std::shared_ptr<const io::video::VideoStreamColorTable> resolved_video_colors;
                };
                const double total_session_duration = state.duration;
                const size_t pipeline_queue_capacity = std::max<size_t>(1, options.pipeline_queue_capacity);
                std::mutex queue_mutex;
                std::condition_variable_any queue_condition;
                std::deque<QueuedFrame> queue;
                bool decoded_all = false;
                std::atomic_bool finish_decode{false};
                std::exception_ptr decode_error;
                std::jthread decoder([&] {
                    try {
                        size_t clip_idx = start_clip_idx;
                        size_t tracker_clip_idx = start_clip_idx;
                        double clip_offset = probed_offsets[clip_idx];
                        double local_next_timestamp = initial_local_seek;
                        size_t selected_frames = 0;
                        size_t density_clip_idx = std::numeric_limits<size_t>::max();
                        size_t density_kept_count = 0;
                        bool density_has_kept_time = false;
                        double density_last_kept_time = 0.0;
                        uint64_t applied_pause_ns = 0;
                        bool has_emitted_frame = false;
                        double last_emitted_global_t = 0.0;
                        std::optional<Calibration> pending_clip_cal;
                        core::Tensor pending_clip_tracking_mask;
                        core::Tensor pending_clip_native_mask;
                        VideoCounterTotals completed_video_counters;
                        auto decode_resolved_colors = video_options.resolved_colors;
                        auto open_clip_video = [&](const size_t idx) {
                            if (active_video)
                                completed_video_counters.absorb(active_video->diagnostics());
                            active_video = std::make_unique<Video>(
                                clip_paths[idx], options.processing_width, stop, video_options);
                            const auto diag = active_video->diagnostics();
                            recordResolvedVideoStream(
                                decode_resolved_colors, clip_paths[idx],
                                diag.video_stream_index, diag.resolved_color);
                            video_options.resolved_colors = decode_resolved_colors;
                        };
                        AutoDynamicMasker auto_masker;
                        for (;;) {
                            {
                                std::unique_lock lock(queue_mutex);
                                queue_condition.wait(lock, stop, [&] {
                                    return finish_decode.load(std::memory_order_seq_cst) || queue.size() < pipeline_queue_capacity;
                                });
                                if (finish_decode.load(std::memory_order_seq_cst) || stop.stop_requested())
                                    break;
                            }
                            waitWhilePaused(
                                stop, applied_pause_ns,
                                [&](uint64_t delta) {
                                    current_epoch += std::chrono::nanoseconds(delta);
                                    if (active_video)
                                        active_video->shiftSourceEpoch(std::chrono::nanoseconds(delta));
                                },
                                &finish_decode);
                            if (finish_decode.load(std::memory_order_seq_cst) || stop.stop_requested())
                                break;
                            QueuedFrame queued;
                            if (!active_video || !active_video->next(queued.frame, local_next_timestamp)) {
                                ++clip_idx;
                                if (clip_idx >= clip_paths.size())
                                    break;
                                clip_offset = std::max(
                                    probed_offsets[clip_idx],
                                    has_emitted_frame ? last_emitted_global_t + 1e-3 : 0.0);
                                if (!options.range.isDefault(total_session_duration) &&
                                    options.range.out_time > 0.0 &&
                                    clip_offset > options.range.out_time + 1e-3) {
                                    break;
                                }
                                open_clip_video(clip_idx);
                                const auto clip_offset_dur =
                                    std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(clip_offset));
                                const auto now_tp = Clock::now();
                                if (current_epoch + clip_offset_dur > now_tp)
                                    current_epoch = now_tp - clip_offset_dur;
                                active_video->setSourceEpoch(current_epoch + clip_offset_dur);
                                auto clip_cal = loadCalibration(
                                    clip_paths[clip_idx], options.calibration,
                                    active_video->sourceWidth(), active_video->sourceHeight(),
                                    options.camera_vendor, stop);
                                pending_clip_tracking_mask = {};
                                pending_clip_native_mask = {};
                                if (const auto& fisheye_probe = probe_clip_fisheye(
                                        clip_idx, clip_cal, active_video->width(), active_video->height())) {
                                    clip_cal = fisheye_probe->calibration;
                                    pending_clip_tracking_mask = fisheye_probe->tracking_mask;
                                    pending_clip_native_mask = fisheye_probe->native_mask;
                                } else {
                                    probe_anycalib_auto_pinhole(clip_idx, clip_cal);
                                    if (const auto& verified = probe_clip_insta360_fisheye(clip_idx, clip_cal)) {
                                        clip_cal = *verified;
                                    }
                                }
                                pending_clip_cal = clip_cal.scaled(active_video->width(), active_video->height());
                                local_next_timestamp = 0.0;
                                continue;
                            }
                            const double local_t = queued.frame.timestamp;
                            local_next_timestamp = local_t + 1.0 / options.target_fps - 0.001;
                            queued.frame.source_video_index = static_cast<uint32_t>(clip_idx);
                            queued.frame.source_video_path = clip_paths[clip_idx];
                            queued.frame.source_local_timestamp = local_t;
                            queued.frame.source_image_width = active_video->sourceWidth();
                            queued.frame.source_image_height = active_video->sourceHeight();
                            queued.frame.timestamp = clip_offset + local_t;
                            const uint64_t src_idx =
                                queued.frame.reader_source_frame_index
                                    ? clip_clocks[clip_idx].start_frame + *queued.frame.reader_source_frame_index
                                    : clip_clocks[clip_idx].at(local_t);
                            if (!options.range.isDefault(total_session_duration)) {
                                if (options.range.out_time > 0.0 && queued.frame.timestamp > options.range.out_time + 1e-3)
                                    break;
                                if (!options.range.isTimeKept(queued.frame.timestamp, 1e-3)) {
                                    if (!options.realtime) {
                                        double next_kept = -1.0;
                                        for (const auto& seg : options.range.keptSegments(total_session_duration)) {
                                            if (seg.end > queued.frame.timestamp + 1e-3) {
                                                next_kept = std::max(seg.start, queued.frame.timestamp + 1e-3);
                                                break;
                                            }
                                        }
                                        if (next_kept < 0.0)
                                            break;
                                        if (has_valid_clip_timeline && clip_idx + 1 < clip_paths.size() &&
                                            next_kept >= probed_offsets[clip_idx + 1] - 1e-3) {
                                            size_t target_clip = clip_idx + 1;
                                            while (target_clip + 1 < clip_paths.size() &&
                                                   next_kept >= probed_offsets[target_clip + 1] - 1e-3) {
                                                ++target_clip;
                                            }
                                            clip_idx = target_clip;
                                            clip_offset = std::max(
                                                probed_offsets[clip_idx],
                                                has_emitted_frame ? last_emitted_global_t + 1e-3 : 0.0);
                                            open_clip_video(clip_idx);
                                            const double seek_local = std::max(0.0, next_kept - probed_offsets[clip_idx]);
                                            if (seek_local > 0.0)
                                                active_video->seek(seek_local);
                                            const auto clip_offset_dur =
                                                std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(clip_offset));
                                            const auto now_tp = Clock::now();
                                            if (current_epoch + clip_offset_dur > now_tp)
                                                current_epoch = now_tp - clip_offset_dur;
                                            active_video->setSourceEpoch(current_epoch + clip_offset_dur);
                                            auto clip_cal = loadCalibration(
                                                clip_paths[clip_idx], options.calibration,
                                                active_video->sourceWidth(), active_video->sourceHeight(),
                                                options.camera_vendor, stop);
                                            pending_clip_tracking_mask = {};
                                            pending_clip_native_mask = {};
                                            if (const auto& fisheye_probe = probe_clip_fisheye(
                                                    clip_idx, clip_cal, active_video->width(), active_video->height())) {
                                                clip_cal = fisheye_probe->calibration;
                                                pending_clip_tracking_mask = fisheye_probe->tracking_mask;
                                                pending_clip_native_mask = fisheye_probe->native_mask;
                                            } else {
                                                probe_anycalib_auto_pinhole(clip_idx, clip_cal);
                                                if (const auto& verified = probe_clip_insta360_fisheye(clip_idx, clip_cal)) {
                                                    clip_cal = *verified;
                                                }
                                            }
                                            pending_clip_cal = clip_cal.scaled(active_video->width(), active_video->height());
                                            local_next_timestamp = seek_local;
                                            continue;
                                        }
                                        if (next_kept > queued.frame.timestamp + 1.5) {
                                            const double seek_local = std::max(0.0, next_kept - clip_offset);
                                            active_video->seek(seek_local);
                                            local_next_timestamp = seek_local;
                                        }
                                    }
                                    continue;
                                }
                                if (density_clip_idx != clip_idx) {
                                    density_clip_idx = clip_idx;
                                    density_kept_count = 0;
                                    density_has_kept_time = false;
                                    density_last_kept_time = 0.0;
                                }
                                const auto [clip_density_mode, clip_density_param] =
                                    options.range.resolvedClipDensity(static_cast<size_t>(clip_clocks[clip_idx].start_frame));
                                const size_t kept_ordinal = density_kept_count++;
                                if (clip_density_mode == io::CaptureDensityMode::EveryNth) {
                                    const size_t step = static_cast<size_t>(std::max(1LL, std::llround(clip_density_param)));
                                    if (step > 1 && (kept_ordinal % step) != 0)
                                        continue;
                                } else if (clip_density_mode == io::CaptureDensityMode::Fps) {
                                    const double min_dt = 1.0 / std::max(1e-3, clip_density_param);
                                    if (density_has_kept_time &&
                                        (queued.frame.timestamp - density_last_kept_time) < (min_dt - 1e-3)) {
                                        continue;
                                    }
                                }
                                density_has_kept_time = true;
                                density_last_kept_time = queued.frame.timestamp;
                            }
                            if (options.capture_masks && options.capture_masks->hasExternalMasksForLens(0) &&
                                queued.frame.rgb.is_valid() && queued.frame.rgb.ndim() >= 2) {
                                const int fh = static_cast<int>(queued.frame.rgb.shape()[0]);
                                const int fw = static_cast<int>(queued.frame.rgb.shape()[1]);
                                queued.frame.mask = options.capture_masks->composeNativeValidMask(
                                    0, src_idx, fw, fh, queued.frame.mask);
                            }
                            queued.starts_new_clip = (clip_idx != tracker_clip_idx);
                            if (queued.starts_new_clip) {
                                queued.clip_calibration = std::move(pending_clip_cal);
                                queued.clip_tracking_aperture_mask = std::move(pending_clip_tracking_mask);
                                queued.clip_native_valid_mask = std::move(pending_clip_native_mask);
                                tracker_clip_idx = clip_idx;
                                auto_masker.reset();
                            }
                            if (options.auto_dynamic_mask && queued.frame.rgb.is_valid()) {
                                queued.frame.mask = auto_masker.processFrame(0, queued.frame.rgb, queued.frame.mask);
                            }
                            queued.clip_id = static_cast<uint32_t>(clip_idx);
                            queued.clip_time_offset = clip_offset;
                            queued.completed_counters = completed_video_counters;
                            queued.resolved_video_colors = decode_resolved_colors;
                            has_emitted_frame = true;
                            last_emitted_global_t = queued.frame.timestamp;
                            queued.decoded_ns = ns();
                            queued.available_ns = source_epoch_ns.load(std::memory_order_relaxed) +
                                                  uint64_t(queued.frame.timestamp * 1e9);
                            if (options.feature_overlap && !queued.starts_new_clip &&
                                !tracker.shouldSkipEagerPrepare()) {
                                queued.feature_started_ns = ns();
                                queued.features = tracker.prepare(queued.frame);
                                queued.features_ready_ns = ns();
                            }
                            {
                                std::lock_guard lock(queue_mutex);
                                if (finish_decode.load(std::memory_order_seq_cst))
                                    break;
                                queue.push_back(std::move(queued));
                            }
                            ++selected_frames;
                            queue_condition.notify_all();
                            if (options.maximum_frames && selected_frames >= options.maximum_frames)
                                break;
                        }
                    } catch (...) {
                        // LFS-CENSUS-OK(empty-catch): exception captured via std::current_exception() and rethrown on tracking thread
                        std::lock_guard lock(queue_mutex);
                        decode_error = std::current_exception();
                    }
                    {
                        std::lock_guard lock(queue_mutex);
                        decoded_all = true;
                    }
                    queue_condition.notify_all();
                });
                // Destroy/join the decoder before Video or the queue leaves scope,
                // including exceptions thrown by tracking or publication.
                struct DecoderGuard {
                    std::jthread& thread;
                    std::mutex& mutex;
                    std::condition_variable_any& condition;
                    std::mutex& pause_mutex;
                    std::condition_variable_any& pause_condition;
                    std::atomic_bool& finish;
                    ~DecoderGuard() {
                        finish.store(true, std::memory_order_seq_cst);
                        {
                            std::lock_guard lock(mutex);
                        }
                        condition.notify_all();
                        {
                            std::lock_guard lock(pause_mutex);
                        }
                        pause_condition.notify_all();
                        if (thread.joinable())
                            thread.join();
                    }
                } decoder_guard{decoder, queue_mutex, queue_condition, mutex, condition, finish_decode};
                tbb::task_arena arena(4);
                // Live delivery has a replaceable pending snapshot. In offline
                // reconstruction, admit depth views only from the final optimized map
                // so output never depends on worker thread scheduling.
                const bool final_map_depth = options.ordered_offline_reconstruction && !options.realtime &&
                                             !metadata.vi_mcap && clip_paths.size() == 1;
                uint64_t submitted_bulk = 0;
                while (!stop.stop_requested()) {
                    waitWhilePaused(stop);
                    if (stop.stop_requested())
                        break;
                    QueuedFrame queued;
                    size_t waiting = 0;
                    {
                        std::unique_lock lock(queue_mutex);
                        queue_condition.wait(lock, stop, [&] { return decoded_all || !queue.empty(); });
                        if (queue.empty()) {
                            if (decode_error)
                                std::rethrow_exception(decode_error);
                            break;
                        }
                        waiting = queue.size();
                        queued = std::move(queue.front());
                        queue.pop_front();
                    }
                    queue_condition.notify_all();
                    auto& frame = queued.frame;
                    if (queued.starts_new_clip) {
                        tracker.beginNewClip(queued.clip_id,
                                             queued.clip_calibration ? &*queued.clip_calibration : nullptr,
                                             queued.clip_time_offset);
                        tracker.setApertureMasks(queued.clip_id,
                                                 std::move(queued.clip_tracking_aperture_mask),
                                                 std::move(queued.clip_native_valid_mask));
                    }
                    state.active_video_index = frame.source_video_index;
                    if (!frame.source_video_path.empty())
                        state.source_video_path = frame.source_video_path;
                    if (frame.source_image_width > 0 && frame.source_image_height > 0) {
                        state.source_image_width = frame.source_image_width;
                        state.source_image_height = frame.source_image_height;
                    }
                    state.display_rotation = frame.display_rotation;
                    const auto began = Clock::now();
                    state.startup_progress = 1.0;
                    state.timestamp = frame.timestamp;
                    state.inliers = 0;
                    state.rmse = 0;
                    state.source_available_ns = queued.available_ns;
                    state.waiting_selected_frames = waiting;
                    state.peak_waiting_selected_frames = std::max(waiting, state.peak_waiting_selected_frames);
                    VideoCounterTotals total_counters = queued.completed_counters;
                    total_counters.absorb(frame.counters);
                    state.decoded_source_frames = total_counters.decoded_frames;
                    state.hardware_frames = total_counters.hardware_frames;
                    state.software_frames = total_counters.cpu_frames;
                    state.color_converted_frames = total_counters.color_converted_frames;
                    state.hw_to_cpu_transfers = total_counters.hw_to_cpu_transfers;
                    state.hdr_tonemap_init_seconds = total_counters.hdr_tonemap_init_seconds;
                    state.hdr_tonemap_seconds = total_counters.hdr_tonemap_seconds;
                    state.hdr_tonemap_readback_seconds = total_counters.hdr_tonemap_readback_seconds;
                    state.color_conversion_backend = total_counters.color_conversion_backend;
                    if (queued.resolved_video_colors)
                        state.resolved_video_colors = queued.resolved_video_colors;
                    state.hardware_decode = frame.counters.hardware_active;
                    state.decoder_fallback = frame.counters.cpu_fallback;
                    state.decode_ms = frame.decode_seconds * 1000;
                    state.conversion_ms = frame.convert_seconds * 1000;
                    arena.execute([&] { tracker.process(frame, state, queued.features); });
                    if (clip_paths.size() > 1) {
                        state.message = std::format("Video {}/{}: {}", frame.source_video_index + 1,
                                                    clip_paths.size(), state.message);
                    }
                    state.phase = state.state == "Tracking" ? SlamPhase::Tracking : SlamPhase::Initializing;
                    state.reprojection_median_px = state.rmse;
                    const bool encode_preview =
                        options.render_live_preview &&
                        (last_preview == Clock::time_point{} || seconds(last_preview) >= preview_publish_interval);
                    const auto preview_begin = Clock::now();
                    double preview_ms = 0;
                    if (encode_preview) {
                        const auto& preview = frame.preview_rgb.is_valid() ? frame.preview_rgb : frame.rgb;
                        const auto match_input = tracker.matchPreviewInput();
                        const auto& pts = tracker.imagePoints();
                        state.preview = renderLiveFlowPreview(preview, pts, match_input, state);
                        if (state.preview.is_valid())
                            ++state.preview_revision_left;
                        state.preview_ref = match_input.ref_rgb.is_valid()
                                                ? renderRefPreview(match_input.ref_rgb, state)
                                                : renderRefPreview(preview, state);
                        if (state.preview_ref.is_valid())
                            ++state.preview_ref_revision_left;
                        state.lens_features = {pts.size(), 0};
                        if (state.lens_inliers.empty())
                            state.lens_inliers = {state.inliers, 0};
                        else
                            state.lens_inliers[0] = state.inliers;
                        preview_ms = seconds(preview_begin) * 1000;
                        last_preview = Clock::now();
                    } else if (!options.render_live_preview) {
                        state.lens_features = {tracker.imagePoints().size(), 0};
                        if (state.lens_inliers.empty())
                            state.lens_inliers = {state.inliers, 0};
                        else
                            state.lens_inliers[0] = state.inliers;
                    }
                    const double foreground_ms = seconds(began) * 1000;
                    state.processing_ms = foreground_ms + (queued.features ? state.feature_ms : 0.0);
                    FrameTiming timing;
                    timing.frame = state.frames;
                    timing.source_timestamp = frame.timestamp;
                    timing.source_available_ns = queued.available_ns;
                    timing.decoded_ns = queued.decoded_ns;
                    timing.tracking_started_ns = ns(began);
                    timing.waiting_selected_frames = waiting;
                    timing.feature_on_decode_worker = bool(queued.features);
                    timing.feature_started_ns = queued.features ? queued.feature_started_ns : ns(began);
                    timing.features_ready_ns = queued.features ? queued.features_ready_ns : ns(began) + uint64_t(state.feature_ms * 1e6);
                    timing.foreground_ms = foreground_ms;
                    timing.decoded_source_frames = state.decoded_source_frames;
                    timing.decode_ms = state.decode_ms;
                    timing.conversion_ms = state.conversion_ms;
                    timing.video_preview_ms = frame.preview_seconds * 1000;
                    timing.feature_ms = state.feature_ms;
                    timing.tracking_ms = state.tracking_ms;
                    timing.map_lock_wait_ms = state.map_lock_wait_ms;
                    timing.track_lock_hold_ms = state.track_lock_hold_ms;
                    timing.motion_track_ms = state.motion_track_ms;
                    timing.inertial_recovery_ms = state.inertial_recovery_ms;
                    timing.relocalization_ms = state.relocalization_ms;
                    timing.inertial_recovery_interval = state.inertial_recovery_interval;
                    timing.inertial_recovery_attempted = state.inertial_recovery_attempted;
                    timing.inertial_recovery_succeeded = state.inertial_recovery_succeeded;
                    timing.relocalization_candidates = state.relocalization_candidates;
                    timing.bow_track_ms = state.bow_track_ms;
                    timing.robust_track_ms = state.robust_track_ms;
                    timing.local_map_search_ms = state.local_map_search_ms;
                    timing.pose_optimize_ms = state.pose_optimize_ms;
                    timing.update_last_frame_ms = state.update_last_frame_ms;
                    timing.backend_inliers = state.backend_inliers;
                    timing.bounded_visible_landmarks = state.bounded_visible_landmarks;
                    timing.full_visible_landmarks = state.full_visible_landmarks;
                    timing.bounded_support_ratio = state.bounded_support_ratio;
                    timing.bounded_spatial_ratio = state.bounded_spatial_ratio;
                    timing.bounded_association_used = state.bounded_association_used;
                    timing.association_fell_back = state.association_fell_back;
                    timing.local_landmarks_considered = state.local_landmarks_considered;
                    timing.publish_ms = state.publish_ms;
                    timing.jpeg_ms = state.jpeg_ms;
                    timing.preview_ms = preview_ms;
                    timing.processing_ms = state.processing_ms;
                    timing.features = state.features;
                    timing.inliers = state.inliers;
                    timing.tracked = state.state == "Tracking";
                    timing.hardware = frame.hardware;
                    timing.map_version = state.map_version;
                    publish(state, &timing);
                    if (depth && !final_map_depth && state.bulk_revision != submitted_bulk) {
                        if (depth->enqueue(state))
                            submitted_bulk = state.bulk_revision;
                    }
                }
                {
                    std::lock_guard lock(queue_mutex);
                    finish_decode = true;
                }
                queue_condition.notify_all();
                if (decoder.joinable())
                    decoder.join();
                const auto drain_begin = Clock::now();
                flight_gravity = tracker.finish(state, [&] { publish(state); }, {}, options.use_orientation ? &refreshed_metadata : nullptr);
                state.optimization_drain_seconds = seconds(drain_begin);
                if (!stop.stop_requested() && !options.trajectory_output_dir.empty()) {
                    auto tracked = tracker.trackedTrajectoryPoses();
                    if (tracked.empty())
                        tracked = tracker.slamKeyframePoses();
                    if (!tracked.empty()) {
                        std::sort(tracked.begin(), tracked.end(),
                                  [](const Tracker::SlamKeyframePose& a, const Tracker::SlamKeyframePose& b) {
                                      return a.timestamp < b.timestamp;
                                  });
                        std::vector<TumPose> tum_poses;
                        tum_poses.reserve(tracked.size());
                        for (const auto& sp : tracked) {
                            const Eigen::Matrix3d R_wc = sp.R_cw.transpose();
                            const Eigen::Vector3d p_wc = -(R_wc * sp.t_cw);
                            if (!R_wc.allFinite() || !p_wc.allFinite())
                                continue;
                            const Eigen::Quaterniond q_wc(R_wc);
                            TumPose tp;
                            tp.timestamp_s = sp.timestamp;
                            tp.position = {p_wc.x(), p_wc.y(), p_wc.z()};
                            tp.quat_xyzw = {q_wc.x(), q_wc.y(), q_wc.z(), q_wc.w()};
                            tum_poses.push_back(tp);
                        }
                        if (!tum_poses.empty()) {
                            std::error_code ec;
                            lfs::core::native_fs::create_directories(options.trajectory_output_dir, ec);
                            const auto traj_path = options.trajectory_output_dir / "trajectory.txt";
                            if (writeTumTrajectory(traj_path, tum_poses)) {
                                LOG_INFO("Exported monocular SLAM trajectory: {} poses to {}",
                                         tum_poses.size(), lfs::core::path_to_utf8(traj_path));
                            }
                        }
                    }
                }
                publish(state);
                if (!stop.stop_requested() && depth) {
                    state.phase = SlamPhase::Colorizing;
                    state.state = "Draining depth";
                    state.message = state.depth_message.empty() ? "Estimating leftover depth views..." : state.depth_message;
                    publish(state);
                    const auto drain_begin = Clock::now();
                    // Zero drains to coverage saturation; explicit cancellation is still honored.
                    depth->drain(state, final_map_depth ? 0.0 : options.final_drain_budget_seconds);
                    state.state = "Colorizing";
                    state.final_depth_drain_seconds = seconds(drain_begin);
                    size_t final_depth_pts = state.depth_point_count;
                    size_t final_depth_views = state.depth_accepted;
                    {
                        std::lock_guard lock(mutex);
                        if (latest) {
                            final_depth_pts = latest->depth_point_count;
                            final_depth_views = latest->depth_accepted;
                        }
                    }
                    LOG_INFO("Monocular depth drain finished in {:.2f}s ({} pts from {} views)",
                             state.final_depth_drain_seconds, final_depth_pts, final_depth_views);
                    publish(state);
                } else if (!stop.stop_requested() && !options.no_dense && !options.depth_weights.empty()) {
                    state.phase = SlamPhase::Colorizing;
                    state.state = "Adding depth";
                    publish(state);
                    const auto drain_begin = Clock::now();
                    try {
                        addDepthDetail(state, options.depth_weights, stop, [&] { publish(state); }, options.depth_tokens);
                    } catch (const std::exception& error) {
                        LOG_ERROR("Depth detail pass failed: {}", error.what());
                        state.depth_error = error.what();
                    }
                    state.final_depth_drain_seconds = seconds(drain_begin);
                    state.state = "Colorizing";
                }
                if (depth)
                    depth->close();
                state.required_drain_seconds = seconds(drain_begin);
                state.preview = {};
                state.preview_right = {};
                state.preview_ref = {};
                state.preview_ref_right = {};
                state.phase = stop.stop_requested() ? SlamPhase::Stopped : SlamPhase::Finished;
                state.reprojection_median_px = state.rmse;
                state.message = stop.stop_requested()
                                    ? "Tracking stopped"
                                    : (clip_paths.size() > 1 ? std::format("{} videos finished", clip_paths.size())
                                                             : "Video finished");
                if (!state.frames && !stop.stop_requested())
                    state.message = "Video contains no decoded frames";
            } catch (const std::exception& error) {
                if (parallel_submap_entered) {
                    clear_parallel_state_fields(/*clear_geometry=*/!parallel_merged_finalized);
                    parallel_submap_entered = false;
                }
                if (!stop.stop_requested()) {
                    LOG_ERROR("SLAM tracking session failed: {}", error.what());
                    state.preview = {};
                    state.preview_right = {};
                    state.preview_ref = {};
                    state.preview_ref_right = {};
                    state.has_preview_source_frame_left = false;
                    state.has_preview_source_frame_right = false;
                    ++state.preview_revision_left;
                    ++state.preview_ref_revision_left;
                    state.phase = SlamPhase::Error;
                    state.state = "Error";
                    state.error = error.what();
                    state.message = "Tracking could not continue";
                } else {
                    LOG_DEBUG("SLAM tracking exited after stop request: {}", error.what());
                }
            }
            finish_run();
        }
    };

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
    Session::Session() : impl_(std::make_unique<Impl>()) {
        registerSlamSessionControl(impl_->worker_control);
    }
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
                    if (isLidarRigCapture(entry)) {
                        expanded.push_back(entry);
                        continue;
                    }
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
        if (!std::isfinite(options.final_sparse_ba_budget_seconds) || options.final_sparse_ba_budget_seconds < 0)
            throw std::invalid_argument("Final sparse BA budget must be finite and nonnegative");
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

        struct StartReservationGuard {
            std::shared_ptr<SessionWorkerControl> control;
            bool active = false;
            ~StartReservationGuard() {
                if (!active || !control)
                    return;
                std::lock_guard lock(control->mutex);
                control->starting = false;
                control->cancel_pending_start = false;
                control->join_cv.notify_all();
            }
        } start_guard{impl_->worker_control, false};

        {
            std::unique_lock worker_lock(impl_->worker_control->mutex);
            impl_->worker_control->join_cv.wait(worker_lock, [&] { return !impl_->worker_control->joining; });
            if (impl_->worker_control->starting || impl_->worker_control->worker.joinable())
                throw std::runtime_error("Stop the current tracking session first");
            if (slamProcessTeardownRequested().load(std::memory_order_acquire) || core::gpu_process_teardown_started())
                return;
            impl_->worker_control->starting = true;
            impl_->worker_control->cancel_pending_start = false;
            start_guard.active = true;
        }
        {
            std::lock_guard lock(impl_->mutex);
            impl_->timings.clear();
            impl_->depth_result.reset();
            impl_->published_depth_cameras.reset();
            impl_->published_depth_cameras_bulk_rev = UINT64_MAX;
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
            impl_->throughput = ThroughputTracker{};
            impl_->throughput_cursor = KeptMediaCursor{};
            impl_->throughput_kept.clear();
            impl_->throughput_started = false;
            impl_->throughput_source_fps = 0.0;
            impl_->throughput_last_frames = 0;
            impl_->throughput_last_timestamp = -1.0;
            impl_->throughput_kept_initialized = false;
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
        std::function<void()> start_notify;
        {
            std::lock_guard worker_lock(impl_->worker_control->mutex);
            if (impl_->worker_control->cancel_pending_start ||
                slamProcessTeardownRequested().load(std::memory_order_acquire) ||
                core::gpu_process_teardown_started()) {
                Snapshot stopped;
                stopped.running = false;
                stopped.phase = SlamPhase::Stopped;
                stopped.state = "Stopped";
                start_notify = impl_->publishNoNotify(stopped);
                impl_->worker_control->starting = false;
                impl_->worker_control->cancel_pending_start = false;
                start_guard.active = false;
                impl_->worker_control->join_cv.notify_all();
            } else {
                Snapshot opening;
                opening.running = true;
                opening.phase = SlamPhase::Opening;
                opening.state = "Opening";
                start_notify = impl_->publishNoNotify(opening);
                impl_->worker_control->worker =
                    std::jthread([this, options, multi_rig = std::move(multi_rig), configured_camera_directory](std::stop_token token) {
                        impl_->run(options, multi_rig, configured_camera_directory, token);
                    });
                impl_->worker_control->worker_tid = impl_->worker_control->worker.get_id();
                impl_->worker_control->starting = false;
                impl_->worker_control->cancel_pending_start = false;
                start_guard.active = false;
                impl_->worker_control->join_cv.notify_all();
            }
        }
        if (start_notify)
            start_notify();
    }
    void Session::pause(bool paused) {
        std::function<void()> on_update;
        {
            std::lock_guard lock(impl_->mutex);
            if (!impl_->latest->running)
                return;
            if (impl_->paused.load(std::memory_order_seq_cst) == paused)
                return;
            const auto changed_ns = ns();
            if (paused) {
                impl_->pause_started_ns = changed_ns;
                impl_->throughput.onPause();
            } else {
                if (impl_->pause_started_ns) {
                    const auto duration = changed_ns - impl_->pause_started_ns;
                    if (impl_->source_epoch_ns.load(std::memory_order_seq_cst))
                        impl_->source_pause_total_ns.fetch_add(duration, std::memory_order_seq_cst);
                    impl_->pause_started_ns = 0;
                }
                impl_->throughput.onResume();
            }
            impl_->paused.store(paused, std::memory_order_seq_cst);
            auto updated = std::make_shared<Snapshot>(*impl_->latest);
            updated->paused = paused;
            updated->throughput = impl_->throughput.snapshot();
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
        if (!impl_ || !impl_->worker_control)
            return;
        stopSessionWorkerControl(impl_->worker_control);
    }
    void Session::releaseFinishedResources() {
        if (!impl_)
            return;
        std::shared_ptr<const Snapshot> old_latest;
        std::shared_ptr<const Snapshot> old_depth;
        {
            std::lock_guard lock(impl_->mutex);
            if (!impl_->latest || impl_->latest->running)
                return;
            auto trimmed = std::make_shared<Snapshot>(*impl_->latest);
            trimmed->points = {};
            trimmed->colors = {};
            trimmed->point_normals = {};
            trimmed->point_track_lengths = {};
            trimmed->point_parallax_deg = {};
            trimmed->depth_points = {};
            trimmed->depth_colors = {};
            trimmed->depth_normals = {};
            trimmed->depth_reflectivity = {};
            trimmed->visual_points = {};
            trimmed->visual_colors = {};
            trimmed->preview = {};
            trimmed->preview_right = {};
            trimmed->preview_ref = {};
            trimmed->preview_ref_right = {};
            trimmed->cameras.clear();
            trimmed->cameras.shrink_to_fit();
            trimmed->depth_cameras.clear();
            trimmed->depth_cameras.shrink_to_fit();
            trimmed->depth_cameras_shared.reset();
            trimmed->tracked_rig_cameras.clear();
            trimmed->tracked_rig_cameras.shrink_to_fit();
            trimmed->trajectory.clear();
            trimmed->trajectory.shrink_to_fit();
            trimmed->observation_links.clear();
            trimmed->observation_links.shrink_to_fit();
            trimmed->active_tracked_landmarks.clear();
            trimmed->active_tracked_landmarks.shrink_to_fit();
            trimmed->covisibility.reset();
            trimmed->keyframe_samples.reset();
            trimmed->trajectory_history.reset();
            trimmed->capture_masks.reset();
            old_latest = std::move(impl_->latest);
            old_depth = std::move(impl_->depth_result);
            impl_->published_depth_cameras.reset();
            impl_->published_depth_cameras_bulk_rev = UINT64_MAX;
            impl_->latest = std::move(trimmed);
            impl_->timings.clear();
            impl_->timings.shrink_to_fit();
            impl_->viewport_poses.clear();
        }
        {
            std::lock_guard cache_lock(impl_->sharpness_cache_mutex);
            impl_->sharpness_cache.clear();
        }
        old_latest.reset();
        old_depth.reset();
        SlamGpuService::instance().releaseIdleResources();
        trimHostHeapToOs();
    }
    bool Session::interruptFinalDrain(int signal) {
        std::lock_guard lock(impl_->mutex);
        uint64_t expected = 0;
        if (signal > 0 && impl_->final_drain_interrupt_ns.compare_exchange_strong(expected, ns()))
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
        const auto consumed = ns();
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
        const auto consumed = ns();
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
        if (options.stop.stop_requested())
            throw core::OperationCancelled();
        const auto state = snapshot();
        if (!state)
            throw std::runtime_error("No SLAM snapshot available to export");
        std::unordered_map<uint32_t, float> cache_copy;
        if (frame_selection.enabled) {
            if (options.progress && !options.stop.stop_requested())
                options.progress(DatasetExportPhase::Preparing, 0, 0);
            cache_copy = impl_->runCachedProposal(*state, frame_selection, options.progress, options.stop).second;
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
        const std::optional<glm::dmat4>& output_transform,
        const std::stop_token stop) const {
        if (stop.stop_requested())
            throw core::OperationCancelled();
        const auto state = snapshot();
        if (!state)
            throw std::runtime_error("No SLAM snapshot available for in-memory handoff");
        PointCloudPruneOptions prune_opts;
        prune_opts.target_max_points = max_points;
        std::unordered_map<uint32_t, float> cache_copy;
        if (frame_selection.enabled) {
            if (progress && !stop.stop_requested())
                progress(DatasetExportPhase::Preparing, 0, 0);
            cache_copy = impl_->runCachedProposal(*state, frame_selection, progress, stop).second;
        }
        auto built = buildLoadedSceneFromSnapshot(*state, image_cache_dir, prune_opts, frame_selection,
                                                  frame_selection.enabled ? &cache_copy : nullptr, progress, persist_dataset,
                                                  output_transform, stop);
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
                        if (isLidarRigCapture(entry)) {
                            videos.push_back(entry);
                            continue;
                        }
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
            } else if (isLidarRigCapture(video)) {
                const auto cap = loadLidarRigCapture(video);
                lens_count = cap.cameras.size();
                lens_names.reserve(lens_count);
                active_lenses.reserve(lens_count);
                const ResolvedLidarChannels channels =
                    cap.isRos1Bag() ? resolveLidarRigChannels(cap, io::readRosbagSummary(cap.mcap_path))
                                    : resolveLidarRigChannels(cap, io::readMcapSummary(cap.mcap_path));
                for (size_t i = 0; i < cap.cameras.size(); ++i) {
                    lens_names.push_back(cap.cameras[i].name);
                    const bool recorded = i < channels.cameras.size() && channels.cameras[i].has_value() &&
                                          (!channels.has_stats || channels.camera_counts[i] > 0);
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
