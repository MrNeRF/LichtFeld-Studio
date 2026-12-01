/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "calibration.hpp"
#include "colmap_export.hpp"
#include "cuda/depth_fusion.cuh"
#include "cuda/learned_depth_refine.cuh"
#include "depth.hpp"
#include "preview.hpp"
#include "rig_depth_schedule.hpp"
#include "rig_session.hpp"
#include "sift_matcher.hpp"
#include "tracker.hpp"
#include "video.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <core/tensor/internal/cuda_stream_context.hpp>
#include <core/tensor/internal/memory_pool.hpp>
#include <cuda_runtime.h>
#include <deque>
#include <format>
#include <fstream>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <pthread.h>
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
        using Clock = std::chrono::steady_clock;
        uint64_t ns(Clock::time_point time = Clock::now()) {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
        }
        double seconds(Clock::time_point begin) { return std::chrono::duration<double>(Clock::now() - begin).count(); }
        void copyDepth(Snapshot& to, const Snapshot& from) {
            to.depth_points = from.depth_points;
            to.depth_colors = from.depth_colors;
            to.depth_normals = from.depth_normals;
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
            to.surface_carving_spared_grazing = from.surface_carving_spared_grazing;
            to.surface_carving_spared_depth_smooth = from.surface_carving_spared_depth_smooth;
            to.surface_carving_spared_incidence_margin = from.surface_carving_spared_incidence_margin;
            to.surface_carving_spared_dense = from.surface_carving_spared_dense;
            to.surface_carving_spared_floor = from.surface_carving_spared_floor;
            to.surface_carving_spared_ceiling = from.surface_carving_spared_ceiling;
            to.surface_carving_spared_wall = from.surface_carving_spared_wall;
            to.surface_carving_spared_clutter = from.surface_carving_spared_clutter;
            to.surface_carving_spared_grazing_floor = from.surface_carving_spared_grazing_floor;
            to.surface_carving_spared_grazing_ceiling = from.surface_carving_spared_grazing_ceiling;
            to.surface_carving_spared_grazing_wall = from.surface_carving_spared_grazing_wall;
            to.surface_carving_spared_grazing_clutter = from.surface_carving_spared_grazing_clutter;
            to.surface_carving_spared_depth_smooth_floor = from.surface_carving_spared_depth_smooth_floor;
            to.surface_carving_spared_depth_smooth_ceiling = from.surface_carving_spared_depth_smooth_ceiling;
            to.surface_carving_spared_depth_smooth_wall = from.surface_carving_spared_depth_smooth_wall;
            to.surface_carving_spared_depth_smooth_clutter = from.surface_carving_spared_depth_smooth_clutter;
            to.surface_carving_spared_incidence_margin_floor = from.surface_carving_spared_incidence_margin_floor;
            to.surface_carving_spared_incidence_margin_ceiling = from.surface_carving_spared_incidence_margin_ceiling;
            to.surface_carving_spared_incidence_margin_wall = from.surface_carving_spared_incidence_margin_wall;
            to.surface_carving_spared_incidence_margin_clutter = from.surface_carving_spared_incidence_margin_clutter;
            to.surface_carving_spared_dense_floor = from.surface_carving_spared_dense_floor;
            to.surface_carving_spared_dense_ceiling = from.surface_carving_spared_dense_ceiling;
            to.surface_carving_spared_dense_wall = from.surface_carving_spared_dense_wall;
            to.surface_carving_spared_dense_clutter = from.surface_carving_spared_dense_clutter;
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
            to.depth_error = from.depth_error;
            to.depth_map_version = from.depth_map_version;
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
            if (to.gravity_alignment.source != GravitySource::Imu &&
                from.gravity_alignment.available &&
                from.gravity_alignment.source == GravitySource::VisualNormals) {
                to.gravity_alignment = from.gravity_alignment;
            }
        }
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
            to.surface_carving_spared_grazing = from.surface_carving_spared_grazing;
            to.surface_carving_spared_depth_smooth = from.surface_carving_spared_depth_smooth;
            to.surface_carving_spared_incidence_margin = from.surface_carving_spared_incidence_margin;
            to.surface_carving_spared_dense = from.surface_carving_spared_dense;
            to.surface_carving_spared_floor = from.surface_carving_spared_floor;
            to.surface_carving_spared_ceiling = from.surface_carving_spared_ceiling;
            to.surface_carving_spared_wall = from.surface_carving_spared_wall;
            to.surface_carving_spared_clutter = from.surface_carving_spared_clutter;
            to.surface_carving_spared_grazing_floor = from.surface_carving_spared_grazing_floor;
            to.surface_carving_spared_grazing_ceiling = from.surface_carving_spared_grazing_ceiling;
            to.surface_carving_spared_grazing_wall = from.surface_carving_spared_grazing_wall;
            to.surface_carving_spared_grazing_clutter = from.surface_carving_spared_grazing_clutter;
            to.surface_carving_spared_depth_smooth_floor = from.surface_carving_spared_depth_smooth_floor;
            to.surface_carving_spared_depth_smooth_ceiling = from.surface_carving_spared_depth_smooth_ceiling;
            to.surface_carving_spared_depth_smooth_wall = from.surface_carving_spared_depth_smooth_wall;
            to.surface_carving_spared_depth_smooth_clutter = from.surface_carving_spared_depth_smooth_clutter;
            to.surface_carving_spared_incidence_margin_floor = from.surface_carving_spared_incidence_margin_floor;
            to.surface_carving_spared_incidence_margin_ceiling = from.surface_carving_spared_incidence_margin_ceiling;
            to.surface_carving_spared_incidence_margin_wall = from.surface_carving_spared_incidence_margin_wall;
            to.surface_carving_spared_incidence_margin_clutter = from.surface_carving_spared_incidence_margin_clutter;
            to.surface_carving_spared_dense_floor = from.surface_carving_spared_dense_floor;
            to.surface_carving_spared_dense_ceiling = from.surface_carving_spared_dense_ceiling;
            to.surface_carving_spared_dense_wall = from.surface_carving_spared_dense_wall;
            to.surface_carving_spared_dense_clutter = from.surface_carving_spared_dense_clutter;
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
            to.depth_error = from.depth_error;
            to.depth_map_version = from.depth_map_version;
            to.depth_surface_stale = from.depth_surface_stale;
            to.depth_surface_map_version_compatible = from.depth_surface_map_version_compatible;
            to.depth_surface_compatible_map_version = from.depth_surface_compatible_map_version;
            to.depth_dependency_version_matches = from.depth_dependency_version_matches;
            to.depth_dependency_version_failures = from.depth_dependency_version_failures;
        }
    } // namespace
    struct Session::Impl {
        mutable std::mutex mutex;
        std::condition_variable_any condition;
        std::jthread worker;
        std::atomic<bool> paused{false};
        std::shared_ptr<const Snapshot> latest = std::make_shared<Snapshot>();
        std::shared_ptr<const Snapshot> depth_result;
        std::vector<FrameTiming> timings;
        std::deque<LiveCameraUpdate> viewport_poses;
        size_t viewport_queue_overflows = 0;
        nlohmann::json depth_events = nlohmann::json::array();
        nlohmann::json depth_schedule_events = nlohmann::json::array();
        nlohmann::json final_drain_report;
        std::atomic<int> final_drain_signal{0};
        std::atomic<uint64_t> final_drain_interrupt_ns{0};
        nlohmann::json loop_closure_receipts = nlohmann::json::array();
        nlohmann::json video_receipt;
        uint64_t session_started_ns = 0;
        std::atomic<uint64_t> source_epoch_ns{0};
        uint64_t pause_started_ns = 0;
        std::atomic<uint64_t> source_pause_total_ns{0};
        nlohmann::json source_pause_events = nlohmann::json::array();
        size_t depth_updates = 0, stale_depth_results = 0, depth_pending = 0;
        size_t learned_depth_refinement_attempts = 0, learned_depth_refinement_skipped = 0;
        size_t depth_dependency_version_matches = 0, depth_dependency_version_failures = 0;
        uint64_t last_completed_depth_map_version = 0;
        uint64_t consumed_surface_revision = 0, consumed_surface_ns = 0;
        bool causal = false;
        std::string depth_failure;
        std::filesystem::path diagnostic_directory;
        std::function<void()> on_update;
        Options last_options;
        Clock::time_point last_preview{};
        static constexpr double preview_publish_interval = 0.05;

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
                snapshot.depth_surface_stale = snapshot.depth_surface_stale ||
                                               (snapshot.depth_point_count && snapshot.depth_map_version != snapshot.map_version &&
                                                !(snapshot.depth_surface_map_version_compatible &&
                                                  snapshot.depth_surface_compatible_map_version == snapshot.map_version));
            }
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
        void publish(Snapshot& snapshot, FrameTiming* timing = nullptr) {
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
            lock.unlock();
            previous.reset();
            if (on_update)
                on_update();
        }
        void recordTiming(FrameTiming timing) {
            const auto began = Clock::now();
            std::lock_guard lock(mutex);
            timing.session_lock_wait_ms = seconds(began) * 1000;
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
            const auto dependency_check_begin = Clock::now();
            const bool publication_dependency_match = publication_dependency_check &&
                                                      depthSurfaceDependenciesMatch(result, *latest, *diag.surface_dependency_certificate);
            const double publication_dependency_check_seconds = publication_dependency_check ? seconds(dependency_check_begin) : 0.;
            compatible_with_latest = compatible_with_latest || publication_dependency_match;
            result.depth_surface_map_version_compatible = compatible_with_latest;
            result.depth_surface_compatible_map_version = compatible_with_latest ? latest->map_version : 0;
            result.depth_surface_stale = diag.surface_stale_for_map_version ||
                                         (result.depth_point_count && surface_map_version != latest->map_version && !compatible_with_latest);
            const bool surface_stale = result.depth_surface_stale;
            const nlohmann::json chain_snapshot = {{"schema", result.provenance_schema},
                                                   {"sequential_hash", result.sequential_identity_hash},
                                                   {"sequential_records", result.sequential_records},
                                                   {"sequential_chains", result.sequential_chains},
                                                   {"loop_hash", result.loop_identity_hash},
                                                   {"loop_records", result.loop_records},
                                                   {"local_geometry_hash", result.local_geometry_identity_hash},
                                                   {"local_geometry_records", result.local_geometry_records}};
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
                // A completed stale surface remains observable and is marked
                // stale by mergeDepth; the worker will refresh it from a newer
                // coalesced snapshot instead of deleting the only cloud.
                auto updated = std::make_shared<Snapshot>(*latest);
                mergeDepth(*updated);
                ++updated->revision;
                latest = std::move(updated);
            }
            nlohmann::json learned_refinement = nlohmann::json::array();
            const bool compact_depth_events = !last_options.diagnostic_depth_outputs;
            if (!compact_depth_events)
                for (const auto& view : diag.learned_depth_refinement) {
                    nlohmann::json sources = nlohmann::json::array();
                    for (const auto& source : view.sources)
                        sources.push_back({{"id", source.keyframe_id},
                                           {"timestamp", source.timestamp},
                                           {"lens", source.lens_index},
                                           {"baseline", source.baseline},
                                           {"baseline_fraction", source.baseline_fraction},
                                           {"overlap", source.overlap},
                                           {"score", source.score},
                                           {"finite_patch", source.finite_patch},
                                           {"ncc_below_gate", source.ncc_below_gate},
                                           {"curve_margin", source.curve_margin},
                                           {"agreeing_group", source.agreeing_group}});
                    learned_refinement.push_back({{"id", view.keyframe_id}, {"source_time", view.source_time}, {"map_version", view.map_version}, {"refined", view.refined}, {"seed_revision", view.seed_revision}, {"seed_reason", view.seed_reason}, {"attempt", view.attempt}, {"source_count", view.source_count}, {"diagnostic_error", view.diagnostic_error}, {"supported_fraction", view.supported_fraction}, {"seconds", view.seconds}, {"reason", view.reason}, {"sources", std::move(sources)}});
                    learned_refinement.back()["source_pool"] = {{"faces_before", view.candidates_before}, {"faces_after", view.candidates_after}, {"physical_before", view.physical_candidates_before}, {"physical_after", view.physical_candidates_after}, {"pool_faces", view.pool_faces}, {"pool_physical_images", view.pool_physical_images}, {"pool_rgb_resident", view.pool_rgb_resident}, {"rejected_same_physical", view.rejected_same_physical}, {"rejected_baseline_small", view.rejected_baseline_small}, {"rejected_baseline_large", view.rejected_baseline_large}, {"rejected_overlap", view.rejected_overlap}, {"eligible_before", view.eligible_before}, {"eligible_after", view.eligible_after}, {"eligible_round2", view.eligible_round2}, {"median_seed_depth", view.median_seed_depth}, {"stereo_baseline", view.stereo_baseline}};
                    learned_refinement.back()["revision_suppressed"] = view.revision_suppressed;
                    learned_refinement.back()["validation_revision"] = view.validation_revision;
                    learned_refinement.back()["witness_invalidated"] = view.witness_invalidated;
                    learned_refinement.back()["rescaled"] = view.rescaled;
                }
            depth_events.push_back({{"map_version", diag.map_version}, {"source_timestamp", selected_time}, {"completed_ns", ns()}, {"source_available_ns", source_epoch_ns.load(std::memory_order_relaxed) + uint64_t(std::max(0., selected_time) * 1e9)}, {"surface_revision", depth_updates}, {"surface_changed", changed}, {"viewport_consumed_ns", uint64_t(0)}, {"surface_map_version", surface_map_version}, {"surface_map_version_compatible", diag.surface_map_version_compatible}, {"surface_compatible_map_version", diag.surface_compatible_map_version}, {"surface_compatible_with_latest", compatible_with_latest}, {"publication_map_version", latest->map_version}, {"publication_dependency_check", publication_dependency_check}, {"publication_dependency_match", publication_dependency_match}, {"publication_dependency_check_seconds", publication_dependency_check_seconds}, {"surface_dependency_version_match", diag.surface_dependency_version_match}, {"surface_dependency_version_failure", diag.surface_dependency_version_failure}, {"surface_dependency_version_matches_total", depth_dependency_version_matches}, {"surface_dependency_version_failures_total", depth_dependency_version_failures}, {"stale_rejected", false}, {"stale_result", stale}, {"older_result", older}, {"surface_stale", surface_stale}, {"surface_stale_worker", diag.surface_stale_for_map_version}, {"inferences", diag.inferences_this_step}, {"cached_views", diag.cached_validated_views}, {"working_neighborhood", diag.working_neighborhood}, {"fusion_rebuilt", diag.fusion_rebuilt}, {"fusion_incremental", diag.fusion_incremental}, {"inference_seconds", diag.inference_seconds}, {"affine_seconds", diag.affine_seconds}, {"graph_seconds", diag.graph_seconds}, {"validation_seconds", diag.validation_seconds}, {"fusion_seconds", diag.fusion_seconds}, {"learned_depth_refinement_skipped", diag.learned_depth_refinement_skipped}, {"learned_depth_refinement_seconds", diag.learned_depth_refinement_seconds}, {"learned_depth_refinement", std::move(learned_refinement)}, {"fusion_input_seconds", diag.fusion_input_seconds}, {"fusion_rebuild_seconds", diag.fusion_rebuild_seconds}, {"fusion_reused_source_views", diag.fusion_reused_source_views}, {"fusion_recomputed_source_views", diag.fusion_recomputed_source_views}, {"fusion_cached_source_views", diag.fusion_cached_source_views}, {"fusion_cached_contribution_bytes", diag.fusion_cached_contribution_bytes}, {"fusion_progress_seconds", diag.fusion_progress_seconds}, {"depth_status_publication_seconds", diag.depth_status_publication_seconds}, {"depth_status_publications", diag.depth_status_publications}, {"fusion_voxel_size", diag.fusion_voxel_size}, {"fusion_failure", diag.fusion_failure}, {"fusion_allocation_attempts", diag.fusion_allocation_attempts}, {"fusion_output_count", diag.fusion_output_count}, {"fusion_output_target", diag.fusion_output_target}, {"step_seconds", diag.step_seconds}, {"graph_reason", diag.graph_reason}, {"proven_sequential_pairs", diag.proven_sequential_pairs}, {"proven_loop_pairs", diag.proven_loop_pairs}, {"temporal_proxy_pairs", diag.temporal_proxy_pairs}, {"spatial_proxy_pairs", diag.speculative_revisit_pairs}, {"working_view_ids", diag.working_view_ids}, {"consumed_identity_hash", diag.provenance.identity_hash}, {"validation_population_hash", diag.provenance.validation_population_hash}, {"consumed_sequential_observations", diag.provenance.sequential.unique_observations}, {"consumed_sequential_tracks", diag.provenance.sequential.unique_tracks}, {"consumed_loop_observations", diag.provenance.loop.unique_observations}, {"consumed_loop_tracks", diag.provenance.loop.unique_tracks}, {"consumed_local_geometry_observations", diag.provenance.local_geometry.unique_observations}, {"consumed_local_geometry_chains", diag.provenance.local_geometry.unique_tracks}, {"auxiliary_chain_snapshot", chain_snapshot}, {"provenance_excluded_records", diag.provenance.excluded_records}, {"residual_weighting", diag.residual_weighting}});
            auto& event = depth_events.back();
            event["views"] = nlohmann::json::array();
            event["learned_depth_refinement_cpu_seconds"] = diag.learned_depth_refinement_cpu_seconds;
            event["learned_depth_refinement_witness_changes"] = diag.learned_depth_refinement_witness_changes;
            event["fusion_pixels_with_zero_support"] = diag.fusion_pixels_with_zero_support;
            event["fusion_pixels_with_one_support"] = diag.fusion_pixels_with_one_support;
            event["fusion_pixels_with_two_or_more_supports"] = diag.fusion_pixels_with_two_or_more_supports;
            event["fusion_single_support_deposited"] = diag.fusion_single_support_deposited;
            event["fusion_pixels_dropped_single_support"] = diag.fusion_pixels_dropped_single_support;
            event["fusion_pixels_dropped_three_percent"] = diag.fusion_pixels_dropped_three_percent;
            if (compact_depth_events) {
                event.erase("learned_depth_refinement");
                event.erase("working_view_ids");
                event.erase("auxiliary_chain_snapshot");
            }
            event["fusion_anchor_deposits"] = diag.fusion_anchor_deposits;
            event["fusion_consensus_displacement_median"] = diag.fusion_consensus_displacement_median;
            event["fusion_consensus_displacement_p95"] = diag.fusion_consensus_displacement_p95;
            event["fusion_stale_views_rebuilt"] = diag.fusion_stale_views_rebuilt;
            event["fusion_dirty_refit"] = diag.fusion_dirty_refit;
            event["fusion_deferred"] = diag.fusion_deferred;
            event["fusion_new_views"] = diag.fusion_new_views;
            event["fusion_moved_views"] = diag.fusion_moved_views;
            event["fusion_pose_delta_max_voxels"] = diag.fusion_pose_delta_max_voxels;
            event["fusion_pose_delta_median_voxels"] = diag.fusion_pose_delta_median_voxels;
            event["learned_depth_refinement_attempts"] = diag.learned_depth_refinement_attempts;
            event["learned_depth_refinement_retries"] = diag.learned_depth_refinement_retries;
            event["learned_depth_refinement_k2_runs"] = diag.learned_depth_refinement_k2_runs;
            event["learned_depth_refinement_seed_changes"] = diag.learned_depth_refinement_seed_changes;
            event["learned_depth_refinement_suppressed_revisions"] = diag.learned_depth_refinement_suppressed_revisions;
            event["learned_depth_refinement_rescales"] = diag.learned_depth_refinement_rescales;
            event["surface_views"] = nlohmann::json::array();
            if (!compact_depth_events)
                for (const auto& view : diag.surface_views)
                    event["surface_views"].push_back({{"keyframe", view.keyframe_id},
                                                      {"source_timestamp", view.source_timestamp},
                                                      {"source_available_ns", source_epoch_ns.load(std::memory_order_relaxed) + uint64_t(std::max(0., view.source_timestamp) * 1e9)},
                                                      {"supported_pixels", view.supported_pixels}});
            std::map<unsigned, std::array<size_t, 2>> step_by_lens;
            for (const auto& view : diag.views) {
                auto& row = step_by_lens[view.lens_index];
                ++row[0];
                row[1] += view.affine_accepted;
                if (!compact_depth_events)
                    event["views"].push_back({{"keyframe", view.keyframe_id},
                                              {"lens", view.lens_index},
                                              {"face", view.face},
                                              {"source_timestamp", view.source_timestamp},
                                              {"source_available_ns", source_epoch_ns.load(std::memory_order_relaxed) + uint64_t(std::max(0., view.source_timestamp) * 1e9)},
                                              {"affine_accepted", view.affine_accepted},
                                              {"inference_cache_hit", view.inference_cache_hit},
                                              {"inference_seconds", view.inference_seconds},
                                              {"reason", view.reason}});
            }
            if (compact_depth_events) {
                event.erase("views");
                event.erase("surface_views");
            }
            nlohmann::json by_lens = nlohmann::json::array();
            for (const auto& [lens, row] : step_by_lens)
                by_lens.push_back({{"lens", lens}, {"inferred", row[0]}, {"accepted", row[1]}});
            event["by_lens"] = std::move(by_lens);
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
                        split.fit >= 20 && split.holdout >= 10 &&
                        (holdout_pairs.contains(c.id / 12) ||
                         countWithinWindow(holdout_times, c.timestamp, 6.0) >= 3);
                }
                return {c.id, c.timestamp, c.depth_view_index, c.depth_rectified, anchors, image,
                        c.periodic_depth_sample, gate_supply, sibling_calibrated};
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
            std::filesystem::path diagnostics;
            Clock::time_point last_refusion{};
            int diagnostic_delay_ms = 0;
            bool diagnostic_delay_injected = false;
            bool learned_depth_refinement = true;
            int learned_depth_refinement_sources = 5;
            bool learned_depth_refinement_diverse = true;
            bool learned_depth_refinement_pyramid = false;
            std::string surface_policy = "balanced";
            bool diagnostic_legacy_fusion = false;
            bool diagnostic_anchor_quality = false;
            std::string depth_calibration = "scale";
            std::string depth_view_gate = "permissive";
            int depth_tokens = core::nn::models::kMogeProductionTokens;
            Options depth_diagnostic_options;
            DepthWorker(Impl& o, const Options& options, std::stop_token token)
                : owner(o),
                  stop(token),
                  weights(options.depth_weights),
                  diagnostics(options.diagnostic_depth_outputs ? options.diagnostics_directory : std::filesystem::path{}),
                  diagnostic_delay_ms(options.diagnostic_depth_delay_ms) {
                diagnostic_legacy_fusion = options.diagnostic_legacy_fusion;
                diagnostic_anchor_quality = options.diagnostic_anchor_quality && !diagnostics.empty();
                depth_calibration = options.depth_calibration;
                depth_view_gate = options.depth_view_gate;
                depth_tokens = options.depth_tokens;
                depth_diagnostic_options.diagnostic_temporal_capture_history = options.diagnostic_temporal_capture_history;
                depth_diagnostic_options.diagnostic_capture_fusion_evidence = options.diagnostic_capture_fusion_evidence;
                depth_diagnostic_options.diagnostic_admission_cohort = options.diagnostic_admission_cohort;
                depth_diagnostic_options.diagnostic_fusion_directory = options.diagnostic_fusion_directory;
                depth_diagnostic_options.diagnostic_fusion_local_plane = options.diagnostic_fusion_local_plane;
                depth_diagnostic_options.surface_consolidation = options.surface_consolidation;
                depth_diagnostic_options.diagnostic_surface_carving = options.diagnostic_surface_carving;
                depth_diagnostic_options.diagnostics_directory = options.diagnostics_directory;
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
                if (pending) {
                    std::lock_guard owner_lock(owner.mutex);
                    owner.depth_schedule_events.push_back({{"event", "bulk_superseded"}, {"at_ns", ns()}, {"old_map_version", pending->state.map_version}, {"new_map_version", input.map_version}, {"note", "unadmitted optional snapshot replaced; active selected view retained"}});
                }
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
            double depthAdmissionGap(const Snapshot& snapshot) const {
                if (snapshot.lens_count != 2)
                    return kDepthAdmissionGapSeconds;
                const double effective_duration =
                    (owner.last_options.maximum_frames && owner.last_options.target_fps > 0)
                        ? std::min(snapshot.duration > 0 ? snapshot.duration : 1e9,
                                   double(owner.last_options.maximum_frames) / owner.last_options.target_fps)
                        : snapshot.duration;
                return std::max(kRigDrainMinGapSeconds, std::max(1.50, effective_duration / 60.) * drain_gap_scale);
            }
            void drain(const Snapshot& input, double budget) {
                NvtxRange drain_range("depth.final_drain");
                if (!std::isfinite(budget) || budget < 0)
                    throw std::invalid_argument("Final drain budget must be finite and nonnegative");
                Clock::time_point began;
                size_t admitted_before;
                {
                    std::lock_guard lock(mutex);
                    began = Clock::now();
                    admitted_before = admitted.size();
                    final_drain_started = began;
                    final_drain_budget = budget;
                    drain_gap_scale = 1.0;
                    if (pending)
                        pending->admit = false;
                }
                const std::unordered_set<uint32_t> keyframe_endpoints(input.depth_admission_keyframes.begin(),
                                                                      input.depth_admission_keyframes.end());
                std::unordered_set<uint32_t> link_endpoints;
                for (const auto& link : input.observation_links)
                    if (link.origin == ObservationOrigin::Sequential && link.keyframe_a != link.keyframe_b &&
                        std::isfinite(link.empirical_weight) && link.empirical_weight > 0) {
                        link_endpoints.insert(link.keyframe_a);
                        link_endpoints.insert(link.keyframe_b);
                    }
                nlohmann::json report = {{"event", "final_drain"}, {"started_ns", ns(began)}, {"budget_seconds", budget}, {"phase", "required"}, {"required_completed", false}, {"views_left_eligible", 0}, {"final_refusion_completed", false}};
                bool budget_exhausted = false;
                std::optional<size_t> counted_admitted;
                const auto poll = [&] {
                    const int signal = owner.final_drain_signal.load();
                    const auto interrupt_ns = owner.final_drain_interrupt_ns.load();
                    const bool grace_expired = signal && ns() - interrupt_ns >= 30'000'000'000ULL;
                    if (grace_expired)
                        processing_stop.request_stop();
                    report["seconds"] = seconds(began);
                    report["interrupted"] = signal != 0 || stop.stop_requested();
                    report["signal"] = signal;
                    report["signal_received_ns"] = interrupt_ns;
                    report["grace_expired"] = grace_expired;
                    {
                        std::lock_guard lock(mutex);
                        report["views_admitted"] = admitted.size() - admitted_before;
                        if (!counted_admitted || *counted_admitted != admitted.size()) {
                            size_t left = 0;
                            const double gap = depthAdmissionGap(input);
                            std::unordered_map<unsigned, std::vector<double>> face_times;
                            std::unordered_set<uint32_t> holdout_pairs;
                            std::vector<double> holdout_times;
                            holdout_pairs.reserve(holdout_accepted_view_ids.size());
                            for (const auto id : holdout_accepted_view_ids)
                                holdout_pairs.insert(id / 12);
                            for (const auto& c : depthCameraSamples(input)) {
                                if (!c.depth_rectified)
                                    continue;
                                if (admitted.contains(c.id))
                                    face_times[c.depth_view_index].push_back(c.timestamp);
                                if (holdout_accepted_view_ids.contains(c.id))
                                    holdout_times.push_back(c.timestamp);
                            }
                            for (auto& [face, times] : face_times)
                                std::sort(times.begin(), times.end());
                            std::sort(holdout_times.begin(), holdout_times.end());
                            for (const auto& c : depthCameraSamples(input)) {
                                const auto adm = makeAdmissionCamera(c, holdout_pairs, holdout_times);
                                if (!rigDepthAdmissionEligible(adm, admitted))
                                    continue;
                                double hole = std::numeric_limits<double>::infinity();
                                bool spaced = false;
                                if (c.depth_rectified) {
                                    const auto ft = face_times.find(c.depth_view_index);
                                    if (ft != face_times.end())
                                        hole = rigDepthAdmissionHole(ft->second, c.timestamp);
                                    spaced = hole >= gap;
                                } else {
                                    spaced = admitted.size() < 2 || last_admitted_time < 0 ||
                                             c.timestamp - last_admitted_time >= gap;
                                }
                                const bool endpoint = keyframe_endpoints.contains(c.id) ||
                                                      (link_endpoints.contains(c.id) &&
                                                       (!c.depth_rectified || hole >= 0.85 * gap));
                                if (endpoint || c.id == revisit_depth_pair[0] || c.id == revisit_depth_pair[1] ||
                                    (c.periodic_depth_sample && spaced))
                                    ++left;
                            }
                            report["views_left_eligible"] = left;
                            counted_admitted = admitted.size();
                        }
                    }
                    report["budget_exhausted"] = budget_exhausted && report["views_left_eligible"].get<size_t>() > 0;
                    std::lock_guard owner_lock(owner.mutex);
                    owner.final_drain_report = report;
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
                report["required_completed"] = ready;
                report["required_finished_ns"] = ready ? ns() : 0;
                report["phase"] = "admitting";
                poll();
                while (ready && !stop.stop_requested() && !processing_stop.stop_requested() && !owner.final_drain_signal.load()) {
                    if (budget > 0 && seconds(began) >= budget) {
                        budget_exhausted = true;
                        break;
                    }
                    if (!enqueue(input, false, true))
                        break;
                    waitIdle(poll);
                    std::lock_guard lock(mutex);
                    if (!last_process_succeeded) {
                        budget_exhausted = budget > 0 && seconds(began) >= budget;
                        break;
                    }
                    if (!last_pop_added) {
                        if (input.lens_count != 2 || depthAdmissionGap(input) <= kRigDrainMinGapSeconds) {
                            budget_exhausted = budget > 0 && seconds(began) >= budget;
                            break;
                        }
                        drain_gap_scale *= 0.5;
                        counted_admitted.reset();
                    }
                }
                bool required_pending;
                {
                    std::lock_guard lock(mutex);
                    required_pending = last_required_pending && last_step_progress;
                }
                if (required_pending && !stop.stop_requested() && !processing_stop.stop_requested())
                    ready = required();
                report["required_completed"] = ready;
                report["phase"] = "final_refusion";
                poll();
                // Signal interruption uses the separate processing token, so
                // the final publication is still dispatched during its grace.
                if (!stop.stop_requested()) {
                    const bool accepted = enqueue(input, true, false);
                    waitIdle(poll);
                    std::lock_guard lock(mutex);
                    report["final_refusion_completed"] = accepted && last_process_succeeded && !last_required_pending &&
                                                         !processing_stop.stop_requested() && !stop.stop_requested();
                }
                report["phase"] = "complete";
                poll();
                std::lock_guard owner_lock(owner.mutex);
                owner.depth_schedule_events.push_back(report);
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
                    // under the guard gives MoGe weights the same home stream
                    // as its first forward pass.
                    {
                        core::CUDAStreamGuard stream_guard(depth_stream);
                        processor = std::make_unique<DepthProcessor>(weights, diagnostic_legacy_fusion, surface_policy, depth_diagnostic_options);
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
                            admission_cameras.reserve(job.state.depth_cameras.size() + job.state.cameras.size());
                            std::vector<RigDepthAdmissionLink> admission_links;
                            admission_links.reserve(job.state.observation_links.size());
                            nlohmann::json admission_inventory = nlohmann::json::array();
                            std::map<unsigned, std::array<size_t, 5>> admission_counts;
                            std::unordered_set<uint32_t> holdout_pairs;
                            std::vector<double> holdout_times;
                            holdout_pairs.reserve(holdout_accepted_view_ids.size());
                            for (const auto id : holdout_accepted_view_ids)
                                holdout_pairs.insert(id / 12);
                            for (const auto& c : depthCameraSamples(job.state))
                                if (c.depth_rectified && holdout_accepted_view_ids.contains(c.id))
                                    holdout_times.push_back(c.timestamp);
                            std::sort(holdout_times.begin(), holdout_times.end());
                            for (const auto& c : depthCameraSamples(job.state)) {
                                const auto adm = makeAdmissionCamera(c, holdout_pairs, holdout_times);
                                admission_cameras.push_back(adm);
                                auto& counts = admission_counts[c.lens_index];
                                ++counts[0];
                                counts[1] += adm.has_anchors && adm.has_image && (adm.gate_supply || adm.sibling_calibrated);
                                counts[2] += admitted.contains(c.id);
                                counts[3] += inferred_view_ids.contains(c.id);
                                counts[4] += accepted_view_ids.contains(c.id);
                                if (!adm.has_image)
                                    admission_inventory.push_back({{"keyframe", c.id}, {"lens", c.lens_index}, {"face", c.depth_view_index % 6}, {"reason", "missing_original_image"}});
                            }
                            {
                                std::lock_guard owner_lock(owner.mutex);
                                nlohmann::json counts = nlohmann::json::array();
                                for (const auto& [lens, row] : admission_counts)
                                    counts.push_back({{"lens", lens}, {"built", row[0]}, {"eligible", row[1]}, {"queued", row[2]}, {"inferred", row[3]}, {"accepted", row[4]}});
                                owner.depth_schedule_events.push_back({{"event", "admission_inventory"},
                                                                       {"map_version", job.state.map_version},
                                                                       {"source_timestamp", job.state.timestamp},
                                                                       {"by_lens", counts},
                                                                       {"skips", admission_inventory}});
                            }
                            for (const auto& link : job.state.observation_links)
                                admission_links.push_back({link.keyframe_a, link.keyframe_b,
                                                           link.origin == ObservationOrigin::Sequential,
                                                           link.origin == ObservationOrigin::Loop, link.empirical_weight});
                            NvtxRange admit_range("depth.admit");
                            const int admission_slots = leftover_drain ? int(kDepthDrainInferencesPerStep) : 2;
                            for (int slot = 0; slot < admission_slots; ++slot) {
                                const auto pick = rigSelectDepthAdmission(admission_cameras, admitted, admission_links,
                                                                          revisit_depth_pair[0], revisit_depth_pair[1], gap, last_admitted_time, rig_last_admitted_time,
                                                                          prefer_provenance_admission, job.state.depth_admission_keyframes);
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
                                std::lock_guard owner_lock(owner.mutex);
                                owner.depth_schedule_events.push_back({{"event", "view_admitted"}, {"at_ns", ns()}, {"keyframe", candidate->id}, {"lens", candidate->lens_index}, {"face", candidate->depth_view_index % 6}, {"source_timestamp", candidate->timestamp}, {"map_version", job.state.map_version}, {"reason", pick.reason}, {"updates_periodic_spacing", pick.updates_periodic_spacing}, {"active_selected_views", admitted_this_pop}, {"waiting_selected_views", 0}});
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
                        request.defer_fusion = false;
                        request.diagnostics_directory = diagnostics;
                        request.diagnostic_anchor_quality = diagnostic_anchor_quality;
                        request.depth_calibration = depth_calibration;
                        request.depth_view_gate = depth_view_gate;
                        if (owner.last_options.maximum_frames)
                            request.processed_capture_span = std::max(0.0, job.state.timestamp);
                        for (const auto& c : depthCameraSamples(job.state))
                            if (c.image_rgb.is_valid() && (!request.inference_view_ids || request.inference_view_ids->contains(c.id)))
                                request.images.push_back({c.id, c.image_rgb});
                        for (const auto& link : job.state.observation_links) {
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
                            } else
                                continue;
                            request.pair_provenance.push_back(pair);
                        }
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
                        if (diagnostic_delay_ms > 0 && !diagnostic_delay_injected && !job.drain &&
                            diag.fusion_rebuilt && job.state.loop_closures > 0) {
                            diagnostic_delay_injected = true;
                            const auto delayed_from = ns();
                            {
                                std::unique_lock lock(mutex);
                                condition.wait_for(lock, stop, std::chrono::milliseconds(diagnostic_delay_ms), [&] { return closing; });
                            }
                            std::lock_guard owner_lock(owner.mutex);
                            owner.depth_schedule_events.push_back({{"event", "diagnostic_result_delayed"},
                                                                   {"at_ns", ns()},
                                                                   {"started_ns", delayed_from},
                                                                   {"requested_ms", diagnostic_delay_ms},
                                                                   {"result_map_version", diag.map_version},
                                                                   {"current_map_version", owner.latest->map_version},
                                                                   {"loop_closures", job.state.loop_closures}});
                        }
                        owner.acceptDepth(std::move(job.state), diag, job.selected_time);
                        process_succeeded = true;
                    } catch (const std::exception& error) {
                        LOG_ERROR("Depth worker step failed: {}", error.what());
                        std::lock_guard owner_lock(owner.mutex);
                        owner.depth_failure = error.what();
                        auto updated = std::make_shared<Snapshot>(*owner.latest);
                        updated->depth_error = error.what();
                        ++updated->revision;
                        owner.latest = std::move(updated);
                    } catch (...) {
                        LOG_ERROR("Depth worker step failed with unknown exception");
                        std::lock_guard owner_lock(owner.mutex);
                        owner.depth_failure = "unknown depth worker failure";
                    }
                    {
                        std::lock_guard lock(mutex);
                        if (process_succeeded) {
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
            state.state = "Opening rig";
            state.message = "Loading both lenses and the fixed rig calibration";
            publish(state);
            RigTrackingPipeline pipeline(options, metadata, stop);
            std::unique_ptr<DepthWorker> depth;
            if (!options.no_dense && !options.depth_weights.empty() && options.progressive_depth) {
                state.depth_message = "Loading MoGe-3 for calibrated rig views";
                publish(state);
                depth = std::make_unique<DepthWorker>(*this, options, stop);
            }
            uint64_t submitted_bulk = UINT64_MAX;
            const auto epoch = Clock::now() - std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(options.start_timestamp));
            pipeline.setSourceEpoch(epoch);
            {
                std::lock_guard lock(mutex);
                source_epoch_ns.store(ns(epoch), std::memory_order_relaxed);
                if (paused.load(std::memory_order_relaxed))
                    pause_started_ns = ns();
            }
            state.startup_seconds = seconds(started);
            const size_t decode_queue_capacity = std::max<size_t>(1, options.pipeline_queue_capacity);
            const size_t feature_queue_capacity = decode_queue_capacity;
            std::mutex queue_mutex;
            std::condition_variable_any queue_condition;
            std::deque<PreparedRigFrame> decode_queue, feature_queue;
            std::atomic_bool finish_decode = false;
            bool decoded_all = false, extracted_all = false;
            std::exception_ptr pipeline_error;
            const bool overlap_features = options.feature_overlap;
            // Each FIFO holds pipeline_queue_capacity pairs. Worst-case in-flight
            // pairs are 2*capacity+1: capacity in each queue plus one pair in
            // the foreground, with the producer of a full queue idle. Capacity 1
            // is the historical three-pair bound.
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
                        waitWhilePaused(stop, applied_pause_ns, [&](uint64_t delta) { pipeline.shiftSourceEpoch(std::chrono::nanoseconds(delta)); }, &finish_decode);
                        if (finish_decode || stop.stop_requested())
                            break;
                        PreparedRigFrame prepared;
                        if (!pipeline.decodeNext(prepared))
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
                        if (overlap_features)
                            pipeline.extractFeatures(prepared);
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
                const bool publish_snapshot = pipeline.process(std::move(prepared), state, timing);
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
            const auto drain_begin = Clock::now();
            pipeline.finish(state, [&] { publish(state); });
            publish(state);
            if (!stop.stop_requested() && depth) {
                state.state = "Draining depth";
                publish(state);
                const auto depth_begin = Clock::now();
                depth->drain(state, options.final_drain_budget_seconds);
                state.state = "Tracking";
                state.final_depth_drain_seconds = seconds(depth_begin);
                publish(state);
            } else if (!stop.stop_requested() && !options.no_dense && !options.depth_weights.empty()) {
                const auto depth_begin = Clock::now();
                try {
                    addDepthDetail(state, options.depth_weights, stop, [&] { publish(state); }, options.depth_tokens);
                } catch (const std::exception& error) {
                    LOG_ERROR("Rig depth detail pass failed: {}", error.what());
                    state.depth_error = error.what();
                }
                state.final_depth_drain_seconds = seconds(depth_begin);
            }
            pipeline.writeDiagnostics(state);
            if (depth)
                depth->close();
            state.required_drain_seconds = seconds(drain_begin);
            {
                std::lock_guard lock(mutex);
                video_receipt = pipeline.diagnostics();
                paused = false;
            }
            state.message = stop.stop_requested() ? "Rig tracking stopped" : "Video finished";
        }
        void run(const Options& requested, const std::stop_token stop) {
            Options options = requested;
            set_thread_name("lfs-tracking");
            const auto started = Clock::now();
            Snapshot state;
            struct SessionGpuCacheReleaseGuard {
                ~SessionGpuCacheReleaseGuard() noexcept {
                    releaseSiftMatcherGpuCache();
                    releaseLearnedDepthRefineGpuCache();
                }
            } gpu_cache_release_guard;
            state.running = true;
            state.state = "Opening";
            state.message = "Opening video and camera metadata";
            publish(state);
            try {
                const auto metadata = readRecordingMetadata(options.video, options.camera_vendor, stop);
                if (metadata.report.at("video_tracks").size() == 2) {
                    runRig(options, metadata, state, stop, started);
                    releaseSiftMatcherGpuCache();
                    releaseLearnedDepthRefineGpuCache();
                    state.running = false;
                    publish(state);
                    return;
                }
                options.resolveDepthDefaults();
                if (options.diagnostic_single_lens >= 0)
                    throw std::invalid_argument("Single-lens rig ablation requires a two-track capture");
                VideoOptions video_options;
                video_options.decoder = options.decoder == "software" ? VideoDecoder::Software : options.decoder == "nvdec" ? VideoDecoder::NVDEC
                                                                                                                            : VideoDecoder::Auto;
                video_options.allow_cpu_fallback = options.decoder != "nvdec";
                video_options.color_matrix = options.color_matrix == "bt709" ? VideoColorMatrix::BT709 : options.color_matrix == "bt601" ? VideoColorMatrix::BT601
                                                                                                                                         : VideoColorMatrix::SoftwareDefault;
                video_options.causal_replay = options.realtime;
                video_options.sequence_fps = options.target_fps;
                Video video(options.video, options.processing_width, stop, video_options);
                if (options.start_timestamp > 0)
                    video.seek(options.start_timestamp);
                const auto calibration = loadCalibration(options.video, options.calibration, video.sourceWidth(), video.sourceHeight(), options.camera_vendor, stop);
                state.calibration_source = calibration.source;
                state.centered_principal_point = calibration.centered_principal_point;
                state.source_video_path = options.video;
                state.source_color_matrix = options.color_matrix;
                state.source_image_width = video.sourceWidth();
                state.source_image_height = video.sourceHeight();
                state.duration = video.duration();
                state.message = "Preparing GPU SIFT and place recognition";
                publish(state);
                Tracker tracker(calibration.scaled(video.width(), video.height()), options, stop);
                std::unique_ptr<DepthWorker> depth;
                if (!options.no_dense && !options.depth_weights.empty() && options.progressive_depth) {
                    state.depth_message = "Loading MoGe-3";
                    publish(state);
                    depth = std::make_unique<DepthWorker>(*this, options, stop);
                }
                if (!options.frame_export_directory.empty())
                    lfs::core::native_fs::create_directories(options.frame_export_directory);
                const auto epoch = Clock::now() - std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(options.start_timestamp));
                video.setSourceEpoch(epoch);
                {
                    std::lock_guard lock(mutex);
                    source_epoch_ns.store(ns(epoch), std::memory_order_relaxed);
                    if (paused.load(std::memory_order_relaxed))
                        pause_started_ns = ns();
                }
                state.startup_seconds = seconds(started);
                struct QueuedFrame {
                    VideoFrame frame;
                    std::shared_ptr<PreparedSlamFeatures> features;
                    uint64_t decoded_ns = 0, available_ns = 0, feature_started_ns = 0, features_ready_ns = 0;
                };
                const size_t pipeline_queue_capacity = std::max<size_t>(1, options.pipeline_queue_capacity);
                std::mutex queue_mutex;
                std::condition_variable_any queue_condition;
                std::deque<QueuedFrame> queue;
                bool decoded_all = false;
                std::atomic_bool finish_decode{false};
                std::exception_ptr decode_error;
                std::jthread decoder([&] {
                    try {
                        double next_timestamp = options.start_timestamp;
                        size_t selected_frames = 0;
                        uint64_t applied_pause_ns = 0;
                        for (;;) {
                            {
                                std::unique_lock lock(queue_mutex);
                                queue_condition.wait(lock, stop, [&] {
                                    return finish_decode.load(std::memory_order_seq_cst) || queue.size() < pipeline_queue_capacity;
                                });
                                if (finish_decode.load(std::memory_order_seq_cst) || stop.stop_requested())
                                    break;
                            }
                            waitWhilePaused(stop, applied_pause_ns, [&](uint64_t delta) { video.shiftSourceEpoch(std::chrono::nanoseconds(delta)); }, &finish_decode);
                            if (finish_decode.load(std::memory_order_seq_cst) || stop.stop_requested())
                                break;
                            QueuedFrame queued;
                            if (!video.next(queued.frame, next_timestamp))
                                break;
                            next_timestamp = queued.frame.timestamp + 1 / options.target_fps - 0.001;
                            queued.decoded_ns = ns();
                            queued.available_ns = source_epoch_ns.load(std::memory_order_relaxed) +
                                                  uint64_t(queued.frame.timestamp * 1e9);
                            if (options.feature_overlap) {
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
                    const auto began = Clock::now();
                    state.timestamp = frame.timestamp;
                    state.inliers = 0;
                    state.rmse = 0;
                    state.source_available_ns = queued.available_ns;
                    state.waiting_selected_frames = waiting;
                    state.peak_waiting_selected_frames = std::max(waiting, state.peak_waiting_selected_frames);
                    state.decoded_source_frames = frame.counters.decoded_frames;
                    state.hardware_frames = frame.counters.hardware_frames;
                    state.software_frames = frame.counters.cpu_frames;
                    state.hardware_decode = frame.counters.hardware_active;
                    state.decoder_fallback = frame.counters.cpu_fallback;
                    state.decode_ms = frame.decode_seconds * 1000;
                    state.conversion_ms = frame.convert_seconds * 1000;
                    arena.execute([&] { tracker.process(frame, state, queued.features); });
                    if (!options.frame_export_directory.empty())
                        core::save_image_u8(options.frame_export_directory / std::format("frame_{:06}.png", state.frames), frame.rgb.to(core::Device::CPU));
                    const bool encode_preview =
                        last_preview == Clock::time_point{} || seconds(last_preview) >= preview_publish_interval;
                    const auto preview_begin = Clock::now();
                    double preview_ms = 0;
                    if (encode_preview) {
                        const auto& preview = frame.preview_rgb.is_valid() ? frame.preview_rgb : frame.rgb;
                        state.preview = renderSideBySideMatchPreview(
                            preview, tracker.imagePoints(), tracker.matchPreviewInput(), state);
                        preview_ms = seconds(preview_begin) * 1000;
                        last_preview = Clock::now();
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
                    timing.decoded_source_frames = frame.counters.decoded_frames;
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
                    if (depth && state.bulk_revision != submitted_bulk) {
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
                const auto counters = video.diagnostics();
                {
                    std::lock_guard lock(mutex);
                    video_receipt = {{"hardware_requested", counters.hardware_requested}, {"hardware_active", counters.hardware_active}, {"cpu_fallback", counters.cpu_fallback}, {"source_is_p010", counters.source_is_p010}, {"source_full_range", counters.source_full_range}, {"declared_color_space", counters.declared_color_space_name}, {"declared_color_primaries", counters.declared_color_primaries_name}, {"declared_color_trc", counters.declared_color_trc_name}, {"declared_color_range", counters.declared_color_range_name}, {"declared_chroma_location", counters.declared_chroma_location_name}, {"selected_color_matrix", counters.selected_color_matrix_name}, {"selected_color_range", counters.selected_color_range_name}, {"selected_chroma_location", counters.selected_chroma_location_name}, {"chroma_location_from_frame", counters.chroma_location_from_frame}, {"chroma_location_unspecified", counters.chroma_location_unspecified}, {"chroma_location_legacy_forced", counters.chroma_location_legacy_forced}, {"decoded_frames", counters.decoded_frames}, {"converted_frames", counters.converted_frames}, {"hardware_frames", counters.hardware_frames}, {"cpu_frames", counters.cpu_frames}, {"decode_seconds", counters.decode_seconds}, {"convert_seconds", counters.convert_seconds}, {"preview_seconds", counters.preview_seconds}, {"causal_packets_seen", counters.causal_packets_seen}, {"causal_early_accesses", counters.causal_early_accesses}, {"causal_max_early_access_ns", counters.causal_max_early_access_ns}, {"causal_future_pts_packets", counters.causal_future_pts_packets}, {"causal_wait_seconds", counters.causal_wait_seconds}, {"metadata_packets", counters.metadata_packets}, {"metadata_samples", counters.metadata_samples}, {"metadata_future_batch_packets", counters.metadata_future_batch_packets}, {"metadata_future_batch_unverified", counters.metadata_future_batch_unverified}, {"causal_stream_probe_uncontrolled", counters.causal_stream_probe_uncontrolled}};
                }
                const auto drain_begin = Clock::now();
                tracker.finish(state, [&] { publish(state); });
                {
                    std::lock_guard lock(mutex);
                    for (const auto& receipt : tracker.loopClosureReceipts())
                        loop_closure_receipts.push_back({{"closure_serial", receipt.closure_serial}, {"applied", receipt.applied}, {"current_keyframe", receipt.current_keyframe_id}, {"candidate_keyframe", receipt.candidate_keyframe_id}, {"current_source_timestamp", receipt.current_timestamp}, {"candidate_source_timestamp", receipt.candidate_timestamp}, {"raw_matches", receipt.raw_matches}, {"optimized_inliers", receipt.optimized_inliers}, {"final_projection_matches", receipt.final_projection_matches}, {"candidate_to_current_scale", receipt.candidate_to_current_scale}, {"candidate_to_current_rotation_row_major", receipt.candidate_to_current_rotation}, {"candidate_to_current_translation", receipt.candidate_to_current_translation}});
                }
                state.optimization_drain_seconds = seconds(drain_begin);
                publish(state);
                if (!stop.stop_requested() && depth) {
                    state.state = "Draining depth";
                    publish(state);
                    const auto drain_begin = Clock::now();
                    depth->drain(state, options.final_drain_budget_seconds);
                    state.state = "Tracking";
                    state.final_depth_drain_seconds = seconds(drain_begin);
                    publish(state);
                } else if (!stop.stop_requested() && !options.no_dense && !options.depth_weights.empty()) {
                    state.state = "Adding depth";
                    const auto drain_begin = Clock::now();
                    try {
                        addDepthDetail(state, options.depth_weights, stop, [&] { publish(state); }, options.depth_tokens);
                    } catch (const std::exception& error) {
                        LOG_ERROR("Depth detail pass failed: {}", error.what());
                        state.depth_error = error.what();
                    }
                    state.final_depth_drain_seconds = seconds(drain_begin);
                    state.state = "Tracking";
                }
                if (depth)
                    depth->close();
                state.required_drain_seconds = seconds(drain_begin);
                state.message = stop.stop_requested() ? "Tracking stopped" : "Video finished";
                if (!state.frames && !stop.stop_requested())
                    state.message = "Video contains no decoded frames";
            } catch (const std::exception& error) {
                LOG_ERROR("SLAM tracking session failed: {}", error.what());
                if (!stop.stop_requested()) {
                    state.state = "Error";
                    state.error = error.what();
                    state.message = "Tracking could not continue";
                }
            }
            releaseSiftMatcherGpuCache();
            releaseLearnedDepthRefineGpuCache();
            state.running = false;
            {
                std::lock_guard lock(mutex);
                paused = false;
            }
            publish(state);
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
    Session::Session() : impl_(std::make_unique<Impl>()) {}
    Session::~Session() { stop(); }
    void Session::start(const Options& requested) {
        const bool explicit_learned = requested.depth_method == DepthMethod::Learned;
        Options options = requested;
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
        if (options.diagnostic_fusion_local_plane && options.diagnostic_fusion_directory.empty())
            throw std::invalid_argument("diagnostic_fusion_local_plane requires diagnostic_fusion_directory");
        if (options.diagnostic_capture_fusion_evidence &&
            (options.diagnostics_directory.empty() || !options.diagnostic_depth_outputs))
            throw std::invalid_argument("diagnostic_capture_fusion_evidence requires depth diagnostics");
        for (const auto& path : {options.diagnostic_loop_settings, options.diagnostic_admission_cohort})
            if (!path.empty() && !lfs::core::native_fs::is_regular_file(path))
                throw std::invalid_argument("Diagnostic input file does not exist: " + path.string());
        cameraVendorName(options.camera_vendor);
        depthMethodName(options.depth_method);
        if (explicit_learned && !options.no_dense && options.depth_weights.empty())
            throw std::invalid_argument("Learned depth requires MoGe weights");
        if (!std::isfinite(options.start_timestamp) || options.start_timestamp < 0)
            throw std::invalid_argument("Tracking start time must be finite and nonnegative");
        if (options.video.empty() ||
            (!lfs::core::native_fs::is_regular_file(options.video) && !lfs::core::native_fs::is_directory(options.video)))
            throw std::invalid_argument("Choose an existing video file or image sequence directory");
        if (options.processing_width < 640 || options.processing_width > 2560 || !std::isfinite(options.target_fps) || options.target_fps < 1 || options.target_fps > 60)
            throw std::invalid_argument("Tracking width must be 640-2560 and frame rate 1-60");
        if (options.rig_face_size < 256 || options.rig_face_size > 1536)
            throw std::invalid_argument("Rig depth face size must be between 256 and 1536");
        if (options.decoder != "auto" && options.decoder != "software" && options.decoder != "nvdec")
            throw std::invalid_argument("Unknown video decoder");
        if (options.color_matrix != "legacy" && options.color_matrix != "bt601" && options.color_matrix != "bt709")
            throw std::invalid_argument("Unknown color matrix");
        if (options.upright_learned_depth && (options.depth_method != DepthMethod::Learned ||
                                              !options.progressive_depth || !options.use_orientation))
            options.upright_learned_depth = false;
        if (!options.diagnostic_depth_outputs && options.diagnostic_depth_delay_ms)
            throw std::invalid_argument("Depth delay diagnostic requires depth diagnostic outputs");
        if (options.diagnostic_single_lens < -1 || options.diagnostic_single_lens > 1 ||
            (options.diagnostic_single_lens >= 0 && options.diagnostics_directory.empty()))
            throw std::invalid_argument("Single-lens ablation requires lens 0 or 1 and a diagnostics directory");
        if (options.diagnostic_depth_delay_ms < 0 || options.diagnostic_depth_delay_ms > 2000 ||
            (options.diagnostic_depth_delay_ms > 0 && options.diagnostics_directory.empty()))
            throw std::invalid_argument("Depth delay diagnostic requires a directory and a delay of 0-2000 ms");
        if (options.diagnostic_final_ba_iterations < 0 || options.diagnostic_final_ba_iterations > 10 ||
            options.diagnostic_final_ba_budget_ms < 1 || options.diagnostic_final_ba_budget_ms > 1500 ||
            (options.diagnostic_final_ba_iterations > 0 && options.diagnostics_directory.empty()))
            throw std::invalid_argument("Final BA diagnostic requires a directory, 0-10 iterations and a 1-1500 ms budget");
        if (!std::isfinite(options.final_sparse_ba_budget_seconds) || options.final_sparse_ba_budget_seconds < 0 ||
            options.final_sparse_ba_budget_seconds > 120)
            throw std::invalid_argument("Final sparse BA budget must be 0-120 seconds");
        if (!std::isfinite(options.sparse_publish_interval) || options.sparse_publish_interval < 0)
            throw std::invalid_argument("Sparse publish interval must be finite and nonnegative");
        applyTrackingSessionOptions(options);
        setClampRigSeam(options.clamp_rig_seam);
        if (snapshot()->running)
            throw std::runtime_error("Stop the current tracking session first");
        stop();
        {
            std::lock_guard lock(impl_->mutex);
            impl_->timings.clear();
            impl_->depth_result.reset();
            impl_->viewport_poses.clear();
            impl_->viewport_queue_overflows = 0;
            impl_->depth_events = nlohmann::json::array();
            impl_->depth_schedule_events = nlohmann::json::array();
            impl_->depth_updates = 0;
            impl_->learned_depth_refinement_attempts = 0;
            impl_->learned_depth_refinement_skipped = 0;
            impl_->stale_depth_results = 0;
            impl_->depth_pending = 0;
            impl_->final_drain_report = nullptr;
            impl_->final_drain_signal.store(0);
            impl_->final_drain_interrupt_ns.store(0);
            impl_->loop_closure_receipts = nlohmann::json::array();
            impl_->depth_dependency_version_matches = 0;
            impl_->depth_dependency_version_failures = 0;
            impl_->depth_failure.clear();
            impl_->last_completed_depth_map_version = 0;
            impl_->consumed_surface_revision = 0;
            impl_->consumed_surface_ns = 0;
            impl_->video_receipt = {};
            impl_->session_started_ns = ns();
            impl_->source_epoch_ns = 0;
            impl_->paused = false;
            impl_->pause_started_ns = 0;
            impl_->source_pause_total_ns = 0;
            impl_->source_pause_events = nlohmann::json::array();
            impl_->causal = options.realtime;
            impl_->diagnostic_directory = options.diagnostics_directory;
            impl_->on_update = options.on_update;
            impl_->last_options = options;
        }
        if (!options.diagnostics_directory.empty())
            lfs::core::native_fs::create_directories(options.diagnostics_directory);
        Snapshot opening;
        opening.running = true;
        opening.state = "Opening";
        impl_->publish(opening);
        impl_->worker = std::jthread([this, options](std::stop_token token) { impl_->run(options, token); });
    }
    void Session::pause(bool paused) {
        {
            std::lock_guard lock(impl_->mutex);
            if (!impl_->latest->running)
                return;
            if (impl_->paused.load(std::memory_order_seq_cst) == paused)
                return;
            const auto changed_ns = ns();
            if (paused)
                impl_->pause_started_ns = changed_ns;
            else if (impl_->pause_started_ns) {
                const auto duration = changed_ns - impl_->pause_started_ns;
                if (impl_->source_epoch_ns.load(std::memory_order_seq_cst))
                    impl_->source_pause_total_ns.fetch_add(duration, std::memory_order_seq_cst);
                impl_->source_pause_events.push_back({{"paused_ns", impl_->pause_started_ns}, {"resumed_ns", changed_ns}, {"duration_ns", duration}, {"source_schedule_active", impl_->source_epoch_ns.load(std::memory_order_seq_cst) != 0}});
                impl_->pause_started_ns = 0;
            }
            impl_->paused.store(paused, std::memory_order_seq_cst);
            auto updated = std::make_shared<Snapshot>(*impl_->latest);
            updated->paused = paused;
            ++updated->revision;
            impl_->latest = std::move(updated);
        }
        impl_->condition.notify_all();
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
        if (signal > 0 && impl_->final_drain_interrupt_ns.compare_exchange_strong(expected, ns()))
            impl_->final_drain_signal.store(signal);
        return impl_->latest->state == "Draining depth";
    }
    std::string Session::finalDrainReport() const {
        std::lock_guard lock(impl_->mutex);
        return impl_->final_drain_report.dump();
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
        for (auto it = impl_->depth_events.rbegin(); it != impl_->depth_events.rend(); ++it) {
            if ((*it).value("surface_revision", uint64_t(0)) != revision || !(*it).value("surface_changed", false))
                continue;
            if (!(*it).value("viewport_consumed_ns", uint64_t(0)))
                (*it)["viewport_consumed_ns"] = consumed;
            break;
        }
    }
    void Session::writeDiagnostics(const std::filesystem::path& path) const {
        nlohmann::json result, rows = nlohmann::json::array();
        {
            std::lock_guard lock(impl_->mutex);
            for (const auto& t : impl_->timings)
                rows.push_back({{"frame", t.frame}, {"source_timestamp", t.source_timestamp}, {"source_available_ns", t.source_available_ns}, {"decoded_ns", t.decoded_ns}, {"tracking_started_ns", t.tracking_started_ns}, {"feature_started_ns", t.feature_started_ns}, {"features_ready_ns", t.features_ready_ns}, {"feature_on_decode_worker", t.feature_on_decode_worker}, {"foreground_ms", t.foreground_ms}, {"pose_published_ns", t.pose_published_ns}, {"viewport_consumed_ns", t.viewport_consumed_ns}, {"viewport_publish_started_ns", t.viewport_publish_started_ns}, {"viewport_sparse_finished_ns", t.viewport_sparse_finished_ns}, {"viewport_surface_finished_ns", t.viewport_surface_finished_ns}, {"viewport_batch_size", t.viewport_batch_size}, {"waiting_selected_frames", t.waiting_selected_frames}, {"decoded_source_frames", t.decoded_source_frames}, {"decode_ms", t.decode_ms}, {"conversion_ms", t.conversion_ms}, {"video_preview_ms", t.video_preview_ms}, {"feature_ms", t.feature_ms}, {"cross_lens_match_ms", t.cross_lens_match_ms}, {"tracking_ms", t.tracking_ms}, {"map_lock_wait_ms", t.map_lock_wait_ms}, {"track_lock_hold_ms", t.track_lock_hold_ms}, {"motion_track_ms", t.motion_track_ms}, {"inertial_recovery_ms", t.inertial_recovery_ms}, {"relocalization_ms", t.relocalization_ms}, {"inertial_recovery_interval", t.inertial_recovery_interval}, {"inertial_recovery_attempted", t.inertial_recovery_attempted}, {"inertial_recovery_succeeded", t.inertial_recovery_succeeded}, {"relocalization_candidates", t.relocalization_candidates}, {"bow_track_ms", t.bow_track_ms}, {"robust_track_ms", t.robust_track_ms}, {"local_map_search_ms", t.local_map_search_ms}, {"pose_optimize_ms", t.pose_optimize_ms}, {"update_last_frame_ms", t.update_last_frame_ms}, {"backend_inliers", t.backend_inliers}, {"local_landmarks_considered", t.local_landmarks_considered}, {"bounded_visible_landmarks", t.bounded_visible_landmarks}, {"full_visible_landmarks", t.full_visible_landmarks}, {"bounded_support_ratio", t.bounded_support_ratio}, {"bounded_spatial_ratio", t.bounded_spatial_ratio}, {"bounded_association_used", t.bounded_association_used}, {"association_fell_back", t.association_fell_back}, {"publish_ms", t.publish_ms}, {"jpeg_ms", t.jpeg_ms}, {"preview_ms", t.preview_ms}, {"processing_ms", t.processing_ms}, {"rig_snapshot_ms", t.rig_snapshot_ms}, {"rig_map_lock_wait_ms", t.rig_map_lock_wait_ms}, {"rig_covisibility_ms", t.rig_covisibility_ms}, {"rig_provenance_ms", t.rig_provenance_ms}, {"rig_jpeg_stats_ms", t.rig_jpeg_stats_ms}, {"snapshot_copy_ms", t.snapshot_copy_ms}, {"session_lock_wait_ms", t.session_lock_wait_ms}, {"rig_pose_publication_ms", t.rig_pose_publication_ms}, {"rig_anchor_refresh_ms", t.rig_anchor_refresh_ms}, {"rig_point_publication_ms", t.rig_point_publication_ms}, {"rig_sparse_publication_ms", t.rig_sparse_publication_ms}, {"rig_image_preparation_ms", t.rig_image_preparation_ms}, {"rig_view_publication_ms", t.rig_view_publication_ms}, {"features", t.features}, {"inliers", t.inliers}, {"tracked", t.tracked}, {"hardware", t.hardware}, {"map_version", t.map_version}});
            result = {{"session_started_ns", impl_->session_started_ns}, {"source_epoch_ns", impl_->source_epoch_ns.load(std::memory_order_relaxed)}, {"source_pause_total_ns", impl_->source_pause_total_ns.load(std::memory_order_relaxed)}, {"source_pause_events", impl_->source_pause_events}, {"causal_replay", impl_->causal}, {"frames", std::move(rows)}, {"video", impl_->video_receipt}, {"loop_closure_receipts", impl_->loop_closure_receipts}, {"depth_events", impl_->depth_events}, {"depth_schedule_events", impl_->depth_schedule_events}, {"depth_updates", impl_->depth_updates}, {"stale_depth_results", impl_->stale_depth_results}, {"depth_dependency_version_matches", impl_->depth_dependency_version_matches}, {"depth_dependency_version_failures", impl_->depth_dependency_version_failures}, {"viewport_queue_overflows", impl_->viewport_queue_overflows}, {"clock", "steady_clock nanoseconds; source availability is independent of decoding and processing"}, {"processing_definition", "feature-worker (extract plus overlapped cross-lens SIFT match) plus foreground service time per frame when features overlap; overlapping work on different frames is not additive wall time"}, {"viewport_definition", "GUI scene publisher consumed the live camera transform; zero means unconsumed/coalesced"}};
            const size_t pipeline_queue_capacity = std::max<size_t>(1, impl_->last_options.pipeline_queue_capacity);
            nlohmann::json live_loop = {
                {"decoder_queue_capacity", pipeline_queue_capacity},
                {"feature_queue_capacity", pipeline_queue_capacity},
                {"pipeline_queue_capacity", pipeline_queue_capacity},
                {"viewport_pose_queue_capacity", 2},
                {"tracker_waits_on_viewport", false},
                {"waiting_selected_policy", "decode queue plus feature queue, each bounded by pipeline_queue_capacity, waiting_selected_frames is the sum across both queues including the pair about to process, source order, no selected-pair drops"},
                {"feature_ms_definition", "extract total_seconds plus overlapped cross-lens SIFT match; match is not in tracking_ms when the feature worker ran it"},
                {"tracking_ms_definition", "Tracker::process wall time; overlapped cross-lens SIFT match is excluded because it already ran on the feature worker"},
                {"features_ready_ns_definition", "end of extract plus overlapped cross-lens SIFT match on the feature worker; extract only when the feature stage did not run"},
                {"causal_replay", impl_->causal},
                {"no_dense", impl_->last_options.no_dense},
                {"rig_display_interval_s", impl_->last_options.rig_display_interval_s},
                {"connected_rig_revisits", impl_->last_options.connected_rig_revisits},
                {"inertial_initialization_reoptimization", impl_->last_options.inertial_initialization_reoptimization},
                {"sparse_publish_interval", impl_->last_options.sparse_publish_interval},
                {"save_camera_images", impl_->last_options.save_camera_images},
                {"camera_image_directory", impl_->last_options.camera_image_directory.string()},
                {"live_depth_inventory", liveDepthInventoryEnabled(impl_->last_options)},
                {"preview_ring", impl_->last_options.no_dense ? 8 : 0},
                {"viewport_queue_overflows", impl_->viewport_queue_overflows},
                {"frames", impl_->timings.size()},
            };
            if (!impl_->timings.empty()) {
                double jpeg = 0, preview = 0, publish = 0, decode = 0, feature = 0, tracking = 0, processing = 0,
                       image_prep = 0;
                size_t wait_peak = 0, jpeg_frames = 0;
                for (const auto& t : impl_->timings) {
                    jpeg += t.jpeg_ms;
                    preview += t.preview_ms;
                    publish += t.publish_ms;
                    decode += t.decode_ms;
                    feature += t.feature_ms;
                    tracking += t.tracking_ms;
                    processing += t.processing_ms;
                    image_prep += t.rig_image_preparation_ms;
                    wait_peak = std::max(wait_peak, t.waiting_selected_frames);
                    if (t.jpeg_ms > 0)
                        ++jpeg_frames;
                }
                const double n = double(impl_->timings.size());
                live_loop["jpeg_ms_mean"] = jpeg / n;
                live_loop["jpeg_ms_sum"] = jpeg;
                live_loop["frames_with_jpeg"] = jpeg_frames;
                if (impl_->latest) {
                    live_loop["jpeg_encode_ms_median"] = impl_->latest->jpeg_ms_median;
                    live_loop["jpeg_encode_ms_mean"] = impl_->latest->jpeg_ms_mean;
                    live_loop["jpeg_encode_ms_p95"] = impl_->latest->jpeg_ms_p95;
                    live_loop["jpeg_encodes"] = impl_->latest->jpeg_encodes;
                }
                live_loop["preview_ms_mean"] = preview / n;
                live_loop["publish_ms_mean"] = publish / n;
                live_loop["decode_ms_mean"] = decode / n;
                live_loop["feature_ms_mean"] = feature / n;
                live_loop["tracking_ms_mean"] = tracking / n;
                live_loop["processing_ms_mean"] = processing / n;
                live_loop["rig_image_preparation_ms_mean"] = image_prep / n;
                live_loop["waiting_selected_frames_peak"] = wait_peak;
            }
            if (impl_->latest) {
                live_loop["camera_images_written"] = impl_->latest->camera_images_written;
                live_loop["preview_ring_retained"] = impl_->latest->preview_ring_retained;
                live_loop["depth_views_refreshed"] = impl_->latest->depth_views_refreshed;
                live_loop["peak_waiting_selected_frames"] = impl_->latest->peak_waiting_selected_frames;
            }
            result["live_loop"] = std::move(live_loop);
        }
        if (!path.parent_path().empty())
            lfs::core::native_fs::create_directories(path.parent_path());
        std::ofstream output(lfs::core::native_fs::native_path(path));
        output << result.dump(2) << '\n';
        if (!output)
            throw std::runtime_error("Cannot write SLAM timing diagnostics");
    }
    void Session::exportColmap(const std::filesystem::path& output_dir, size_t max_points) const {
        const auto state = snapshot();
        if (!state)
            throw std::runtime_error("No SLAM snapshot available to export");
        exportColmapDataset(*state, output_dir, max_points);
    }
} // namespace lfs::slam
