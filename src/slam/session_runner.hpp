/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "calibration.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <slam/session.hpp>
#include <stop_token>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lfs::slam {
    // The state behind Session that every build shares. run() is the tracking worker:
    // session.cpp implements it with CUDA, slam_gpu_unsupported.cpp without.
    struct SessionRunner {
        using Clock = std::chrono::steady_clock;
        static uint64_t ns(Clock::time_point time = Clock::now()) {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
        }
        static double seconds(Clock::time_point begin) {
            return std::chrono::duration<double>(Clock::now() - begin).count();
        }

        SessionRunner() = default;
        virtual ~SessionRunner() = default;
        SessionRunner(const SessionRunner&) = delete;
        SessionRunner& operator=(const SessionRunner&) = delete;

        virtual void run(const Options& requested, const std::optional<MultiCameraRigOptions>& multi_rig,
                         const std::filesystem::path& configured_camera_directory, std::stop_token stop) = 0;

        mutable std::mutex mutex;
        std::condition_variable_any condition;
        std::jthread worker;
        std::atomic<bool> paused{false};
        std::atomic<int> followed_submap_index{-1};
        std::atomic<uint64_t> follow_change_seq{0};
        std::mutex follow_handler_mutex;
        std::function<void(int)> completed_follow_handler;
        std::shared_ptr<const Snapshot> latest = std::make_shared<Snapshot>();
        std::shared_ptr<const Snapshot> depth_result;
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
        std::filesystem::path owned_temp_staging_dir;
        mutable std::mutex sharpness_cache_mutex;
        mutable std::unordered_map<uint32_t, float> sharpness_cache;
        mutable std::mutex sharpness_compute_mutex;
        mutable std::mutex sharpness_progress_mutex;
        mutable std::vector<const DatasetExportProgress*> sharpness_progress_waiters;

        struct SharpnessProgressGuard {
            const SessionRunner* impl = nullptr;
            const DatasetExportProgress* cb = nullptr;
            SharpnessProgressGuard(const SessionRunner* i, const DatasetExportProgress* c) : impl(i), cb(c) {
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

        void broadcastSharpnessProgress(DatasetExportPhase phase, size_t done, size_t total) const;

        std::pair<DatasetFrameProposal, std::unordered_map<uint32_t, float>> runCachedProposal(
            const Snapshot& state,
            const DatasetFrameSelectionOptions& options,
            const DatasetExportProgress& progress = {}) const;
        std::function<void()> on_update;
        Options last_options;
        Clock::time_point last_preview{};
        static constexpr double preview_publish_interval = 0.016;

        void cleanupOwnedTempStagingDir() noexcept;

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
        void waitWhilePaused(std::stop_token stop);

        void mergeDepth(Snapshot& snapshot);
        std::function<void()> publishNoNotify(Snapshot& snapshot, FrameTiming* timing = nullptr);
        void publish(Snapshot& snapshot, FrameTiming* timing = nullptr);
        void recordTiming(FrameTiming timing);
        // Publishes the end of a run, as stopped when it neither completed nor failed.
        void finish(Snapshot& state, std::stop_token stop);
    };

    [[nodiscard]] std::unique_ptr<SessionRunner> makeSessionRunner();
} // namespace lfs::slam
