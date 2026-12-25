/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "io/loader.hpp"
#include "sequencer/sequencer_controller.hpp"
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
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lfs::vis {
    class SceneManager;
    class RenderingManager;
    class SequencerFrameIntegrityTest;
    class SequencerFrameDemandTest;
    class SequencerFrameDemandTest_PropagatesPlaybackStreamAndPreviewDemand_Test;
    class SequencerFrameDemandTest_ReportsFrameFailureUntilSuccessfulRetry_Test;
    class SequencerFrameDemandTest_DuplicateNumberedSourceKeepsFramesAndHistoryIndependent_Test;
    class SequencerFrameDemandTest_ExportUsesExactFrameAndRestoresPlayback_Test;

    // Owns streaming, residency and presentation for the active PLY source.
    // The viewer thread supplies time requests and publishes decoded frames to the scene.
    class PlySequencePlayer {
    public:
        ~PlySequencePlayer();

        void start(std::vector<std::filesystem::path> paths, lfs::io::SplatTensorAllocator allocator,
                   bool loop, bool exporting);
        void stop();
        void restorePrimary(const PlySequenceClip& clip, SceneManager& scene, bool loop);
        bool appendSource(PlySequenceClip clip, lfs::io::SplatTensorAllocator allocator,
                          const core::Scene* restored_scene = nullptr);
        void removeAppendedSource(const core::Uuid& uuid);
        [[nodiscard]] bool hasAppendedSources() const { return !sources_.empty(); }
        [[nodiscard]] std::shared_ptr<const core::Uuid> retainAppendedSource(const core::Uuid& uuid);
        [[nodiscard]] std::vector<const PlySequenceClip*> appendedClips() const;
        [[nodiscard]] const PlySequenceClip* appendedClip(const core::Uuid& uuid) const;
        [[nodiscard]] std::optional<size_t> appendedDisplayedFrame(const core::Uuid& uuid) const;
        [[nodiscard]] size_t appendedRequestedFrame(const core::Uuid& uuid) const;
        void retryFailedFrame(const core::Uuid& uuid, size_t frame);
        struct SourceRequest {
            std::optional<size_t> frame;
            bool playing = false;
            bool loop = false;
            bool reverse = false;
        };
        void tickSources(SceneManager& scene, RenderingManager* rendering, bool hydration_pending,
                         const std::function<SourceRequest(const PlySequenceClip&)>& request);
        void requestWindow(size_t frame_index, size_t frame_count, bool loop, bool exporting, bool playing);
        [[nodiscard]] bool hasWork() const;
        void setReversePlayback(bool reverse) { target_reverse_.store(reverse, std::memory_order_release); }
        void drain(SceneManager& scene_manager, const PlySequenceClip& sequence, std::optional<size_t> requested_frame,
                   bool loop, RenderingManager* rendering);
        bool evict(SceneManager& scene_manager, const PlySequenceClip& sequence, size_t keep_frame,
                   const core::Scene::PerNodeSelectionSlices& selection, bool loop,
                   std::optional<size_t> protected_fallback = std::nullopt);
        void present(SceneManager& scene_manager, const PlySequenceClip& sequence, std::optional<size_t> requested_frame,
                     bool playing, bool loop, bool exporting, RenderingManager* rendering);
        [[nodiscard]] std::optional<size_t> displayedFrame() const { return displayed_frame_; }
        void clearDisplayedFrame() { displayed_frame_.reset(); }

        enum class PlyStreamFrameState : uint8_t {
            Empty,
            Queued,
            Loading,
            Resident,
            Failed
        };

        struct PlyStreamResult {
            uint64_t generation = 0;
            size_t frame_index = 0;
            std::unique_ptr<lfs::core::SplatData> model;
            std::string error;
            double load_ms = 0.0;
            bool cache_hit = false;
            bool cache_miss = false;
            bool cache_written = false;
            bool cache_write_failed = false;
            bool cancelled = false;
        };

        struct Stats {
            size_t resident = 0;
            size_t max_slots = 0;
            size_t queued = 0;
            size_t failed = 0;
            bool requested_frame_failed = false;
            bool inflight = false;
            double last_load_ms = 0.0;
            size_t misses = 0;
            size_t fallbacks = 0;
            size_t evictions = 0;
            size_t stale_drops = 0;
            size_t cache_hits = 0;
            size_t cache_misses = 0;
            size_t cache_writes = 0;
            size_t cache_write_failures = 0;
        };

        static constexpr size_t MAX_STREAM_RESIDENT_FRAMES = 64;

        void requestFrame(size_t frame_index, bool priority, bool exporting, bool retry_failed = true);
        [[nodiscard]] bool isFailed(size_t frame) const;
        [[nodiscard]] Stats stats(std::optional<size_t> requested) const;
        [[nodiscard]] std::optional<size_t> selectDisplayFrame(size_t requested, size_t frame_count,
                                                               bool playing, bool loop) const;

    private:
        friend class SequencerFrameIntegrityTest;
        friend class SequencerFrameDemandTest;
        friend class SequencerFrameDemandTest_PropagatesPlaybackStreamAndPreviewDemand_Test;
        friend class SequencerFrameDemandTest_ReportsFrameFailureUntilSuccessfulRetry_Test;
        friend class SequencerFrameDemandTest_DuplicateNumberedSourceKeepsFramesAndHistoryIndependent_Test;
        friend class SequencerFrameDemandTest_ExportUsesExactFrameAndRestoresPlayback_Test;

        [[nodiscard]] std::deque<PlyStreamResult> takeCompletions();
        [[nodiscard]] uint64_t generation() const;
        [[nodiscard]] static size_t frameDistance(size_t lhs, size_t rhs, size_t frame_count, bool loop);
        [[nodiscard]] bool isFrameInWindow(size_t frame_index, size_t center_frame,
                                           size_t frame_count, bool loop) const;
        [[nodiscard]] std::pair<size_t, size_t> prefetchWindow(size_t limit) const;
        void markFailed(size_t frame, std::optional<double> load_ms = std::nullopt);
        void markCancelled(const PlyStreamResult& result);
        void adoptRestoredFrame(size_t frame);
        bool reconcileHistoryResidency(const core::Scene& scene, const PlySequenceClip& sequence);
        void markResident(const PlyStreamResult& result);
        void markEvicted(size_t frame);
        void recordDisplay(size_t requested, std::optional<size_t> displayed);

        void pruneRequests(size_t frame_index, size_t frame_count, bool loop);
        class DecodeScheduler;
        void decodeOne(lfs::io::Loader& loader);
        void scheduleDecode();
        void startStream(std::vector<std::filesystem::path> paths, lfs::io::SplatTensorAllocator allocator,
                         bool loop, bool exporting, const core::Scene* restored_scene = nullptr,
                         const PlySequenceClip* restored_clip = nullptr);
        void stopStream();
        [[nodiscard]] size_t residentFrameLimit() const;
        void ensureSchedulerAndBudget();
        void updateBudgetShares();
        void setFrameState(size_t frame, PlyStreamFrameState state);

        static constexpr size_t STREAM_PREFETCH_AHEAD = 48;
        static constexpr size_t STREAM_PREFETCH_BEHIND = 12;
        static constexpr size_t FALLBACK_RESIDENT_BYTES = 512ULL * 1024 * 1024;

        mutable std::mutex mutex_;
        std::shared_ptr<DecodeScheduler> scheduler_;
        std::atomic<bool> stopping_{false};
        std::atomic<uint64_t> generation_{0};
        std::atomic<size_t> target_frame_{0};
        std::atomic<bool> target_loop_{false};
        std::atomic<bool> target_playing_{false};
        std::atomic<bool> target_reverse_{false};
        std::atomic<size_t> resident_frame_limit_{MAX_STREAM_RESIDENT_FRAMES};
        std::atomic<size_t> resident_byte_budget_{FALLBACK_RESIDENT_BYTES};
        std::atomic<size_t> largest_frame_bytes_{0};
        size_t total_resident_budget_ = FALLBACK_RESIDENT_BYTES;
        struct Source {
            PlySequenceClip clip;
            std::unique_ptr<PlySequencePlayer> stream;
            std::optional<lfs::io::SplatTensorAllocator> deferred_allocator;
            bool detached = false;
            std::weak_ptr<const core::Uuid> history_owner;
        };
        void startAppendedSource(Source& source, lfs::io::SplatTensorAllocator allocator,
                                 const core::Scene* restored_scene);
        std::unordered_map<core::Uuid, Source> sources_;
        std::vector<size_t> resident_frames_;
        std::optional<uint64_t> residency_history_generation_;
        std::optional<size_t> displayed_frame_;
        std::vector<std::filesystem::path> paths_;
        lfs::io::SplatTensorAllocator allocator_;
        std::vector<PlyStreamFrameState> frame_states_;
        // Retain failures while retries are queued or loading; successful loads clear them.
        std::unordered_set<size_t> failed_frames_;
        std::deque<size_t> requests_;
        std::deque<PlyStreamResult> completions_;
        bool inflight_ = false;
        bool synced_mip_filter_ = false;
        double last_load_ms_ = 0.0;
        size_t failed_count_ = 0;
        size_t miss_count_ = 0;
        size_t fallback_count_ = 0;
        size_t eviction_count_ = 0;
        size_t stale_request_drop_count_ = 0;
        size_t cache_hit_count_ = 0;
        size_t cache_miss_count_ = 0;
        size_t cache_write_count_ = 0;
        size_t cache_write_fail_count_ = 0;
    };
} // namespace lfs::vis
