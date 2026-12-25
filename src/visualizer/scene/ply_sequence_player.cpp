/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "scene/ply_sequence_player.hpp"
#include "core/environment.hpp"
#include "core/guarded_task.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/sh_value_quant.hpp"
#include "core/splat_data.hpp"
#include "core/tensor_backend.hpp"
#include "operation/undo_history.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "scene/viewer_splat_quantize.hpp"
#include "selection/selection_service.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <format>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>

namespace lfs::vis {

    namespace {
        constexpr uint32_t PLY_SEQUENCE_CACHE_MAGIC = 0x4C465351; // "LFSQ"
        constexpr uint32_t PLY_SEQUENCE_CACHE_VERSION = 2;
        constexpr uint64_t PLY_SEQUENCE_CACHE_FLAG_ANTIALIASED = 1ull << 0;

        struct PlySequenceCacheHeader {
            uint32_t magic = PLY_SEQUENCE_CACHE_MAGIC;
            uint32_t version = PLY_SEQUENCE_CACHE_VERSION;
            uint64_t source_size = 0;
            int64_t source_mtime_ns = 0;
            uint64_t source_key = 0;
            uint64_t flags = 0;
        };

        [[nodiscard]] uint64_t fnv1a64(std::string_view text) {
            uint64_t hash = 14695981039346656037ull;
            for (const unsigned char c : text) {
                hash ^= static_cast<uint64_t>(c);
                hash *= 1099511628211ull;
            }
            return hash;
        }

        [[nodiscard]] int64_t fileTimeNs(const std::filesystem::path& path) {
            std::error_code ec;
            const auto write_time = lfs::core::native_fs::last_write_time(path, ec);
            if (ec)
                return 0;
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                       write_time.time_since_epoch())
                .count();
        }

        [[nodiscard]] std::filesystem::path stableAbsolutePath(const std::filesystem::path& path) {
            std::error_code ec;
            auto absolute = lfs::core::native_fs::weakly_canonical(path, ec);
            if (!ec && !absolute.empty())
                return absolute;
            absolute = std::filesystem::absolute(path, ec);
            return ec ? path : absolute;
        }

        [[nodiscard]] std::filesystem::path plySequenceCacheRoot() {
#ifdef _WIN32
            if (const auto local_app_data = lfs::core::environment::value("LOCALAPPDATA")) {
                return lfs::core::utf8_to_path(*local_app_data) / "LichtFeld" / "ply_sequence_cache";
            }
            if (const auto temp = lfs::core::environment::value("TEMP")) {
                return lfs::core::utf8_to_path(*temp) / "LichtFeld" / "ply_sequence_cache";
            }
            return std::filesystem::path("C:/Temp/LichtFeld/ply_sequence_cache");
#else
            if (const auto xdg_cache = lfs::core::environment::value("XDG_CACHE_HOME")) {
                return lfs::core::utf8_to_path(*xdg_cache) / "lichtfeld" / "ply_sequence_cache";
            }
            if (const auto home = lfs::core::environment::value("HOME")) {
                return lfs::core::utf8_to_path(*home) / ".cache" / "lichtfeld" / "ply_sequence_cache";
            }
            return lfs::core::native_fs::temp_directory_path() / "lichtfeld" / "ply_sequence_cache";
#endif
        }

        [[nodiscard]] std::optional<PlySequenceCacheHeader> makePlySequenceCacheHeader(
            const std::filesystem::path& source_path) {
            std::error_code ec;
            const uint64_t source_size = lfs::core::native_fs::file_size(source_path, ec);
            if (ec)
                return std::nullopt;

            const auto absolute = stableAbsolutePath(source_path);
            const int64_t source_mtime_ns = fileTimeNs(source_path);
            const std::string key_text = std::format("{}|{}|{}",
                                                     lfs::core::path_to_utf8(absolute),
                                                     source_size,
                                                     source_mtime_ns);
            return PlySequenceCacheHeader{
                .magic = PLY_SEQUENCE_CACHE_MAGIC,
                .version = PLY_SEQUENCE_CACHE_VERSION,
                .source_size = source_size,
                .source_mtime_ns = source_mtime_ns,
                .source_key = fnv1a64(key_text)};
        }

        // Decoded frames may take an eighth of the memory that is free on the graphics card.
        [[nodiscard]] size_t residentBudget(const size_t fallback_bytes) {
            const auto memory = core::gpu_backend_memory_info(core::default_gpu_backend());
            return memory.total_bytes > 0 ? memory.free_bytes / 8 : fallback_bytes;
        }

        [[nodiscard]] std::filesystem::path plySequenceCachePath(
            const PlySequenceCacheHeader& header) {
            return plySequenceCacheRoot() / std::format("{:016x}.lfs_splat", header.source_key);
        }

        [[nodiscard]] bool cacheHeaderMatches(const PlySequenceCacheHeader& actual,
                                              const PlySequenceCacheHeader& expected) {
            return actual.magic == PLY_SEQUENCE_CACHE_MAGIC &&
                   actual.version == PLY_SEQUENCE_CACHE_VERSION &&
                   actual.source_size == expected.source_size &&
                   actual.source_mtime_ns == expected.source_mtime_ns &&
                   actual.source_key == expected.source_key;
        }

        [[nodiscard]] std::unique_ptr<lfs::core::SplatData> loadPlySequenceCache(
            const std::filesystem::path& source_path,
            const lfs::io::SplatTensorAllocator& allocator,
            std::string& error) {
            const auto expected_header = makePlySequenceCacheHeader(source_path);
            if (!expected_header) {
                error = "source metadata unavailable";
                return nullptr;
            }

            const auto cache_path = plySequenceCachePath(*expected_header);
            std::ifstream file;
            if (!lfs::core::open_file_for_read(cache_path, std::ios::binary, file)) {
                error = "cache miss";
                return nullptr;
            }

            PlySequenceCacheHeader actual_header{};
            file.read(reinterpret_cast<char*>(&actual_header), sizeof(actual_header));
            if (!file || !cacheHeaderMatches(actual_header, *expected_header)) {
                error = "stale cache";
                std::error_code ec;
                lfs::core::native_fs::remove(cache_path, ec);
                return nullptr;
            }

            try {
                auto model = std::make_unique<lfs::core::SplatData>();
                model->deserialize(file, allocator);
                if (!file) {
                    error = "truncated cache";
                    std::error_code ec;
                    lfs::core::native_fs::remove(cache_path, ec);
                    return nullptr;
                }
                model->set_antialiased((actual_header.flags & PLY_SEQUENCE_CACHE_FLAG_ANTIALIASED) != 0);
                return model;
            } catch (const std::exception&) {
                error = lfs::core::detail::normalize_current_exception({
                                                                           .name = "ply-sequence.cache-read",
                                                                           .domain = lfs::ErrorDomain::IO,
                                                                           .operation_id = lfs::OperationId::generate(),
                                                                           .site = LFS_SOURCE_SITE_CURRENT(),
                                                                       })
                            .detail();
                std::error_code ec;
                lfs::core::native_fs::remove(cache_path, ec);
                return nullptr;
            }
        }

        [[nodiscard]] bool writePlySequenceCache(const std::filesystem::path& source_path,
                                                 const lfs::core::SplatData& model,
                                                 std::string& error) {
            auto header = makePlySequenceCacheHeader(source_path);
            if (!header) {
                error = "source metadata unavailable";
                return false;
            }
            if (model.is_antialiased()) {
                header->flags |= PLY_SEQUENCE_CACHE_FLAG_ANTIALIASED;
            }

            const auto cache_path = plySequenceCachePath(*header);
            std::error_code ec;
            lfs::core::native_fs::create_directories(cache_path.parent_path(), ec);
            if (ec) {
                error = ec.message();
                return false;
            }

            auto tmp_path = cache_path;
            tmp_path += ".tmp";
            std::ofstream file;
            if (!lfs::core::open_file_for_write(tmp_path,
                                                std::ios::binary | std::ios::trunc,
                                                file)) {
                error = "open failed";
                return false;
            }

            try {
                file.write(reinterpret_cast<const char*>(&*header), sizeof(*header));
                model.serialize(file);
            } catch (const std::exception&) {
                error = lfs::core::detail::normalize_current_exception({
                                                                           .name = "ply-sequence.cache-write",
                                                                           .domain = lfs::ErrorDomain::IO,
                                                                           .operation_id = lfs::OperationId::generate(),
                                                                           .site = LFS_SOURCE_SITE_CURRENT(),
                                                                       })
                            .detail();
                lfs::core::native_fs::remove(tmp_path, ec);
                return false;
            }
            file.close();
            if (!file) {
                error = "write failed";
                lfs::core::native_fs::remove(tmp_path, ec);
                return false;
            }

            lfs::core::native_fs::remove(cache_path, ec);
            ec.clear();
            lfs::core::native_fs::rename(tmp_path, cache_path, ec);
            if (ec) {
                error = ec.message();
                lfs::core::native_fs::remove(tmp_path, ec);
                return false;
            }
            return true;
        }

    } // namespace

    class PlySequencePlayer::DecodeScheduler {
    public:
        DecodeScheduler() : worker_([this] { run(); }) {}

        ~DecodeScheduler() {
            {
                std::lock_guard lock(mutex_);
                stopping_ = true;
            }
            condition_.notify_one();
            worker_.join();
        }

        void schedule(PlySequencePlayer& source) {
            std::lock_guard lock(mutex_);
            if (std::find(ready_.begin(), ready_.end(), &source) == ready_.end()) {
                ready_.push_back(&source);
                condition_.notify_one();
            }
        }

        void retire(const PlySequencePlayer& source) {
            std::unique_lock lock(mutex_);
            std::erase(ready_, &source);
            condition_.wait(lock, [&] { return active_ != &source; });
        }

    private:
        void run() {
            auto loader = lfs::io::Loader::create();
            std::unique_lock lock(mutex_);
            for (;;) {
                condition_.wait(lock, [this] { return stopping_ || !ready_.empty(); });
                if (stopping_)
                    return;

                active_ = ready_.front();
                ready_.pop_front();
                auto* const source = active_;
                lock.unlock();
                source->decodeOne(*loader);
                lock.lock();
                active_ = nullptr;
                condition_.notify_all();
            }
        }

        std::mutex mutex_;
        std::condition_variable condition_;
        std::deque<PlySequencePlayer*> ready_;
        PlySequencePlayer* active_ = nullptr;
        bool stopping_ = false;
        std::thread worker_;
    };

    PlySequencePlayer::~PlySequencePlayer() {
        stop();
    }

    void PlySequencePlayer::scheduleDecode() {
        if (scheduler_ && !requests_.empty() && completions_.empty())
            scheduler_->schedule(*this);
    }

    bool PlySequencePlayer::hasWork() const {
        if (std::any_of(sources_.begin(), sources_.end(), [](const auto& source) {
                return source.second.detached ? source.second.history_owner.expired()
                                              : source.second.stream->hasWork();
            }))
            return true;
        std::lock_guard lock(mutex_);
        return inflight_ ||
               !requests_.empty() ||
               !completions_.empty();
    }

    size_t PlySequencePlayer::frameDistance(const size_t lhs,
                                            const size_t rhs,
                                            const size_t frame_count, const bool loop) {
        if (frame_count == 0)
            return 0;

        const size_t direct = lhs > rhs ? lhs - rhs : rhs - lhs;
        if (!loop)
            return direct;
        return std::min(direct, frame_count - direct);
    }

    std::optional<size_t> PlySequencePlayer::selectDisplayFrame(const size_t requested_frame, const size_t frame_count,
                                                                const bool playing, const bool loop) const {
        std::lock_guard lock(mutex_);
        if (requested_frame >= frame_count)
            return std::nullopt;
        if (requested_frame < frame_states_.size() &&
            frame_states_[requested_frame] == PlyStreamFrameState::Resident) {
            return requested_frame;
        }

        const bool reverse = target_reverse_.load(std::memory_order_acquire);
        const auto oriented = [&](const size_t frame) { return reverse ? frame_count - 1 - frame : frame; };
        const size_t target = oriented(requested_frame);
        std::optional<size_t> best_frame;
        size_t best_score = 0;
        for (const size_t frame : resident_frames_) {
            if (frame >= frame_count || frame >= frame_states_.size() ||
                frame_states_[frame] != PlyStreamFrameState::Resident)
                continue;

            size_t score = 0;
            if (!playing) {
                score = frameDistance(frame, requested_frame, frame_count, loop);
            } else if (loop) {
                score = (target + frame_count - oriented(frame)) % frame_count;
            } else if (oriented(frame) <= target) {
                score = target - oriented(frame);
            } else {
                score = frame_count + oriented(frame) - target;
            }

            if (!best_frame.has_value() || score < best_score ||
                (score == best_score && frame < *best_frame)) {
                best_frame = frame;
                best_score = score;
            }
        }

        return best_frame;
    }

    std::deque<PlySequencePlayer::PlyStreamResult> PlySequencePlayer::takeCompletions() {
        std::deque<PlyStreamResult> result;
        std::lock_guard lock(mutex_);
        result.swap(completions_);
        scheduleDecode();
        return result;
    }

    uint64_t PlySequencePlayer::generation() const {
        return generation_.load(std::memory_order_acquire);
    }

    bool PlySequencePlayer::isFailed(const size_t frame) const {
        std::lock_guard lock(mutex_);
        return frame < frame_states_.size() && frame_states_[frame] == PlyStreamFrameState::Failed;
    }

    void PlySequencePlayer::setFrameState(const size_t frame, const PlyStreamFrameState state) {
        if (frame < frame_states_.size())
            frame_states_[frame] = state;
    }

    void PlySequencePlayer::markFailed(const size_t frame, const std::optional<double> load_ms) {
        std::lock_guard lock(mutex_);
        setFrameState(frame, PlyStreamFrameState::Failed);
        failed_frames_.insert(frame);
        ++failed_count_;
        if (load_ms)
            last_load_ms_ = *load_ms;
    }

    void PlySequencePlayer::markCancelled(const PlyStreamResult& result) {
        std::lock_guard lock(mutex_);
        setFrameState(result.frame_index, PlyStreamFrameState::Empty);
        last_load_ms_ = result.load_ms;
    }

    void PlySequencePlayer::adoptRestoredFrame(const size_t frame) {
        {
            std::lock_guard lock(mutex_);
            setFrameState(frame, PlyStreamFrameState::Resident);
            failed_frames_.erase(frame);
            std::erase(requests_, frame);
        }
        if (std::ranges::find(resident_frames_, frame) == resident_frames_.end())
            resident_frames_.push_back(frame);
    }

    bool PlySequencePlayer::reconcileHistoryResidency(const core::Scene& scene, const PlySequenceClip& sequence) {
        const auto history_generation = op::undoHistory().generation();
        if (residency_history_generation_ == history_generation)
            return false;
        residency_history_generation_ = history_generation;

        // Undo/Redo can restore or unload a payload outside the streaming window.
        // Look at the scene once per history change, never on every scrub update.
        std::vector<bool> has_model;
        has_model.reserve(sequence.frames.size());
        for (const auto& frame : sequence.frames) {
            const auto node_id = resolvePlySequenceNode(scene, frame.node_uuid, frame.node_name);
            const auto* node = node_id ? scene.getNodeById(*node_id) : nullptr;
            has_model.push_back(node && node->model);
        }

        // Scene lookup and resident_frames_ are viewer-thread work. Only the
        // decoder's states and queues need the worker mutex.
        std::vector<size_t> unloaded;
        std::erase_if(resident_frames_, [&](const size_t index) {
            if (index < has_model.size() && has_model[index])
                return false;
            unloaded.push_back(index);
            return true;
        });
        std::vector<size_t> adopted;
        {
            std::lock_guard lock(mutex_);
            const auto count = std::min(frame_states_.size(), has_model.size());
            for (const size_t index : unloaded)
                setFrameState(index, PlyStreamFrameState::Empty);
            for (size_t index = 0; index < count; ++index) {
                if (frame_states_[index] != PlyStreamFrameState::Resident && has_model[index]) {
                    setFrameState(index, PlyStreamFrameState::Resident);
                    failed_frames_.erase(index);
                    adopted.push_back(index);
                }
            }
            if (!adopted.empty()) {
                std::erase_if(requests_, [&](const size_t index) {
                    return index < count && frame_states_[index] == PlyStreamFrameState::Resident;
                });
            }
        }
        resident_frames_.insert(resident_frames_.end(), adopted.begin(), adopted.end());
        return !unloaded.empty() || !adopted.empty();
    }

    void PlySequencePlayer::markResident(const PlyStreamResult& result) {
        std::lock_guard lock(mutex_);
        setFrameState(result.frame_index, PlyStreamFrameState::Resident);
        failed_frames_.erase(result.frame_index);
        last_load_ms_ = result.load_ms;
        cache_hit_count_ += result.cache_hit;
        cache_miss_count_ += result.cache_miss;
        cache_write_count_ += result.cache_written;
        cache_write_fail_count_ += result.cache_write_failed;
    }

    void PlySequencePlayer::markEvicted(const size_t frame) {
        std::lock_guard lock(mutex_);
        setFrameState(frame, PlyStreamFrameState::Empty);
        ++eviction_count_;
    }

    void PlySequencePlayer::recordDisplay(const size_t requested, const std::optional<size_t> displayed) {
        if (displayed == requested)
            return;
        std::lock_guard lock(mutex_);
        ++miss_count_;
        if (displayed)
            ++fallback_count_;
    }

    PlySequencePlayer::Stats PlySequencePlayer::stats(const std::optional<size_t> requested) const {
        std::lock_guard lock(mutex_);
        Stats result{
            .max_slots = std::min(residentFrameLimit(), frame_states_.size()),
            .queued = requests_.size(),
            .failed = failed_count_,
            .requested_frame_failed = requested && failed_frames_.contains(*requested),
            .inflight = inflight_,
            .last_load_ms = last_load_ms_,
            .misses = miss_count_,
            .fallbacks = fallback_count_,
            .evictions = eviction_count_,
            .stale_drops = stale_request_drop_count_,
            .cache_hits = cache_hit_count_,
            .cache_misses = cache_miss_count_,
            .cache_writes = cache_write_count_,
            .cache_write_failures = cache_write_fail_count_,
        };
        size_t queued = 0;
        size_t failed = 0;
        for (const auto state : frame_states_) {
            switch (state) {
            case PlyStreamFrameState::Resident: ++result.resident; break;
            case PlyStreamFrameState::Queued: ++queued; break;
            case PlyStreamFrameState::Failed: ++failed; break;
            case PlyStreamFrameState::Loading:
            case PlyStreamFrameState::Empty: break;
            }
        }
        result.queued = std::max(result.queued, queued);
        result.failed = std::max(result.failed, failed);
        return result;
    }

    std::pair<size_t, size_t> PlySequencePlayer::prefetchWindow(const size_t limit) const {
        const size_t behind = std::min(STREAM_PREFETCH_BEHIND, (limit - 1) / 5);
        return {std::min(STREAM_PREFETCH_AHEAD, limit - 1 - behind), behind};
    }

    bool PlySequencePlayer::isFrameInWindow(const size_t frame_index,
                                            const size_t center_frame,
                                            const size_t frame_count,
                                            const bool loop) const {
        if (frame_count == 0 || frame_index >= frame_count || center_frame >= frame_count)
            return false;
        const size_t limit = residentFrameLimit();
        if (frame_count <= limit)
            return true;
        if (frame_index == center_frame)
            return true;
        auto [ahead, behind] = prefetchWindow(limit);
        if (target_reverse_.load(std::memory_order_acquire))
            std::swap(ahead, behind);

        if (loop) {
            const size_t forward = (frame_index + frame_count - center_frame) % frame_count;
            const size_t backward = (center_frame + frame_count - frame_index) % frame_count;
            return forward <= ahead || backward <= behind;
        }

        if (frame_index > center_frame)
            return frame_index - center_frame <= ahead;
        return center_frame - frame_index <= behind;
    }

    void PlySequencePlayer::requestFrame(const size_t frame_index, const bool priority, const bool exporting, const bool retry_failed) {
        std::lock_guard lock(mutex_);
        if (frame_index >= frame_states_.size())
            return;

        auto& state = frame_states_[frame_index];
        if (state == PlyStreamFrameState::Resident || state == PlyStreamFrameState::Loading ||
            ((exporting || !retry_failed) && state == PlyStreamFrameState::Failed))
            return;

        if (state == PlyStreamFrameState::Queued) {
            if (priority) {
                std::erase(requests_, frame_index);
                requests_.push_front(frame_index);
            }
            return;
        }

        state = PlyStreamFrameState::Queued;
        if (priority)
            requests_.push_front(frame_index);
        else
            requests_.push_back(frame_index);
        scheduleDecode();
    }

    void PlySequencePlayer::pruneRequests(const size_t frame_index, const size_t count, const bool loop) {
        if (count <= residentFrameLimit())
            return;

        std::lock_guard lock(mutex_);
        for (auto it = requests_.begin(); it != requests_.end();) {
            const size_t queued_frame = *it;
            if (isFrameInWindow(queued_frame, frame_index, count, loop)) {
                ++it;
                continue;
            }
            if (queued_frame < frame_states_.size() &&
                frame_states_[queued_frame] == PlyStreamFrameState::Queued) {
                frame_states_[queued_frame] = PlyStreamFrameState::Empty;
            }
            it = requests_.erase(it);
            ++stale_request_drop_count_;
        }
    }

    void PlySequencePlayer::requestWindow(const size_t frame_index, const size_t count,
                                          const bool loop, const bool exporting, const bool playing) {
        if (count == 0)
            return;
        target_frame_.store(frame_index, std::memory_order_release);
        target_loop_.store(loop, std::memory_order_release);
        target_playing_.store(playing, std::memory_order_release);
        pruneRequests(frame_index, count, loop);
        requestFrame(frame_index, true, exporting, false);

        const size_t limit = residentFrameLimit();
        if (count <= limit) {
            for (size_t frame = 0; frame < count; ++frame)
                requestFrame(frame, frame == frame_index, exporting, false);
            return;
        }

        const auto [ahead, behind] = prefetchWindow(limit);
        const bool reverse = target_reverse_.load(std::memory_order_acquire);
        const auto oriented = [&](const size_t frame) { return reverse ? count - 1 - frame : frame; };
        const size_t target = oriented(frame_index);
        for (size_t offset = 1; offset <= ahead && offset < count; ++offset) {
            const size_t next = loop ? (target + offset) % count : target + offset;
            if (next >= count)
                break;
            requestFrame(oriented(next), false, exporting, false);
        }

        for (size_t offset = 1; offset <= behind && offset < count; ++offset) {
            if (loop) {
                requestFrame(oriented((target + count - offset) % count), false, exporting, false);
            } else if (offset <= target) {
                requestFrame(oriented(target - offset), false, exporting, false);
            } else {
                break;
            }
        }
    }

    void PlySequencePlayer::decodeOne(lfs::io::Loader& loader) {
        size_t frame_index = 0;
        size_t frame_count = 0;
        uint64_t generation = 0;
        std::filesystem::path path;
        lfs::io::SplatTensorAllocator allocator;

        {
            std::lock_guard lock(mutex_);
            if (stopping_.load(std::memory_order_acquire) || !completions_.empty())
                return;
            while (!requests_.empty()) {
                frame_index = requests_.front();
                requests_.pop_front();
                if (frame_index < frame_states_.size() && frame_index < paths_.size() &&
                    frame_states_[frame_index] == PlyStreamFrameState::Queued) {
                    frame_states_[frame_index] = PlyStreamFrameState::Loading;
                    inflight_ = true;
                    generation = generation_.load(std::memory_order_acquire);
                    frame_count = paths_.size();
                    path = paths_[frame_index];
                    allocator = allocator_;
                    break;
                }
            }
            if (!inflight_)
                return;
        }

        const auto start = std::chrono::steady_clock::now();
        PlyStreamResult completed{};
        completed.generation = generation;
        completed.frame_index = frame_index;

        const auto cancelled = [this, generation, frame_index, frame_count] {
            if (stopping_.load(std::memory_order_acquire) ||
                generation_.load(std::memory_order_acquire) != generation)
                return true;
            // Playback may advance faster than a frame can be decoded.
            // Prune queued work, but let the in-flight frame become a fallback.
            if (target_playing_.load(std::memory_order_acquire))
                return false;
            const size_t target = target_frame_.load(std::memory_order_acquire);
            return target < frame_count &&
                   !isFrameInWindow(frame_index, target, frame_count, target_loop_.load(std::memory_order_acquire));
        };
        try {
            if (cancelled())
                throw lfs::io::LoadCancelledError("PLY sequence frame is no longer requested");
            std::string cache_error;
            completed.model = loadPlySequenceCache(path, allocator, cache_error);
            completed.cache_hit = completed.model != nullptr;
            completed.cache_miss = !completed.cache_hit;

            if (!completed.model) {
                if (!cache_error.empty())
                    LOG_DEBUG("PLY sequence cache miss for '{}': {}", lfs::core::path_to_utf8(path), cache_error);
                const lfs::io::LoadOptions load_options{
                    .resize_factor = -1,
                    .max_width = 0,
                    .images_folder = "images",
                    .validate_only = false,
                    .cancel_requested = cancelled,
                    .splat_tensor_allocator = allocator,
                    .shN_q16 = lfs::core::sh_value_quant::enabled()};

                auto load_result = loader.load(path, load_options);
                if (!load_result) {
                    const auto& error = load_result.error();
                    if (error.is(lfs::io::ErrorCode::CANCELLED))
                        throw lfs::io::LoadCancelledError(error.message);
                    throw std::runtime_error(error.format());
                }

                auto* splat_data = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&load_result->data);
                if (!splat_data || !*splat_data)
                    throw std::runtime_error("sequence frame is not a gaussian splat PLY");

                completed.model = std::make_unique<lfs::core::SplatData>(std::move(**splat_data));
                std::string write_error;
                if (writePlySequenceCache(path, *completed.model, write_error)) {
                    completed.cache_written = true;
                } else {
                    completed.cache_write_failed = true;
                    LOG_DEBUG("Failed to write PLY sequence cache for '{}': {}",
                              lfs::core::path_to_utf8(path),
                              write_error);
                }
            }
            if (cancelled())
                throw lfs::io::LoadCancelledError("PLY sequence frame is no longer requested");
            // Cache deserialize always materializes fp32 swizzled shN; quantize
            // after both hit and miss so resident frames (up to 64) stay q16.
            quantizeViewerLoadedPlyShN(path, *completed.model);
            const auto& model = *completed.model;
            const size_t bytes = model.means_raw().bytes() + model.sh0_raw().bytes() + model.shN_raw().bytes() +
                                 model.shN_value_bounds().bytes() + model.scaling_raw().bytes() +
                                 model.rotation_raw().bytes() + model.opacity_raw().bytes() +
                                 (model.has_deleted_mask() ? model.deleted().bytes() : 0);
            largest_frame_bytes_.store(std::max(bytes, largest_frame_bytes_.load(std::memory_order_relaxed)),
                                       std::memory_order_relaxed);
        } catch (const lfs::io::LoadCancelledError& e) {
            completed.model.reset();
            completed.cancelled = true;
            completed.error = e.what();
        } catch (const std::exception&) {
            // Quantize can throw after the model is assigned. Drain installs
            // any non-null model, so drop it rather than bind a broken q16 pair.
            completed.model.reset();
            completed.error = lfs::core::detail::normalize_current_exception({
                                                                                 .name = "ply-sequence.decode",
                                                                                 .domain = lfs::ErrorDomain::IO,
                                                                                 .operation_id = lfs::OperationId::generate(),
                                                                                 .site = LFS_SOURCE_SITE_CURRENT(),
                                                                             })
                                  .detail();
        }

        completed.load_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

        {
            std::lock_guard lock(mutex_);
            if (generation_.load(std::memory_order_acquire) == generation) {
                completions_.push_back(std::move(completed));
            }
            inflight_ = false;
        }
    }

    void PlySequencePlayer::drain(SceneManager& scene_manager, const PlySequenceClip& sequence,
                                  const std::optional<size_t> current_frame, const bool loop,
                                  RenderingManager* rendering) {
        auto& scene = scene_manager.getScene();
        const bool residency_changed = reconcileHistoryResidency(scene, sequence);
        auto completed = takeCompletions();
        if (completed.empty() && !residency_changed)
            return;

        const uint64_t active_generation = generation();
        // Loading or unloading a frame shifts the selection offsets of every later
        // node. Keep the selection by node and restore it once the topology settles.
        const auto selection = scene.hasSelection() ? scene.capturePerNodeSelectionSlices()
                                                    : core::Scene::PerNodeSelectionSlices{};
        core::Scene::Transaction transaction(scene);
        bool topology_changed = false;

        while (!completed.empty()) {
            auto result = std::move(completed.front());
            completed.pop_front();
            if (result.generation != active_generation ||
                result.frame_index >= sequence.frames.size()) {
                continue;
            }

            const auto& frame = sequence.frames[result.frame_index];
            const auto resolved_node = resolvePlySequenceNode(scene, frame.node_uuid, frame.node_name);
            if (!resolved_node) {
                LOG_ERROR("Cannot stream PLY sequence frame {}: {}",
                          result.frame_index,
                          resolved_node.error().message);
                markFailed(result.frame_index);
                continue;
            }
            const auto* frame_node = scene.getNodeById(*resolved_node);
            assert(frame_node);
            // History may have restored the payload while this read was in flight.
            if (frame_node->model &&
                (frame_node->payload_diverged ||
                 std::ranges::find(resident_frames_, result.frame_index) != resident_frames_.end())) {
                adoptRestoredFrame(result.frame_index);
                continue;
            }

            const std::string node_name = frame_node->name;
            if (!result.model) {
                if (result.cancelled) {
                    markCancelled(result);
                    continue;
                }

                LOG_ERROR("Failed to stream PLY sequence frame {}: {}",
                          result.frame_index,
                          result.error.empty() ? "unknown error" : result.error);
                markFailed(result.frame_index, result.load_ms);
                continue;
            }

            const size_t gaussian_count = result.model->size();
            auto old_model = scene.swapNodeModel(node_name, std::move(result.model));
            old_model.reset();
            topology_changed = true;
            // A reload must preserve the frame already on screen, including
            // a fallback shown while the requested frame is still unavailable.
            if (displayed_frame_ != result.frame_index)
                scene.setNodeVisibility(*resolved_node, false);
            scene_manager.setPlyPath(frame_node->uuid, frame.path);

            markResident(result);
            std::erase(resident_frames_, result.frame_index);
            resident_frames_.push_back(result.frame_index);

            LOG_INFO("Streamed PLY sequence frame {} '{}' ({} gaussians, {:.1f}ms, cache={})",
                     result.frame_index,
                     node_name,
                     gaussian_count,
                     result.load_ms,
                     result.cache_hit ? "hit" : "miss");
        }

        if (rendering)
            rendering->markDirty(DirtyFlag::SPLATS, lfs::vis::FrameReason::SceneChange);
        std::optional<size_t> protected_fallback;
        if (current_frame && target_playing_.load(std::memory_order_acquire) &&
            resident_frames_.size() > residentFrameLimit()) {
            // Preserve the next visible fallback until present can switch to it.
            protected_fallback = selectDisplayFrame(*current_frame, sequence.frames.size(), true, loop);
        }
        if (current_frame && evict(scene_manager, sequence, *current_frame, selection, loop, protected_fallback))
            topology_changed = true;
        if (topology_changed && !selection.empty())
            scene.applyPerNodeSelectionSlices(selection);
    }

    bool PlySequencePlayer::evict(SceneManager& scene_manager, const PlySequenceClip& sequence,
                                  const size_t keep_frame_index,
                                  const core::Scene::PerNodeSelectionSlices& selection, const bool loop,
                                  const std::optional<size_t> protected_fallback) {
        auto& scene = scene_manager.getScene();
        const size_t frame_count = sequence.frames.size();
        const size_t budget = std::min(residentFrameLimit(), frame_count);
        if (resident_frames_.size() <= budget)
            return false;

        // A frame without a node holds no payload; drop it so it does not take a slot.
        std::erase_if(resident_frames_, [&](const size_t frame_index) {
            if (frame_index >= frame_count)
                return true;
            const auto& frame = sequence.frames[frame_index];
            const auto resolved = resolvePlySequenceNode(scene, frame.node_uuid, frame.node_name);
            if (!resolved)
                LOG_ERROR("Cannot evict PLY sequence frame {}: {}", frame_index, resolved.error().message);
            return !resolved;
        });

        bool evicted = false;
        while (resident_frames_.size() > budget) {
            auto victim_it = resident_frames_.end();
            bool victim_outside_window = false;
            size_t victim_distance = 0;
            core::NodeId victim_id = core::NULL_NODE;

            for (auto it = resident_frames_.begin(); it != resident_frames_.end(); ++it) {
                const size_t candidate = *it;
                if (candidate == keep_frame_index || candidate == protected_fallback ||
                    (displayed_frame_.has_value() && candidate == *displayed_frame_)) {
                    continue;
                }

                const auto& frame = sequence.frames[candidate];
                const auto resolved = resolvePlySequenceNode(scene, frame.node_uuid, frame.node_name);
                assert(resolved);
                const auto* node = scene.getNodeById(*resolved);
                assert(node);
                const auto source = scene_manager.getPlyPath(node->uuid);
                // Reload uses frame.path, so a missing or changed source cannot
                // recover this payload. Edited and selected frames stay resident too.
                if (node->payload_diverged || selection.contains(node->uuid) ||
                    frame.path.empty() || !source || *source != frame.path)
                    continue;

                const bool outside_window = !isFrameInWindow(candidate, keep_frame_index, frame_count, loop);
                const size_t distance = PlySequencePlayer::frameDistance(candidate, keep_frame_index, frame_count, loop);
                if (victim_it == resident_frames_.end() ||
                    (outside_window && !victim_outside_window) ||
                    (outside_window == victim_outside_window && distance > victim_distance)) {
                    victim_it = it;
                    victim_outside_window = outside_window;
                    victim_distance = distance;
                    victim_id = *resolved;
                }
            }

            // Protected payloads may exceed the soft residency budget.
            if (victim_it == resident_frames_.end())
                break;

            const size_t victim = *victim_it;
            resident_frames_.erase(victim_it);
            const auto* victim_node = scene.getNodeById(victim_id);
            assert(victim_node);
            auto old_model = scene.swapNodeModel(victim_node->name, nullptr);
            old_model.reset();
            evicted = true;
            scene.setNodeVisibility(victim_id, false);
            markEvicted(victim);
        }
        return evicted;
    }

    void PlySequencePlayer::present(SceneManager& scene_manager, const PlySequenceClip& sequence,
                                    const std::optional<size_t> frame_index, const bool playing,
                                    const bool loop, const bool exporting, RenderingManager* rendering) {
        // Reconcile inside drain before requesting the new window. A seek can
        // arrive immediately after history restores a frame, before the next tick.
        drain(scene_manager, sequence, frame_index, loop, rendering);
        if (!frame_index) {
            displayed_frame_.reset();
            return;
        }
        if (*frame_index >= sequence.frames.size())
            return;

        const size_t requested_frame = *frame_index;
        auto& scene = scene_manager.getScene();
        if (std::ranges::find(resident_frames_, requested_frame) == resident_frames_.end()) {
            const auto& frame = sequence.frames[requested_frame];
            if (const auto resolved = resolvePlySequenceNode(scene, frame.node_uuid, frame.node_name)) {
                if (const auto* node = scene.getNodeById(*resolved);
                    node && node->model) {
                    adoptRestoredFrame(requested_frame);
                }
            }
        }
        requestWindow(requested_frame, sequence.frames.size(), loop, exporting, playing);
        const auto display_frame = selectDisplayFrame(requested_frame, sequence.frames.size(), playing, loop);
        recordDisplay(requested_frame, display_frame);
        if (!display_frame)
            return;
        const auto evict_excess = [&] {
            if (resident_frames_.size() <= residentFrameLimit())
                return;
            const auto selection = scene.hasSelection() ? scene.capturePerNodeSelectionSlices()
                                                        : core::Scene::PerNodeSelectionSlices{};
            core::Scene::Transaction transaction(scene);
            if (evict(scene_manager, sequence, requested_frame, selection, loop)) {
                if (!selection.empty())
                    scene.applyPerNodeSelectionSlices(selection);
                if (rendering)
                    rendering->markDirty(DirtyFlag::SPLATS, FrameReason::SceneChange);
            }
        };
        const auto sync_mip_filter_if_visible = [&](const size_t frame_index) {
            if (synced_mip_filter_ || !rendering || frame_index >= sequence.frames.size())
                return;
            const auto& frame = sequence.frames[frame_index];
            if (const auto resolved_node = resolvePlySequenceNode(scene, frame.node_uuid, frame.node_name); resolved_node) {
                const auto* node = scene.getNodeById(*resolved_node);
                if (node && node->model && node->model->is_antialiased() &&
                    scene.isNodeEffectivelyVisible(node->id)) {
                    auto settings = rendering->getSettings();
                    if (!settings.mip_filter) {
                        settings.mip_filter = true;
                        rendering->updateSettings(settings);
                        LOG_INFO("Synced viewer mip filter with PLY sequence: enabled");
                    }
                    synced_mip_filter_ = true;
                }
            }
        };
        if (displayed_frame_ == display_frame) {
            sync_mip_filter_if_visible(*display_frame);
            evict_excess();
            return;
        }
        if (auto* selection = scene_manager.getSelectionService())
            selection->onPlaybackFrameChanged();
        const auto set_frame_visibility = [&](const size_t index, const bool visible) {
            const auto& frame = sequence.frames[index];
            const auto resolved_node = resolvePlySequenceNode(scene, frame.node_uuid, frame.node_name);
            if (!resolved_node) {
                LOG_ERROR("Cannot resolve PLY sequence frame {}: {}", index, resolved_node.error().message);
                return false;
            }
            scene.setNodeVisibility(*resolved_node, visible);
            return true;
        };
        if (displayed_frame_.has_value() &&
            *displayed_frame_ < sequence.frames.size()) {
            (void)set_frame_visibility(*displayed_frame_, false);
        } else {
            for (const size_t loaded_frame : resident_frames_) {
                if (loaded_frame == *display_frame || loaded_frame >= sequence.frames.size())
                    continue;
                (void)set_frame_visibility(loaded_frame, false);
            }
        }

        if (!set_frame_visibility(*display_frame, true)) {
            return;
        }
        sync_mip_filter_if_visible(*display_frame);
        displayed_frame_ = display_frame;
        evict_excess();
        if (rendering)
            rendering->markDirty(DirtyFlag::SPLATS, lfs::vis::FrameReason::SceneChange);
    }

    size_t PlySequencePlayer::residentFrameLimit() const {
        const auto bytes = largest_frame_bytes_.load(std::memory_order_relaxed);
        const auto slots = resident_frame_limit_.load(std::memory_order_relaxed);
        return bytes == 0 ? slots : std::clamp(resident_byte_budget_.load(std::memory_order_relaxed) / bytes, size_t{1}, slots);
    }

    void PlySequencePlayer::ensureSchedulerAndBudget() {
        if (!scheduler_) {
            total_resident_budget_ = residentBudget(FALLBACK_RESIDENT_BYTES);
            scheduler_ = std::make_shared<DecodeScheduler>();
        }
    }

    void PlySequencePlayer::updateBudgetShares() {
        const auto active = std::ranges::count_if(sources_, [](const auto& entry) { return !entry.second.detached; });
        const auto share = total_resident_budget_ / (static_cast<size_t>(active) + 1);
        resident_byte_budget_.store(share, std::memory_order_relaxed);
        for (auto& [uuid, source] : sources_)
            source.stream->resident_byte_budget_.store(share, std::memory_order_relaxed);
    }

    bool PlySequencePlayer::appendSource(PlySequenceClip clip, lfs::io::SplatTensorAllocator allocator,
                                         const core::Scene* restored_scene) {
        if (clip.node_uuid.is_nil() || clip.frames.empty() || sources_.contains(clip.node_uuid))
            return false;
        ensureSchedulerAndBudget();
        const auto uuid = clip.node_uuid;
        auto& source = sources_.emplace(uuid, Source{
                                                  .clip = std::move(clip),
                                                  .stream = std::make_unique<PlySequencePlayer>()})
                           .first->second;
        source.stream->scheduler_ = scheduler_;
        updateBudgetShares();
        if (restored_scene)
            source.deferred_allocator.emplace(std::move(allocator));
        else
            startAppendedSource(source, std::move(allocator), nullptr);
        return true;
    }

    void PlySequencePlayer::startAppendedSource(Source& source, lfs::io::SplatTensorAllocator allocator,
                                                const core::Scene* restored_scene) {
        std::vector<std::filesystem::path> paths;
        paths.reserve(source.clip.frames.size());
        for (const auto& frame : source.clip.frames)
            paths.push_back(frame.path);
        source.stream->startStream(std::move(paths), std::move(allocator), true, false, restored_scene, &source.clip);
    }

    void PlySequencePlayer::removeAppendedSource(const core::Uuid& uuid) {
        if (sources_.erase(uuid) != 0)
            updateBudgetShares();
    }

    std::shared_ptr<const core::Uuid> PlySequencePlayer::retainAppendedSource(const core::Uuid& uuid) {
        const auto it = sources_.find(uuid);
        if (it == sources_.end())
            return {};
        auto owner = it->second.history_owner.lock();
        if (!owner) {
            owner = std::make_shared<const core::Uuid>(uuid);
            it->second.history_owner = owner;
        }
        return owner;
    }

    std::vector<const PlySequenceClip*> PlySequencePlayer::appendedClips() const {
        std::vector<const PlySequenceClip*> clips;
        clips.reserve(sources_.size());
        for (const auto& [uuid, source] : sources_)
            clips.push_back(&source.clip);
        std::ranges::sort(clips, {}, [](const auto* clip) { return clip->node_uuid.to_string(); });
        return clips;
    }

    const PlySequenceClip* PlySequencePlayer::appendedClip(const core::Uuid& uuid) const {
        const auto it = sources_.find(uuid);
        return it != sources_.end() ? &it->second.clip : nullptr;
    }

    std::optional<size_t> PlySequencePlayer::appendedDisplayedFrame(const core::Uuid& uuid) const {
        const auto it = sources_.find(uuid);
        return it == sources_.end() ? std::nullopt : it->second.stream->displayedFrame();
    }

    size_t PlySequencePlayer::appendedRequestedFrame(const core::Uuid& uuid) const {
        const auto it = sources_.find(uuid);
        return it == sources_.end() ? 0 : it->second.stream->target_frame_.load(std::memory_order_acquire);
    }

    void PlySequencePlayer::retryFailedFrame(const core::Uuid& uuid, const size_t frame) {
        const auto it = sources_.find(uuid);
        if (it != sources_.end() && it->second.detached)
            return;
        auto& stream = it == sources_.end() ? *this : *it->second.stream;
        if (stream.isFailed(frame))
            stream.requestFrame(frame, true, false);
    }

    void PlySequencePlayer::tickSources(SceneManager& scene, RenderingManager* rendering, const bool hydration_pending,
                                        const std::function<SourceRequest(const PlySequenceClip&)>& request) {
        bool budget_changed = false;
        for (auto it = sources_.begin(); it != sources_.end();) {
            auto& [uuid, source] = *it;
            const bool missing = scene.getScene().getNodeIdByUuid(uuid) == core::NULL_NODE;
            if (missing && source.history_owner.expired()) {
                it = sources_.erase(it);
                budget_changed = true;
                continue;
            }
            ++it;
            if (source.detached != missing) {
                source.detached = missing;
                budget_changed = true;
                if (missing) {
                    source.stream->stopStream();
                    source.deferred_allocator.reset();
                } else {
                    source.deferred_allocator.emplace(scene.makeExternalSplatAllocator());
                }
            }
        }
        if (budget_changed)
            updateBudgetShares();
        for (auto& [uuid, source] : sources_) {
            if (source.detached)
                continue;
            if (source.deferred_allocator) {
                if (hydration_pending)
                    continue;
                auto allocator = std::move(*source.deferred_allocator);
                source.deferred_allocator.reset();
                startAppendedSource(source, std::move(allocator), &scene.getScene());
            }
            const auto view = request(source.clip);
            if (!view.frame) {
                source.stream->drain(scene, source.clip, source.stream->displayedFrame(), false, rendering);
                continue;
            }
            source.stream->setReversePlayback(view.playing && view.reverse);
            source.stream->present(scene, source.clip, view.frame, view.playing, view.loop, false, rendering);
        }
    }

    void PlySequencePlayer::restorePrimary(const PlySequenceClip& clip, SceneManager& scene, const bool loop) {
        stopStream();
        ensureSchedulerAndBudget();
        updateBudgetShares();
        std::vector<std::filesystem::path> paths;
        paths.reserve(clip.frames.size());
        for (const auto& frame : clip.frames)
            paths.push_back(frame.path);
        startStream(std::move(paths), scene.makeExternalSplatAllocator(), loop, false, &scene.getScene(), &clip);
    }

    void PlySequencePlayer::start(std::vector<std::filesystem::path> paths,
                                  lfs::io::SplatTensorAllocator allocator, const bool loop, const bool exporting) {
        stopStream();
        total_resident_budget_ = residentBudget(FALLBACK_RESIDENT_BYTES);
        updateBudgetShares();
        if (!scheduler_)
            scheduler_ = std::make_shared<DecodeScheduler>();
        startStream(std::move(paths), std::move(allocator), loop, exporting);
    }

    void PlySequencePlayer::startStream(std::vector<std::filesystem::path> paths,
                                        lfs::io::SplatTensorAllocator allocator, const bool loop, const bool exporting,
                                        const core::Scene* restored_scene, const PlySequenceClip* restored_clip) {
        size_t initial_frame = 0;
        {
            std::lock_guard lock(mutex_);
            synced_mip_filter_ = false;
            paths_ = std::move(paths);
            residency_history_generation_ = op::undoHistory().generation();
            allocator_ = std::move(allocator);
            frame_states_.assign(paths_.size(), PlyStreamFrameState::Empty);
            if (restored_scene && restored_clip) {
                size_t max_restored_bytes = 0;
                for (size_t i = 0; i < restored_clip->frames.size(); ++i) {
                    const auto* node = restored_scene->getNodeByUuid(restored_clip->frames[i].node_uuid);
                    if (!node)
                        continue;
                    if (node->visible)
                        initial_frame = i;
                    if (node->model) {
                        const auto& model = *node->model;
                        const size_t bytes = model.means_raw().bytes() + model.sh0_raw().bytes() + model.shN_raw().bytes() +
                                             model.shN_value_bounds().bytes() + model.scaling_raw().bytes() +
                                             model.rotation_raw().bytes() + model.opacity_raw().bytes() +
                                             (model.has_deleted_mask() ? model.deleted().bytes() : 0);
                        max_restored_bytes = std::max(max_restored_bytes, bytes);
                        frame_states_[i] = PlyStreamFrameState::Resident;
                        resident_frames_.push_back(i);
                        if (node->visible)
                            displayed_frame_ = i;
                    }
                }
                if (max_restored_bytes > 0) {
                    largest_frame_bytes_.store(
                        std::max(max_restored_bytes, largest_frame_bytes_.load(std::memory_order_relaxed)),
                        std::memory_order_relaxed);
                }
            }
        }
        target_frame_.store(initial_frame, std::memory_order_release);
        target_loop_.store(loop, std::memory_order_release);

        target_playing_.store(false, std::memory_order_release);
        setReversePlayback(false);
        stopping_.store(false, std::memory_order_release);
        if (!scheduler_)
            scheduler_ = std::make_shared<DecodeScheduler>();

        requestWindow(initial_frame, paths_.size(), loop, exporting, false);
    }

    void PlySequencePlayer::stop() {
        sources_.clear();
        stopStream();
    }

    void PlySequencePlayer::stopStream() {
        {
            std::lock_guard lock(mutex_);
            stopping_.store(true, std::memory_order_release);
            generation_.fetch_add(1, std::memory_order_acq_rel);
        }
        if (scheduler_)
            scheduler_->retire(*this);

        std::lock_guard lock(mutex_);
        resident_frames_.clear();
        residency_history_generation_.reset();
        resident_frame_limit_.store(MAX_STREAM_RESIDENT_FRAMES, std::memory_order_relaxed);
        largest_frame_bytes_.store(0, std::memory_order_relaxed);
        displayed_frame_.reset();
        synced_mip_filter_ = false;
        paths_.clear();
        allocator_ = {};
        frame_states_.clear();
        failed_frames_.clear();
        requests_.clear();
        completions_.clear();
        inflight_ = false;
        last_load_ms_ = 0.0;
        failed_count_ = 0;
        miss_count_ = 0;
        fallback_count_ = 0;
        eviction_count_ = 0;
        stale_request_drop_count_ = 0;
        cache_hit_count_ = 0;
        cache_miss_count_ = 0;
        cache_write_count_ = 0;
        cache_write_fail_count_ = 0;
        target_frame_.store(0, std::memory_order_release);
        target_loop_.store(false, std::memory_order_release);
    }

} // namespace lfs::vis
