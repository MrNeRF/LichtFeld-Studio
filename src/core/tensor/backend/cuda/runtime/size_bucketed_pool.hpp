/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "core/tensor/internal/private_access.hpp"

#include "core/alloc_counter.hpp"
#include "core/cuda_error.hpp"
#include "core/export.hpp"
#include "core/logger.hpp"
#include "cuda_event_pool.hpp"
#include "diagnostics/vram_profiler.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cuda_runtime.h>
#include <limits>
#include <mutex>
#include <vector>

namespace lfs::core {

    // Size-bucketed memory pool. Rounds allocations to bucket boundaries and caches
    // freed memory per bucket to maximize reuse and reduce fragmentation.
    //
    // Cache entries are tagged with the stream their last use is ordered on.
    // Same-stream reuse is free (stream ordering); cross-stream reuse bridges
    // with a GPU-side event edge and retags. Evictions free on the entry's tag
    // stream — freeing on any other stream would be unordered with the last use.
    class SizeBucketedPool {
    public:
        static constexpr size_t MIN_BUCKET_SIZE = 256 * 1024;
        static constexpr size_t MAX_TRACKED_SIZE = 16ULL * 1024 * 1024 * 1024;
        static constexpr size_t CACHE_SIZE_PER_BUCKET = 4;
        static constexpr size_t MIN_CACHE_BUDGET = 16ULL * 1024 * 1024;
        static constexpr size_t MAX_CACHE_BUDGET = 32ULL * 1024 * 1024;
        static constexpr size_t TRAINING_CACHE_BUDGET = 4ULL * 1024 * 1024;
        static constexpr size_t TRAINING_EXACT_CACHE_BUDGET = 26ULL * 1024 * 1024;
        static constexpr size_t TRAINING_EXACT_MAX_ENTRIES = 8;
        static constexpr size_t TRAINING_EXACT_MAX_PER_SIZE = 2;
        // Buckets above 16 MiB step by 16-64 MiB and round live tensors up by
        // tens of MiB; cudaMallocAsync already pools them at 2 MiB VMM granularity.
        // During training, bypass >2 MiB from rounded buckets so buffers allocate
        // exact bytes, while caching exact sizes (2-16 MiB) for zero-waste reuse.
        static constexpr size_t MAX_CACHED_BLOCK_SIZE = 16ULL * 1024 * 1024;
        static constexpr size_t TRAINING_MAX_CACHED_BLOCK_SIZE = 2ULL * 1024 * 1024;
        static constexpr size_t NUM_BUCKETS = 128;

        struct Stats {
            std::atomic<uint64_t> cache_hits{0};
            std::atomic<uint64_t> cache_misses{0};
            std::atomic<uint64_t> alloc_count{0};
            std::atomic<uint64_t> free_count{0};
            std::atomic<uint64_t> bytes_cached{0};
            std::atomic<uint64_t> bytes_wasted{0};
            std::atomic<uint64_t> live_rounding_waste{0};
            std::atomic<uint64_t> cross_stream_reuse{0};
        };

        static LFS_CORE_API SizeBucketedPool& instance();

        void shutdown() {
            bool expected = false;
            if (!shutdown_.compare_exchange_strong(expected, true))
                return;
            trim_cache();
        }

        static size_t get_bucket_size(size_t bytes) {
            if (bytes <= MIN_BUCKET_SIZE)
                return MIN_BUCKET_SIZE;
            if (bytes <= 1024 * 1024)
                return ((bytes + 256 * 1024 - 1) / (256 * 1024)) * (256 * 1024);
            if (bytes <= 16 * 1024 * 1024)
                return ((bytes + 1024 * 1024 - 1) / (1024 * 1024)) * (1024 * 1024);
            if (bytes <= 256 * 1024 * 1024)
                return ((bytes + 16 * 1024 * 1024 - 1) / (16 * 1024 * 1024)) * (16 * 1024 * 1024);
            if (bytes <= 1024ULL * 1024 * 1024)
                return ((bytes + 64 * 1024 * 1024 - 1) / (64 * 1024 * 1024)) * (64 * 1024 * 1024);
            if (bytes <= 8ULL * 1024 * 1024 * 1024)
                return ((bytes + 256ULL * 1024 * 1024 - 1) / (256ULL * 1024 * 1024)) * (256ULL * 1024 * 1024);
            return ((bytes + 1024ULL * 1024 * 1024 - 1) / (1024ULL * 1024 * 1024)) * (1024ULL * 1024 * 1024);
        }

        // Unclamped bucket index. Values ≥ NUM_BUCKETS mean "too large for the
        // fixed cache table" — callers must bypass the cache rather than alias
        // into bucket 127 (which would let try_allocate_cached hand back a
        // smaller cached block for a ≥~60 GiB request). get_bucket_size itself
        // is correct and must not be changed.
        static size_t get_bucket_index(size_t bucket_size) {
            if (bucket_size <= 1024 * 1024)
                return (bucket_size / (256 * 1024)) - 1;
            if (bucket_size <= 16 * 1024 * 1024)
                return 4 + (bucket_size / (1024 * 1024)) - 1;
            if (bucket_size <= 256 * 1024 * 1024)
                return 20 + (bucket_size / (16 * 1024 * 1024)) - 1;
            if (bucket_size <= 1024ULL * 1024 * 1024)
                return 36 + (bucket_size / (64 * 1024 * 1024)) - 4;
            if (bucket_size <= 8ULL * 1024 * 1024 * 1024)
                return 48 + (bucket_size / (256ULL * 1024 * 1024)) - 4;
            return 76 + (bucket_size / (1024ULL * 1024 * 1024)) - 8;
        }

        /// True when the request is larger than the last cacheable bucket and
        /// must not share bucket 127 with smaller sizes.
        [[nodiscard]] static bool bucket_index_bypasses_cache(size_t bucket_index) {
            return bucket_index >= NUM_BUCKETS;
        }

        static size_t max_cached_entries_for_bucket(size_t bucket_size) {
            if (bucket_size <= 16ULL * 1024 * 1024)
                return CACHE_SIZE_PER_BUCKET;
            if (bucket_size <= 64ULL * 1024 * 1024)
                return 3;
            if (bucket_size <= 256ULL * 1024 * 1024)
                return 2;
            return 1;
        }

        static size_t cache_budget_for_total_memory(size_t total_bytes) {
            if (total_bytes == 0)
                return MAX_CACHE_BUDGET;
            return std::clamp(total_bytes / 384, MIN_CACHE_BUDGET, MAX_CACHE_BUDGET);
        }

        // A bucket larger than the cache budget or block cap suffers rounding
        // waste; let cudaMallocAsync handle it at native 2 MiB VMM granularity.
        [[nodiscard]] bool may_cache(const size_t bytes) {
            const size_t bucket_size = get_bucket_size(bytes);
            const size_t block_cap = training_active_.load(std::memory_order_acquire)
                                         ? TRAINING_MAX_CACHED_BLOCK_SIZE
                                         : MAX_CACHED_BLOCK_SIZE;
            return bucket_size <= std::min(current_cache_budget(), block_cap);
        }

        // During training, mid-sized per-step buffers (2-16 MiB, e.g. rendered
        // images and staging frames) are cached by exact byte size so they
        // reuse without cudaMallocAsync churn or bucket rounding waste.
        [[nodiscard]] bool may_exact_cache(const size_t bytes) const noexcept {
            return training_active_.load(std::memory_order_acquire) &&
                   bytes > TRAINING_MAX_CACHED_BLOCK_SIZE &&
                   bytes <= MAX_CACHED_BLOCK_SIZE;
        }

        void* try_allocate_exact_cached(const size_t bytes, cudaStream_t stream = nullptr) {
            LFS_CUDA_BREADCRUMB_STREAM("tensor.exact_cache.allocate", stream);
            ExactCachedBlock block{};
            bool found = false;
            {
                std::lock_guard<std::mutex> lock(exact_mutex_);
                size_t pick = exact_cache_.size();
                for (size_t i = exact_cache_.size(); i-- > 0;) {
                    if (exact_cache_[i].bytes != bytes) {
                        continue;
                    }
                    if (exact_cache_[i].stream == stream) {
                        pick = i;
                        break;
                    }
                    if (pick == exact_cache_.size()) {
                        pick = i;
                    }
                }
                if (pick < exact_cache_.size()) {
                    block = exact_cache_[pick];
                    exact_cache_.erase(exact_cache_.begin() + pick);
                    exact_bytes_cached_ -= block.bytes;
                    stats_.bytes_cached.fetch_sub(block.bytes, std::memory_order_relaxed);
                    found = true;
                }
            }
            if (!found) {
                stats_.cache_misses.fetch_add(1, std::memory_order_relaxed);
                return nullptr;
            }
            if (block.stream != stream) {
                if (!bridgeStreams(block.stream, stream)) {
                    publish_cache_bytes();
                    return nullptr; // Undrained block is no longer reusable.
                }
                stats_.cross_stream_reuse.fetch_add(1, std::memory_order_relaxed);
            }
            stats_.cache_hits.fetch_add(1, std::memory_order_relaxed);
            publish_cache_bytes();
            return block.ptr;
        }

        void deallocate_exact(void* ptr, const size_t bytes, cudaStream_t stream = nullptr) {
            LFS_CUDA_BREADCRUMB_STREAM("tensor.exact_cache.free", stream);
            if (!ptr) {
                return;
            }
            if (!may_exact_cache(bytes) || shutdown_.load(std::memory_order_acquire)) {
                free_exact_async(ptr, bytes, stream, "cudaFreeAsync(exact training uncached block)");
                return;
            }
            static_assert(MAX_CACHED_BLOCK_SIZE <= TRAINING_EXACT_CACHE_BUDGET);

            std::vector<ExactCachedBlock> evicted;
            {
                std::lock_guard<std::mutex> lock(exact_mutex_);
                size_t same_size_count = 0;
                for (const auto& entry : exact_cache_) {
                    if (entry.bytes == bytes) {
                        ++same_size_count;
                    }
                }
                while (same_size_count >= TRAINING_EXACT_MAX_PER_SIZE) {
                    size_t victim = exact_cache_.size();
                    for (size_t i = 0; i < exact_cache_.size(); ++i) {
                        if (exact_cache_[i].bytes == bytes &&
                            (victim == exact_cache_.size() ||
                             exact_cache_[i].last_use_epoch < exact_cache_[victim].last_use_epoch)) {
                            victim = i;
                        }
                    }
                    if (victim == exact_cache_.size()) {
                        break;
                    }
                    evicted.push_back(exact_cache_[victim]);
                    exact_bytes_cached_ -= exact_cache_[victim].bytes;
                    stats_.bytes_cached.fetch_sub(exact_cache_[victim].bytes, std::memory_order_relaxed);
                    exact_cache_.erase(exact_cache_.begin() + victim);
                    --same_size_count;
                }
                while (!exact_cache_.empty() &&
                       (exact_cache_.size() >= TRAINING_EXACT_MAX_ENTRIES ||
                        exact_bytes_cached_ + bytes > TRAINING_EXACT_CACHE_BUDGET)) {
                    size_t victim = 0;
                    for (size_t i = 1; i < exact_cache_.size(); ++i) {
                        if (exact_cache_[i].last_use_epoch < exact_cache_[victim].last_use_epoch) {
                            victim = i;
                        }
                    }
                    evicted.push_back(exact_cache_[victim]);
                    exact_bytes_cached_ -= exact_cache_[victim].bytes;
                    stats_.bytes_cached.fetch_sub(exact_cache_[victim].bytes, std::memory_order_relaxed);
                    exact_cache_.erase(exact_cache_.begin() + victim);
                }
                const uint64_t epoch = reuse_epoch_.fetch_add(1, std::memory_order_relaxed) + 1;
                exact_cache_.push_back({ptr, bytes, stream, epoch});
                exact_bytes_cached_ += bytes;
                stats_.free_count.fetch_add(1, std::memory_order_relaxed);
                stats_.bytes_cached.fetch_add(bytes, std::memory_order_relaxed);
            }

            for (const auto& old : evicted) {
                LFS_CUDA_BREADCRUMB_STREAM_ARGS(
                    "tensor.exact_cache.evict", old.stream,
                    reinterpret_cast<uintptr_t>(old.ptr), old.bytes,
                    reinterpret_cast<uintptr_t>(old.stream));
                free_exact_async(old.ptr, old.bytes, old.stream, "cudaFreeAsync(exact training cache eviction)");
            }
            publish_cache_bytes();
        }

        // Stream-ordered release of exact-cached training blocks without a host sync.
        void trim_exact_cache() {
            if (cuda_device_lost())
                return;
            std::vector<ExactCachedBlock> dropped;
            {
                std::lock_guard<std::mutex> lock(exact_mutex_);
                dropped.swap(exact_cache_);
                if (exact_bytes_cached_ > 0) {
                    stats_.bytes_cached.fetch_sub(exact_bytes_cached_, std::memory_order_relaxed);
                    exact_bytes_cached_ = 0;
                }
            }
            for (const auto& block : dropped) {
                LFS_CUDA_BREADCRUMB_STREAM_ARGS(
                    "tensor.exact_cache.trim", block.stream,
                    reinterpret_cast<uintptr_t>(block.ptr), block.bytes,
                    reinterpret_cast<uintptr_t>(block.stream));
                free_exact_async(block.ptr, block.bytes, block.stream, "cudaFreeAsync(exact training cache trim)");
            }
            if (!dropped.empty()) {
                publish_cache_bytes();
            }
        }

        void* try_allocate_cached(size_t bytes, cudaStream_t stream = nullptr) {
            LFS_CUDA_BREADCRUMB_STREAM("tensor.bucket.allocate", stream);
            const size_t bucket_size = get_bucket_size(bytes);
            const size_t bucket_idx = get_bucket_index(bucket_size);
            if (bucket_index_bypasses_cache(bucket_idx))
                return nullptr;

            {
                std::lock_guard<std::mutex> lock(buckets_[bucket_idx].mutex);
                Bucket& bucket = buckets_[bucket_idx];
                bucket.bucket_size = bucket_size;
                if (!bucket.cache.empty()) {
                    size_t pick = bucket.cache.size() - 1;
                    for (size_t i = bucket.cache.size(); i-- > 0;) {
                        if (bucket.cache[i].stream == stream) {
                            pick = i;
                            break;
                        }
                    }
                    const CachedBlock block = bucket.cache[pick];
                    bucket.cache.erase(bucket.cache.begin() + pick);
                    bucket.cached_bytes -= bucket_size;
                    bucket_bytes_cached_.fetch_sub(bucket_size, std::memory_order_relaxed);
                    stats_.bytes_cached.fetch_sub(bucket_size, std::memory_order_relaxed);
                    if (block.stream != stream) {
                        if (!bridgeStreams(block.stream, stream)) {
                            publish_cache_bytes();
                            return nullptr;
                        }
                        stats_.cross_stream_reuse.fetch_add(1, std::memory_order_relaxed);
                    }
                    bucket.hits++;
                    bucket.last_hit_epoch = reuse_epoch_.fetch_add(1, std::memory_order_relaxed) + 1;
                    stats_.cache_hits.fetch_add(1, std::memory_order_relaxed);
                    stats_.bytes_wasted.fetch_add(bucket_size - bytes, std::memory_order_relaxed);
                    account_live_allocation(bytes);
                    publish_cache_bytes();
                    return block.ptr;
                }
                bucket.misses++;
            }
            stats_.cache_misses.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }

        // `stream` must be the stream the block's last use is ordered on.
        bool cache_free(void* ptr, size_t bytes, cudaStream_t stream = nullptr) {
            const size_t bucket_size = get_bucket_size(bytes);
            const size_t bucket_idx = get_bucket_index(bucket_size);
            // Bypass cache for oversize requests (same predicate as allocate).
            if (bucket_index_bypasses_cache(bucket_idx))
                return false;

            retire_live_allocation(bytes);

            {
                std::lock_guard<std::mutex> lock(buckets_[bucket_idx].mutex);
                Bucket& bucket = buckets_[bucket_idx];
                bucket.bucket_size = bucket_size;

                const size_t budget = current_cache_budget();
                const bool large_probationary_buffer =
                    bucket_size > budget / 2 && bucket.hits == 0 && bucket.misses < 2;
                if (large_probationary_buffer) {
                    const cudaError_t free_status = cudaFreeAsync(ptr, stream);
                    if (free_status != cudaSuccess) {
                        ensure_cuda_success(
                            free_status, "cudaFreeAsync(size-bucket probationary block)",
                            ::lfs::core::detail::format_cuda_safe("ptr={}, bytes={}, stream={}", ptr, bucket_size,
                                                                  static_cast<void*>(stream)),
                            LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
                    }
                    publish_cache_bytes();
                    return true;
                }

                const size_t max_entries = max_cached_entries_for_bucket(bucket_size);
                while (bucket.cache.size() >= max_entries) {
                    const CachedBlock old = bucket.cache.front();
                    bucket.cache.erase(bucket.cache.begin());
                    bucket.cached_bytes -= bucket_size;
                    bucket_bytes_cached_.fetch_sub(bucket_size, std::memory_order_relaxed);
                    stats_.bytes_cached.fetch_sub(bucket_size, std::memory_order_relaxed);
                    LFS_CUDA_BREADCRUMB_STREAM_ARGS(
                        "tensor.bucket.evict", old.stream,
                        reinterpret_cast<uintptr_t>(old.ptr), bucket_size,
                        reinterpret_cast<uintptr_t>(old.stream));
                    const cudaError_t free_status = cudaFreeAsync(old.ptr, old.stream);
                    if (free_status != cudaSuccess) {
                        ensure_cuda_success(
                            free_status, "cudaFreeAsync(size-bucket entry eviction)",
                            ::lfs::core::detail::format_cuda_safe("ptr={}, bytes={}, stream={}", old.ptr, bucket_size,
                                                                  static_cast<void*>(old.stream)),
                            LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
                    }
                }

                bucket.cache.push_back({ptr, stream});
                bucket.cached_bytes += bucket_size;
                stats_.free_count.fetch_add(1, std::memory_order_relaxed);
                bucket_bytes_cached_.fetch_add(bucket_size, std::memory_order_relaxed);
                stats_.bytes_cached.fetch_add(bucket_size, std::memory_order_relaxed);
            }

            enforce_cache_budget();
            publish_cache_bytes();
            return true;
        }

        void* allocate(size_t bytes, cudaStream_t stream = nullptr, cudaError_t* failure_status = nullptr) {
            if (failure_status)
                *failure_status = cudaSuccess;
            void* ptr = try_allocate_cached(bytes, stream);
            if (ptr)
                return ptr;

            const size_t bucket_size = get_bucket_size(bytes);
            cudaError_t err = cudaMallocAsync(&ptr, bucket_size, stream);
            if (err == cudaErrorMemoryAllocation) {
                trim_cache();
                err = cudaMallocAsync(&ptr, bucket_size, stream);
            }
            if (err != cudaSuccess) {
                if (failure_status)
                    *failure_status = err;
                ensure_cuda_success(err, "cudaMallocAsync(size bucket)",
                                    ::lfs::core::detail::format_cuda_safe("bucket_bytes={}", bucket_size),
                                    LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
                if (err == cudaErrorMemoryAllocation)
                    (void)cudaGetLastError();
                return nullptr;
            }
            alloc_counter::record_site(alloc_counter::Site::PoolBucket);
            stats_.alloc_count.fetch_add(1, std::memory_order_relaxed);
            stats_.bytes_wasted.fetch_add(bucket_size - bytes, std::memory_order_relaxed);
            account_live_allocation(bytes);
            return ptr;
        }

        void deallocate(void* ptr, size_t bytes, cudaStream_t stream = nullptr) {
            LFS_CUDA_BREADCRUMB_STREAM("tensor.bucket.free", stream);
            if (!ptr)
                return;
            if (!cache_free(ptr, bytes, stream)) {
                retire_live_allocation(bytes);
                const cudaError_t free_status = cudaFreeAsync(ptr, stream);
                if (free_status != cudaSuccess) {
                    ensure_cuda_success(
                        free_status, "cudaFreeAsync(size-bucket uncached block)",
                        ::lfs::core::detail::format_cuda_safe("ptr={}, bytes={}, stream={}", ptr, bytes,
                                                              static_cast<void*>(stream)),
                        LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
                }
            }
        }

        // Retags cached entries from one stream to another. Caller must have
        // synchronized `from` first.
        void retag_stream(cudaStream_t from, cudaStream_t to) {
            for (size_t i = 0; i < NUM_BUCKETS; ++i) {
                std::lock_guard<std::mutex> lock(buckets_[i].mutex);
                for (CachedBlock& block : buckets_[i].cache) {
                    if (block.stream == from) {
                        block.stream = to;
                    }
                }
            }
            std::lock_guard<std::mutex> lock(exact_mutex_);
            for (ExactCachedBlock& block : exact_cache_) {
                if (block.stream == from) {
                    block.stream = to;
                }
            }
        }

        // Severs cached entries belonging to an unsynchronized retiring stream
        // without freeing or reusing them (caller is about to destroy `from`).
        void quarantine_stream(cudaStream_t from) {
            bool changed = false;
            for (size_t i = 0; i < NUM_BUCKETS; ++i) {
                std::lock_guard<std::mutex> lock(buckets_[i].mutex);
                Bucket& bucket = buckets_[i];
                const size_t before = bucket.cache.size();
                std::erase_if(bucket.cache, [from](const CachedBlock& b) { return b.stream == from; });
                const size_t removed = before - bucket.cache.size();
                if (removed > 0) {
                    const size_t bytes = removed * bucket.bucket_size;
                    bucket.cached_bytes -= bytes;
                    bucket_bytes_cached_.fetch_sub(bytes, std::memory_order_relaxed);
                    stats_.bytes_cached.fetch_sub(bytes, std::memory_order_relaxed);
                    changed = true;
                }
            }
            {
                std::lock_guard<std::mutex> lock(exact_mutex_);
                size_t removed_bytes = 0;
                std::erase_if(exact_cache_, [from, &removed_bytes](const ExactCachedBlock& b) {
                    if (b.stream != from)
                        return false;
                    removed_bytes += b.bytes;
                    return true;
                });
                if (removed_bytes > 0) {
                    exact_bytes_cached_ -= removed_bytes;
                    stats_.bytes_cached.fetch_sub(removed_bytes, std::memory_order_relaxed);
                    changed = true;
                }
            }
            if (changed) {
                publish_cache_bytes();
            }
        }

        // Caller must have synchronized the device first; after that cached
        // blocks no longer need their last-use stream to free safely.
        void retag_all_streams(cudaStream_t to) {
            for (size_t i = 0; i < NUM_BUCKETS; ++i) {
                std::lock_guard<std::mutex> lock(buckets_[i].mutex);
                for (CachedBlock& block : buckets_[i].cache) {
                    block.stream = to;
                }
            }
            std::lock_guard<std::mutex> lock(exact_mutex_);
            for (ExactCachedBlock& block : exact_cache_) {
                block.stream = to;
            }
        }

        void trim_cache() {
            if (cuda_device_lost())
                return;
            for (size_t i = 0; i < NUM_BUCKETS; ++i) {
                std::lock_guard<std::mutex> lock(buckets_[i].mutex);
                for (const CachedBlock& block : buckets_[i].cache) {
                    // Stream-ordered free: these were cudaMallocAsync'd and a block
                    // last used on a non-default stream may still have pending work,
                    // which a plain cudaFree would not be ordered against.
                    LFS_CUDA_BREADCRUMB_STREAM_ARGS(
                        "tensor.bucket.trim", block.stream,
                        reinterpret_cast<uintptr_t>(block.ptr), buckets_[i].bucket_size,
                        reinterpret_cast<uintptr_t>(block.stream));
                    const cudaError_t free_status = cudaFreeAsync(block.ptr, block.stream);
                    if (free_status != cudaSuccess) {
                        ensure_cuda_success(
                            free_status, "cudaFreeAsync(size-bucket cache trim)",
                            ::lfs::core::detail::format_cuda_safe("ptr={}, bytes={}, stream={}", block.ptr,
                                                                  buckets_[i].bucket_size,
                                                                  static_cast<void*>(block.stream)),
                            LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
                    }
                }
                if (buckets_[i].cached_bytes > 0) {
                    bucket_bytes_cached_.fetch_sub(buckets_[i].cached_bytes, std::memory_order_relaxed);
                    stats_.bytes_cached.fetch_sub(buckets_[i].cached_bytes, std::memory_order_relaxed);
                }
                buckets_[i].cache.clear();
                buckets_[i].cached_bytes = 0;
            }
            trim_exact_cache();
            publish_cache_bytes();
        }

        struct TakenBlock {
            void* ptr = nullptr;
            cudaStream_t stream = nullptr;
        };

        // Takes every cached block out of the cache, so that blocks freed later
        // are not mixed in. Release them with free_taken.
        std::vector<TakenBlock> take_cache() {
            std::vector<TakenBlock> taken;
            for (size_t i = 0; i < NUM_BUCKETS; ++i) {
                std::lock_guard<std::mutex> lock(buckets_[i].mutex);
                for (const CachedBlock& block : buckets_[i].cache) {
                    taken.push_back({block.ptr, block.stream});
                }
                bucket_bytes_cached_.fetch_sub(buckets_[i].cached_bytes, std::memory_order_relaxed);
                stats_.bytes_cached.fetch_sub(buckets_[i].cached_bytes, std::memory_order_relaxed);
                buckets_[i].cache.clear();
                buckets_[i].cached_bytes = 0;
            }
            {
                std::lock_guard<std::mutex> lock(exact_mutex_);
                for (const ExactCachedBlock& block : exact_cache_) {
                    taken.push_back({block.ptr, block.stream});
                }
                if (exact_bytes_cached_ > 0) {
                    stats_.bytes_cached.fetch_sub(exact_bytes_cached_, std::memory_order_relaxed);
                    exact_bytes_cached_ = 0;
                }
                exact_cache_.clear();
            }
            publish_cache_bytes();
            return taken;
        }

        // Frees blocks from take_cache: on the legacy stream when their streams
        // have since been synchronized, else after their last use.
        static void free_taken(const std::vector<TakenBlock>& taken, const bool synchronized) {
            for (const TakenBlock& block : taken) {
                const cudaStream_t stream = synchronized ? nullptr : block.stream;
                LFS_CUDA_BREADCRUMB_STREAM_ARGS(
                    "tensor.bucket.trim", stream, reinterpret_cast<uintptr_t>(block.ptr), 0,
                    reinterpret_cast<uintptr_t>(stream));
                const cudaError_t free_status = cudaFreeAsync(block.ptr, stream);
                if (free_status != cudaSuccess) {
                    ensure_cuda_success(
                        free_status, "cudaFreeAsync(size-bucket cache trim)",
                        ::lfs::core::detail::format_cuda_safe("ptr={}, stream={}", block.ptr,
                                                              static_cast<void*>(stream)),
                        LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
                }
            }
        }

        const Stats& stats() const { return stats_; }

        // Fresh bucket allocations are issued by CudaMemoryPool so it can keep
        // its own method/site accounting. Record their live quantization here.
        void account_live_allocation(const size_t bytes) {
            stats_.live_rounding_waste.fetch_add(
                get_bucket_size(bytes) - bytes, std::memory_order_relaxed);
            publish_cache_bytes();
        }

        // Fault-isolated policy hook for allocator regression tests. Zero
        // restores automatic device-sized budgeting on the next cache use.
        void set_cache_budget_for_testing(const size_t bytes) {
            cache_budget_bytes_.store(bytes, std::memory_order_release);
            if (bytes != 0) {
                enforce_cache_budget();
                publish_cache_bytes();
            }
        }

        // Training keeps a tighter reuse cache because its long-lived working set
        // competes with the rasterizer arena. The normal device-sized budget remains
        // cached and is restored automatically when training becomes inactive.
        void set_training_active(const bool active) {
            const bool was_active = training_active_.exchange(active, std::memory_order_acq_rel);
            if (active && !was_active) {
                enforce_cache_budget();
                publish_cache_bytes();
            } else if (!active && was_active) {
                trim_exact_cache();
            }
        }

        [[nodiscard]] bool training_active() const {
            return training_active_.load(std::memory_order_acquire);
        }

        // Calculate waste percentage for a given size
        static double get_waste_percentage(size_t bytes) {
            size_t bucket = get_bucket_size(bytes);
            return 100.0 * (bucket - bytes) / bucket;
        }

        SizeBucketedPool(const SizeBucketedPool&) = delete;
        SizeBucketedPool& operator=(const SizeBucketedPool&) = delete;

    private:
        // Publish the live reuse-cache size so the HUD can split it out of
        // cuda.pool.untracked_used: these are freed-but-retained cudaMallocAsync
        // buffers, still in the pool's UsedMemCurrent but dropped from the tensor
        // allocator's live map. Reclaimable via trim_cache().
        void publish_cache_bytes() const {
            lfs::diagnostics::VramProfiler::instance().setCudaPoolBucketCacheBytes(
                stats_.bytes_cached.load(std::memory_order_relaxed));
            lfs::diagnostics::VramProfiler::instance().setCudaPoolBucketLiveWasteBytes(
                stats_.live_rounding_waste.load(std::memory_order_relaxed));
        }

        void retire_live_allocation(const size_t bytes) {
            stats_.live_rounding_waste.fetch_sub(
                get_bucket_size(bytes) - bytes, std::memory_order_relaxed);
            publish_cache_bytes();
        }

        size_t current_cache_budget() {
            const size_t cached = cache_budget_bytes_.load(std::memory_order_acquire);
            if (cached != 0)
                return training_active_.load(std::memory_order_acquire)
                           ? std::min(cached, TRAINING_CACHE_BUDGET)
                           : cached;

            size_t free_bytes = 0;
            size_t total_bytes = 0;
            size_t budget = MAX_CACHE_BUDGET;
            const cudaError_t memory_status = cudaMemGetInfo(&free_bytes, &total_bytes);
            if (memory_status == cudaSuccess) {
                budget = cache_budget_for_total_memory(total_bytes);
            } else {
                ensure_cuda_success(
                    memory_status, "cudaMemGetInfo(size-bucket cache budget)",
                    ::lfs::core::detail::format_cuda_safe("fallback_budget_bytes={}", budget),
                    LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
            }

            size_t expected = 0;
            if (cache_budget_bytes_.compare_exchange_strong(expected, budget, std::memory_order_release)) {
                return training_active_.load(std::memory_order_acquire)
                           ? std::min(budget, TRAINING_CACHE_BUDGET)
                           : budget;
            }
            const size_t normal_budget = cache_budget_bytes_.load(std::memory_order_acquire);
            return training_active_.load(std::memory_order_acquire)
                       ? std::min(normal_budget, TRAINING_CACHE_BUDGET)
                       : normal_budget;
        }

        size_t choose_eviction_bucket() {
            size_t best = NUM_BUCKETS;
            uint64_t best_epoch = std::numeric_limits<uint64_t>::max();
            size_t best_bucket_size = 0;

            for (size_t i = 0; i < NUM_BUCKETS; ++i) {
                std::lock_guard<std::mutex> lock(buckets_[i].mutex);
                const Bucket& bucket = buckets_[i];
                if (bucket.cache.empty() || bucket.bucket_size == 0)
                    continue;

                const uint64_t epoch = bucket.last_hit_epoch;
                if (best == NUM_BUCKETS ||
                    epoch < best_epoch ||
                    (epoch == best_epoch && bucket.bucket_size > best_bucket_size)) {
                    best = i;
                    best_epoch = epoch;
                    best_bucket_size = bucket.bucket_size;
                }
            }

            return best;
        }

        void enforce_cache_budget() {
            const size_t budget = current_cache_budget();
            while (bucket_bytes_cached_.load(std::memory_order_relaxed) > budget) {
                const size_t victim_idx = choose_eviction_bucket();
                if (victim_idx >= NUM_BUCKETS)
                    break;

                CachedBlock victim{};
                size_t victim_size = 0;
                {
                    std::lock_guard<std::mutex> lock(buckets_[victim_idx].mutex);
                    Bucket& bucket = buckets_[victim_idx];
                    if (bucket.cache.empty() || bucket.bucket_size == 0)
                        continue;
                    victim = bucket.cache.front();
                    bucket.cache.erase(bucket.cache.begin());
                    victim_size = bucket.bucket_size;
                    bucket.cached_bytes -= victim_size;
                    bucket_bytes_cached_.fetch_sub(victim_size, std::memory_order_relaxed);
                    stats_.bytes_cached.fetch_sub(victim_size, std::memory_order_relaxed);
                }

                LFS_CUDA_BREADCRUMB_STREAM_ARGS(
                    "tensor.bucket.budget_evict", victim.stream,
                    reinterpret_cast<uintptr_t>(victim.ptr), victim_size,
                    reinterpret_cast<uintptr_t>(victim.stream));
                const cudaError_t free_status = cudaFreeAsync(victim.ptr, victim.stream);
                if (free_status != cudaSuccess) {
                    ensure_cuda_success(
                        free_status, "cudaFreeAsync(size-bucket budget eviction)",
                        ::lfs::core::detail::format_cuda_safe("ptr={}, bytes={}, stream={}", victim.ptr, victim_size,
                                                              static_cast<void*>(victim.stream)),
                        LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
                }
            }
        }

        struct CachedBlock {
            void* ptr = nullptr;
            cudaStream_t stream = nullptr;
        };

        static void free_exact_async(void* ptr, const size_t bytes, cudaStream_t stream, const char* context) {
            const cudaError_t free_status = cudaFreeAsync(ptr, stream);
            if (free_status != cudaSuccess) {
                ensure_cuda_success(
                    free_status, context,
                    ::lfs::core::detail::format_cuda_safe("ptr={}, bytes={}, stream={}", ptr, bytes,
                                                          static_cast<void*>(stream)),
                    LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
            }
        }

        struct ExactCachedBlock {
            void* ptr = nullptr;
            size_t bytes = 0;
            cudaStream_t stream = nullptr;
            uint64_t last_use_epoch = 0;
        };

        struct Bucket {
            std::vector<CachedBlock> cache;
            std::mutex mutex;
            size_t cached_bytes{0};
            size_t bucket_size{0};
            uint64_t hits{0};
            uint64_t misses{0};
            uint64_t last_hit_epoch{0};

            Bucket() {
                cache.reserve(CACHE_SIZE_PER_BUCKET);
            }
        };

        SizeBucketedPool() {
            exact_cache_.reserve(TRAINING_EXACT_MAX_ENTRIES);
        }

        ~SizeBucketedPool() {
            shutdown();
        }

        std::array<Bucket, NUM_BUCKETS> buckets_;
        std::atomic<size_t> bucket_bytes_cached_{0};
        std::vector<ExactCachedBlock> exact_cache_;
        std::mutex exact_mutex_;
        size_t exact_bytes_cached_{0};
        std::atomic<bool> shutdown_{false};
        std::atomic<bool> training_active_{false};
        std::atomic<size_t> cache_budget_bytes_{0};
        std::atomic<uint64_t> reuse_epoch_{1};
        Stats stats_;
    };

} // namespace lfs::core
