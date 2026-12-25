/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/tensor.hpp"
#include "core/tensor/backend/cuda/runtime/gpu_slab_allocator.hpp"
#include "core/tensor/backend/cuda/runtime/memory_pool.hpp"
#include "core/tensor/backend/cuda/runtime/size_bucketed_pool.hpp"
#include "core/training_manager.hpp"
#include "cuda_backend_test.hpp"
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <thread>
#include <vector>

namespace tensor_hardening {
    cudaError_t launch_delay_kernel(cudaStream_t stream, uint64_t cycles);
}

using namespace lfs::core;

TEST(AllocatorPolicyTest, SlabReserveScalesBySizeClass) {
    constexpr size_t KiB = 1024;
    constexpr size_t MiB = 1024 * KiB;

    size_t all_classes_first_touch = 0;
    for (size_t i = 0; i < GPUSlabAllocator::NUM_SIZE_CLASSES; ++i) {
        const size_t block_size = GPUSlabAllocator::get_block_size(i);
        const size_t slab_size = GPUSlabAllocator::slab_size_for_class(i);
        EXPECT_GE(slab_size, block_size);
        EXPECT_EQ(slab_size % block_size, 0u);
        EXPECT_GE(slab_size / block_size, 32u);
        all_classes_first_touch += slab_size;
    }

    EXPECT_EQ(GPUSlabAllocator::slab_size_for_class(0), 256 * KiB);
    EXPECT_EQ(GPUSlabAllocator::slab_size_for_class(10), 8 * MiB);
    EXPECT_LT(all_classes_first_touch, 64 * MiB);
}

TEST(AllocatorPolicyTest, BucketCacheBudgetStaysBoundedOnLargeGpus) {
    constexpr size_t MiB = 1024 * 1024;
    constexpr size_t GiB = 1024 * MiB;

    EXPECT_EQ(SizeBucketedPool::cache_budget_for_total_memory(2 * GiB), 16 * MiB);
    EXPECT_GT(SizeBucketedPool::cache_budget_for_total_memory(8 * GiB), 16 * MiB);
    EXPECT_LT(SizeBucketedPool::cache_budget_for_total_memory(8 * GiB), 32 * MiB);
    EXPECT_EQ(SizeBucketedPool::cache_budget_for_total_memory(24 * GiB), 32 * MiB);
    EXPECT_EQ(SizeBucketedPool::cache_budget_for_total_memory(48 * GiB), 32 * MiB);
}

// get_bucket_size remains correct (bucket_size(x) >= x). get_bucket_index must
// NOT clamp to NUM_BUCKETS-1 — oversize requests bypass the cache entirely.
TEST(AllocatorPolicyTest, BucketIndexBypassesCachePastTableAndSizeContractHolds) {
    constexpr size_t GiB = 1024ULL * 1024 * 1024;
    // Sweep includes sizes that formerly alias into bucket 127 (≥ ~60 GiB).
    const size_t sizes[] = {
        1 * GiB,
        8 * GiB,
        16 * GiB,
        32 * GiB,
        59 * GiB,
        60 * GiB,
        70 * GiB,
        100 * GiB,
    };
    for (const size_t req : sizes) {
        const size_t bucket_size = SizeBucketedPool::get_bucket_size(req);
        EXPECT_GE(bucket_size, req) << "get_bucket_size must round up for " << req;
        const size_t idx = SizeBucketedPool::get_bucket_index(bucket_size);
        if (idx >= SizeBucketedPool::NUM_BUCKETS) {
            EXPECT_TRUE(SizeBucketedPool::bucket_index_bypasses_cache(idx));
            // try_allocate_cached / cache_free must no-op (return null/false)
            // without handing back a smaller block from bucket 127.
            auto& pool = SizeBucketedPool::instance();
            EXPECT_EQ(pool.try_allocate_cached(req), nullptr);
            EXPECT_FALSE(pool.cache_free(reinterpret_cast<void*>(0x1), req));
        } else {
            EXPECT_FALSE(SizeBucketedPool::bucket_index_bypasses_cache(idx));
            EXPECT_LT(idx, SizeBucketedPool::NUM_BUCKETS);
        }
    }
    // Explicit aliasing pair: two sizes that under the old clamp shared 127.
    const size_t a = SizeBucketedPool::get_bucket_size(60 * GiB);
    const size_t b = SizeBucketedPool::get_bucket_size(70 * GiB);
    EXPECT_GE(a, 60 * GiB);
    EXPECT_GE(b, 70 * GiB);
    EXPECT_TRUE(SizeBucketedPool::bucket_index_bypasses_cache(
        SizeBucketedPool::get_bucket_index(a)));
    EXPECT_TRUE(SizeBucketedPool::bucket_index_bypasses_cache(
        SizeBucketedPool::get_bucket_index(b)));
}

class AllocatorPolicyCudaTest : public lfs::test::CudaBackendTest {};

TEST_F(AllocatorPolicyCudaTest, OversizedSingletonDoesNotEscapeBucketCacheBudget) {
    constexpr size_t MiB = 1024 * 1024;
    auto& pool = SizeBucketedPool::instance();
    pool.trim_cache();
    pool.set_cache_budget_for_testing(1 * MiB);

    // The first use is deliberately probationary. A second miss makes this a
    // reusable bucket and exercises global budget enforcement on deallocation.
    for (int attempt = 0; attempt < 2; ++attempt) {
        void* ptr = pool.allocate(2 * MiB);
        EXPECT_NE(ptr, nullptr);
        if (ptr) {
            pool.deallocate(ptr, 2 * MiB);
        }
    }

    EXPECT_EQ(pool.stats().bytes_cached.load(std::memory_order_relaxed), 0u);
    pool.trim_cache();
    pool.set_cache_budget_for_testing(0);
}

// Fails if a trainer manager destroyed while paused leaves the pool in training mode: everything
// after it would run with the smaller training reuse cache.
TEST_F(AllocatorPolicyCudaTest, DestroyedPausedTrainerManagerRestoresCacheMode) {
    auto& pool = SizeBucketedPool::instance();
    ASSERT_FALSE(pool.training_active());
    {
        lfs::vis::TrainerManager manager;
        auto& machine = const_cast<lfs::vis::TrainingStateMachine&>(manager.getStateMachine());
        for (const auto state : {lfs::vis::TrainingState::Ready, lfs::vis::TrainingState::Starting,
                                 lfs::vis::TrainingState::Running, lfs::vis::TrainingState::Paused})
            ASSERT_TRUE(machine.transitionTo(state));
        EXPECT_TRUE(pool.training_active());
    }
    EXPECT_FALSE(pool.training_active());
}

TEST_F(AllocatorPolicyCudaTest, LiveBucketWasteTracksOnlyOutstandingAllocations) {
    constexpr size_t MiB = 1024 * 1024;
    auto& pool = SizeBucketedPool::instance();
    const auto baseline =
        pool.stats().live_rounding_waste.load(std::memory_order_relaxed);

    void* exact = pool.allocate(MiB);
    ASSERT_NE(exact, nullptr);
    EXPECT_EQ(pool.stats().live_rounding_waste.load(std::memory_order_relaxed),
              baseline);
    pool.deallocate(exact, MiB);
    EXPECT_EQ(pool.stats().live_rounding_waste.load(std::memory_order_relaxed),
              baseline);

    constexpr size_t request = MiB + 1;
    const size_t expected_waste = SizeBucketedPool::get_bucket_size(request) - request;
    void* rounded = pool.allocate(request);
    ASSERT_NE(rounded, nullptr);
    EXPECT_EQ(pool.stats().live_rounding_waste.load(std::memory_order_relaxed),
              baseline + expected_waste);
    pool.deallocate(rounded, request);
    EXPECT_EQ(pool.stats().live_rounding_waste.load(std::memory_order_relaxed),
              baseline);
}

TEST_F(AllocatorPolicyCudaTest, ExactAsyncBypassesBucketCache) {
    constexpr size_t MiB = 1024 * 1024;
    constexpr size_t request = MiB + 17;
    auto& bucket_pool = SizeBucketedPool::instance();
    const auto cached_before =
        bucket_pool.stats().bytes_cached.load(std::memory_order_relaxed);
    const auto waste_before =
        bucket_pool.stats().live_rounding_waste.load(std::memory_order_relaxed);

    void* ptr = nullptr;
    {
        CudaMemoryPool::LabelGuard label_guard("test.exact_async");
        ptr = allocate_cuda_storage(
            request, nullptr, CudaStorageMode::ExactAsync,
            "test.exact_async", "allocator-policy-test");
    }
    ASSERT_NE(ptr, nullptr);
    EXPECT_EQ(bucket_pool.stats().bytes_cached.load(std::memory_order_relaxed),
              cached_before);
    EXPECT_EQ(
        bucket_pool.stats().live_rounding_waste.load(std::memory_order_relaxed),
        waste_before);

    safe_cuda_pool_deallocate(ptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(bucket_pool.stats().bytes_cached.load(std::memory_order_relaxed),
              cached_before);
    EXPECT_EQ(
        bucket_pool.stats().live_rounding_waste.load(std::memory_order_relaxed),
        waste_before);
}

// A bucketed Tensor::empty of this size rounds up and would raise the live
// rounding waste; empty_exact must not touch the buckets at all.
TEST_F(AllocatorPolicyCudaTest, EmptyExactTensorSkipsBucketRounding) {
    constexpr size_t MiB = 1024 * 1024;
    const TensorShape shape({3, 1633, 2449});
    const size_t bytes = shape.elements() * sizeof(float);
    ASSERT_GT(SizeBucketedPool::get_bucket_size(bytes), bytes + MiB);

    auto& bucket_pool = SizeBucketedPool::instance();
    const auto waste_before = bucket_pool.stats().live_rounding_waste.load(std::memory_order_relaxed);
    size_t cached_before_free = 0;
    float mean_value = 0.0f;
    {
        auto exact = Tensor::empty_exact(shape, DataType::Float32);
        ASSERT_TRUE(exact.is_valid());
        EXPECT_EQ(exact.device(), Device::CUDA);
        EXPECT_EQ(exact.dtype(), DataType::Float32);
        EXPECT_EQ(exact.shape(), shape);
        EXPECT_TRUE(exact.is_contiguous());
        EXPECT_EQ(exact.bytes(), bytes);
        EXPECT_EQ(bucket_pool.stats().live_rounding_waste.load(std::memory_order_relaxed), waste_before);

        exact.fill_(2.5f);
        mean_value = exact.mean().item<float>();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        // Snapshot after reduction scratch settles so the check isolates whether
        // freeing the exact tensor itself enters the bucket cache.
        cached_before_free = bucket_pool.stats().bytes_cached.load(std::memory_order_relaxed);
    }
    EXPECT_NEAR(mean_value, 2.5f, 1e-4f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(bucket_pool.stats().bytes_cached.load(std::memory_order_relaxed), cached_before_free);
    EXPECT_EQ(bucket_pool.stats().live_rounding_waste.load(std::memory_order_relaxed), waste_before);
}

// cudaDeviceSynchronize does not wait for work submitted while it waits. A
// block freed then, with its last write still queued, must not reach another
// stream before that write lands.
TEST(AllocatorPolicyTest, TrimKeepsBlocksFreedDuringItsSyncOnTheirStream) {
    int device_count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    if (device_count == 0) {
        GTEST_SKIP() << "No CUDA device available";
    }
    int clock_khz = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0), cudaSuccess);
    const auto cycles_for_ms = [clock_khz](const uint64_t ms) { return ms * static_cast<uint64_t>(clock_khz); };

    constexpr size_t kBytes = 64 * 1024;
    auto& pool = CudaMemoryPool::instance();
    cudaStream_t held = nullptr;
    cudaStream_t writer = nullptr;
    cudaStream_t reader = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&held, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&writer, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&reader, cudaStreamNonBlocking), cudaSuccess);
    // A live block keeps the slab of this size class from being reclaimed.
    void* keeper = pool.allocate(kBytes, reader);
    ASSERT_NE(keeper, nullptr);

    // The trim waits for `held`; meanwhile `writer` frees a block whose write
    // is queued behind a longer delay.
    EXPECT_EQ(tensor_hardening::launch_delay_kernel(held, cycles_for_ms(400)), cudaSuccess);
    std::thread trimmer([&pool] { pool.trim_cached_memory(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    void* freed = pool.allocate(kBytes, writer);
    EXPECT_NE(freed, nullptr);
    EXPECT_EQ(tensor_hardening::launch_delay_kernel(writer, cycles_for_ms(800)), cudaSuccess);
    EXPECT_EQ(cudaMemsetAsync(freed, 0xAB, kBytes, writer), cudaSuccess);
    pool.deallocate(freed, writer);
    trimmer.join();

    void* mine = pool.allocate(kBytes, reader);
    ASSERT_NE(mine, nullptr);
    EXPECT_EQ(cudaMemsetAsync(mine, 0, kBytes, reader), cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(writer), cudaSuccess);
    std::vector<unsigned char> host(kBytes, 0xFF);
    EXPECT_EQ(cudaMemcpyAsync(host.data(), mine, kBytes, cudaMemcpyDeviceToHost, reader), cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(reader), cudaSuccess);
    EXPECT_EQ(static_cast<size_t>(std::count(host.begin(), host.end(), 0)), kBytes);

    pool.deallocate(mine, reader);
    pool.deallocate(keeper, reader);
    for (cudaStream_t stream : {held, writer, reader}) {
        pool.release_stream(stream);
        EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
}

TEST(AllocatorPolicyTest, TrainingExactCacheReusesWithoutRoundingWaste) {
    int device_count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    if (device_count == 0) {
        GTEST_SKIP() << "No CUDA device available";
    }

    constexpr size_t kRequest = 3 * 1024 * 1024 + 12345; // >2 MiB training bucket cap, <=16 MiB
    auto& pool = CudaMemoryPool::instance();
    auto& bucket_pool = SizeBucketedPool::instance();
    bucket_pool.trim_cache();
    bucket_pool.set_training_active(true);

    const auto waste_before = bucket_pool.stats().live_rounding_waste.load(std::memory_order_relaxed);
    const auto hits_before = bucket_pool.stats().cache_hits.load(std::memory_order_relaxed);

    void* first = pool.allocate(kRequest, nullptr);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(bucket_pool.stats().live_rounding_waste.load(std::memory_order_relaxed), waste_before);
    pool.deallocate(first, nullptr);
    EXPECT_GE(bucket_pool.stats().bytes_cached.load(std::memory_order_relaxed), kRequest);

    void* second = pool.allocate(kRequest, nullptr);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(second, first);
    EXPECT_GT(bucket_pool.stats().cache_hits.load(std::memory_order_relaxed), hits_before);
    EXPECT_EQ(bucket_pool.stats().live_rounding_waste.load(std::memory_order_relaxed), waste_before);
    pool.deallocate(second, nullptr);

    bucket_pool.trim_exact_cache();
    EXPECT_EQ(bucket_pool.stats().bytes_cached.load(std::memory_order_relaxed), 0u);
    bucket_pool.set_training_active(false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST(AllocatorPolicyTest, SlabThresholdStaysCappedOutsideTraining) {
    int device_count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    if (device_count == 0) {
        GTEST_SKIP() << "No CUDA device available";
    }

    auto& pool = CudaMemoryPool::instance();
    auto& bucket_pool = SizeBucketedPool::instance();
    auto& slabs = GPUSlabAllocator::instance();
    bucket_pool.set_training_active(false);
    bucket_pool.trim_cache();

    void* medium = pool.allocate(16 * 1024, nullptr);
    ASSERT_NE(medium, nullptr);
    EXPECT_FALSE(slabs.owns_pointer(medium));
    pool.deallocate(medium, nullptr);

    void* tiny = pool.allocate(1024, nullptr);
    ASSERT_NE(tiny, nullptr);
    EXPECT_TRUE(slabs.owns_pointer(tiny));
    pool.deallocate(tiny, nullptr);

    bucket_pool.trim_cache();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}
