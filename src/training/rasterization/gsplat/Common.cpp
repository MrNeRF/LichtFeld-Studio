/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "Common.h"
#include "GeometryFeatures.h"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/tensor/backend/cuda/runtime/memory_pool.hpp"

#include <algorithm>
#include <exception>
#include <format>
#include <mutex>
#include <vector>

#if LFS_CUDA_FAILURE_INJECTION_ENABLED
#include <atomic>
#endif

namespace gsplat_lfs {

    void* allocate_exact_async_storage(const size_t bytes,
                                       const cudaStream_t stream,
                                       const char* const label) {
        lfs::core::CudaMemoryPool::LabelGuard label_guard(label);
        return lfs::core::allocate_cuda_storage(
            bytes, stream, lfs::core::CudaStorageMode::ExactAsync,
            label, "gsplat exact workspace allocation");
    }

    void release_exact_async_storage(void* const ptr, const cudaStream_t stream) noexcept {
        lfs::core::safe_cuda_pool_deallocate(ptr, stream);
    }

    void record_exact_async_stream(void* const ptr, const cudaStream_t stream) noexcept {
        lfs::core::CudaMemoryPool::instance().record_stream(ptr, stream);
    }

    namespace {
        // Process-wide camera-space rays by intrinsics, least recently used first. Shared across
        // training and GUI metrics threads so physical cameras are cached once and reclaimed on
        // device memory pressure. A hit costs no allocation, no memory query and no kernel launch.
        class GsplatCameraRayOctCache {
        public:
            std::shared_ptr<const CameraRayOctEntry> ensure(const CameraRayCacheKey& key,
                                                            const float* const K,
                                                            const float* const radial,
                                                            const float* const tangential,
                                                            const float* const thin_prism,
                                                            const cudaStream_t stream) {
                register_pressure_client();
                std::shared_ptr<const CameraRayOctEntry> hit_entry;
                {
                    std::lock_guard lock(mutex_);
                    const auto hit = std::ranges::find(slots_, key, &Slot::key);
                    if (hit != slots_.end()) {
                        std::rotate(hit, hit + 1, slots_.end());
                        hit_entry = slots_.back().entry;
                    }
                }
                if (hit_entry) {
                    hit_entry->prepare_for_stream(stream);
                    return hit_entry;
                }
                if (key.width == 0 || key.height == 0)
                    return {};
#if LFS_CUDA_FAILURE_INJECTION_ENABLED
                // The cache is optional; forced failures are meant for required allocations.
                if (cuda_allocation_failure_is_forced())
                    return {};
#endif
                const size_t bytes = checked_bytes(
                    checked_multiply(key.width, key.height, "gsplat camera ray pixels"),
                    sizeof(float2), "gsplat camera rays");
                constexpr size_t kMinFreeHeadroom = size_t{512} << 20;
                size_t free_bytes = 0;
                size_t total_bytes = 0;
                if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return {};
                }
                const Budget budget = budget_for(total_bytes);
                if (bytes > budget.bytes)
                    return {};

                // Evict outside any allocation so destructors run unlocked and never re-enter
                // this mutex through MemoryPressureCoordinator.
                std::vector<std::shared_ptr<const CameraRayOctEntry>> evicted;
                bool has_headroom = false;
                {
                    std::lock_guard lock(mutex_);
                    size_t available = free_bytes;
                    const auto lacks_headroom = [&] { return available < bytes + kMinFreeHeadroom; };
                    while (!slots_.empty() &&
                           (cached_bytes_ + bytes > budget.bytes || slots_.size() >= budget.entries ||
                            lacks_headroom())) {
                        auto oldest = std::move(slots_.front().entry);
                        const size_t entry_bytes = oldest->buffer.size();
                        // A render context may still hold the entry; its memory is not free yet.
                        if (oldest.use_count() == 1)
                            available += entry_bytes;
                        cached_bytes_ -= entry_bytes;
                        slots_.erase(slots_.begin());
                        evicted.push_back(std::move(oldest));
                    }
                    has_headroom = !lacks_headroom();
                }
                evicted.clear();
                if (!has_headroom)
                    return {};

                std::shared_ptr<CameraRayOctEntry> entry;
                try {
                    entry = std::make_shared<CameraRayOctEntry>(bytes, stream);
                    launch_precompute_camera_rays_oct(K, key.model, radial, tangential, thin_prism,
                                                      key.width, key.height,
                                                      entry->buffer.as<float2>(), stream);
                    LFS_CUDA_CHECK(
                        cudaEventCreateWithFlags(&entry->ready_event, cudaEventDisableTiming));
                    LFS_CUDA_CHECK(cudaEventRecord(entry->ready_event, stream));
                } catch (const std::exception& e) {
                    (void)cudaGetLastError();
                    LOG_WARN("Camera ray cache population of {} bytes failed; computing rays per pass: {}",
                             bytes, e.what());
                    return {};
                }

                std::shared_ptr<const CameraRayOctEntry> existing;
                {
                    std::lock_guard lock(mutex_);
                    const auto hit = std::ranges::find(slots_, key, &Slot::key);
                    if (hit != slots_.end()) {
                        std::rotate(hit, hit + 1, slots_.end());
                        existing = slots_.back().entry;
                    } else {
                        while (!slots_.empty() &&
                               (cached_bytes_ + bytes > budget.bytes || slots_.size() >= budget.entries)) {
                            auto oldest = std::move(slots_.front().entry);
                            cached_bytes_ -= oldest->buffer.size();
                            slots_.erase(slots_.begin());
                            evicted.push_back(std::move(oldest));
                        }
                        slots_.push_back({key, entry});
                        cached_bytes_ += bytes;
                    }
                }
                evicted.clear();
                if (existing) {
                    entry.reset();
                    existing->prepare_for_stream(stream);
                    return existing;
                }
                return entry;
            }

            [[nodiscard]] size_t estimate_reclaimable(const int device) const {
                std::lock_guard lock(mutex_);
                size_t reclaimable = 0;
                for (const auto& slot : slots_) {
                    if (slot.key.device == device && slot.entry.use_count() == 1)
                        reclaimable += slot.entry->buffer.size();
                }
                return reclaimable;
            }

            size_t shrink_device(const int device) {
                std::vector<std::shared_ptr<const CameraRayOctEntry>> evicted;
                size_t released = 0;
                {
                    std::lock_guard lock(mutex_);
                    auto it = slots_.begin();
                    while (it != slots_.end()) {
                        if (it->key.device == device) {
                            const size_t entry_bytes = it->entry->buffer.size();
                            cached_bytes_ -= entry_bytes;
                            if (it->entry.use_count() == 1)
                                released += entry_bytes;
                            evicted.push_back(std::move(it->entry));
                            it = slots_.erase(it);
                        } else {
                            ++it;
                        }
                    }
                }
                evicted.clear();
                return released;
            }

            [[nodiscard]] size_t entries() const noexcept {
                std::lock_guard lock(mutex_);
                return slots_.size();
            }

            bool release() noexcept {
                std::vector<Slot> dropped;
                {
                    std::lock_guard lock(mutex_);
                    dropped.swap(slots_);
                    cached_bytes_ = 0;
                }
                dropped.clear();
                return true;
            }

        private:
            struct Slot {
                CameraRayCacheKey key;
                std::shared_ptr<const CameraRayOctEntry> entry;
            };

            struct Budget {
                size_t bytes;
                size_t entries;
            };

            static Budget budget_for(const size_t total_device_bytes) {
                if (total_device_bytes >= (size_t{16} << 30))
                    return {size_t{384} << 20, 8};
                if (total_device_bytes >= (size_t{9} << 30))
                    return {size_t{256} << 20, 6};
                return {size_t{128} << 20, 4};
            }

            void register_pressure_client() {
                if (lfs::core::gpu_process_teardown_started())
                    return;
                std::call_once(pressure_registered_, [this] {
                    lfs::core::MemoryPressureCoordinator::instance().register_client(
                        lfs::core::PressureClient{
                            .name = "gsplat-camera-ray-cache",
                            .priority = 5,
                            .domain = lfs::core::MemoryDomain::CudaDevice,
                            .affinity = lfs::core::PressureAffinity::ImmediateThreadSafe,
                            .estimate =
                                [this](const lfs::core::PressureRequest& req) -> size_t {
                                return estimate_reclaimable(req.device);
                            },
                            .shrink =
                                [this](const lfs::core::PressureRequest& req) {
                                    return lfs::core::ReclaimResult{
                                        .logical_bytes_released = shrink_device(req.device)};
                                },
                        });
                });
            }

            mutable std::mutex mutex_;
            std::once_flag pressure_registered_;
            std::vector<Slot> slots_;
            size_t cached_bytes_ = 0;
        };

        GsplatCameraRayOctCache& camera_ray_oct_cache() {
            static GsplatCameraRayOctCache cache;
            return cache;
        }
    } // namespace

    void* GrowOnlyWorkspaceBuffer::ensure(const size_t bytes, const cudaStream_t stream,
                                          const char* const label) {
        if (bytes == 0) {
            return nullptr;
        }
        if (bytes <= capacity_bytes && buffer) {
            buffer.bind_stream(stream);
            return buffer.get();
        }
        StreamOrderedDeviceBuffer replacement(bytes, stream, label);
        buffer = std::move(replacement);
        capacity_bytes = bytes;
        ++growth_generation;
        return buffer.get();
    }

    bool GrowOnlyWorkspaceBuffer::release() noexcept {
        buffer.reset();
        capacity_bytes = 0;
        return !buffer;
    }

    void* ensure_gsplat_cub_workspace(Workspace& saved, const size_t bytes, const cudaStream_t stream) {
        return saved.cub.ensure(bytes, stream, "rasterizer.gsplat.cub_workspace");
    }

    void* ensure_gsplat_color_grad_workspace(Workspace& saved, const size_t bytes, const cudaStream_t stream) {
        return saved.color_grad.ensure(bytes, stream, "rasterizer.gsplat.color_gradients");
    }

    void* ensure_gsplat_ray_workspace(Workspace& saved, const size_t bytes, const cudaStream_t stream) {
        return saved.ray.ensure(bytes, stream, "rasterizer.gsplat.ray_workspace");
    }

    bool release_gsplat_camera_ray_cache() noexcept {
        return camera_ray_oct_cache().release();
    }

    CameraRayOctEntry::CameraRayOctEntry(const size_t bytes, const cudaStream_t stream)
        : buffer(bytes, stream, "rasterizer.gsplat.camera_rays_oct") {
        // Pool tracks home/extra streams; clear the local hint so destruction never uses a
        // retired stream handle if the buffer outlives its populating stream.
        buffer.clear_stream_hint();
    }

    CameraRayOctEntry::~CameraRayOctEntry() {
        if (ready_event == nullptr || lfs::core::gpu_process_teardown_started())
            return;
        const cudaError_t status = cudaEventDestroy(ready_event);
        if (status != cudaSuccess && status != cudaErrorCudartUnloading) {
            lfs::core::ensure_cuda_success(
                status, "cudaEventDestroy(gsplat camera rays)", {},
                LFS_SOURCE_SITE_CURRENT(),
                lfs::core::CudaFailureDisposition::LogOnlyNoLatch);
        }
    }

    void CameraRayOctEntry::prepare_for_stream(const cudaStream_t stream) const {
        if (ready_event != nullptr && !ready_completed.load(std::memory_order_acquire)) {
            const cudaError_t status = cudaEventQuery(ready_event);
            if (status == cudaSuccess) {
                ready_completed.store(true, std::memory_order_release);
            } else {
                if (status != cudaErrorNotReady)
                    (void)cudaGetLastError();
                LFS_CUDA_CHECK(cudaStreamWaitEvent(stream, ready_event, 0));
            }
        }
        // Always record the stream with the memory pool: release_stream() may have re-homed the
        // allocation to null while a recreated stream reused the same handle address.
        buffer.record_stream(stream);
    }

    std::shared_ptr<const CameraRayOctEntry> ensure_gsplat_camera_rays_oct(
        const CameraRayCacheKey& key,
        const float* const K,
        const float* const radial,
        const float* const tangential,
        const float* const thin_prism,
        const cudaStream_t stream) {
        return camera_ray_oct_cache().ensure(key, K, radial, tangential, thin_prism, stream);
    }

    size_t gsplat_camera_ray_cache_entries() noexcept {
        return camera_ray_oct_cache().entries();
    }

#if LFS_CUDA_FAILURE_INJECTION_ENABLED
    namespace {
        std::atomic_bool force_cuda_allocation_failure{false};
    }

    void set_cuda_allocation_failure_for_testing(const bool fail) {
        force_cuda_allocation_failure.store(fail, std::memory_order_relaxed);
    }

    bool cuda_allocation_failure_is_forced() {
        return force_cuda_allocation_failure.load(std::memory_order_relaxed);
    }
#endif

} // namespace gsplat_lfs
