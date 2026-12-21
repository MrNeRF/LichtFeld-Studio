/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "background_sh.hpp"
#include "camera_ray_cache.hpp"
#include "core/crash_handler.hpp"
#include "core/cuda_error.hpp"
#include <algorithm>
#include <mutex>
#include <vector>

namespace lfs::training::kernels {
    namespace {
        // One block per 16x16 tile. Dilate occupied tiles by one in all directions.
        __global__ void build_rays(BackgroundShCamera view, uint32_t* rays, uint32_t* bits, uint8_t* validity) {
            const int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
            bool valid = false;
            if (x < view.width && y < view.height) {
                float d[3];
                valid = calibrated_camera_ray(view, x, y, d);
                const auto i = static_cast<size_t>(y) * view.width + x;
                if (rays)
                    rays[i] = valid ? encode_oct_ray(make_float3(d[0], d[1], d[2])) : kInvalidOctRay;
                else
                    validity[i] = valid;
            }
            if (rays)
                return;
            if (__syncthreads_or(valid) && threadIdx.x < 3 && threadIdx.y < 3) {
                const unsigned tx = blockIdx.x + threadIdx.x - 1, ty = blockIdx.y + threadIdx.y - 1;
                if (tx < gridDim.x && ty < gridDim.y) {
                    const unsigned i = ty * gridDim.x + tx;
                    atomicOr(bits + i / 32, 1u << (i % 32));
                }
            }
        }

        struct Artifact {
            uint32_t* data = nullptr;
            cudaEvent_t ready = nullptr;
        };

        struct Entry {
            BackgroundShCamera view;
            int device;
            Artifact support, rays;

            ~Entry() {
                if ((!support.data && !rays.data) || core::gpu_process_teardown_started() ||
                    core::cuda_is_unavailable() || core::cuda_device_lost())
                    return;
                int previous;
                if (cudaGetDevice(&previous) != cudaSuccess ||
                    (previous != device && cudaSetDevice(device) != cudaSuccess))
                    return;
                // Legacy cudaMalloc storage waits for all submitted readers on free.
                for (auto artifact : {support, rays}) {
                    if (core::cuda_is_unavailable() || core::cuda_device_lost())
                        return;
                    if (artifact.ready)
                        core::ensure_cuda_success(cudaEventDestroy(artifact.ready), "cudaEventDestroy", "ray cache",
                                                  LFS_SOURCE_SITE_CURRENT(), core::CudaFailureDisposition::LogOnly);
                    if (artifact.data && !core::cuda_is_unavailable() && !core::cuda_device_lost())
                        core::ensure_cuda_success(cudaFree(artifact.data), "cudaFree", "ray cache",
                                                  LFS_SOURCE_SITE_CURRENT(), core::CudaFailureDisposition::LogOnly);
                }
                if (previous != device && !core::cuda_is_unavailable() && !core::cuda_device_lost())
                    core::ensure_cuda_success(cudaSetDevice(previous), "cudaSetDevice", "ray cache",
                                              LFS_SOURCE_SITE_CURRENT(), core::CudaFailureDisposition::LogOnly);
            }

            bool matches(const BackgroundShCamera& v, int gpu) const {
                return device == gpu && view.model == v.model && view.width == v.width && view.height == v.height &&
                       view.fx == v.fx && view.fy == v.fy && view.cx == v.cx && view.cy == v.cy &&
                       view.native_lens_domain == v.native_lens_domain && view.radial_limit == v.radial_limit &&
                       view.gut_max_angle == v.gut_max_angle && view.num_distortion == v.num_distortion &&
                       std::equal(view.distortion, view.distortion + 12, v.distortion);
            }
        };
        struct CacheState {
            std::mutex mutex;
            std::vector<std::shared_ptr<Entry>> entries;
        };

        CacheState& cache_state() {
            // Explicitly cleared by the trainer. Never call CUDA from static destruction.
            static auto* state = new CacheState{};
            return *state;
        }

        size_t tile_words(dim3 grid) { return (static_cast<size_t>(grid.x) * grid.y + 31) / 32; }

        std::shared_ptr<Entry> acquire(BackgroundShCamera key, cudaStream_t stream, bool rays, size_t* ray_bytes = nullptr) {
            int gpu;
            LFS_CUDA_CHECK(cudaGetDevice(&gpu));
            key.world_to_camera = nullptr;
            key.ray_lut = nullptr;
            auto& [mutex, cache] = cache_state();
            std::shared_ptr<Entry> evicted; // Destroy only after unlocking.
            const std::lock_guard lock(mutex);
            auto it = std::find_if(cache.begin(), cache.end(), [&](const auto& e) { return e->matches(key, gpu); });
            if (it == cache.end()) {
                auto e = std::make_shared<Entry>();
                e->view = key;
                e->device = gpu;
                cache.insert(cache.begin(), std::move(e));
            } else {
                std::rotate(cache.begin(), it, it + 1);
            }
            const auto& entry = cache.front();
            const size_t pixels = static_cast<size_t>(key.width) * key.height;
            if (ray_bytes)
                *ray_bytes = entry->rays.data ? pixels * sizeof(uint32_t) : 0;
            auto& artifact = rays ? entry->rays : entry->support;
            if (artifact.ready) {
                LFS_CUDA_CHECK(cudaStreamWaitEvent(stream, artifact.ready));
                return entry;
            }
            const dim3 grid((key.width + 15) / 16, (key.height + 15) / 16);
            const size_t words = tile_words(grid);
            try {
                LFS_CUDA_CHECK(cudaMalloc(&artifact.data, rays ? pixels * sizeof(uint32_t) : words * sizeof(uint32_t) + pixels));
                if (!rays)
                    LFS_CUDA_CHECK(cudaMemsetAsync(artifact.data, 0, words * sizeof(uint32_t), stream));
                build_rays<<<grid, dim3(16, 16), 0, stream>>>(
                    key, rays ? artifact.data : nullptr, rays ? nullptr : artifact.data,
                    rays ? nullptr : reinterpret_cast<uint8_t*>(artifact.data + words));
                LFS_CUDA_LAUNCH_CHECK(stream, "training.camera_rays.build");
                LFS_CUDA_CHECK(cudaEventCreateWithFlags(&artifact.ready, cudaEventDisableTiming));
                LFS_CUDA_CHECK(cudaEventRecord(artifact.ready, stream));
            } catch (...) {
                evicted = std::move(cache.front());
                cache.erase(cache.begin());
                throw;
            }
            if (cache.size() > 8) {
                evicted = std::move(cache.back());
                cache.pop_back();
            }
            return entry;
        }
    } // namespace

    void clear_camera_ray_cache() {
        auto& [mutex, cache] = cache_state();
        std::vector<std::shared_ptr<Entry>> evicted;
        const std::lock_guard lock(mutex);
        evicted.swap(cache);
    }

    CameraSupport cache_camera_support(const BackgroundShCamera& view, cudaStream_t stream) {
        if (!view.calibrated || !(view.radial_limit > 0.f) || view.width <= 0 || view.height <= 0)
            return {};
        size_t ray_bytes = 0;
        const auto entry = acquire(view, stream, false, &ray_bytes);
        auto* bits = entry->support.data;
        const dim3 grid((view.width + 15) / 16, (view.height + 15) / 16);
        return {{entry, reinterpret_cast<uint8_t*>(bits + tile_words(grid))}, bits, ray_bytes};
    }

    CameraRays cache_camera_rays(BackgroundShCamera& view, cudaStream_t stream, int x, int y,
                                 int full_width, int full_height) {
        view.ray_lut = nullptr;
        if (!view.calibrated || !(view.radial_limit > 0.f) || view.width <= 0 || view.height <= 0)
            return {};
        auto key = view;
        key.width = full_width > 0 ? full_width : view.width;
        key.height = full_height > 0 ? full_height : view.height;
        key.cx += x;
        key.cy += y;
        if (x < 0 || y < 0 || x > key.width - view.width || y > key.height - view.height)
            return {};

        const auto entry = acquire(key, stream, true);
        view.ray_stride = key.width;
        view.ray_lut = entry->rays.data + static_cast<size_t>(y) * key.width + x;
        return {{entry, entry->rays.data}};
    }
} // namespace lfs::training::kernels
