/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "background_sh.hpp"
#include "camera_ray_cache.hpp"
#include "core/cuda_error.hpp"
#include <algorithm>
#include <list>
#include <mutex>

namespace lfs::training::kernels {
    namespace {
        // One block per 16x16 tile. Dilate occupied tiles by one in all directions.
        __global__ void build_rays(BackgroundShCamera view, uint32_t* rays, uint32_t* bits) {
            const int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
            bool valid = false;
            if (x < view.width && y < view.height) {
                float d[3];
                valid = calibrated_camera_ray(view, x, y, d);
                rays[static_cast<size_t>(y) * view.width + x] =
                    valid ? encode_oct_ray(make_float3(d[0], d[1], d[2])) : kInvalidOctRay;
            }
            if (__syncthreads_or(valid) && threadIdx.x < 3 && threadIdx.y < 3) {
                const unsigned tx = blockIdx.x + threadIdx.x - 1, ty = blockIdx.y + threadIdx.y - 1;
                if (tx < gridDim.x && ty < gridDim.y) {
                    const unsigned i = ty * gridDim.x + tx;
                    atomicOr(bits + i / 32, 1u << (i % 32));
                }
            }
        }

        __global__ void unpack_validity(const uint32_t* rays, uint8_t* valid, size_t pixels) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < pixels)
                valid[i] = rays && rays[i] != kInvalidOctRay;
        }

        struct Entry {
            BackgroundShCamera view;
            int device;
            uint32_t* data = nullptr;
            cudaEvent_t ready = nullptr;
            ~Entry() {
                if (ready)
                    core::ensure_cuda_success(cudaEventDestroy(ready), "cudaEventDestroy", "ray cache",
                                              LFS_SOURCE_SITE_CURRENT(), core::CudaFailureDisposition::LogOnly);
                // cudaFree of legacy cudaMalloc storage waits for all submitted readers.
                if (data)
                    core::ensure_cuda_success(cudaFree(data), "cudaFree", "ray cache", LFS_SOURCE_SITE_CURRENT(),
                                              core::CudaFailureDisposition::LogOnly);
            }

            bool matches(const BackgroundShCamera& v, int gpu) const {
                return device == gpu && view.model == v.model && view.width == v.width && view.height == v.height &&
                       view.fx == v.fx && view.fy == v.fy && view.cx == v.cx && view.cy == v.cy &&
                       view.native_lens_domain == v.native_lens_domain && view.radial_limit == v.radial_limit &&
                       view.gut_max_angle == v.gut_max_angle && view.num_distortion == v.num_distortion &&
                       std::equal(view.distortion, view.distortion + 12, v.distortion);
            }
        };
        std::mutex mutex;
        std::list<std::shared_ptr<Entry>> cache;
    } // namespace

    void ray_validity(const uint32_t* rays, uint8_t* valid, size_t pixels, cudaStream_t stream) {
        unpack_validity<<<static_cast<unsigned>((pixels + 255) / 256), 256, 0, stream>>>(rays, valid, pixels);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.camera_rays.validity");
    }

    void clear_camera_ray_cache() {
        const std::lock_guard lock(mutex);
        cache.clear();
    }

    CameraRays cache_camera_rays(BackgroundShCamera& view, cudaStream_t stream, int x, int y,
                                 int full_width, int full_height) {
        view.ray_lut = nullptr;
        if (!view.calibrated || !(view.radial_limit > 0.f) || view.width <= 0 || view.height <= 0)
            return {};
        auto key = view;
        key.world_to_camera = nullptr;
        key.width = full_width > 0 ? full_width : view.width;
        key.height = full_height > 0 ? full_height : view.height;
        key.cx += x;
        key.cy += y;
        if (x < 0 || y < 0 || x > key.width - view.width || y > key.height - view.height)
            return {};

        int gpu;
        LFS_CUDA_CHECK(cudaGetDevice(&gpu));
        const std::lock_guard lock(mutex);
        const size_t pixels = static_cast<size_t>(key.width) * key.height;
        auto it = std::find_if(cache.begin(), cache.end(), [&](const auto& e) { return e->matches(key, gpu); });
        if (it == cache.end()) {
            if (cache.size() == 8)
                cache.pop_back();
            const dim3 grid((key.width + 15) / 16, (key.height + 15) / 16);
            const size_t words = (static_cast<size_t>(grid.x) * grid.y + 31) / 32;
            auto e = std::make_shared<Entry>();
            e->view = key;
            e->device = gpu;
            LFS_CUDA_CHECK(cudaMalloc(&e->data, (pixels + words) * sizeof(uint32_t)));
            auto* data = e->data;
            LFS_CUDA_CHECK(cudaMemsetAsync(data + pixels, 0, words * sizeof(uint32_t), stream));
            build_rays<<<grid, dim3(16, 16), 0, stream>>>(key, data, data + pixels);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.camera_rays.build");
            LFS_CUDA_CHECK(cudaEventCreateWithFlags(&e->ready, cudaEventDisableTiming));
            LFS_CUDA_CHECK(cudaEventRecord(e->ready, stream));
            cache.push_front(std::move(e));
        } else {
            LFS_CUDA_CHECK(cudaStreamWaitEvent(stream, (*it)->ready));
            cache.splice(cache.begin(), cache, it);
        }
        const auto& entry = cache.front();
        view.ray_stride = key.width;
        view.ray_lut = entry->data + static_cast<size_t>(y) * key.width + x;
        return {{entry, entry->data}, entry->data + pixels};
    }
} // namespace lfs::training::kernels
