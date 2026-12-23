/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/alloc_counter.hpp"
#include "core/assert.hpp"
#include "core/checked_arithmetic.hpp"
#include "core/crash_handler.hpp"
#include "core/cuda_allocation.hpp"
#include "core/cuda_error.hpp"
#include "core/memory_pressure.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

// cuda.h defines CUDA_VERSION which GLM needs to detect CUDA version properly
// Must be included before any GLM headers
#include <cuda.h>
#include <cuda_runtime.h>

#include <glm/gtc/type_ptr.hpp>

#ifndef LFS_CUDA_FAILURE_INJECTION_ENABLED
#define LFS_CUDA_FAILURE_INJECTION_ENABLED 0
#endif

//
// Camera Types (at global scope for compatibility with Cameras.cuh)
//
#ifndef _GSPLAT_CAMERA_MODEL_TYPE_DEFINED
#define _GSPLAT_CAMERA_MODEL_TYPE_DEFINED
enum CameraModelType {
    PINHOLE = 0,
    ORTHO = 1,
    FISHEYE = 2,
    EQUIRECTANGULAR = 3,
    THIN_PRISM_FISHEYE = 4
};
#endif

#ifndef _GSPLAT_SHUTTER_TYPE_DEFINED
#define _GSPLAT_SHUTTER_TYPE_DEFINED
enum class ShutterType {
    ROLLING_TOP_TO_BOTTOM,
    ROLLING_LEFT_TO_RIGHT,
    ROLLING_BOTTOM_TO_TOP,
    ROLLING_RIGHT_TO_LEFT,
    GLOBAL
};
#endif

#ifndef _GSPLAT_UNSCENTED_TRANSFORM_PARAMS_DEFINED
#define _GSPLAT_UNSCENTED_TRANSFORM_PARAMS_DEFINED
struct UnscentedTransformParameters {
    float alpha = 0.1f;
    float beta = 2.f;
    float kappa = 0.f;
    float in_image_margin_factor = 0.1f;
    bool require_all_sigma_points_valid = true;
};
#endif

namespace gsplat_lfs {

    void* allocate_exact_async_storage(size_t bytes, cudaStream_t stream, const char* label);
    void release_exact_async_storage(void* ptr, cudaStream_t stream) noexcept;
    void record_exact_async_stream(void* ptr, cudaStream_t stream) noexcept;

// Redundant pointer validation is debug-only; public tensor/device contracts are
// established by the caller before this low-level backend boundary.
#ifdef DEBUG_BUILD
    inline void debug_validate_cuda_pointer(const void* pointer, const std::string_view name) {
        LFS_VALIDATE_CUDA_DEVICE_POINTER(pointer, name);
    }
#else
    inline void debug_validate_cuda_pointer(const void*, std::string_view) {}
#endif

    inline size_t checked_multiply(const size_t lhs,
                                   const size_t rhs,
                                   const std::string_view quantity) {
        return lfs::core::checked_product(lhs, rhs, quantity);
    }

    inline size_t checked_bytes(const size_t count,
                                const size_t element_size,
                                const std::string_view allocation) {
        return lfs::core::checked_product(count, element_size, allocation);
    }

#if LFS_CUDA_FAILURE_INJECTION_ENABLED
    void set_cuda_allocation_failure_for_testing(bool fail);
    bool cuda_allocation_failure_is_forced();

    inline void maybe_inject_cuda_allocation_failure(const std::string_view label) {
        if (cuda_allocation_failure_is_forced()) [[unlikely]] {
            LFS_ASSERT_MSG(
                false,
                lfs::core::detail::format_cuda_safe(
                    "CUDA allocation for '{}' failed (injected)", label));
        }
    }
#else
    inline void maybe_inject_cuda_allocation_failure(std::string_view) noexcept {}
#endif

    // Exact, stream-ordered ownership for gsplat's retained workspaces. The
    // exact tier bypasses bucket rounding while the pool still records every
    // allocation in the VRAM ledger and routes release through the serving
    // stream. A reused workspace records any newly participating stream.
    class ExactAsyncDeviceBuffer {
    public:
        ExactAsyncDeviceBuffer() = default;
        explicit ExactAsyncDeviceBuffer(const char* label) : label_(label) {}
        ExactAsyncDeviceBuffer(const size_t bytes, const cudaStream_t stream, const char* label)
            : label_(label) {
            allocate_exact(bytes, stream);
        }
        ExactAsyncDeviceBuffer(const ExactAsyncDeviceBuffer&) = delete;
        ExactAsyncDeviceBuffer& operator=(const ExactAsyncDeviceBuffer&) = delete;
        ExactAsyncDeviceBuffer(ExactAsyncDeviceBuffer&& other) noexcept
            : ptr_(std::exchange(other.ptr_, nullptr)),
              bytes_(std::exchange(other.bytes_, 0)),
              stream_(std::exchange(other.stream_, nullptr)),
              label_(other.label_) {}
        ExactAsyncDeviceBuffer& operator=(ExactAsyncDeviceBuffer&& other) noexcept {
            if (this != &other) {
                reset();
                ptr_ = std::exchange(other.ptr_, nullptr);
                bytes_ = std::exchange(other.bytes_, 0);
                stream_ = std::exchange(other.stream_, nullptr);
                label_ = other.label_;
            }
            return *this;
        }
        ~ExactAsyncDeviceBuffer() { reset(); }

        void bind_stream(cudaStream_t stream) {
            if (ptr_ && stream != stream_) {
                record_exact_async_stream(ptr_, stream);
            }
            stream_ = stream;
        }

        void record_stream(cudaStream_t stream) const noexcept {
            if (ptr_) {
                record_exact_async_stream(ptr_, stream);
            }
        }

        void clear_stream_hint() noexcept { stream_ = nullptr; }

        void allocate_exact(const size_t bytes, const cudaStream_t stream) {
            LFS_ASSERT_MSG(ptr_ == nullptr && bytes_ == 0,
                           "gsplat exact workspace must be empty before allocation");
            LFS_ASSERT_MSG(bytes > 0, "gsplat exact workspace cannot allocate zero bytes");
            maybe_inject_cuda_allocation_failure(label_);
            ptr_ = allocate_exact_async_storage(bytes, stream, label_);
            LFS_ASSERT_MSG(ptr_ != nullptr, "gsplat exact workspace allocation returned null");
            bytes_ = bytes;
            stream_ = stream;
        }

        void reset() noexcept {
            if (!ptr_) {
                return;
            }
            void* const ptr = std::exchange(ptr_, nullptr);
            bytes_ = 0;
            if (lfs::core::gpu_process_teardown_started()) {
                stream_ = nullptr;
                return;
            }
            release_exact_async_storage(ptr, stream_);
            stream_ = nullptr;
        }

        [[nodiscard]] void* get() const noexcept { return ptr_; }
        template <typename T>
        [[nodiscard]] T* as() const noexcept {
            return static_cast<T*>(ptr_);
        }
        [[nodiscard]] size_t size() const noexcept { return bytes_; }
        [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

    private:
        void* ptr_ = nullptr;
        size_t bytes_ = 0;
        cudaStream_t stream_ = nullptr;
        const char* label_ = "rasterizer.gsplat.workspace";
    };

    using StreamOrderedDeviceBuffer = ExactAsyncDeviceBuffer;

    /// Grow-only CUB temp storage shared by gsplat scan/sort (thread-local).
    /// Returns a workspace of at least @p bytes; never shrinks until release.
    [[nodiscard]] void* ensure_gsplat_cub_workspace(size_t bytes, cudaStream_t stream);
    [[nodiscard]] size_t gsplat_cub_workspace_capacity_bytes() noexcept;
    [[nodiscard]] uint64_t gsplat_cub_workspace_growth_generation() noexcept;
    bool release_gsplat_cub_workspace() noexcept;

    /// Grow-only intermediate for fused SH backward color grads (thread-local).
    /// Replaces per-backward StreamOrderedDeviceBuffer malloc/free of C×N×ch floats.
    [[nodiscard]] void* ensure_gsplat_color_grad_workspace(size_t bytes, cudaStream_t stream);
    bool release_gsplat_color_grad_workspace() noexcept;

    /// Grow-only per-pixel world rays for one row band (thread-local).
    [[nodiscard]] void* ensure_gsplat_ray_workspace(size_t bytes, cudaStream_t stream);
    /// Releases this thread's ray workspace (strictly TLS; makes no CUDA calls when unused).
    bool release_gsplat_ray_workspace() noexcept;

    /// Everything camera-space rays depend on. Floats are compared by their bits.
    struct CameraRayCacheKey {
        int device = 0;
        CameraModelType model = PINHOLE;
        uint32_t width = 0;
        uint32_t height = 0;
        std::array<uint32_t, 4> k_bits{}; // K[0][0], K[1][1], K[0][2], K[1][2]
        uint8_t has_radial = 0;
        uint8_t has_tangential = 0;
        uint8_t has_thin_prism = 0;
        std::array<uint32_t, 6> radial_bits{};
        std::array<uint32_t, 2> tangential_bits{};
        std::array<uint32_t, 4> thin_prism_bits{};

        bool operator==(const CameraRayCacheKey&) const = default;
    };

    /// Octahedral camera-space rays of one camera, [height, width] float2. Whoever holds the
    /// shared pointer keeps the buffer alive, also after the cache dropped it.
    class CameraRayOctEntry {
    public:
        CameraRayOctEntry(size_t bytes, cudaStream_t stream);
        ~CameraRayOctEntry();
        CameraRayOctEntry(const CameraRayOctEntry&) = delete;
        CameraRayOctEntry& operator=(const CameraRayOctEntry&) = delete;

        [[nodiscard]] const float2* data() const noexcept { return buffer.as<const float2>(); }

        /// Orders reads on @p stream after the rays were written and records the stream, so the
        /// memory pool frees the buffer only after those reads. Call before every use.
        void prepare_for_stream(cudaStream_t stream) const;

        mutable ExactAsyncDeviceBuffer buffer;
        cudaEvent_t ready_event = nullptr; // recorded on the populating stream once the rays are written
        mutable std::atomic<bool> ready_completed{false};
    };

    /// Camera rays for @p key from a process-wide LRU cache, computed on a miss from the device
    /// pointers. Null when the rays do not fit the memory budget; callers then compute rays per
    /// pass. Registered with MemoryPressureCoordinator so OOM recovery reclaims idle entries.
    [[nodiscard]] std::shared_ptr<const CameraRayOctEntry> ensure_gsplat_camera_rays_oct(
        const CameraRayCacheKey& key,
        const float* K,
        const float* radial,
        const float* tangential,
        const float* thin_prism,
        cudaStream_t stream);
    [[nodiscard]] size_t gsplat_camera_ray_cache_entries() noexcept;
    /// Releases every entry from the process-wide camera ray cache (live render contexts keep
    /// their own shared_ptr alive until destroyed).
    bool release_gsplat_camera_ray_cache() noexcept;

    /// Run a CUB query+execute pair against the pooled grow-only workspace.
    template <typename Operation>
    void run_cub_operation(const std::string_view name,
                           const cudaStream_t stream,
                           Operation&& operation) {
        size_t workspace_bytes = 0;
        LFS_CUDA_CHECK_MSG(operation(nullptr, workspace_bytes),
                           "{} workspace query", name);
        LFS_ASSERT_MSG(
            workspace_bytes > 0,
            std::string(name) + " returned an empty workspace for a nonempty operation");
        void* const workspace = ensure_gsplat_cub_workspace(workspace_bytes, stream);
        size_t storage_bytes = workspace_bytes;
        LFS_CUDA_CHECK_MSG(operation(workspace, storage_bytes),
                           "gsplat CUB workspace operation: {}", name);
    }

    //
    // Convenience typedefs for CUDA types
    //
    using vec2 = glm::vec<2, float>;
    using vec3 = glm::vec<3, float>;
    using vec4 = glm::vec<4, float>;
    using mat2 = glm::mat<2, 2, float>;
    using mat3 = glm::mat<3, 3, float>;
    using mat4 = glm::mat<4, 4, float>;
    using mat3x2 = glm::mat<3, 2, float>;

#define N_THREADS_PACKED 256
#define ALPHA_THRESHOLD  (1.f / 255.f)

} // namespace gsplat_lfs
