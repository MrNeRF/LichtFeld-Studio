/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "buffer_utils.h"
#include "core/crash_handler.hpp"
#include "core/cuda/radix_sort.cuh"
#include "forward.h"
#include "helper_math.h"
#include "kernels_forward.cuh"
#include "rasterization_config.h"
#include "utils.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <functional>
#include <iterator>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace fast_lfs::rasterization::detail {
    // Random-access iterator that gathers counts[order[i]] inside cub::DeviceScan::InclusiveSum,
    // eliminating the standalone gather_depth_ordered_counts_cu pass.
    struct GatherU32Iterator {
        using iterator_category = std::random_access_iterator_tag;
        using value_type = uint;
        using difference_type = std::ptrdiff_t;
        using pointer = const uint*;
        using reference = uint;

        const uint* order = nullptr;
        const uint* counts = nullptr;

        __host__ __device__ __forceinline__ uint operator*() const {
            return counts[*order];
        }
        __host__ __device__ __forceinline__ uint operator[](const difference_type i) const {
            return counts[order[i]];
        }
        __host__ __device__ __forceinline__ GatherU32Iterator& operator++() {
            ++order;
            return *this;
        }
        __host__ __device__ __forceinline__ GatherU32Iterator operator++(int) {
            GatherU32Iterator prev = *this;
            ++order;
            return prev;
        }
        __host__ __device__ __forceinline__ GatherU32Iterator& operator+=(const difference_type n) {
            order += n;
            return *this;
        }
        __host__ __device__ __forceinline__ GatherU32Iterator operator+(const difference_type n) const {
            return {order + n, counts};
        }
        __host__ __device__ __forceinline__ difference_type operator-(const GatherU32Iterator& other) const {
            return order - other.order;
        }
        __host__ __device__ __forceinline__ bool operator==(const GatherU32Iterator& other) const {
            return order == other.order;
        }
        __host__ __device__ __forceinline__ bool operator!=(const GatherU32Iterator& other) const {
            return order != other.order;
        }
    };
} // namespace fast_lfs::rasterization::detail

namespace {
    namespace raster = fast_lfs::rasterization;
    using fast_lfs::rasterization::detail::GatherU32Iterator;
    static_assert(sizeof(raster::InstanceKey) == sizeof(uint64_t));
    static_assert(sizeof(raster::InstanceKey) == 8);

    // Both blend variants consume these indirections. Check them before either
    // launch, while the ordered list is immutable and no block barriers are live.
    __global__ void validateNativeLensBlend(const uint2* ranges, const uint* order, const uint* indices,
                                            const uint* work, const bool indices_are_work,
                                            uint tiles, uint instances, uint primitives, uint visible,
                                            raster::FastGSForwardStatus* status) {
        const uint tile = order ? order[blockIdx.x] : blockIdx.x;
        if (tile >= tiles) {
            if (!threadIdx.x)
                raster::report_fastgs_status(status, raster::kFastGSForwardStatusTileIndexOutOfRange,
                                             blockIdx.x, tile, tile, {}, tiles, tile);
            return;
        }
        const auto range = ranges[tile];
        if (range.x > range.y || range.y > instances) {
            if (!threadIdx.x)
                raster::report_fastgs_status(status, raster::kFastGSForwardStatusTileInstanceRangeOutOfRange,
                                             blockIdx.x, tile, range.x, {}, instances, range.y);
            return;
        }
        for (uint i = range.x + threadIdx.x; i < range.y; i += blockDim.x) {
            const uint raw_id = indices[i];
            const uint slot = indices_are_work ? raw_id : (raw_id < primitives ? work[raw_id] : ~0u);
            if (slot >= visible)
                raster::report_fastgs_status(status, raster::kFastGSForwardStatusPrimitiveIndexOutOfRange,
                                             raw_id, tile, i, make_uint4(range.x, range.y, primitives, visible), visible, slot);
        }
    }

    // Publishes the preprocess counts to mapped host memory from the compute queue. A 32-byte
    // cudaMemcpyAsync would occupy the copy engine until preprocess finishes and hold back the
    // data loader's image uploads queued behind it.
    __global__ void __launch_bounds__(1) publish_scan_header_cu(const raster::ScanHeader* __restrict__ counts,
                                                                raster::ScanHeader* __restrict__ host_counts) {
        *host_counts = *counts;
    }

    constexpr size_t kCubWorkspaceAlignment = 256;
    static_assert((kCubWorkspaceAlignment & (kCubWorkspaceAlignment - 1)) == 0);

    [[nodiscard]] size_t aligned_cub_workspace_offset(const size_t data_bytes) {
        constexpr size_t padding = kCubWorkspaceAlignment - 1;
        if (data_bytes > std::numeric_limits<size_t>::max() - padding) {
            throw std::overflow_error("FastGS CUB workspace alignment overflow");
        }
        return (data_bytes + padding) & ~padding;
    }

    // Small bucketed cache for CUB temporary-storage queries (keyed by device, op tag,
    // end_bit, and quantized count). Eliminates repeated cudaGetDevice/attribute queries
    // on the hot forward path while keeping deterministic, exact-upper-bound sizing.
    enum class CubQueryTag : std::uint8_t {
        SortU16 = 0,
        SortU32 = 1,
        SortU64 = 2,
        ScanU32 = 3,
        ScanGatherU32 = 4,
    };

    struct CubQueryCacheKey {
        int device = -1;
        CubQueryTag tag = CubQueryTag::SortU16;
        int end_bit = 0;
        int bucket = 0;
        bool operator==(const CubQueryCacheKey&) const = default;
    };

    struct CubQueryCacheEntry {
        CubQueryCacheKey key{};
        size_t bytes = 0;
        bool valid = false;
    };

    [[nodiscard]] int cub_query_bucket(const int n) noexcept {
        if (n <= 4096)
            return n;
        constexpr int kStep = 65536;
        if (n > std::numeric_limits<int>::max() - kStep + 1)
            return n;
        return ((n + kStep - 1) / kStep) * kStep;
    }

    template <typename QueryFn>
    [[nodiscard]] size_t cached_cub_temp_bytes(const CubQueryTag tag, const int end_bit, const int n, QueryFn&& query_fn) {
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) {
            (void)cudaGetLastError();
            device = 0;
        }
        const int bucket = cub_query_bucket(n);
        const CubQueryCacheKey key{device, tag, end_bit, bucket};

        static std::mutex cache_mutex;
        static std::array<CubQueryCacheEntry, 64> cache_entries{};
        static size_t next_slot = 0;

        {
            std::lock_guard<std::mutex> lock(cache_mutex);
            for (const auto& entry : cache_entries) {
                if (entry.valid && entry.key == key)
                    return entry.bytes;
            }
        }

        const size_t bytes = query_fn(bucket);
        {
            std::lock_guard<std::mutex> lock(cache_mutex);
            for (const auto& entry : cache_entries) {
                if (entry.valid && entry.key == key)
                    return entry.bytes;
            }
            cache_entries[next_slot] = CubQueryCacheEntry{key, bytes, true};
            next_slot = (next_slot + 1u) % cache_entries.size();
        }
        return bytes;
    }

    // FastGS sort storage places keys before values on 256-byte boundaries so
    // sorted primitive_indices_current is always >= 2*sizeof(Key)*N >= 4*N bytes
    // past the phase base (disjoint from [0, 4*N) during retain_prefix compaction).
    // When the dead pre-sort phase prefix [0, P_sort) is large enough, primitive_indices_alternate
    // aliases offset 0 directly (saving one full index buffer and giving zero-copy on odd passes).
    template <typename Key>
    struct FastGSSortWorkspace {
        char* base = nullptr;
        uint* aliased_indices_alt = nullptr;
        size_t total_bytes = 0;
        size_t keys_alternate_offset_bytes = 0;
        size_t indices_current_offset_bytes = 0;
        size_t indices_alt_offset_bytes = 0;
        size_t cub_workspace_bytes = 0;
        size_t cub_workspace_offset_bytes = 0;
        int n_instances = 0;

        [[nodiscard]] Key* keys_current() const noexcept {
            return reinterpret_cast<Key*>(base);
        }

        [[nodiscard]] Key* keys_alternate() const noexcept {
            return reinterpret_cast<Key*>(base + keys_alternate_offset_bytes);
        }

        [[nodiscard]] uint* primitive_indices_current() const noexcept {
            return reinterpret_cast<uint*>(base + indices_current_offset_bytes);
        }

        [[nodiscard]] uint* primitive_indices_alternate() const noexcept {
            return aliased_indices_alt ? aliased_indices_alt
                                       : reinterpret_cast<uint*>(base + indices_alt_offset_bytes);
        }

        [[nodiscard]] void* cub_workspace() const noexcept {
            return base ? base + cub_workspace_offset_bytes : nullptr;
        }

        void bind_layout(char* allocation,
                         uint* alt_alias,
                         int instance_count,
                         size_t keys_alt_off,
                         size_t idx_cur_off,
                         size_t idx_alt_off,
                         size_t cub_bytes,
                         size_t cub_offset_bytes,
                         size_t allocation_bytes) {
            LFS_ASSERT_MSG(allocation != nullptr && allocation_bytes > 0,
                           "FastGS sort layout requires a nonempty arena allocation");
            base = allocation;
            aliased_indices_alt = alt_alias;
            n_instances = instance_count;
            keys_alternate_offset_bytes = keys_alt_off;
            indices_current_offset_bytes = idx_cur_off;
            indices_alt_offset_bytes = idx_alt_off;
            cub_workspace_bytes = cub_bytes;
            cub_workspace_offset_bytes = cub_offset_bytes;
            total_bytes = allocation_bytes;
            LFS_ASSERT_MSG(
                cub_workspace_offset_bytes % kCubWorkspaceAlignment == 0,
                "FastGS CUB workspace offset must be 256-byte aligned");
            LFS_ASSERT_MSG(
                reinterpret_cast<std::uintptr_t>(cub_workspace()) %
                        kCubWorkspaceAlignment ==
                    0,
                "FastGS CUB workspace address must be 256-byte aligned");
        }
    };

    // Persistent per-thread mapped host buffer + non-timing event for single-pass scan count readback.
    // Each forward waits for its own counts before it returns or throws, so a thread never has two writers.
    struct PinnedScanHeaderCache {
        raster::ScanHeader* ptr = nullptr;
        raster::ScanHeader* mapped = nullptr;
        cudaEvent_t event = nullptr;
        int event_device = -1;
        bool init_attempted = false;

        raster::ScanHeader* get() noexcept {
            if (!init_attempted) {
                init_attempted = true;
                void* allocated = nullptr;
                if (cudaHostAlloc(&allocated, sizeof(raster::ScanHeader),
                                  cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
                    ptr = static_cast<raster::ScanHeader*>(allocated);
                    void* device_address = nullptr;
                    if (cudaHostGetDevicePointer(&device_address, ptr, 0) == cudaSuccess) {
                        mapped = static_cast<raster::ScanHeader*>(device_address);
                    } else {
                        (void)cudaGetLastError();
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
            return ptr;
        }

        // Address of the buffer for kernels, or null when it could not be mapped.
        raster::ScanHeader* device_ptr() noexcept {
            return get() ? mapped : nullptr;
        }

        cudaEvent_t get_event() noexcept {
            int cur_dev = 0;
            if (cudaGetDevice(&cur_dev) != cudaSuccess) {
                (void)cudaGetLastError();
                return nullptr;
            }
            if (event && event_device != cur_dev) {
                (void)cudaEventDestroy(event);
                event = nullptr;
                event_device = -1;
            }
            if (!event) {
                if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) == cudaSuccess) {
                    event_device = cur_dev;
                } else {
                    (void)cudaGetLastError();
                    event = nullptr;
                }
            }
            return event;
        }

        ~PinnedScanHeaderCache() {
            if (event) {
                (void)cudaEventDestroy(event);
                event = nullptr;
            }
            if (ptr) {
                (void)cudaFreeHost(ptr);
                ptr = nullptr;
                mapped = nullptr;
            }
        }
    };

    // Waits for a count write that a throwing forward leaves in flight, so the thread's exit does not have to.
    struct ScanHeaderWriteGuard {
        cudaStream_t stream = nullptr;
        bool in_flight = false;

        explicit ScanHeaderWriteGuard(const cudaStream_t s) noexcept : stream(s) {}
        ScanHeaderWriteGuard(const ScanHeaderWriteGuard&) = delete;
        ScanHeaderWriteGuard& operator=(const ScanHeaderWriteGuard&) = delete;
        ~ScanHeaderWriteGuard() {
            if (in_flight)
                (void)cudaStreamSynchronize(stream);
        }
    };

    PinnedScanHeaderCache& pinned_scan_header_cache() noexcept {
        static thread_local PinnedScanHeaderCache cache;
        return cache;
    }

    // test hooks (host-side; passed as kernel args each launch).
    std::atomic<int> g_sort_mode{2};
    std::atomic<bool> g_touched_gating{true};
    std::atomic<int> g_warp_cull_mode{0};            // 0=on, 1=off, 2=wrong empty
    std::atomic<int> g_blend_batch_size_override{0}; // 0 = use config::blend_batch_size

} // namespace

void fast_lfs::rasterization::set_touched_gating_for_testing(const bool enabled) noexcept {
    g_touched_gating.store(enabled, std::memory_order_relaxed);
}

bool fast_lfs::rasterization::touched_gating_for_testing() noexcept {
    return g_touched_gating.load(std::memory_order_relaxed);
}

void fast_lfs::rasterization::set_sort_mode_for_testing(const int mode) noexcept {
    g_sort_mode.store(mode >= 0 && mode <= 2 ? mode : 2, std::memory_order_relaxed);
}

int fast_lfs::rasterization::sort_mode_for_testing() noexcept {
    return g_sort_mode.load(std::memory_order_relaxed);
}

void fast_lfs::rasterization::release_sorted_primitive_indices(
    void* ptr,
    cudaStream_t /*stream*/) noexcept {
    // Sorted indices are part of the owning arena frame. The frame release
    // returns the whole bump allocation after backward has finished.
    (void)ptr;
}

void fast_lfs::rasterization::release_sort_workspace_buffers() noexcept {
    // Kept as a source-compatible no-op for callers that used to release the
    // removed thread-local sort cache. Arena frames own this storage now.
}

std::uint64_t fast_lfs::rasterization::n_instances_fallback_sync_count() noexcept {
    return 0;
}

void fast_lfs::rasterization::reset_n_instances_fallback_sync_count() noexcept {
}

void fast_lfs::rasterization::launch_tile_lpt_sort(
    const uint2* instance_ranges,
    uint* tile_order,
    uint* tile_lpt_scratch,
    const int n_tiles,
    cudaStream_t stream) {
    if (n_tiles <= 1)
        return;
    const uint n_tiles_u32 = static_cast<uint>(n_tiles);
    const uint grid = div_round_up(n_tiles_u32, 256u);
    kernels::forward::tile_lpt_histogram_cu<<<grid, 256u, 0, stream>>>(
        instance_ranges, tile_lpt_scratch, n_tiles_u32);
    LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.tile_lpt_histogram");
    kernels::forward::tile_lpt_scatter_cu<<<grid, 256u, 0, stream>>>(
        instance_ranges, tile_lpt_scratch, tile_order, n_tiles_u32);
    LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.tile_lpt_scatter");
}

void fast_lfs::rasterization::set_warp_cull_mode_for_testing(int mode) noexcept {
    g_warp_cull_mode.store(mode, std::memory_order_relaxed);
}

int fast_lfs::rasterization::warp_cull_mode_for_testing() noexcept {
    return g_warp_cull_mode.load(std::memory_order_relaxed);
}

void fast_lfs::rasterization::set_blend_batch_size_for_testing(int batch_size) noexcept {
    g_blend_batch_size_override.store(batch_size, std::memory_order_relaxed);
}

int fast_lfs::rasterization::blend_batch_size_for_testing() noexcept {
    return g_blend_batch_size_override.load(std::memory_order_relaxed);
}

void fast_lfs::rasterization::set_force_n_instances_sync_for_testing(bool force) noexcept {
    (void)force;
}

void fast_lfs::rasterization::reset_sort_capacity_for_testing() noexcept {
}

std::size_t fast_lfs::rasterization::sort_workspace_required_bytes() noexcept {
    return 0;
}

std::size_t fast_lfs::rasterization::sort_workspace_allocated_bytes() noexcept {
    return 0;
}

int fast_lfs::rasterization::sort_workspace_capacity_n_instances() noexcept {
    return 0;
}

fast_lfs::rasterization::ForwardResult fast_lfs::rasterization::forward(
    std::function<char*(size_t)> per_primitive_buffers_func,
    std::function<void(size_t)> begin_phase_func,
    std::function<char*(size_t)> phase_buffers_func,
    std::function<char*(const void*, size_t)> retain_phase_prefix_func,
    std::function<char*(size_t)> per_tile_buffers_func,
    const float3* means,
    const float3* scales_raw,
    const float4* rotations_raw,
    const float* opacities_raw,
    const float3* sh_coefficients_0,
    const float4* sh_coefficients_rest,
    const float2* sh_value_bounds,
    const uint sh_value_n_cells,
    const uint sh_value_bits,
    const float4* w2c,
    const float3* cam_position,
    float* image,
    float* alpha,
    float* depth,
    float* normal,
    const float* bg_color,
    const float* bg_image,
    const int n_primitives,
    const int active_sh_bases,
    const int sh_layout_bases,
    const int width,
    const int height,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const float near_, // near and far are macros in windows
    const float far_,
    bool mip_filter,
    cudaStream_t stream,
    float* max_screen_share,
    float dilation_scale,
    int visible_capacity_hint,
    bool surface_depth,
    bool radial_sort,
    const NativeLens& lens, const NativeLensTiles& tiles) {

    const dim3 grid(div_round_up(width, config::tile_width), div_round_up(height, config::tile_height), 1);
    const uint64_t n_tiles_u64 = static_cast<uint64_t>(grid.x) * static_cast<uint64_t>(grid.y);
    const int n_tiles = checked_to_int(n_tiles_u64, "n_tiles exceeds int range");
    const uint n_tiles_u32 = static_cast<uint>(n_tiles);
    const int key_end_bit = packed_instance_key_end_bit(n_tiles_u32);
    const uint sh_layout_slots = kernels::shSlotsForBases(static_cast<uint>(sh_layout_bases));

    // Allocate per-tile buffers through arena
    char* per_tile_buffers_blob = per_tile_buffers_func(required<PerTileBuffers>(n_tiles));
    PerTileBuffers per_tile_buffers = PerTileBuffers::from_blob(per_tile_buffers_blob, n_tiles);

    const float w_f = static_cast<float>(width);
    const float h_f = static_cast<float>(height);
    float clip_left, clip_right, clip_top, clip_bottom;
    ewa_clip_bounds(w_f, h_f, fx, fy, cx, cy, clip_left, clip_right, clip_top, clip_bottom);

    const int visible_cap =
        (visible_capacity_hint > 0 && visible_capacity_hint < n_primitives)
            ? visible_capacity_hint
            : n_primitives;
    const int alloc_visible_cap = std::max(visible_cap, 1);

    const uint n_blocks = div_round_up(static_cast<uint>(n_primitives), static_cast<uint>(config::block_size_preprocess));

    uint* primitive_work_indices = reinterpret_cast<uint*>(
        per_primitive_buffers_func(static_cast<size_t>(n_primitives) * sizeof(uint)));
    if (!primitive_work_indices)
        throw std::runtime_error("OUT_OF_MEMORY: Failed to allocate FastGS primitive work indices");

    std::uint8_t* active_block_flag = reinterpret_cast<std::uint8_t*>(
        per_primitive_buffers_func(static_cast<size_t>(n_blocks) * sizeof(std::uint8_t)));
    if (!active_block_flag)
        throw std::runtime_error("OUT_OF_MEMORY: Failed to allocate FastGS active block flags");

    uint* active_block_ids = reinterpret_cast<uint*>(
        per_primitive_buffers_func(static_cast<size_t>(n_blocks) * sizeof(uint)));
    if (!active_block_ids)
        throw std::runtime_error("OUT_OF_MEMORY: Failed to allocate FastGS active block ids");

    uint* visible_indices = reinterpret_cast<uint*>(
        per_primitive_buffers_func(static_cast<size_t>(alloc_visible_cap) * sizeof(uint)));
    if (!visible_indices)
        throw std::runtime_error("OUT_OF_MEMORY: Failed to allocate FastGS visible indices");

    char* per_primitive_buffers_base =
        per_primitive_buffers_func(PerPrimitiveBuffers::required_persistent(alloc_visible_cap));
    if (!per_primitive_buffers_base)
        throw std::runtime_error("OUT_OF_MEMORY: Failed to allocate FastGS primitive buffers");
    char* per_primitive_buffers_blob = per_primitive_buffers_base;
    PerPrimitiveBuffers per_primitive_buffers =
        PerPrimitiveBuffers::from_persistent_blob(per_primitive_buffers_blob, alloc_visible_cap);

    float3* depth_planes = nullptr;
    if (depth != nullptr) {
        depth_planes = reinterpret_cast<float3*>(
            per_primitive_buffers_func(static_cast<size_t>(alloc_visible_cap) * sizeof(float3)));
        if (!depth_planes)
            throw std::runtime_error("OUT_OF_MEMORY: Failed to allocate FastGS depth plane buffer");
    }
    per_primitive_buffers.depth_planes = depth_planes;

    float3* primitive_normals = nullptr;
    if (normal != nullptr) {
        primitive_normals = reinterpret_cast<float3*>(
            per_primitive_buffers_func(static_cast<size_t>(alloc_visible_cap) * sizeof(float3)));
        if (!primitive_normals)
            throw std::runtime_error("OUT_OF_MEMORY: Failed to allocate FastGS primitive normal buffer");
    }

    begin_phase_func(PerPrimitiveBuffers::required_phase_single_pass(n_primitives, alloc_visible_cap));
    PerPrimitiveBuffers phase_buffers =
        PerPrimitiveBuffers::from_phase_allocator_single_pass(phase_buffers_func, n_primitives, alloc_visible_cap);
    per_primitive_buffers.scan_header = phase_buffers.scan_header;
    per_primitive_buffers.scan_tiles = phase_buffers.scan_tiles;
    per_primitive_buffers.depth_keys = phase_buffers.depth_keys;
    per_primitive_buffers.n_touched_tiles = phase_buffers.n_touched_tiles;
    per_primitive_buffers.offset = phase_buffers.offset;
    per_primitive_buffers.screen_bounds = phase_buffers.screen_bounds;

    auto* forward_status = per_primitive_buffers.forward_status;
    const uint n_scan_words = static_cast<uint>(sizeof(ScanHeader) / sizeof(std::uint64_t)) + n_blocks;
    const uint max_clear_items = std::max({n_tiles_u32, n_scan_words, n_blocks, static_cast<uint>(kTileLptScratchUints)});
    const uint clear_grid = std::max(1u, std::min(div_round_up(max_clear_items, 256u), 128u));
    kernels::forward::forward_prologue_clear_cu<<<clear_grid, 256u, 0, stream>>>(
        per_tile_buffers.instance_ranges,
        n_tiles_u32,
        forward_status,
        reinterpret_cast<std::uint64_t*>(per_primitive_buffers.scan_header),
        n_scan_words,
        active_block_flag,
        n_blocks,
        per_tile_buffers.tile_lpt_scratch,
        static_cast<uint>(kTileLptScratchUints));
    LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.forward.prologue_clear");

    const bool sh_is_q16 = (sh_value_bounds != nullptr && sh_value_n_cells > 0u);
    const bool render_depth_planes = (depth != nullptr);
    const bool compute_surface_depth = surface_depth && render_depth_planes;
    const bool need_aux_outputs = compute_surface_depth || (primitive_normals != nullptr);
    auto launch_preprocess = [&]<int ACTIVE_SH_BASES, bool SH_Q16, typename... NativeLensArg>(const NativeLensArg&... native_lens) {
        if constexpr (sizeof...(NativeLensArg) == 0) {
            if (!need_aux_outputs) {
                kernels::forward::preprocess_single_pass_split_fast_cu<ACTIVE_SH_BASES, SH_Q16><<<n_blocks, config::block_size_preprocess, 0, stream>>>(
                    means,
                    scales_raw,
                    rotations_raw,
                    opacities_raw,
                    sh_coefficients_0,
                    sh_coefficients_rest,
                    sh_value_bounds,
                    sh_value_n_cells,
                    sh_value_bits,
                    w2c,
                    cam_position,
                    per_primitive_buffers.scan_header,
                    per_primitive_buffers.scan_tiles,
                    active_block_flag,
                    active_block_ids,
                    primitive_work_indices,
                    visible_indices,
                    per_primitive_buffers.depth_keys,
                    render_depth_planes ? per_primitive_buffers.depth_planes : nullptr,
                    per_primitive_buffers.n_touched_tiles,
                    per_primitive_buffers.screen_bounds,
                    per_primitive_buffers.projected_geometry,
                    per_primitive_buffers.projected_attrs,
                    static_cast<uint>(n_primitives),
                    static_cast<uint>(visible_cap),
                    n_blocks,
                    grid.x,
                    grid.y,
                    sh_layout_slots,
                    fx,
                    fy,
                    cx,
                    cy,
                    clip_left,
                    clip_right,
                    clip_top,
                    clip_bottom,
                    near_,
                    far_,
                    mip_filter,
                    dilation_scale,
                    radial_sort,
                    max_screen_share);
                LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.forward.preprocess_single_pass_fast");
                return;
            }
        }
        kernels::forward::preprocess_single_pass_split_cu<ACTIVE_SH_BASES, SH_Q16, NativeLensArg...><<<n_blocks, config::block_size_preprocess, 0, stream>>>(
            means,
            scales_raw,
            rotations_raw,
            opacities_raw,
            sh_coefficients_0,
            sh_coefficients_rest,
            sh_value_bounds,
            sh_value_n_cells,
            sh_value_bits,
            w2c,
            cam_position,
            per_primitive_buffers.scan_header,
            per_primitive_buffers.scan_tiles,
            active_block_flag,
            active_block_ids,
            primitive_work_indices,
            visible_indices,
            per_primitive_buffers.depth_keys,
            render_depth_planes ? per_primitive_buffers.depth_planes : nullptr,
            per_primitive_buffers.n_touched_tiles,
            per_primitive_buffers.screen_bounds,
            per_primitive_buffers.projected_geometry,
            per_primitive_buffers.projected_attrs,
            primitive_normals,
            static_cast<uint>(n_primitives),
            static_cast<uint>(visible_cap),
            n_blocks,
            grid.x,
            grid.y,
            sh_layout_slots,
            fx,
            fy,
            cx,
            cy,
            clip_left,
            clip_right,
            clip_top,
            clip_bottom,
            near_,
            far_,
            mip_filter,
            dilation_scale,
            compute_surface_depth,
            radial_sort,
            max_screen_share,
            native_lens...);
        LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.forward.preprocess_single_pass");
    };
    auto launch_preprocess_for_bases = [&]<int ACTIVE_SH_BASES>(const auto&... native_lens) {
        if (sh_is_q16)
            launch_preprocess.template operator()<ACTIVE_SH_BASES, true>(native_lens...);
        else
            launch_preprocess.template operator()<ACTIVE_SH_BASES, false>(native_lens...);
    };
    auto launch_preprocess_for_sh = [&](const auto&... native_lens) {
        if (active_sh_bases <= 1)
            launch_preprocess.template operator()<1, false>(native_lens...);
        else if (active_sh_bases <= 4)
            launch_preprocess_for_bases.template operator()<4>(native_lens...);
        else if (active_sh_bases <= 9)
            launch_preprocess_for_bases.template operator()<9>(native_lens...);
        else
            launch_preprocess_for_bases.template operator()<16>(native_lens...);
    };
    if (lens.kind != ProjectionKind::Pinhole)
        dispatch_native_lens(lens, compute_surface_depth, [&]<class Lens>(const Lens& calibration) {
            // The radial lens types already encode whether the surface plane is needed.
            if constexpr (std::is_same_v<Lens, NativeLens>) {
                if (compute_surface_depth)
                    launch_preprocess_for_sh(ForwardNativeLens<Lens, true>{calibration, tiles});
                else
                    launch_preprocess_for_sh(ForwardNativeLens<Lens, false>{calibration, tiles});
            } else {
                launch_preprocess_for_sh(ForwardNativeLens<Lens, true>{calibration, tiles});
            }
        });
    else
        launch_preprocess_for_sh();
    check_cuda_with_fastgs_status(cudaGetLastError(), "preprocess", forward_status, "preprocess", static_cast<uint64_t>(n_primitives), n_tiles_u64);
    sync_fastgs_phase_if_requested("preprocess", forward_status, "preprocess", static_cast<uint64_t>(n_primitives), n_tiles_u64);

    ScanHeader h_scan{};
    auto& scan_cache = pinned_scan_header_cache();
    ScanHeader* const h_scan_pinned = scan_cache.get();
    cudaEvent_t scan_event = h_scan_pinned ? scan_cache.get_event() : nullptr;
    ScanHeaderWriteGuard scan_write(stream);
    if (h_scan_pinned) {
        scan_write.in_flight = true;
        if (ScanHeader* const d_scan_mapped = scan_cache.device_ptr()) {
            publish_scan_header_cu<<<1, 1, 0, stream>>>(per_primitive_buffers.scan_header, d_scan_mapped);
            LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.forward.publish_scan_header");
        } else {
            check_cuda_with_fastgs_status(
                cudaMemcpyAsync(
                    h_scan_pinned, per_primitive_buffers.scan_header, sizeof(h_scan), cudaMemcpyDeviceToHost, stream),
                "cudaMemcpyAsync(FastGS single-pass counts)",
                forward_status,
                "preprocess",
                static_cast<uint64_t>(n_primitives),
                n_tiles_u64);
        }
        if (scan_event) {
            check_cuda_with_fastgs_status(
                cudaEventRecord(scan_event, stream),
                "cudaEventRecord(FastGS single-pass counts)",
                forward_status,
                "preprocess",
                static_cast<uint64_t>(n_primitives),
                n_tiles_u64);
        }
    }

    // Overlap host-side mode/config reads and pre-sort contiguity check with GPU preprocess.
    const int sort_mode = sort_mode_for_testing();
    const int warp_cull_mode = g_warp_cull_mode.load(std::memory_order_relaxed);
    const int blend_batch_override = g_blend_batch_size_override.load(std::memory_order_relaxed);
    const bool touched_gating_enabled = g_touched_gating.load(std::memory_order_relaxed);
    // Renders without normals take the quadrant blend: the instance lists stay uncompacted,
    // no per-instance position array is needed, and sorted indices store work_idx directly.
    const bool quadrant_blend = normal == nullptr && warp_cull_mode == 0 && blend_batch_override == 0;
    const bool emit_work_idx = quadrant_blend;

    char* const phase_prefix_base = reinterpret_cast<char*>(phase_buffers.scan_header);
    const size_t scan_bytes = sizeof(ScanHeader) + static_cast<size_t>(n_blocks) * sizeof(std::uint64_t);
    bool pre_sort_contiguous =
        phase_prefix_base != nullptr &&
        (reinterpret_cast<std::uintptr_t>(phase_prefix_base) & size_t{255u}) == 0u;
    char* pre_sort_end = phase_prefix_base;
    const auto track_pre_sort = [&](const void* ptr, const size_t raw_bytes) {
        if (pre_sort_contiguous && static_cast<const char*>(ptr) == pre_sort_end) {
            pre_sort_end += aligned_cub_workspace_offset(raw_bytes);
        } else {
            pre_sort_contiguous = false;
        }
    };
    track_pre_sort(phase_buffers.scan_header, scan_bytes);
    track_pre_sort(phase_buffers.depth_keys, static_cast<size_t>(alloc_visible_cap) * sizeof(uint));
    track_pre_sort(phase_buffers.n_touched_tiles, static_cast<size_t>(alloc_visible_cap) * sizeof(uint));
    track_pre_sort(phase_buffers.offset, static_cast<size_t>(alloc_visible_cap) * sizeof(uint));
    track_pre_sort(phase_buffers.screen_bounds, static_cast<size_t>(alloc_visible_cap) * sizeof(ushort4));

    if (scan_event) {
        check_cuda_with_fastgs_status(
            cudaEventSynchronize(scan_event),
            "cudaEventSynchronize(FastGS single-pass scan)",
            forward_status,
            "preprocess",
            static_cast<uint64_t>(n_primitives),
            n_tiles_u64);
    } else {
        check_cuda_with_fastgs_status(
            cudaStreamSynchronize(stream),
            "cudaStreamSynchronize(FastGS single-pass scan)",
            forward_status,
            "preprocess",
            static_cast<uint64_t>(n_primitives),
            n_tiles_u64);
    }
    scan_write.in_flight = false;
    LFS_FASTGS_PHASE_CHECK("cudaEventSynchronize(FastGS single-pass scan)");
    if (h_scan_pinned) {
        h_scan = *h_scan_pinned;
    } else {
        check_cuda_with_fastgs_status(
            cudaMemcpy(&h_scan, per_primitive_buffers.scan_header, sizeof(h_scan), cudaMemcpyDeviceToHost),
            "cudaMemcpy(FastGS single-pass counts)",
            forward_status,
            "preprocess",
            static_cast<uint64_t>(n_primitives),
            n_tiles_u64);
    }
    const int n_visible = checked_fastgs_visible_count(h_scan.n_visible, n_primitives);
    if (n_visible > visible_cap) {
        ForwardResult overflow;
        overflow.n_visible = n_visible;
        overflow.visible_capacity_overflow = true;
        return overflow;
    }

    int n_instances = 0;
    uint* sorted_primitive_indices = nullptr;
    size_t per_instance_sort_total_size = 0;
    size_t visible_sort_scratch_size = 0;
    unsigned tile_sort_key_bytes = 0;

    if (n_visible > 0) {
        n_instances = checked_fastgs_instance_count(
            h_scan.n_instances, static_cast<uint64_t>(n_primitives), n_tiles_u64);

        // Signed blend batch offsets include padded lanes beyond the last instance.
        if (lens.kind != ProjectionKind::Pinhole && n_instances > std::numeric_limits<int>::max() - config::block_size_blend_forward)
            throw std::overflow_error("FastGS native blend batch offset overflow");
        if (n_instances > 0) {
            auto sort_instances = [&]<typename Key, bool DepthOrdered>(const uint* depth_work_order, const int sort_end_bit) {
                FastGSSortWorkspace<Key> sort_workspace;
                constexpr CubQueryTag sort_tag = sizeof(Key) == 2   ? CubQueryTag::SortU16
                                                 : sizeof(Key) == 4 ? CubQueryTag::SortU32
                                                                    : CubQueryTag::SortU64;
                const size_t cub_bytes = cached_cub_temp_bytes(
                    sort_tag, sort_end_bit, n_instances,
                    [&](const int count) {
                        cub::DoubleBuffer<Key> query_keys(
                            static_cast<Key*>(nullptr),
                            static_cast<Key*>(nullptr));
                        cub::DoubleBuffer<uint> query_indices(
                            static_cast<uint*>(nullptr),
                            static_cast<uint*>(nullptr));
                        size_t bytes = 0;
                        check_cuda_with_fastgs_status(
                            lfs::core::cuda::DeviceRadixSort::SortPairs(
                                nullptr,
                                bytes,
                                query_keys,
                                query_indices,
                                count,
                                0,
                                sort_end_bit,
                                stream),
                            "cub::DeviceRadixSort::SortPairs workspace query",
                            forward_status,
                            "radix sort workspace query",
                            static_cast<uint64_t>(n_primitives),
                            n_tiles_u64);
                        return bytes;
                    });
                LFS_ASSERT_MSG(
                    cub_bytes > 0,
                    "FastGS CUB radix sort returned an empty workspace for nonempty instance input");

                const size_t n = static_cast<size_t>(n_instances);
                if (n > std::numeric_limits<size_t>::max() / std::max(sizeof(Key), sizeof(uint))) {
                    throw std::overflow_error("FastGS exact sort workspace size overflow");
                }
                const size_t aligned_index_bytes = aligned_cub_workspace_offset(n * sizeof(uint));
                const size_t aligned_key_bytes = aligned_cub_workspace_offset(n * sizeof(Key));
                const size_t dead_prefix_bytes =
                    pre_sort_contiguous ? static_cast<size_t>(pre_sort_end - phase_prefix_base) : 0u;
                // Everything in [phase_prefix_base, pre_sort_end) is dead once create_instances
                // finishes and before SortPairs touches primitive_indices.Alternate().
                uint* const alias_alt =
                    (dead_prefix_bytes >= aligned_index_bytes)
                        ? reinterpret_cast<uint*>(phase_prefix_base)
                        : nullptr;

                // Keys precede values so primitive_indices_current sits >= 2*sizeof(Key)*N >= 4*N bytes
                // past the phase base (disjoint from [0, 4*N) during retain_prefix compaction).
                // When [0, P_sort) is large enough, primitive_indices_alternate aliases offset 0 directly.
                static_assert(2 * sizeof(Key) >= sizeof(uint),
                              "Keys-first sort layout requires 2*sizeof(Key) >= sizeof(uint)");
                size_t cursor = aligned_key_bytes; // keys_current at offset 0
                const size_t keys_alt_off = cursor;
                if (aligned_key_bytes > std::numeric_limits<size_t>::max() - cursor)
                    throw std::overflow_error("FastGS exact sort workspace size overflow");
                cursor += aligned_key_bytes;
                const size_t idx_cur_off = cursor;
                if (aligned_index_bytes > std::numeric_limits<size_t>::max() - cursor)
                    throw std::overflow_error("FastGS exact sort workspace size overflow");
                cursor += aligned_index_bytes;
                size_t idx_alt_off = 0;
                if (!alias_alt) {
                    idx_alt_off = cursor;
                    if (aligned_index_bytes > std::numeric_limits<size_t>::max() - cursor)
                        throw std::overflow_error("FastGS exact sort workspace size overflow");
                    cursor += aligned_index_bytes;
                }
                const size_t cub_offset_bytes = aligned_cub_workspace_offset(cursor);
                if (cub_bytes > std::numeric_limits<size_t>::max() - cub_offset_bytes) {
                    throw std::overflow_error("FastGS exact sort workspace size overflow");
                }
                const size_t total_bytes = cub_offset_bytes + cub_bytes;
                char* const sort_blob = phase_buffers_func(total_bytes);
                if (!sort_blob) {
                    throw std::runtime_error("OUT_OF_MEMORY: Failed to allocate FastGS sort buffers from arena");
                }
                sort_workspace.bind_layout(
                    sort_blob, alias_alt, n_instances,
                    keys_alt_off, idx_cur_off, idx_alt_off,
                    cub_bytes, cub_offset_bytes, total_bytes);
                per_instance_sort_total_size = total_bytes;
                tile_sort_key_bytes = sizeof(Key);

                cub::DoubleBuffer<Key> keys(
                    sort_workspace.keys_current(),
                    sort_workspace.keys_alternate());
                cub::DoubleBuffer<uint> primitive_indices(
                    sort_workspace.primitive_indices_current(),
                    sort_workspace.primitive_indices_alternate());

                if (lens.kind != ProjectionKind::Pinhole && lfs::core::cuda_sync_debug_enabled()) {
                    // In diagnostic sync mode, poison sort inputs so any short emit is caught cleanly.
                    LFS_CUDA_CHECK(cudaMemsetAsync(keys.Current(), 0, n * sizeof(Key), stream));
                    LFS_CUDA_CHECK(cudaMemsetAsync(primitive_indices.Current(), 0xff, n * sizeof(uint), stream));
                }
                auto emit = [&]<bool EMIT_WORK>(auto... support) {
                    kernels::forward::create_instances_split_cu<Key, DepthOrdered, EMIT_WORK>
                        <<<div_round_up(n_visible, config::block_size_create_instances), config::block_size_create_instances, 0, stream>>>(
                            per_primitive_buffers.n_touched_tiles,
                            per_primitive_buffers.offset,
                            per_primitive_buffers.depth_keys,
                            per_primitive_buffers.screen_bounds,
                            per_primitive_buffers.projected_geometry,
                            per_primitive_buffers.projected_attrs,
                            visible_indices,
                            depth_work_order,
                            keys.Current(),
                            primitive_indices.Current(),
                            forward_status,
                            grid.x,
                            static_cast<uint>(n_visible),
                            static_cast<uint>(n_instances), support...);
                    LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.forward.create_instances");
                };
                if (lens.kind != ProjectionKind::Pinhole) {
                    if (emit_work_idx)
                        emit.template operator()<true>(tiles);
                    else
                        emit.template operator()<false>(tiles);
                } else {
                    if (emit_work_idx)
                        emit.template operator()<true>();
                    else
                        emit.template operator()<false>();
                }
                check_cuda_with_fastgs_status(cudaGetLastError(), "create_instances", forward_status, "create_instances", static_cast<uint64_t>(n_primitives), n_tiles_u64);
                sync_fastgs_phase_if_requested("create_instances", forward_status, "create_instances", static_cast<uint64_t>(n_primitives), n_tiles_u64);

                check_cuda_with_fastgs_status(
                    lfs::core::cuda::DeviceRadixSort::SortPairs(
                        sort_workspace.cub_workspace(),
                        sort_workspace.cub_workspace_bytes,
                        keys,
                        primitive_indices,
                        n_instances, 0, sort_end_bit,
                        stream),
                    "cub::DeviceRadixSort::SortPairs (Tile/Depth)",
                    forward_status,
                    "radix sort",
                    static_cast<uint64_t>(n_primitives),
                    n_tiles_u64);
                LFS_FASTGS_PHASE_CHECK("cub::DeviceRadixSort::SortPairs (Tile/Depth)");
                sync_fastgs_phase_if_requested(
                    "cub::DeviceRadixSort::SortPairs (Tile/Depth)",
                    forward_status,
                    "radix sort",
                    static_cast<uint64_t>(n_primitives),
                    n_tiles_u64);

                const uint* sorted_source = primitive_indices.Current();
                if (sorted_source != sort_workspace.primitive_indices_current() &&
                    sorted_source != sort_workspace.primitive_indices_alternate()) {
                    throw std::runtime_error("FastGS radix sort returned an unexpected sorted index buffer");
                }

                kernels::forward::extract_instance_ranges_cu<Key><<<div_round_up(n_instances, config::block_size_extract_instance_ranges), config::block_size_extract_instance_ranges, 0, stream>>>(
                    keys.Current(),
                    per_tile_buffers.instance_ranges,
                    forward_status,
                    n_tiles_u32,
                    static_cast<uint>(n_instances),
                    /*d_n_instances=*/nullptr);
                LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.forward.extract_instance_ranges");
                check_cuda_with_fastgs_status(cudaGetLastError(), "extract_instance_ranges", forward_status, "extract_instance_ranges", static_cast<uint64_t>(n_primitives), n_tiles_u64);
                sync_fastgs_phase_if_requested("extract_instance_ranges", forward_status, "extract_instance_ranges", static_cast<uint64_t>(n_primitives), n_tiles_u64);

                // Retain the sorted values interval in place (zero-copy when inside FastGSPhaseArena).
                sorted_primitive_indices = reinterpret_cast<uint*>(
                    retain_phase_prefix_func(sorted_source,
                                             static_cast<size_t>(n_instances) * sizeof(uint)));
            };
            // Keep small frames on the packed-key path; once instances are large enough,
            // depth-sorting visible splats once and running a narrow tile-ID sort moves
            // much less memory than 64-bit packed-key radix sort and stays bit-identical.
            const bool depth_ordered =
                sort_mode == 1 ||
                (sort_mode == 2 && n_instances >= 65536 &&
                 (n_tiles_u32 <= 65536u ||
                  static_cast<uint64_t>(n_instances) >= 2ull * static_cast<uint64_t>(n_visible)));
            if (depth_ordered) {
                size_t depth_cub_bytes = cached_cub_temp_bytes(
                    CubQueryTag::SortU32, 32, n_visible,
                    [&](const int count) {
                        cub::DoubleBuffer<uint> query_keys(
                            static_cast<uint*>(nullptr),
                            static_cast<uint*>(nullptr));
                        cub::DoubleBuffer<uint> query_values(
                            static_cast<uint*>(nullptr),
                            static_cast<uint*>(nullptr));
                        size_t bytes = 0;
                        LFS_CUDA_CHECK_MSG(lfs::core::cuda::DeviceRadixSort::SortPairs(
                                               nullptr, bytes, query_keys, query_values,
                                               count, 0, 32, stream),
                                           "FastGS visible-depth sort query");
                        return bytes;
                    });
                size_t scan_cub_bytes = cached_cub_temp_bytes(
                    CubQueryTag::ScanGatherU32, 0, n_visible,
                    [&](const int count) {
                        size_t bytes = 0;
                        LFS_CUDA_CHECK_MSG(cub::DeviceScan::InclusiveSum(
                                               nullptr, bytes,
                                               GatherU32Iterator{nullptr, nullptr},
                                               static_cast<uint*>(nullptr),
                                               count, stream),
                                           "FastGS depth-ordered offset scan query");
                        return bytes;
                    });
                const size_t key_bytes = static_cast<size_t>(n_visible) * sizeof(uint);
                auto allocate = [&](size_t bytes) {
                    const size_t aligned_bytes = aligned_cub_workspace_offset(bytes);
                    if (aligned_bytes > std::numeric_limits<size_t>::max() - visible_sort_scratch_size)
                        throw std::overflow_error("FastGS visible sort storage overflow");
                    char* memory = phase_buffers_func(bytes);
                    if (!memory)
                        throw std::runtime_error("OUT_OF_MEMORY: FastGS visible-depth sort storage");
                    track_pre_sort(memory, bytes);
                    visible_sort_scratch_size += aligned_bytes;
                    return memory;
                };
                // Reuse disjoint lifetimes on the same stream via DoubleBuffer:
                // - Passing DoubleBuffer lets CUB ping-pong in place instead of allocating two
                //   extra full-size temporary arrays inside depth_cub_bytes.
                // - per_primitive_buffers.depth_keys is unused after SortPairs (kPackedKey == false)
                //   and per_primitive_buffers.offset is overwritten by InclusiveSum afterward.
                // - GatherU32Iterator fuses the depth-order count gather directly into InclusiveSum.
                // - SortPairs and InclusiveSum run sequentially and share one CUB workspace.
                auto* work_in = reinterpret_cast<uint*>(allocate(key_bytes));
                auto* work_alt = reinterpret_cast<uint*>(allocate(key_bytes));
                const size_t shared_cub_bytes = std::max(depth_cub_bytes, scan_cub_bytes);
                auto* cub_scratch = allocate(shared_cub_bytes);
                kernels::forward::iota_u32_cu<<<div_round_up(static_cast<uint>(n_visible), 256u), 256, 0, stream>>>(
                    work_in, static_cast<uint>(n_visible));
                LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.forward.depth_work_iota");
                cub::DoubleBuffer<uint> depth_keys_buf(per_primitive_buffers.depth_keys, per_primitive_buffers.offset);
                cub::DoubleBuffer<uint> work_order_buf(work_in, work_alt);
                LFS_CUDA_CHECK_MSG(lfs::core::cuda::DeviceRadixSort::SortPairs(
                                       cub_scratch, depth_cub_bytes, depth_keys_buf, work_order_buf,
                                       n_visible, 0, 32, stream),
                                   "FastGS stable visible-depth sort");
                uint* const depth_work_order = work_order_buf.Current();
                LFS_CUDA_CHECK_MSG(cub::DeviceScan::InclusiveSum(
                                       cub_scratch, scan_cub_bytes,
                                       GatherU32Iterator{depth_work_order, per_primitive_buffers.n_touched_tiles},
                                       per_primitive_buffers.offset, n_visible, stream),
                                   "FastGS depth-ordered instance offsets");
                const int tile_bits = std::max(1, key_end_bit - kInstanceDepthBits);
                if (n_tiles_u32 <= 65536u)
                    sort_instances.template operator()<std::uint16_t, true>(depth_work_order, tile_bits);
                else
                    sort_instances.template operator()<uint, true>(depth_work_order, tile_bits);
            } else {
                size_t scan_cub_bytes = cached_cub_temp_bytes(
                    CubQueryTag::ScanU32, 0, n_visible,
                    [&](const int count) {
                        size_t bytes = 0;
                        LFS_CUDA_CHECK_MSG(cub::DeviceScan::InclusiveSum(
                                               nullptr, bytes,
                                               static_cast<const uint*>(nullptr),
                                               static_cast<uint*>(nullptr),
                                               count, stream),
                                           "FastGS packed-key offset scan query");
                        return bytes;
                    });
                char* scan_scratch = phase_buffers_func(scan_cub_bytes);
                if (!scan_scratch)
                    throw std::runtime_error("OUT_OF_MEMORY: FastGS packed-key offset scan storage");
                track_pre_sort(scan_scratch, scan_cub_bytes);
                LFS_CUDA_CHECK_MSG(cub::DeviceScan::InclusiveSum(
                                       scan_scratch, scan_cub_bytes,
                                       per_primitive_buffers.n_touched_tiles,
                                       per_primitive_buffers.offset, n_visible, stream),
                                   "FastGS packed-key instance offsets");
                sort_instances.template operator()<InstanceKey, false>(nullptr, key_end_bit);
            }
        }
    }

    unsigned char* contributor_masks = nullptr;
    uint* contributor_positions = nullptr;
    std::uint8_t* primitive_touched = nullptr;
    size_t contributor_storage_size = 0;
    if (n_instances > 0) {
        const size_t masks_bytes = aligned_cub_workspace_offset(static_cast<size_t>(n_instances));
        const size_t positions_bytes =
            quadrant_blend ? 0 : aligned_cub_workspace_offset(static_cast<size_t>(n_instances) * sizeof(uint));
        if (masks_bytes > std::numeric_limits<size_t>::max() - positions_bytes)
            throw std::overflow_error("FastGS contributor storage overflow");
        const size_t touched_bytes = touched_gating_enabled
                                         ? aligned_cub_workspace_offset(static_cast<size_t>(n_visible))
                                         : 0;
        contributor_storage_size = masks_bytes + positions_bytes;
        if (touched_bytes > std::numeric_limits<size_t>::max() - contributor_storage_size)
            throw std::overflow_error("FastGS touched storage overflow");
        contributor_storage_size += touched_bytes;
        char* memory = phase_buffers_func(contributor_storage_size);
        if (!memory)
            throw std::runtime_error("OUT_OF_MEMORY: FastGS contributor storage");
        contributor_masks = reinterpret_cast<unsigned char*>(memory);
        if (quadrant_blend) {
            if (touched_bytes)
                primitive_touched = reinterpret_cast<std::uint8_t*>(memory + masks_bytes);
            // contributor_masks and primitive_touched are contiguous when positions_bytes == 0.
            LFS_CUDA_CHECK_MSG(cudaMemsetAsync(contributor_masks, 0, masks_bytes + touched_bytes, stream),
                               "FastGS contributor mask & touched reset");
        } else {
            contributor_positions = reinterpret_cast<uint*>(memory + masks_bytes);
            if (touched_bytes) {
                primitive_touched = reinterpret_cast<std::uint8_t*>(memory + masks_bytes + positions_bytes);
                LFS_CUDA_CHECK_MSG(cudaMemsetAsync(primitive_touched, 0, touched_bytes, stream), "FastGS touched reset");
            }
        }
        const size_t indices_bytes = aligned_cub_workspace_offset(static_cast<size_t>(n_instances) * sizeof(uint));
        if (contributor_storage_size > std::numeric_limits<size_t>::max() - indices_bytes)
            throw std::overflow_error("FastGS contributor prefix overflow");
        retain_phase_prefix_func(sorted_primitive_indices, indices_bytes + contributor_storage_size);
    }
    // Schedule heaviest tiles first (LPT) so long-running tiles start at t=0
    // and avoid tail-wave SM idling; tiny <=256-tile frames keep identity order.
    const bool use_tile_lpt = (n_instances > 0 && n_tiles >= kMinTileLptTiles);
    if (use_tile_lpt) {
        launch_tile_lpt_sort(
            per_tile_buffers.instance_ranges,
            per_tile_buffers.tile_order,
            per_tile_buffers.tile_lpt_scratch,
            n_tiles,
            stream);
    }

    if (lens.kind != ProjectionKind::Pinhole && n_instances > 0 && lfs::core::cuda_sync_debug_enabled()) {
        validateNativeLensBlend<<<n_tiles_u32, 128, 0, stream>>>(
            per_tile_buffers.instance_ranges, use_tile_lpt ? per_tile_buffers.tile_order : nullptr,
            sorted_primitive_indices, primitive_work_indices, emit_work_idx,
            n_tiles_u32, n_instances, n_primitives, n_visible, forward_status);
        LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.forward.validate_native_blend");
        FastGSForwardStatus status{};
        LFS_CUDA_CHECK(cudaMemcpyAsync(&status, forward_status, sizeof(status), cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (status.flags)
            throw std::runtime_error(format_fastgs_forward_status(status, "native blend", n_primitives, n_tiles_u64));
    }

    auto launch_blend = [&]<bool RENDER_NORMAL, bool RENDER_DEPTH>() {
        static const bool carved = []() {
            LFS_FASTGS_CUDA_CALL(
                cudaFuncSetAttribute(
                    kernels::forward::blend_cu<RENDER_NORMAL, RENDER_DEPTH>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 50),
                "cudaFuncSetAttribute(blend_cu)");
            return true;
        }();
        (void)carved;
        kernels::forward::blend_cu<RENDER_NORMAL, RENDER_DEPTH><<<n_tiles_u32, config::block_size_blend_forward, 0, stream>>>(
            per_tile_buffers.instance_ranges,
            use_tile_lpt ? per_tile_buffers.tile_order : nullptr,
            sorted_primitive_indices,
            contributor_masks,
            contributor_positions,
            primitive_work_indices,
            per_primitive_buffers.projected_geometry,
            per_primitive_buffers.projected_attrs,
            per_primitive_buffers.depth_planes,
            primitive_normals,
            image,
            alpha,
            depth,
            normal,
            per_tile_buffers.n_contributions,
            per_tile_buffers.final_transmittance,
            bg_color,
            bg_image,
            width,
            height,
            grid.x,
            warp_cull_mode,
            blend_batch_override);
        LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.forward.blend");
    };
    if (quadrant_blend && depth != nullptr) {
        static const bool quadrant_depth_carved = []() {
            LFS_FASTGS_CUDA_CALL(
                cudaFuncSetAttribute(
                    kernels::forward::blend_quadrant_depth_cu,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 50),
                "cudaFuncSetAttribute(blend_quadrant_depth_cu)");
            return true;
        }();
        (void)quadrant_depth_carved;
        kernels::forward::blend_quadrant_depth_cu<<<n_tiles_u32 * 4u, 64u, 0, stream>>>(
            per_tile_buffers.instance_ranges,
            use_tile_lpt ? per_tile_buffers.tile_order : nullptr,
            sorted_primitive_indices,
            contributor_masks,
            per_primitive_buffers.projected_geometry,
            per_primitive_buffers.projected_attrs,
            per_primitive_buffers.depth_planes,
            image,
            alpha,
            depth,
            per_tile_buffers.n_contributions,
            per_tile_buffers.final_transmittance,
            bg_color,
            bg_image,
            width,
            height,
            grid.x);
        LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.forward.blend_quadrant_depth");
    } else if (quadrant_blend) {
        static const bool quadrant_carved = []() {
            LFS_FASTGS_CUDA_CALL(
                cudaFuncSetAttribute(
                    kernels::forward::blend_quadrant_cu,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 50),
                "cudaFuncSetAttribute(blend_quadrant_cu)");
            return true;
        }();
        (void)quadrant_carved;
        kernels::forward::blend_quadrant_cu<<<n_tiles_u32 * 4u, 64u, 0, stream>>>(
            per_tile_buffers.instance_ranges,
            use_tile_lpt ? per_tile_buffers.tile_order : nullptr,
            sorted_primitive_indices,
            contributor_masks,
            per_primitive_buffers.projected_geometry,
            per_primitive_buffers.projected_attrs,
            image,
            alpha,
            per_tile_buffers.n_contributions,
            per_tile_buffers.final_transmittance,
            bg_color,
            bg_image,
            width,
            height,
            grid.x);
        LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.forward.blend_quadrant");
    } else if (normal != nullptr) {
        if (depth != nullptr)
            launch_blend.template operator()<true, true>();
        else
            launch_blend.template operator()<true, false>();
    } else {
        if (depth != nullptr)
            launch_blend.template operator()<false, true>();
        else
            launch_blend.template operator()<false, false>();
    }
    check_cuda_with_fastgs_status(cudaGetLastError(), "blend", forward_status, "blend", static_cast<uint64_t>(n_primitives), n_tiles_u64);
    sync_fastgs_phase_if_requested("blend", forward_status, "blend", static_cast<uint64_t>(n_primitives), n_tiles_u64);

    ForwardResult result;
    result.n_instances = n_instances;
    result.n_visible = n_visible;
    result.visible_capacity = alloc_visible_cap;
    result.per_primitive_buffers = per_primitive_buffers_base;
    result.per_primitive_buffers_size = PerPrimitiveBuffers::required_persistent(alloc_visible_cap);
    result.primitive_work_indices = primitive_work_indices;
    result.visible_indices = visible_indices;
    result.active_block_flag = active_block_flag;
    result.active_block_ids = active_block_ids;
    result.n_active_blocks = static_cast<int>(h_scan.n_active_blocks);
    result.depth_planes = depth_planes;
    result.primitive_normals = primitive_normals;
    result.sorted_primitive_indices = sorted_primitive_indices;
    result.contributor_masks = contributor_masks;
    result.contributor_positions = contributor_positions;
    result.primitive_touched = primitive_touched;
    result.contributor_storage_size = contributor_storage_size;
    result.sorted_primitive_indices_size = static_cast<size_t>(std::max(n_instances, 0)) * sizeof(uint);
    result.per_instance_sort_total_size = per_instance_sort_total_size;
    result.visible_sort_scratch_size = visible_sort_scratch_size;
    result.tile_sort_key_bytes = tile_sort_key_bytes;
    result.sorted_indices_are_work_indices = emit_work_idx;
    result.per_instance_sort_scratch_size = per_instance_sort_total_size > result.sorted_primitive_indices_size
                                                ? per_instance_sort_total_size - result.sorted_primitive_indices_size
                                                : 0;
    return result;
}
