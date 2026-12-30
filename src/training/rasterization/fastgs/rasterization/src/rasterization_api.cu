/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "backward.h"
#include "buffer_utils.h"
#include "core/cuda/memory_arena.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "forward.h"
#include "helper_math.h"
#include "lfs/cuda_scratch.hpp"
#include "rasterization_api.h"
#include "rasterization_config.h"
#include "utils.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <cuda_runtime.h>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fast_lfs::rasterization {

    namespace {
        thread_local std::string last_forward_error;
        thread_local std::string last_backward_error;
        // Host-only adaptive visible capacity hint for single-pass forward compaction (no GPU ownership).
        thread_local float tl_native_ratio = 0.55f;
        thread_local int tl_native_count = 0;
        thread_local cudaStream_t tl_native_stream = nullptr;
        thread_local int tl_visible_cap_hint = 0;
        thread_local int tl_visible_cap_n_prim = 0;
        thread_local int tl_visible_low_streak = 0;

        // count cudaPointerGetAttributes preflight calls (test/telemetry).
        std::atomic<std::uint64_t> g_preflight_pointer_attr_calls{0};

        // Backward helpers are compact [V] AoS arrays (GradGeom + GradColor)
        // plus optional depth-plane/normal helpers and sparse rebound scratch,
        // laid out contiguously so one cudaMemsetAsync clears the entire prefix.
        struct BackwardSlabLayout {
            size_t geom_offset = 0;
            size_t color_offset = 0;
            size_t depth_offset = 0;
            size_t edge_offset = 0;
            size_t depth_plane_offset = 0;
            size_t normal_offset = 0;
            size_t rebound_offset = 0;
            size_t cleared_bytes = 0;
            size_t total_slab_bytes = 0;
            size_t color_mean_bytes = 0;
        };

        BackwardSlabLayout compute_backward_slab_layout(
            const int n_visible,
            const int n_primitives,
            const bool has_depth_coherence,
            const bool has_edge,
            const bool has_depth_plane,
            const bool has_normal,
            const bool has_color_mean) {
            BackwardSlabLayout layout{};
            const size_t n = static_cast<size_t>(std::max(n_visible, 0));
            if (n == 0)
                return layout;
            const auto align256 = [](const size_t b) { return (b + 255u) & ~size_t{255u}; };
            size_t cursor = 0;
            layout.geom_offset = cursor;
            cursor += align256(n * sizeof(GradGeom));
            layout.color_offset = cursor;
            cursor += align256(n * sizeof(GradColor));
            if (has_depth_coherence) {
                layout.depth_offset = cursor;
                cursor += align256(n * sizeof(float));
            }
            if (has_edge) {
                layout.edge_offset = cursor;
                cursor += align256(n * sizeof(float));
            }
            if (has_depth_plane) {
                layout.depth_plane_offset = cursor;
                cursor += align256(n * sizeof(float3));
            }
            if (has_normal) {
                layout.normal_offset = cursor;
                cursor += align256(n * sizeof(float3));
            }
            size_t rebound_bytes = 0;
            size_t rebound_clear_bytes = 0;
            if (n_primitives > 0) {
                rebound_bytes = SparseReboundState::required_bytes(n_primitives);
                // SparseReboundState::from_blob(nullptr, ...) computes clear_bytes only from n_primitives.
                const size_t nb = (static_cast<size_t>(n_primitives) + 255u) / 256u;
                const size_t words = (nb + 31u) / 32u;
                rebound_clear_bytes =
                    align256(2u * kSparseReboundSlots * sizeof(std::uint32_t)) +
                    align256(kSparseReboundSlots * words * sizeof(std::uint32_t)) +
                    align256(kSparseReboundSlots * nb * sizeof(std::uint32_t)) +
                    align256((kSparseReboundSlots - 1) * nb * sizeof(std::uint32_t));
            }
            layout.rebound_offset = cursor;
            layout.cleared_bytes = cursor + rebound_clear_bytes;
            layout.total_slab_bytes = cursor + rebound_bytes;
            if (has_color_mean) {
                layout.color_mean_bytes = align256(n * sizeof(float3));
            }
            return layout;
        }

#ifndef NDEBUG
        // Debug-only preflight helpers (skipped entirely in Release).
        const char* cuda_memory_type_name(cudaMemoryType type) {
            switch (type) {
            case cudaMemoryTypeHost: return "host";
            case cudaMemoryTypeDevice: return "device";
            case cudaMemoryTypeManaged: return "managed";
            default: return "unknown";
            }
        }

        int checked_current_cuda_device(const char* phase) {
            int device_count = 0;
            const cudaError_t count_err = cudaGetDeviceCount(&device_count);
            if (count_err != cudaSuccess) {
                LFS_ENSURE_CUDA_SUCCESS_MSG(
                    count_err, "cudaGetDeviceCount(FastGS preflight)", phase);
            }
            LFS_ASSERT_MSG(device_count > 0,
                           lfs::core::detail::format_cuda_safe(
                               "{}: no CUDA devices are visible", phase));

            int current_device = -1;
            const cudaError_t device_err = cudaGetDevice(&current_device);
            if (device_err != cudaSuccess) {
                LFS_ENSURE_CUDA_SUCCESS_MSG(
                    device_err, "cudaGetDevice(FastGS preflight)",
                    lfs::core::detail::format_cuda_safe(
                        "phase={}, device_count={}", phase, device_count));
            }
            LFS_ASSERT_MSG(
                current_device >= 0 && current_device < device_count,
                lfs::core::detail::format_cuda_safe(
                    "{}: current CUDA device ordinal is out of range "
                    "(current_device={}, device_count={})",
                    phase, current_device, device_count));
            return current_device;
        }

        void checked_no_pending_cuda_error(const char* phase) {
            const cudaError_t pending_err = cudaPeekAtLastError();
            if (pending_err != cudaSuccess) {
                LFS_ENSURE_CUDA_SUCCESS_MSG(
                    pending_err, "cudaPeekAtLastError(FastGS preflight)",
                    lfs::core::detail::format_cuda_safe(
                        "{}: pending CUDA error before buffer sizing", phase));
            }
        }

        void checked_device_pointer_on_current_device(
            const void* ptr,
            const char* name,
            int current_device) {
            LFS_ASSERT_MSG(ptr != nullptr,
                           lfs::core::detail::format_cuda_safe(
                               "FastGS forward preflight: {} is null", name));

            g_preflight_pointer_attr_calls.fetch_add(1, std::memory_order_relaxed);
            cudaPointerAttributes attrs{};
            const cudaError_t attr_err = cudaPointerGetAttributes(&attrs, ptr);
            if (attr_err != cudaSuccess) {
                LFS_ENSURE_CUDA_SUCCESS_MSG(
                    attr_err, "cudaPointerGetAttributes(FastGS preflight)", name);
            }
            LFS_ASSERT_MSG(
                attrs.type == cudaMemoryTypeDevice,
                lfs::core::detail::format_cuda_safe(
                    "FastGS forward preflight: {} is not device memory (type={})",
                    name, cuda_memory_type_name(attrs.type)));
            LFS_ASSERT_MSG(
                attrs.device == current_device,
                lfs::core::detail::format_cuda_safe(
                    "FastGS forward preflight: {} is allocated on CUDA device {} "
                    "but the current CUDA device is {}",
                    name, attrs.device, current_device));
        }
#endif // !NDEBUG

        void validate_fastgs_forward_cuda_preflight(
            const float* means_ptr,
            const float* scales_raw_ptr,
            const float* rotations_raw_ptr,
            const float* opacities_raw_ptr,
            const float* sh_coefficients_0_ptr,
            const float* sh_coefficients_rest_ptr,
            const float* w2c_ptr,
            const float* cam_position_ptr,
            const float* image_ptr,
            const float* alpha_ptr,
            const float* depth_ptr,
            int n_primitives,
            int active_sh_bases,
            int sh_layout_bases,
            int width,
            int height,
            int n_tiles,
            const RollingShutterParams& shutter) {
            // Cheap dimension checks always run (not host driver calls).
            if (n_primitives <= 0 || active_sh_bases <= 0 || active_sh_bases > 16 ||
                sh_layout_bases <= 0 || sh_layout_bases > 16 ||
                width <= 0 || height <= 0 || n_tiles <= 0) {
                throw std::runtime_error(
                    "FastGS forward preflight: invalid dimensions"
                    " (n_primitives=" +
                    std::to_string(n_primitives) +
                    ", active_sh_bases=" + std::to_string(active_sh_bases) +
                    ", sh_layout_bases=" + std::to_string(sh_layout_bases) +
                    ", width=" + std::to_string(width) +
                    ", height=" + std::to_string(height) +
                    ", n_tiles=" + std::to_string(n_tiles) + ")");
            }
            if (sh_layout_bases < active_sh_bases) {
                throw std::runtime_error(
                    "FastGS forward preflight: SH layout is smaller than active SH degree"
                    " (active_sh_bases=" +
                    std::to_string(active_sh_bases) +
                    ", sh_layout_bases=" + std::to_string(sh_layout_bases) + ")");
            }

#ifndef NDEBUG
            // Full CUDA pointer attribute validation — debug builds only.
            const int current_device = checked_current_cuda_device("FastGS forward preflight");
            checked_no_pending_cuda_error("FastGS forward preflight");

            checked_device_pointer_on_current_device(means_ptr, "means_ptr", current_device);
            checked_device_pointer_on_current_device(scales_raw_ptr, "scales_raw_ptr", current_device);
            checked_device_pointer_on_current_device(rotations_raw_ptr, "rotations_raw_ptr", current_device);
            checked_device_pointer_on_current_device(opacities_raw_ptr, "opacities_raw_ptr", current_device);
            checked_device_pointer_on_current_device(sh_coefficients_0_ptr, "sh_coefficients_0_ptr", current_device);
            if (active_sh_bases > 1) {
                checked_device_pointer_on_current_device(sh_coefficients_rest_ptr, "sh_coefficients_rest_ptr", current_device);
            }
            checked_device_pointer_on_current_device(w2c_ptr, "w2c_ptr", current_device);
            checked_device_pointer_on_current_device(cam_position_ptr, "cam_position_ptr", current_device);
            if (shutter.shutter_type != RollingShutterParams::Global) {
                checked_device_pointer_on_current_device(shutter.w2c_start, "w2c_start", current_device);
                checked_device_pointer_on_current_device(shutter.w2c_end, "w2c_end", current_device);
            }
            checked_device_pointer_on_current_device(image_ptr, "image_ptr", current_device);
            checked_device_pointer_on_current_device(alpha_ptr, "alpha_ptr", current_device);
            if (depth_ptr != nullptr) {
                checked_device_pointer_on_current_device(depth_ptr, "depth_ptr", current_device);
            }
#else
            (void)means_ptr;
            (void)scales_raw_ptr;
            (void)rotations_raw_ptr;
            (void)opacities_raw_ptr;
            (void)sh_coefficients_0_ptr;
            (void)sh_coefficients_rest_ptr;
            (void)w2c_ptr;
            (void)cam_position_ptr;
            (void)shutter;
            (void)image_ptr;
            (void)alpha_ptr;
            (void)depth_ptr;
#endif
        }
    } // namespace

    std::uint64_t preflight_pointer_attr_call_count() noexcept {
        return g_preflight_pointer_attr_calls.load(std::memory_order_relaxed);
    }

    void reset_preflight_pointer_attr_call_count() noexcept {
        g_preflight_pointer_attr_calls.store(0, std::memory_order_relaxed);
    }

    ForwardContext forward_raw(
        const float* means_ptr,
        const float* scales_raw_ptr,
        const float* rotations_raw_ptr,
        const float* opacities_raw_ptr,
        const float* sh_coefficients_0_ptr,
        const float* sh_coefficients_rest_ptr,
        const float* w2c_ptr,
        const float* cam_position_ptr,
        float* image_ptr,
        float* alpha_ptr,
        float* depth_ptr,
        float* normal_ptr,
        const float* bg_color_ptr,
        const float* bg_image_ptr,
        int n_primitives,
        int active_sh_bases,
        int sh_layout_bases,
        int width,
        int height,
        float focal_x,
        float focal_y,
        float center_x,
        float center_y,
        float near_plane,
        float far_plane,
        bool mip_filter,
        cudaStream_t stream,
        const float* sh_value_bounds_ptr,
        unsigned int sh_value_n_cells,
        unsigned int sh_value_bits,
        float* max_screen_share_ptr,
        float dilation_scale,
        bool surface_depth,
        bool radial_sort,
        const NativeLens& lens, const NativeLensTiles& tiles,
        const bool reserve_color_mean,
        const bool reserve_edge,
        RollingShutterParams shutter) {

        if (stream == nullptr) {
            stream = lfs::core::getCurrentCUDAStream();
        }

        lfs::core::RasterizerMemoryArena* arena = nullptr;
        uint64_t frame_id = 0;
        bool frame_started = false;
        try {
            auto fail = [&](std::string message, const bool resource_exhausted) {
                if (frame_started && arena) {
                    arena->end_frame(frame_id, stream);
                    frame_started = false;
                }
                last_forward_error = std::move(message);
                ForwardContext error_ctx = {};
                error_ctx.success = false;
                error_ctx.resource_exhausted = resource_exhausted;
                error_ctx.error_message = last_forward_error.c_str();
                error_ctx.frame_id = frame_id;
                error_ctx.stream = stream;
                return error_ctx;
            };

            if (n_primitives <= 0 || width <= 0 || height <= 0) {
                return fail("FastGS forward preflight: invalid dimensions"
                            " (n_primitives=" +
                                std::to_string(n_primitives) +
                                ", width=" + std::to_string(width) +
                                ", height=" + std::to_string(height) + ")",
                            false);
            }

            RollingFrame rolling_frame{shutter};
            if (shutter.shutter_type != RollingShutterParams::Global) {
                if (shutter.shutter_type < RollingShutterParams::TopToBottom ||
                    shutter.shutter_type > RollingShutterParams::RightToLeft ||
                    !shutter.w2c_start || !shutter.w2c_end)
                    return fail("FastGS rolling shutter requires a valid direction and both device poses", false);
                if (shutter.width < 0 || shutter.height < 0)
                    return fail("FastGS rolling shutter sensor dimensions must be nonnegative", false);
                if (!shutter.width)
                    rolling_frame.params.width = width;
                if (!shutter.height)
                    rolling_frame.params.height = height;
            }

            // Calculate grid dimensions
            const dim3 grid(div_round_up(width, config::tile_width),
                            div_round_up(height, config::tile_height), 1);
            const uint64_t n_tiles_u64 = static_cast<uint64_t>(grid.x) * static_cast<uint64_t>(grid.y);
            const int n_tiles = checked_to_int(n_tiles_u64, "n_tiles exceeds int range");

            // Get global arena and begin frame before buffer sizing. begin_frame
            // synchronizes prior arena users, so asynchronous CUDA failures are
            // attributed before the CUB workspace query below.
            arena = &lfs::core::GlobalArenaManager::instance().get_arena();

            constexpr int kSmallPrimitiveExactCap = 262144;
            int visible_cap = n_primitives;
            const bool native = lens.kind != ProjectionKind::Pinhole;
            if (native) {
                // Carry headroom through densification, reset on a new stream or a large scene change.
                if (stream != tl_native_stream || std::abs(tl_native_count - n_primitives) > n_primitives / 4)
                    tl_native_ratio = 0.55f;
                tl_native_stream = stream;
                tl_native_count = n_primitives;
                visible_cap = std::min(n_primitives, std::max(kSmallPrimitiveExactCap,
                                                              static_cast<int>(std::ceil(tl_native_ratio * static_cast<double>(n_primitives)))));
            } else if (n_primitives > kSmallPrimitiveExactCap) {
                if (tl_visible_cap_hint <= 0 || tl_visible_cap_n_prim != n_primitives) {
                    visible_cap = std::min(n_primitives, std::max(kSmallPrimitiveExactCap, (n_primitives * 11) / 20));
                    tl_visible_cap_hint = visible_cap;
                    tl_visible_cap_n_prim = n_primitives;
                    tl_visible_low_streak = 0;
                } else {
                    visible_cap = std::min(n_primitives, tl_visible_cap_hint);
                }
            }

            const size_t per_tile_size = required<PerTileBuffers>(n_tiles);
            char* per_tile_buffers_blob = nullptr;
            std::shared_ptr<FastGSPhaseArena> phase_arena;
            std::function<char*(size_t)> phase_backward_allocator;
            ForwardResult forward_result;

            for (int attempt = 0; attempt < 3; ++attempt) {
                frame_id = arena->begin_frame(stream);
                frame_started = true;
                // Restore caller-provided pointer on every attempt so a visible-capacity overflow
                // never leaves rolling_frame pointing into a recycled arena frame.
                rolling_frame.params.prepared = shutter.prepared;

                if (attempt == 0) {
                    validate_fastgs_forward_cuda_preflight(
                        means_ptr,
                        scales_raw_ptr,
                        rotations_raw_ptr,
                        opacities_raw_ptr,
                        sh_coefficients_0_ptr,
                        sh_coefficients_rest_ptr,
                        w2c_ptr,
                        cam_position_ptr,
                        image_ptr,
                        alpha_ptr,
                        depth_ptr,
                        n_primitives,
                        active_sh_bases,
                        sh_layout_bases,
                        width,
                        height,
                        n_tiles, shutter);
                }

                auto per_primitive_allocator =
                    arena->get_allocator(frame_id, "fastgs.per_primitive");
                auto per_tile_allocator =
                    arena->get_allocator(frame_id, "fastgs.per_tile");
                auto sort_phase_allocator =
                    arena->get_allocator(frame_id, "fastgs.sort_phase");
                phase_arena = std::make_shared<FastGSPhaseArena>(sort_phase_allocator, stream);
                auto phase_forward_allocator =
                    phase_arena->allocator(FastGSPhaseArena::Phase::Forward);
                phase_backward_allocator =
                    phase_arena->allocator(FastGSPhaseArena::Phase::Backward);

                per_tile_buffers_blob = per_tile_allocator(per_tile_size);
                if (!per_tile_buffers_blob) {
                    return fail("OUT_OF_MEMORY: Failed to allocate tile buffers from arena", true);
                }

                // Include work maps, active blocks, visible indices and optional depth/normal planes.
                const auto per_primitive_buffers_func = [&](size_t bytes) {
                    phase_arena->account_primitive(bytes);
                    return per_primitive_allocator(bytes);
                };
                std::function<char*(size_t)> per_tile_buffers_func =
                    [&per_tile_buffers_blob](size_t /*size*/) -> char* {
                    return per_tile_buffers_blob;
                };

                if (shutter.shutter_type != RollingShutterParams::Global) {
                    rolling_frame.samples = reinterpret_cast<float4*>(
                        per_primitive_buffers_func(sizeof(float4) * static_cast<size_t>(visible_cap)));
                    if (!rolling_frame.samples)
                        return fail("OUT_OF_MEMORY: Failed to allocate rolling shutter samples", true);
                    if (!rolling_frame.params.prepared) {
                        auto* prepared_dst = reinterpret_cast<RollingConstants*>(
                            per_primitive_buffers_func(sizeof(RollingConstants)));
                        if (!prepared_dst)
                            return fail("OUT_OF_MEMORY: Failed to allocate rolling shutter constants", true);
                        rolling::prepare_rolling_constants_kernel<<<1, 32, 0, stream>>>(
                            rolling_frame.params, prepared_dst);
                        LFS_CUDA_LAUNCH_CHECK(stream, "training.rs.prepare_constants");
                        rolling_frame.params.prepared = prepared_dst;
                    }
                }
                forward_result = forward(
                    per_primitive_buffers_func,
                    [phase_arena](size_t size) { phase_arena->begin_phase(FastGSPhaseArena::Phase::Forward, size); },
                    phase_forward_allocator,
                    [phase_arena](const void* source, size_t size) { return phase_arena->retain_prefix(source, size); },
                    per_tile_buffers_func,
                    reinterpret_cast<const float3*>(means_ptr),
                    reinterpret_cast<const float3*>(scales_raw_ptr),
                    reinterpret_cast<const float4*>(rotations_raw_ptr),
                    opacities_raw_ptr,
                    reinterpret_cast<const float3*>(sh_coefficients_0_ptr),
                    reinterpret_cast<const float4*>(sh_coefficients_rest_ptr),
                    reinterpret_cast<const float2*>(sh_value_bounds_ptr),
                    sh_value_n_cells,
                    sh_value_bits,
                    reinterpret_cast<const float4*>(w2c_ptr),
                    reinterpret_cast<const float3*>(cam_position_ptr),
                    image_ptr,
                    alpha_ptr,
                    depth_ptr,
                    normal_ptr,
                    bg_color_ptr,
                    bg_image_ptr,
                    n_primitives,
                    active_sh_bases,
                    sh_layout_bases,
                    width,
                    height,
                    focal_x,
                    focal_y,
                    center_x,
                    center_y,
                    near_plane,
                    far_plane,
                    mip_filter,
                    stream,
                    max_screen_share_ptr,
                    dilation_scale,
                    visible_cap,
                    surface_depth,
                    radial_sort,
                    lens, tiles, rolling_frame);

                if (!forward_result.visible_capacity_overflow) {
                    if (native) {
                        const float target = 1.0625f * forward_result.n_visible / n_primitives;
                        tl_native_ratio = std::clamp(std::max(target, tl_native_ratio * 0.998f), 0.25f, 1.0f);
                    } else if (n_primitives > kSmallPrimitiveExactCap) {
                        if (forward_result.n_visible * 4 < visible_cap * 3) {
                            if (++tl_visible_low_streak >= 32) {
                                const int shrunk = std::max(
                                    kSmallPrimitiveExactCap,
                                    (visible_cap * 7 + forward_result.n_visible * 2) / 8);
                                tl_visible_cap_hint = std::min(n_primitives, std::max(shrunk, forward_result.n_visible + 4096));
                                tl_visible_low_streak = 0;
                            }
                        } else {
                            tl_visible_low_streak = 0;
                        }
                    }
                    break;
                }

                arena->end_frame(frame_id, stream);
                frame_started = false;
                const int prev_cap = visible_cap;
                const int needed = forward_result.n_visible;
                visible_cap = (attempt == 0)
                                  ? std::min(n_primitives, std::max(needed + needed / 16, needed + 4096))
                                  : n_primitives;
                LOG_DEBUG("FastGS forward visible_cap overflow (attempt=%d, visible=%d, cap=%d, n_primitives=%d), retrying with cap=%d",
                          attempt + 1, needed, prev_cap, n_primitives, visible_cap);
                if (!native) {
                    tl_visible_cap_hint = visible_cap;
                    tl_visible_cap_n_prim = n_primitives;
                    tl_visible_low_streak = 0;
                }
            }

            // Verify allocations happened
            if (forward_result.n_instances > 0 && !forward_result.sorted_primitive_indices) {
                // Internal invariant guard, not one of the three OOM-class causes:
                // ExactAsync workspace allocation throws on real exhaustion, so
                // this firing means broken bookkeeping — must not classify retryable.
                return fail("OUT_OF_MEMORY: Sorted primitive indices were not allocated despite n_instances > 0", false);
            }

            // Reserve the backward helpers' room now, where a shortage is still a
            // retryable forward failure. backward_raw allocates them inside it, so
            // the loss phase in between can use the whole slice above the prefix.
            // On standard views, sparse SH->mean3d reuses dead projected_geometry (0 extra bytes);
            // sky-nullspace regularization needs a separate color mean.
            const auto reserve_layout = compute_backward_slab_layout(
                forward_result.n_visible, n_primitives,
                /*has_depth_coherence=*/true, /*has_edge=*/reserve_edge,
                depth_ptr != nullptr, normal_ptr != nullptr,
                /*has_color_mean=*/reserve_color_mean && active_sh_bases > 1);
            phase_arena->begin_phase_for_allocations(
                FastGSPhaseArena::Phase::Backward,
                {reserve_layout.total_slab_bytes, reserve_layout.color_mean_bytes});
            // Create and return context
            ForwardContext ctx;
            ctx.per_primitive_buffers = forward_result.per_primitive_buffers;
            ctx.per_tile_buffers = per_tile_buffers_blob;
            ctx.sorted_primitive_indices = forward_result.sorted_primitive_indices;
            ctx.contributor_masks = forward_result.contributor_masks;
            ctx.contributor_positions = forward_result.contributor_positions;
            ctx.primitive_touched = forward_result.primitive_touched;
            ctx.contributor_storage_size = forward_result.contributor_storage_size;
            ctx.per_primitive_buffers_size = forward_result.per_primitive_buffers_size;
            ctx.per_tile_buffers_size = per_tile_size;
            ctx.sorted_primitive_indices_size = forward_result.sorted_primitive_indices_size;
            ctx.per_instance_sort_scratch_size = forward_result.per_instance_sort_scratch_size;
            ctx.per_instance_sort_total_size = forward_result.per_instance_sort_total_size;
            ctx.visible_sort_scratch_size = forward_result.visible_sort_scratch_size;
            ctx.tile_sort_key_bytes = forward_result.tile_sort_key_bytes;
            ctx.sorted_indices_are_work_indices = forward_result.sorted_indices_are_work_indices;
            ctx.n_instances = forward_result.n_instances;
            ctx.n_visible = forward_result.n_visible;
            ctx.visible_capacity = forward_result.visible_capacity;
            ctx.sh_layout_bases = sh_layout_bases;
            ctx.dilation_scale = dilation_scale;
            ctx.surface_depth = surface_depth;
            ctx.lens = lens;
            ctx.rolling = rolling_frame;
            ctx.frame_id = frame_id;
            ctx.stream = stream;
            ctx.depth_planes = forward_result.depth_planes;
            ctx.primitive_normals = forward_result.primitive_normals;
            ctx.primitive_work_indices = forward_result.primitive_work_indices;
            ctx.visible_indices = forward_result.visible_indices;
            ctx.active_block_flag = forward_result.active_block_flag;
            ctx.active_block_ids = forward_result.active_block_ids;
            ctx.n_active_blocks = forward_result.n_active_blocks;
            ctx.phase_allocator = phase_backward_allocator;
            ctx.phase_arena = phase_arena;
            ctx.success = true;
            ctx.error_message = nullptr;

            return ctx;

        } catch (const std::overflow_error& e) {
            // pathological instance counts (garbage scale/rot after
            // post-grow corruption, etc.). Soft-fail the frame; trainer skips
            // the step instead of killing the run.
            if (frame_started && arena) {
                arena->end_frame(frame_id, stream);
                frame_started = false;
            }
            last_forward_error = e.what();
            ForwardContext error_ctx = {};
            error_ctx.success = false;
            error_ctx.instance_count_overflow = true;
            error_ctx.error_message = last_forward_error.c_str();
            error_ctx.frame_id = frame_id;
            error_ctx.stream = stream;
            return error_ctx;
        } catch (const std::exception& e) {
            // Clean up frame on error and return error context instead of throwing
            if (frame_started && arena) {
                arena->end_frame(frame_id, stream);
                frame_started = false;
            }
            last_forward_error = e.what();
            ForwardContext error_ctx = {};
            error_ctx.success = false;
            error_ctx.resource_exhausted =
                last_forward_error.find("OUT_OF_MEMORY") != std::string::npos;
            error_ctx.error_message = last_forward_error.c_str();
            error_ctx.frame_id = frame_id;
            error_ctx.stream = stream;
            return error_ctx;
        }
    }

    void release_forward_context(const ForwardContext& forward_ctx) {
        if (!forward_ctx.success) {
            return;
        }
        // Release on the context's stream, not the caller's current one —
        // robust against unwind paths on threads whose guard already popped.
        auto& arena = lfs::core::GlobalArenaManager::instance().get_arena();
        arena.end_frame(forward_ctx.frame_id, forward_ctx.stream);
    }

    std::function<char*(size_t)> begin_loss_phase(const ForwardContext& forward_ctx) {
        LFS_ASSERT_MSG(forward_ctx.success && forward_ctx.phase_arena,
                       "FastGS loss phase requires a live forward context");
        forward_ctx.phase_arena->begin_phase(FastGSPhaseArena::Phase::Loss, 0);
        return forward_ctx.phase_arena->allocator(FastGSPhaseArena::Phase::Loss);
    }

    lfs::training::FastGSPhaseMemory phase_memory(const ForwardContext& ctx) {
        if (!ctx.phase_arena)
            return {};
        auto memory = ctx.phase_arena->memory();
        memory.tile_bytes = ctx.per_tile_buffers_size;
        return memory;
    }

    size_t loss_phase_available_bytes(const ForwardContext& forward_ctx) {
        if (!forward_ctx.success || !forward_ctx.phase_arena) {
            return 0;
        }
        return forward_ctx.phase_arena->available_phase_bytes();
    }

    ForwardCaptureView forward_capture_view(const ForwardContext& context, const int width, const int height) {
        if (!context.success || !context.per_tile_buffers || width <= 0 || height <= 0)
            throw std::invalid_argument("Invalid context for forward capture");
        const size_t tiles = ((static_cast<size_t>(width) + 15) / 16) *
                             ((static_cast<size_t>(height) + 15) / 16);
        if (tiles > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Tile count exceeds forward capture capacity");
        char* blob = static_cast<char*>(context.per_tile_buffers);
        const auto buffers = PerTileBuffers::from_blob(blob, static_cast<int>(tiles));
        return {buffers.instance_ranges, buffers.n_contributions};
    }

    BackwardOutputs backward_raw(
        float* densification_weight_ptr,
        float* densification_error_ptr,
        const float* densification_error_map_ptr,
        const float* grad_image_ptr,
        const BackgroundAlphaGradient& background_grad,
        const float* grad_depth_ptr,
        const float* grad_normal_ptr,
        const float* image_ptr,
        const float* alpha_ptr,
        const float* means_ptr,
        const float* scales_raw_ptr,
        const float* rotations_raw_ptr,
        const float* raw_opacities_ptr,
        const float* sh_coefficients_rest_ptr,
        const float* w2c_ptr,
        const float* cam_position_ptr,
        const ForwardContext& forward_ctx,
        float* grad_w2c_ptr,
        float* grad_cam_position_ptr,
        int n_primitives,
        int n_visible,
        int active_sh_bases,
        int sh_layout_bases,
        int width,
        int height,
        float focal_x,
        float focal_y,
        float center_x,
        float center_y,
        bool mip_filter,
        DensificationType densification_type,
        const FusedAdamSettings* fused_adam,
        const float* shN_value_bounds_ptr,
        unsigned shN_value_n_cells,
        unsigned shN_value_bits,
        const float* edge_weight_map,
        float* edge_score_out,
        const ColorVarianceLoss& color_variance,
        PostBackwardVisibleHook post_backward_hook,
        const DepthCoherenceLoss& depth_coherence) {

        // The forward chose the stream and chained the arena frame on it; the
        // backward shares the same context/arena frame and must match.
        const cudaStream_t stream = forward_ctx.stream;

        BackwardOutputs outputs;
        outputs.success = false;
        outputs.error_message = nullptr;
        if (fused_adam == nullptr || !fused_adam->enabled) {
            release_forward_context(forward_ctx);
            outputs.error_message = "FastGS backward requires fused Adam settings";
            return outputs;
        }
        if (n_primitives <= 0 || n_visible < 0 || n_visible > n_primitives || width <= 0 ||
            height <= 0 || forward_ctx.n_instances < 0) {
            release_forward_context(forward_ctx);
            outputs.error_message = "Invalid dimensions in backward_raw";
            return outputs;
        }
        if (active_sh_bases <= 0 || active_sh_bases > 16 ||
            sh_layout_bases <= 0 || sh_layout_bases > 16 ||
            sh_layout_bases < active_sh_bases) {
            release_forward_context(forward_ctx);
            last_backward_error =
                "Invalid SH layout in backward_raw (active_sh_bases=" +
                std::to_string(active_sh_bases) +
                ", sh_layout_bases=" + std::to_string(sh_layout_bases) + ")";
            outputs.error_message = last_backward_error.c_str();
            return outputs;
        }
        if ((edge_weight_map == nullptr) != (edge_score_out == nullptr)) {
            release_forward_context(forward_ctx);
            outputs.error_message = "Invalid edge-score inputs in backward_raw";
            return outputs;
        }

        try {
            if ((grad_w2c_ptr == nullptr) != (grad_cam_position_ptr == nullptr))
                throw std::runtime_error("grad_w2c_ptr and grad_cam_position_ptr must be given together");
#ifndef NDEBUG
            // Debug-only device-pointer validation (skipped in Release to avoid ~25 cudaPointerGetAttributes calls/iter).
            LFS_VALIDATE_CUDA_DEVICE_POINTER(grad_image_ptr, "grad_image_ptr");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(background_grad.grad_alpha_map, "grad_alpha_map");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(background_grad.bg_color, "bg_color");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(background_grad.bg_image, "bg_image");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(background_grad.grad_alpha_extra, "grad_alpha_extra");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(grad_depth_ptr, "grad_depth_ptr");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(grad_normal_ptr, "grad_normal_ptr");
            LFS_VALIDATE_CUDA_DEVICE_POINTER(image_ptr, "image_ptr");
            LFS_VALIDATE_CUDA_DEVICE_POINTER(alpha_ptr, "alpha_ptr");
            LFS_VALIDATE_CUDA_DEVICE_POINTER(means_ptr, "means_ptr");
            LFS_VALIDATE_CUDA_DEVICE_POINTER(scales_raw_ptr, "scales_raw_ptr");
            LFS_VALIDATE_CUDA_DEVICE_POINTER(rotations_raw_ptr, "rotations_raw_ptr");
            LFS_VALIDATE_CUDA_DEVICE_POINTER(raw_opacities_ptr, "raw_opacities_ptr");
            if (active_sh_bases > 1) {
                LFS_VALIDATE_CUDA_DEVICE_POINTER(sh_coefficients_rest_ptr, "sh_coefficients_rest_ptr");
            }
            LFS_VALIDATE_CUDA_DEVICE_POINTER(w2c_ptr, "w2c_ptr");
            LFS_VALIDATE_CUDA_DEVICE_POINTER(cam_position_ptr, "cam_position_ptr");

            // Optional pointer
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(densification_weight_ptr, "densification_weight_ptr");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(densification_error_ptr, "densification_error_ptr");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(densification_error_map_ptr, "densification_error_map_ptr");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(grad_w2c_ptr, "grad_w2c_ptr");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(grad_cam_position_ptr, "grad_cam_position_ptr");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(edge_weight_map, "edge_weight_map");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(edge_score_out, "edge_score_out");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(depth_coherence.depth_map, "depth_coherence.depth_map");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(depth_coherence.lidar_depth_map, "depth_coherence.lidar_depth_map");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(depth_coherence.lidar_solid_depth_map, "depth_coherence.lidar_solid_depth_map");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(depth_coherence.lidar_band_depth_map, "depth_coherence.lidar_band_depth_map");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(depth_coherence.valid_pixel_mask, "depth_coherence.valid_pixel_mask");
            LFS_VALIDATE_CUDA_DEVICE_POINTER_OPTIONAL(depth_coherence.lidar_solid_band_mask, "depth_coherence.lidar_solid_band_mask");
#endif
        } catch (const std::exception& e) {
            release_forward_context(forward_ctx);
            last_backward_error = e.what();
            outputs.error_message = last_backward_error.c_str();
            return outputs;
        }

        // Validate forward context
        if (!forward_ctx.per_primitive_buffers || !forward_ctx.per_tile_buffers) {
            release_forward_context(forward_ctx);
            outputs.error_message = "Invalid forward context buffers";
            return outputs;
        }

        if (forward_ctx.n_instances > 0 && !forward_ctx.sorted_primitive_indices) {
            release_forward_context(forward_ctx);
            outputs.error_message = "Missing sorted primitive indices in forward context";
            return outputs;
        }

        if (forward_ctx.n_visible > 0 && (!forward_ctx.primitive_work_indices || !forward_ctx.phase_arena)) {
            release_forward_context(forward_ctx);
            outputs.error_message = "Missing backward phase state in forward context";
            return outputs;
        }
        GradGeom* grad_geom_helper = nullptr;
        GradColor* grad_color_helper = nullptr;
        float* grad_depth_helper = nullptr;
        float* grad_edge_helper = nullptr;
        float3* grad_depth_plane_helper = nullptr;
        float3* grad_color_mean_helper = nullptr;
        float3* grad_normal_helper = nullptr;
        char* sparse_rebound_blob = nullptr;
        bool rebound_already_cleared = false;
        const float3* primitive_normals = nullptr;
        const size_t visible_count = static_cast<size_t>(forward_ctx.n_visible);
        const bool depth_coherence_active =
            ((depth_coherence.weight > 0.0f && depth_coherence.depth_map != nullptr) ||
             (depth_coherence.lidar_los_weight > 0.0f && depth_coherence.lidar_depth_map != nullptr) ||
             (depth_coherence.lidar_solid_weight > 0.0f && depth_coherence.lidar_solid_depth_map != nullptr) ||
             (depth_coherence.lidar_band_weight > 0.0f && depth_coherence.lidar_band_depth_map != nullptr));
        const bool edge_active = (edge_weight_map != nullptr && edge_score_out != nullptr);
        const bool need_separate_color_mean =
            active_sh_bases > 1 &&
            ((fused_adam->sky_nullspace_reg_weight > 0.0f &&
              fused_adam->sky_sh_coeffs != nullptr) ||
             fused_adam->window_expected_alpha != nullptr);
        try {
            if (grad_depth_ptr != nullptr && visible_count > 0 && !forward_ctx.depth_planes) {
                throw std::runtime_error("Missing depth plane buffer in forward context");
            }
            if (grad_normal_ptr != nullptr) {
                primitive_normals = static_cast<const float3*>(forward_ctx.primitive_normals);
                if (visible_count > 0 && !primitive_normals) {
                    throw std::runtime_error("Missing primitive normal buffer in forward context");
                }
                if (visible_count > 0 && !forward_ctx.phase_allocator) {
                    throw std::runtime_error("Missing backward phase allocator in forward context");
                }
            }
            // The forward reserved this room; the loss scratch outside the retained interval is dead now.
            if (visible_count > 0) {
                const auto slab_layout = compute_backward_slab_layout(
                    forward_ctx.n_visible, n_primitives,
                    depth_coherence_active, edge_active,
                    grad_depth_ptr != nullptr, grad_normal_ptr != nullptr, need_separate_color_mean);
                forward_ctx.phase_arena->begin_phase_for_allocations(
                    FastGSPhaseArena::Phase::Backward,
                    {slab_layout.total_slab_bytes, slab_layout.color_mean_bytes});
                char* const cleared_slab = forward_ctx.phase_allocator(slab_layout.total_slab_bytes);
                if (!cleared_slab) {
                    throw std::runtime_error("OUT_OF_MEMORY: Failed to allocate compact backward helpers from arena");
                }
                grad_geom_helper = reinterpret_cast<GradGeom*>(cleared_slab + slab_layout.geom_offset);
                grad_color_helper = reinterpret_cast<GradColor*>(cleared_slab + slab_layout.color_offset);
                if (depth_coherence_active) {
                    grad_depth_helper = reinterpret_cast<float*>(cleared_slab + slab_layout.depth_offset);
                }
                if (edge_active) {
                    grad_edge_helper = reinterpret_cast<float*>(cleared_slab + slab_layout.edge_offset);
                }
                if (grad_depth_ptr != nullptr) {
                    grad_depth_plane_helper = reinterpret_cast<float3*>(cleared_slab + slab_layout.depth_plane_offset);
                }
                if (grad_normal_ptr != nullptr) {
                    grad_normal_helper = reinterpret_cast<float3*>(cleared_slab + slab_layout.normal_offset);
                }
                if (n_primitives > 0) {
                    sparse_rebound_blob = cleared_slab + slab_layout.rebound_offset;
                }
                if (slab_layout.color_mean_bytes > 0) {
                    grad_color_mean_helper =
                        reinterpret_cast<float3*>(forward_ctx.phase_allocator(slab_layout.color_mean_bytes));
                    if (!grad_color_mean_helper) {
                        throw std::runtime_error("OUT_OF_MEMORY: Failed to allocate SH color-mean helper from arena");
                    }
                }
                // One contiguous memset clears GradGeom, GradColor, optional depth/edge/plane/normal,
                // and the SparseReboundState header/dirty/needed prefix.
                LFS_FASTGS_CUDA_CALL(cudaMemsetAsync(cleared_slab, 0, slab_layout.cleared_bytes, stream),
                                     "cudaMemsetAsync(backward_helpers_slab)");
                rebound_already_cleared = (sparse_rebound_blob != nullptr);
            }

            if (grad_w2c_ptr) {
                LFS_FASTGS_CUDA_CALL(cudaMemsetAsync(grad_w2c_ptr, 0, 4 * 4 * sizeof(float), stream),
                                     "cudaMemsetAsync(grad_w2c)");
                LFS_FASTGS_CUDA_CALL(cudaMemsetAsync(grad_cam_position_ptr, 0, 3 * sizeof(float), stream),
                                     "cudaMemsetAsync(grad_cam_position)");
            }

            // Call the actual backward implementation
            const bool used_sparse_backward = backward(
                densification_error_map_ptr,
                grad_image_ptr,
                background_grad,
                grad_depth_ptr,
                grad_normal_ptr,
                image_ptr,
                alpha_ptr,
                reinterpret_cast<const float3*>(means_ptr),
                reinterpret_cast<const float3*>(scales_raw_ptr),
                reinterpret_cast<const float4*>(rotations_raw_ptr),
                raw_opacities_ptr,
                reinterpret_cast<const float4*>(sh_coefficients_rest_ptr),
                reinterpret_cast<const float4*>(w2c_ptr),
                reinterpret_cast<const float3*>(cam_position_ptr),
                static_cast<const float3*>(forward_ctx.depth_planes),
                primitive_normals,
                static_cast<char*>(forward_ctx.per_primitive_buffers),
                static_cast<char*>(forward_ctx.per_tile_buffers),
                static_cast<const uint*>(forward_ctx.sorted_primitive_indices),
                forward_ctx.sorted_indices_are_work_indices,
                forward_ctx.contributor_masks,
                forward_ctx.contributor_positions,
                forward_ctx.primitive_touched,
                forward_ctx.primitive_work_indices,
                forward_ctx.visible_indices,
                forward_ctx.active_block_flag,
                forward_ctx.active_block_ids,
                forward_ctx.n_active_blocks,
                sparse_rebound_blob,
                rebound_already_cleared,
                grad_geom_helper,
                grad_color_helper,
                grad_depth_helper,
                grad_edge_helper,
                grad_color_mean_helper,
                grad_depth_plane_helper,
                grad_normal_helper,
                reinterpret_cast<float4*>(grad_w2c_ptr),
                reinterpret_cast<float3*>(grad_cam_position_ptr),
                densification_weight_ptr,
                densification_error_ptr,
                n_primitives,
                forward_ctx.n_instances,
                forward_ctx.n_visible,
                forward_ctx.visible_capacity,
                active_sh_bases,
                sh_layout_bases,
                width,
                height,
                focal_x,
                focal_y,
                center_x,
                center_y,
                mip_filter,
                forward_ctx.dilation_scale,
                densification_type,
                *fused_adam,
                reinterpret_cast<const float2*>(shN_value_bounds_ptr),
                shN_value_n_cells,
                shN_value_bits,
                edge_weight_map,
                edge_score_out,
                stream,
                color_variance,
                depth_coherence,
                forward_ctx.surface_depth,
                forward_ctx.lens, forward_ctx.rolling);

            if (post_backward_hook.fn != nullptr) {
                post_backward_hook.fn(
                    post_backward_hook.user,
                    forward_ctx.visible_indices,
                    static_cast<size_t>(std::max(forward_ctx.n_visible, 0)),
                    used_sparse_backward,
                    stream);
            }

            // Mark frame as complete
            release_forward_context(forward_ctx);

            outputs.success = true;
            outputs.used_sparse_backward = used_sparse_backward;
            return outputs;

        } catch (const std::exception& e) {
            // Clean up on error
            release_forward_context(forward_ctx);

            last_backward_error = e.what();
            outputs.error_message = last_backward_error.c_str();
            return outputs;
        }
    }

    void warmup_kernels() {
        // Pre-compile rasterization kernels via minimal forward+backward pass.
        // All allocated memory is released before returning.

        constexpr int NUM_GAUSSIANS = 100;
        constexpr int IMG_WIDTH = 64;
        constexpr int IMG_HEIGHT = 64;
        constexpr float FOCAL = 50.0f;
        constexpr float CENTER_X = IMG_WIDTH / 2.0f;
        constexpr float CENTER_Y = IMG_HEIGHT / 2.0f;

        // Allocate all buffers in one block for efficiency
        constexpr size_t INPUT_SIZE = NUM_GAUSSIANS * (3 + 3 + 4 + 1 + 3) * sizeof(float) // means, scales, rotations, opacities, sh0
                                      + 16 * sizeof(float)                                // w2c
                                      + 3 * sizeof(float)                                 // cam_pos
                                      + IMG_WIDTH * IMG_HEIGHT * 5 * sizeof(float);       // image + alpha + depth

        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        lfs::training::cuda_scratch::DeviceBuffer input_buffer(
            INPUT_SIZE, stream, "fastgs.warmup.input");
        char* const buffer = input_buffer.as<char>();
        LFS_CUDA_CHECK_MSG(
            cudaMemsetAsync(buffer, 0, INPUT_SIZE, stream),
            "FastGS warmup input initialization");

        float* const means = reinterpret_cast<float*>(buffer);
        float* const scales = means + NUM_GAUSSIANS * 3;
        float* const rotations = scales + NUM_GAUSSIANS * 3;
        float* const opacities = rotations + NUM_GAUSSIANS * 4;
        float* const sh0 = opacities + NUM_GAUSSIANS;
        float* const w2c = sh0 + NUM_GAUSSIANS * 3;
        float* const cam_pos = w2c + 16;
        float* const image = cam_pos + 3;
        float* const alpha = image + IMG_WIDTH * IMG_HEIGHT * 3;
        float* const depth = alpha + IMG_WIDTH * IMG_HEIGHT;

        // Initialize rotations to identity quaternion
        std::vector<float> rot_data(NUM_GAUSSIANS * 4);
        for (int i = 0; i < NUM_GAUSSIANS; ++i) {
            rot_data[i * 4] = 1.0f; // w=1, x=y=z=0
        }
        LFS_CUDA_CHECK_MSG(
            cudaMemcpyAsync(rotations, rot_data.data(), rot_data.size() * sizeof(float),
                            cudaMemcpyHostToDevice, stream),
            "FastGS warmup rotation upload");

        // Initialize w2c to identity and camera position
        const float identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        const float cam[3] = {0.0f, 0.0f, 5.0f};
        LFS_CUDA_CHECK_MSG(
            cudaMemcpyAsync(w2c, identity, sizeof(identity), cudaMemcpyHostToDevice, stream),
            "FastGS warmup transform upload");
        LFS_CUDA_CHECK_MSG(
            cudaMemcpyAsync(cam_pos, cam, sizeof(cam), cudaMemcpyHostToDevice, stream),
            "FastGS warmup camera upload");
        LFS_CUDA_CHECK_MSG(
            cudaStreamSynchronize(stream),
            "FastGS warmup input upload sync");

        // Forward pass compiles forward kernels
        const auto ctx = forward_raw(
            means, scales, rotations, opacities, sh0, nullptr,
            w2c, cam_pos, image, alpha, depth, nullptr,
            /*bg_color_ptr=*/nullptr, /*bg_image_ptr=*/nullptr,
            NUM_GAUSSIANS, 1, 1,
            IMG_WIDTH, IMG_HEIGHT,
            FOCAL, FOCAL, CENTER_X, CENTER_Y,
            0.01f, 100.0f);

        if (ctx.success) {
            // Allocate image/alpha gradients. Gaussian gradients are fused.
            constexpr size_t GRAD_SIZE = IMG_WIDTH * IMG_HEIGHT * 4 * sizeof(float);
            lfs::training::cuda_scratch::DeviceBuffer gradient_buffer(
                GRAD_SIZE, stream, "fastgs.warmup.gradients");
            char* const grad_buffer = gradient_buffer.as<char>();
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(grad_buffer, 0, GRAD_SIZE, stream),
                "FastGS warmup gradient initialization");

            float* const grad_image = reinterpret_cast<float*>(grad_buffer);
            float* const grad_alpha = grad_image + IMG_WIDTH * IMG_HEIGHT * 3;

            auto make_param = [](float* param, const int n_elements, const int n_attributes) {
                FusedAdamParam adam_param;
                adam_param.param = param;
                adam_param.n_elements = n_elements;
                adam_param.n_attributes = n_attributes;
                adam_param.step_size = 0.0f;
                adam_param.bias_correction2_sqrt_rcp = 1.0f;
                adam_param.enabled = true;
                return adam_param;
            };

            FusedAdamSettings warmup_adam;
            warmup_adam.enabled = true;
            warmup_adam.means = make_param(means, NUM_GAUSSIANS * 3, 3);
            warmup_adam.scaling = make_param(scales, NUM_GAUSSIANS * 3, 3);
            warmup_adam.rotation = make_param(rotations, NUM_GAUSSIANS * 4, 4);
            warmup_adam.opacity = make_param(opacities, NUM_GAUSSIANS, 1);
            warmup_adam.sh0 = make_param(sh0, NUM_GAUSSIANS * 3, 3);

            // Backward pass compiles backward kernels (also releases arena)
            backward_raw(
                nullptr, nullptr, nullptr, grad_image, BackgroundAlphaGradient{.grad_alpha_map = grad_alpha}, nullptr, nullptr, image, alpha,
                means, scales, rotations, opacities, nullptr, w2c, cam_pos, ctx,
                nullptr, nullptr,
                NUM_GAUSSIANS, NUM_GAUSSIANS, 1, 1,
                IMG_WIDTH, IMG_HEIGHT, FOCAL, FOCAL, CENTER_X, CENTER_Y, true,
                DensificationType::None, &warmup_adam);

        } else {
            lfs::core::GlobalArenaManager::instance().get_arena().end_frame(ctx.frame_id, ctx.stream);
        }
    }

    void flush_lazy_adam_raw(
        const FusedAdamSettings& fused_adam,
        const int n_primitives,
        const int active_sh_bases,
        const int sh_layout_bases,
        cudaStream_t stream) {
        flush_lazy_adam(fused_adam, n_primitives, active_sh_bases, sh_layout_bases, stream);
    }

} // namespace fast_lfs::rasterization
