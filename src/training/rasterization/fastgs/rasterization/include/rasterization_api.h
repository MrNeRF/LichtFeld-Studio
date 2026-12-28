/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "fused_adam_types.h"
#include "lfs/training/fastgs_phase_memory.hpp"
#include "rasterization_config.h"
#include "rolling_shutter.cuh"
#include <cstddef> // Added for size_t
#include <cstdint>
#include <functional>
#include <memory>
#include <tuple>

// cstdint already provides std::uint64_t for preflight counters

namespace fast_lfs::rasterization {

    class FastGSPhaseArena;

    struct FastGSSettings {
        const float* cam_position_ptr; // Device pointer [3]
        int active_sh_bases;
        int sh_layout_bases;
        int width;
        int height;
        float focal_x;
        float focal_y;
        float center_x;
        float center_y;
        float near_plane;
        float far_plane;
    };

    struct ForwardContext {
        void* per_primitive_buffers = nullptr;
        void* per_tile_buffers = nullptr;
        // Points into the active rasterizer arena frame; released with frame_id.
        void* sorted_primitive_indices = nullptr;
        size_t per_primitive_buffers_size = 0;
        size_t per_tile_buffers_size = 0;
        size_t sorted_primitive_indices_size = 0;
        unsigned char* contributor_masks = nullptr;
        uint* contributor_positions = nullptr;
        std::uint8_t* primitive_touched = nullptr;
        size_t contributor_storage_size = 0;
        size_t per_instance_sort_scratch_size = 0;
        size_t per_instance_sort_total_size = 0;
        size_t visible_sort_scratch_size = 0;
        unsigned tile_sort_key_bytes = 0;
        bool sorted_indices_are_work_indices = false;
        int n_instances = 0;
        int n_visible = 0;
        int visible_capacity = 0;
        int sh_layout_bases = 1;
        // The forward's dilation factor; the backward differentiates the same kernel.
        float dilation_scale = 1.0f;
        bool surface_depth = false;
        // The forward's lens; the backward replays its projection.
        NativeLens lens{};
        RollingFrame rolling{};
        uint64_t frame_id = 0;
        // The stream all of this context's kernels/allocations are ordered on;
        // releases (sorted indices, arena frame, helper buffers) must use it.
        cudaStream_t stream = nullptr;
        void* depth_planes = nullptr;
        void* primitive_normals = nullptr;
        const uint* primitive_work_indices = nullptr;
        const uint* visible_indices = nullptr;
        const std::uint8_t* active_block_flag = nullptr;
        const uint* active_block_ids = nullptr;
        int n_active_blocks = 0;
        // Backward-phase allocator for the gradient helpers, which backward_raw
        // takes from the room the forward reserved for them.
        std::function<char*(size_t)> phase_allocator;
        std::shared_ptr<FastGSPhaseArena> phase_arena;
        // Error handling for OOM / pathological frames
        bool success = false;
        bool resource_exhausted = false;
        // 32-bit instance-count overflow (garbage extents). Soft
        // fail the step, do not kill the training run.
        bool instance_count_overflow = false;
        const char* error_message = nullptr;
    };

    ForwardContext forward_raw(
        const float* means_ptr,                // Device pointer [N*3]
        const float* scales_raw_ptr,           // Device pointer [N*3]
        const float* rotations_raw_ptr,        // Device pointer [N*4]
        const float* opacities_raw_ptr,        // Device pointer [N]
        const float* sh_coefficients_0_ptr,    // Device pointer [N*3]
        const float* sh_coefficients_rest_ptr, // Device pointer to swizzled shN (float or u16 bitcast)
        const float* w2c_ptr,                  // Device pointer [4*4]
        const float* cam_position_ptr,         // Device pointer [3]
        float* image_ptr,                      // Device pointer [3*H*W]
        float* alpha_ptr,                      // Device pointer [H*W]
        float* depth_ptr,                      // Device pointer [H*W]
        float* normal_ptr,                     // Device pointer [3*H*W] or nullptr — enables the normal render channel
        const float* bg_color_ptr,             // Device pointer [3] solid bg, or nullptr
        const float* bg_image_ptr,             // Device pointer [3*H*W] CHW, or nullptr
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
        bool mip_filter = false,
        cudaStream_t stream = nullptr,              // nullptr → getCurrentCUDAStream()
        const float* sh_value_bounds_ptr = nullptr, // float2 per 256; null = fp32/IEEE-f16 shN
        unsigned int sh_value_n_cells = 0,
        unsigned int sh_value_bits = 0, // 0=fp32, 16=q16(+bounds) or IEEE f16
        float* max_screen_share_ptr = nullptr,
        float dilation_scale = 1.0f,
        bool surface_depth = false,
        bool radial_sort = false, // Order by squared distance to the camera centre (split views).
        const NativeLens& lens = {}, const NativeLensTiles& tiles = {},
        // Backward helpers to reserve beyond the usual ones, so that a shortage fails this forward, which callers
        // can retry, and not the backward: the SH color mean of sky-nullspace regularization and the edge scores.
        bool reserve_color_mean = false,
        bool reserve_edge = false,
        RollingShutterParams shutter = {});

    void release_forward_context(const ForwardContext& forward_ctx);

    // Scratch for the work between forward and backward on the context's stream,
    // carved from the frame's phase slice above the retained forward outputs. The
    // allocator returns null when the slice cannot grow and lives as long as the
    // context. Its memory is reused by backward_raw, so nothing allocated from it
    // may be read after that begins.
    std::function<char*(size_t)> begin_loss_phase(const ForwardContext& forward_ctx);
    lfs::training::FastGSPhaseMemory phase_memory(const ForwardContext& forward_ctx);
    size_t loss_phase_available_bytes(const ForwardContext& forward_ctx);

    // Read-only device buffers for correctness captures. Their lifetime is the
    // context lifetime; callers synchronize its stream before reading them.
    struct ForwardCaptureView {
        const uint2* tile_ranges;
        const uint* last_contributors;
    };
    ForwardCaptureView forward_capture_view(const ForwardContext& context, int width, int height);

    struct BackwardOutputs {
        bool success;
        const char* error_message;
        bool used_sparse_backward = false;
    };

    // Optional callback fired on the backward stream right after backward kernels
    // complete and before release_forward_context() returns the arena frame,
    // giving callers zero-copy access to visible_indices[0..n_visible).
    struct PostBackwardVisibleHook {
        void (*fn)(void* user, const uint* visible_indices, size_t n_visible,
                   bool used_sparse_backward, cudaStream_t stream) = nullptr;
        void* user = nullptr;
    };

    BackwardOutputs backward_raw(
        float* densification_weight_ptr,          // Device pointer [N] or nullptr
        float* densification_error_ptr,           // Device pointer [N] or nullptr
        const float* densification_error_map_ptr, // Device pointer [H*W] or nullptr
        const float* grad_image_ptr,              // Device pointer [3*H*W]
        const BackgroundAlphaGradient& background_grad,
        const float* grad_depth_ptr,           // Device pointer [H*W] or nullptr
        const float* grad_normal_ptr,          // Device pointer [3*H*W] or nullptr
        const float* image_ptr,                // Device pointer [3*H*W]
        const float* alpha_ptr,                // Device pointer [H*W]
        const float* means_ptr,                // Device pointer [N*3]
        const float* scales_raw_ptr,           // Device pointer [N*3]
        const float* rotations_raw_ptr,        // Device pointer [N*4]
        const float* raw_opacities_ptr,        // Device pointer [N]
        const float* sh_coefficients_rest_ptr, // Device pointer to swizzled shN float buffer
        const float* w2c_ptr,                  // Device pointer [4*4]
        const float* cam_position_ptr,         // Device pointer [3]
        const ForwardContext& forward_ctx,
        float* grad_w2c_ptr,          // Device pointer [4*4] - output or nullptr: dL/d(w2c), rows 0-2
        float* grad_cam_position_ptr, // Device pointer [3] - output, required with grad_w2c_ptr: dL/d(cam_position)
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
        // shN representation binds, mirroring forward_raw. The backward
        // kernel decodes sh_coefficients_rest with THESE, never with the fused
        // Adam settings' copy — optimizer enablement (SH warmup) must not change
        // how the coefficient buffer is interpreted. bits==16 with bounds → q16
        // codes; bits==16 without bounds → IEEE f16 swizzle; bits==0 → fp32.
        const float* shN_value_bounds_ptr = nullptr,
        unsigned shN_value_n_cells = 0u,
        unsigned shN_value_bits = 0u,
        const float* edge_weight_map = nullptr,
        float* edge_score_out = nullptr,
        const ColorVarianceLoss& color_variance = {},
        PostBackwardVisibleHook post_backward_hook = {},
        const DepthCoherenceLoss& depth_coherence = {});

    // Pre-compile all CUDA kernels to avoid JIT delays during rendering
    void warmup_kernels();

    void flush_lazy_adam_raw(
        const FusedAdamSettings& fused_adam,
        int n_primitives,
        int active_sh_bases,
        int sh_layout_bases,
        cudaStream_t stream);

    /// cudaPointerGetAttributes preflight call count (0 in Release/NDEBUG).
    [[nodiscard]] std::uint64_t preflight_pointer_attr_call_count() noexcept;
    void reset_preflight_pointer_attr_call_count() noexcept;

} // namespace fast_lfs::rasterization
