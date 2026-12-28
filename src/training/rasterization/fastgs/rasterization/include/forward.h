/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "helper_math.h"
#include "rolling_shutter.cuh"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <functional>

namespace fast_lfs::rasterization {

    struct ForwardResult {
        int n_instances = 0;
        int n_visible = 0;
        int visible_capacity = 0;
        char* per_primitive_buffers = nullptr;
        size_t per_primitive_buffers_size = 0;
        uint* primitive_work_indices = nullptr;
        uint* visible_indices = nullptr;
        std::uint8_t* active_block_flag = nullptr;
        uint* active_block_ids = nullptr;
        int n_active_blocks = 0;
        float3* depth_planes = nullptr;
        float3* primitive_normals = nullptr;
        uint* sorted_primitive_indices = nullptr;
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
        bool visible_capacity_overflow = false;
    };

    // Disables the touched flags that let backward preprocessing skip occluded rows.
    void set_touched_gating_for_testing(bool enabled) noexcept;
    [[nodiscard]] bool touched_gating_for_testing() noexcept;

    // 0: packed depth/tile keys, 1: stable depth then tile, 2: size-based dispatch.
    void set_sort_mode_for_testing(int mode) noexcept;
    [[nodiscard]] int sort_mode_for_testing() noexcept;

    // Warp-cull mode for blend_cu:
    /// 0 = enabled (production), 1 = disabled (all-1s mask, reference),
    /// 2 = wrong empty mask (deliberately incorrect).
    void set_warp_cull_mode_for_testing(int mode) noexcept;
    [[nodiscard]] int warp_cull_mode_for_testing() noexcept;
    /// Override forward blend fetch batch size (multiple of 32, 32..256). 0 = config default.
    void set_blend_batch_size_for_testing(int batch_size) noexcept;

    ForwardResult forward(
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
        const float2* sh_value_bounds, // null = fp32 or IEEE f16
        unsigned int sh_value_n_cells,
        unsigned int sh_value_bits, // 0=fp32, 16=q16 (with bounds) or IEEE f16 (no bounds)
        const float4* w2c,
        const float3* cam_position,
        float* image,
        float* alpha,
        float* depth,
        float* normal,         // [3*H*W] or nullptr
        const float* bg_color, // [3] device solid bg, or nullptr
        const float* bg_image, // [3*H*W] CHW per-pixel bg, or nullptr (wins over bg_color)
        const int n_primitives,
        const int active_sh_bases,
        const int sh_layout_bases,
        const int width,
        const int height,
        const float fx,
        const float fy,
        const float cx,
        const float cy,
        const float near,
        const float far,
        bool mip_filter,
        cudaStream_t stream,
        float* max_screen_share = nullptr,
        float dilation_scale = 1.0f,
        int visible_capacity_hint = 0,
        bool surface_depth = false,
        bool radial_sort = false,
        const NativeLens& lens = {}, const NativeLensTiles& tiles = {},
        RollingFrame rolling_frame = {});

} // namespace fast_lfs::rasterization
