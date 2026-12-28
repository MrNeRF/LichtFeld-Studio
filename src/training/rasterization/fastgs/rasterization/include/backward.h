/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "fused_adam_types.h"
#include "helper_math.h"
#include "rasterization_config.h"
#include "rolling_shutter.cuh"
#include <cuda_runtime.h>
#include <functional>

namespace fast_lfs::rasterization {

    struct GradGeom;
    struct GradColor;

    // Compare the runtime-generic and settings-specialized preprocess kernels in tests.
    void set_force_generic_preprocess_for_testing(bool force) noexcept;
    [[nodiscard]] bool force_generic_preprocess_for_testing() noexcept;

    bool backward(
        const float* densification_error_map,
        const float* grad_image,
        const BackgroundAlphaGradient& background_grad,
        const float* grad_depth,
        const float* grad_normal, // [3*H*W] or nullptr
        const float* image,
        const float* alpha,
        const float3* means,
        const float3* scales_raw,
        const float4* rotations_raw,
        const float* raw_opacities,
        const float4* sh_coefficients_rest, // compact float4-packed swizzled layout
        const float4* w2c,
        const float3* cam_position,
        const float3* depth_planes,      // [N_vis] or nullptr, required when grad_depth != nullptr
        const float3* primitive_normals, // [N] or nullptr, required when grad_normal != nullptr
        char* per_primitive_buffers_blob,
        char* per_tile_buffers_blob,
        const uint* sorted_primitive_indices,
        bool sorted_indices_are_work_indices,
        const unsigned char* contributor_masks,
        const uint* contributor_positions,
        std::uint8_t* primitive_touched,
        const uint* primitive_work_indices,
        const uint* visible_indices,
        const std::uint8_t* active_block_flag,
        const uint* active_block_ids,
        const int n_active_blocks,
        char* sparse_rebound_blob,
        bool rebound_already_cleared,
        GradGeom* grad_geom_helper,
        GradColor* grad_color_helper,
        float* grad_depth_helper,
        float* grad_edge_helper,
        float3* grad_color_mean_helper,
        float3* grad_depth_plane_helper,
        float3* grad_normal_helper,  // [N_vis] or nullptr, required when grad_normal != nullptr
        float4* grad_w2c,            // [4] rows or nullptr; dL/d(w2c) rows 0-2 are added
        float3* grad_cam_position,   // [1] or nullptr, required with grad_w2c; dL/d(cam_position) is added
        float* densification_weight, // [N] or nullptr
        float* densification_error,  // [N] or nullptr
        const int n_primitives,
        const int n_instances,
        const int n_visible,
        const int visible_capacity,
        const int active_sh_bases,
        const int sh_layout_bases,
        const int width,
        const int height,
        const float fx,
        const float fy,
        const float cx,
        const float cy,
        bool mip_filter,
        float dilation_scale,
        DensificationType densification_type,
        FusedAdamSettings fused_adam,
        // model-truth shN-rest decode binds (fused Adam's copy is
        // enablement-gated and null during SH warmup).
        const float2* shN_value_bounds,
        const uint shN_value_n_cells,
        const uint shN_value_bits,
        const float* edge_weight_map,
        float* edge_score_out,
        cudaStream_t stream,
        const ColorVarianceLoss& color_variance = {},
        const DepthCoherenceLoss& depth_coherence = {},
        bool surface_depth = false,
        const NativeLens& lens = {}, RollingFrame rolling_frame = {});

    void flush_lazy_adam(
        const FusedAdamSettings& fused_adam,
        const int n_primitives,
        const int active_sh_bases,
        const int sh_layout_bases,
        cudaStream_t stream);

} // namespace fast_lfs::rasterization
