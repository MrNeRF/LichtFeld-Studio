/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "buffer_utils.h"
#include "fused_adam_types.h"
#include "helper_math.h"
#include "rasterization_config.h"
#include "rolling_shutter.cuh"
#include <cstdint>
#include <cuda_runtime.h>

namespace fast_lfs::rasterization::detail {

    struct BlendBackwardArgs {
        PerPrimitiveBuffers per_primitive_buffers;
        PerTileBuffers per_tile_buffers;
        const uint* sorted_primitive_indices;
        bool sorted_indices_are_work_indices;
        const unsigned char* contributor_masks;
        const uint* contributor_positions;
        const uint* primitive_work_indices;
        const float3* primitive_normals;
        const float* grad_image;
        BackgroundAlphaGradient background_grad;
        const float* grad_depth;
        const float* grad_normal;
        const float* image;
        const float* alpha;
        GradGeom* grad_geom_helper;
        GradColor* grad_color_helper;
        float* grad_depth_helper;
        float* grad_edge_helper;
        float3* grad_depth_plane_helper;
        float3* grad_normal_helper;
        const float* densification_error_map;
        const float* edge_weight_map;
        bool record_blend_peak;
        bool record_edge_score;
        std::uint8_t* primitive_touched;
        FastGSForwardStatus* fastgs_status;
        int n_tiles;
        int n_instances;
        int n_primitives;
        int n_visible;
        int width;
        int height;
        uint grid_x;
        ColorVarianceLoss color_variance;
        DepthCoherenceLoss depth_coherence;
        bool value_only_geometry_grad;
        DensificationType effective_densification_type;
        int warp_cull_mode;
        cudaStream_t stream;
    };

    struct SparseBackwardArgs {
        const float3* means;
        const float3* scales_raw;
        const float4* rotations_raw;
        const float4* sh_coefficients_rest;
        const float4* w2c;
        const float3* cam_position;
        const float* raw_opacities;
        const std::uint8_t* active_block_flag;
        const uint* active_block_ids;
        const uint* primitive_work_indices;
        const std::uint8_t* primitive_touched;
        const PackedMeanBBox* projected_geometry;
        const ProjectedAttrs* projected_attrs;
        const GradGeom* grad_geom_helper;
        const GradColor* grad_color_helper;
        const float* grad_depth_helper;
        const float* grad_edge_helper;
        const float3* grad_depth_plane_helper;
        const float3* grad_normal_helper;
        const float* grad_normal;
        float3* grad_color_mean_helper;
        float4* grad_w2c;
        float3* grad_cam_position;
        float* densification_weight;
        float* densification_error;
        const float* densification_error_map;
        float* edge_score_out;
        float* blend_peak_out;
        DensificationType densification_type;
        DensificationType effective_blend_dens_type;
        FusedAdamSettings fused_adam;
        SparseReboundState rebound;
        const float2* shN_value_bounds;
        uint shN_value_n_cells;
        uint shN_value_bits;
        float inv_hw;
        float w_f;
        float h_f;
        float fx;
        float fy;
        float clip_left;
        float clip_right;
        float clip_top;
        float clip_bottom;
        float dilation_scale;
        bool mip_filter;
        bool surface_depth;
        NativeLens lens;
        RollingFrame rolling;
        int n_primitives;
        int n_active_blocks;
        int active_sh_bases;
        uint sh_layout_slots;
        cudaStream_t stream;
    };

    struct DensePreprocessBackwardArgs {
        const float3* means;
        const float3* scales_raw;
        const float4* rotations_raw;
        const float4* sh_coefficients_rest;
        const float4* w2c;
        const float3* cam_position;
        const float* raw_opacities;
        const std::uint8_t* active_block_flag;
        const uint* primitive_work_indices;
        const std::uint8_t* primitive_touched;
        const PackedMeanBBox* projected_geometry;
        const ProjectedAttrs* projected_attrs;
        const GradGeom* grad_geom_helper;
        const GradColor* grad_color_helper;
        const float* grad_depth_helper;
        const float* grad_edge_helper;
        const float3* grad_depth_plane_helper;
        const float3* grad_normal_helper;
        const float* grad_normal;
        float4* grad_w2c;
        float3* grad_cam_position;
        float* densification_weight;
        float* densification_error;
        const float* densification_error_map;
        float* edge_score_out;
        float* blend_peak_out;
        DensificationType densification_type;
        DensificationType effective_blend_dens_type;
        int n_primitives;
        int active_sh_bases;
        float w_f;
        float h_f;
        float fx;
        float fy;
        float cx;
        float cy;
        float clip_left;
        float clip_right;
        float clip_top;
        float clip_bottom;
        float dilation_scale;
        uint sh_layout_slots;
        bool mip_filter;
        bool surface_depth;
        NativeLens lens;
        RollingFrame rolling;
        FusedAdamSettings fused_adam;
        const float2* shN_value_bounds;
        uint shN_value_n_cells;
        uint shN_value_bits;
        cudaStream_t stream;
    };

    // Returns true when pure depth-coherence (zconc) was fused into blend_backward_subtile_cu.
    bool launch_blend_backward(const BlendBackwardArgs& args);
    void launch_sparse_backward(const SparseBackwardArgs& args);
    void launch_flush_lazy_adam_kernels(const FusedAdamSettings& fused_adam,
                                        int n_primitives,
                                        int active_sh_bases,
                                        uint sh_layout_slots,
                                        cudaStream_t stream, bool before_step = false);

    void launch_dense_preprocess_fast_nomip(const DensePreprocessBackwardArgs& args);
    void launch_dense_preprocess_fast_mip(const DensePreprocessBackwardArgs& args);
    void launch_dense_preprocess_generic_nomip(const DensePreprocessBackwardArgs& args);
    void launch_dense_preprocess_generic_mip(const DensePreprocessBackwardArgs& args);
    void launch_dense_preprocess_camgrad_nomip(const DensePreprocessBackwardArgs& args);
    void launch_dense_preprocess_camgrad_mip(const DensePreprocessBackwardArgs& args);
    void launch_dense_preprocess_native_nomip(const DensePreprocessBackwardArgs& args);
    void launch_dense_preprocess_native_mip(const DensePreprocessBackwardArgs& args);

} // namespace fast_lfs::rasterization::detail
