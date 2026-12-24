/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "Common.h"
#include "TileBatch.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace gsplat_lfs {

    /////////////////////////////////////////////////
    // rasterize_to_pixels_from_world_3dgs - Forward
    /////////////////////////////////////////////////

    template <uint32_t CDIM>
    void launch_rasterize_to_pixels_from_world_3dgs_fwd_kernel(
        // Gaussian parameters
        const float* means,       // [N, 3]
        const float* quats,       // [N, 4]
        const float* scales,      // [N, 3]
        const float* colors,      // [C, N, CDIM]
        const float* opacities,   // [C, N]
        const float* backgrounds, // [C, CDIM] optional (can be nullptr) - solid color
        const float* bg_images,   // [C, CDIM, H, W] optional (can be nullptr) - per-pixel background
        const bool* masks,        // [C, tile_height, tile_width] optional
        // [C, N] mip filter: opacity factor and world variance added to every squared scale (nullptr: off)
        const float* compensations,
        const float* dilations,
        // dimensions
        uint32_t C,
        uint32_t N,
        uint32_t n_isects,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        // camera
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional
        const float* Ks,        // [C, 3, 3]
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,     // optional
        const float* tangential_coeffs, // optional
        const float* thin_prism_coeffs, // optional
        // intersections
        const int32_t* tile_offsets, // [C, tile_height, tile_width]
        const int32_t* flatten_ids,  // [n_isects]
        // outputs (pre-allocated)
        float* renders,    // [C, CDIM, image_height, image_width]
        float* alphas,     // [C, image_height, image_width, 1]
        int32_t* last_ids, // [C, image_height, image_width]
        cudaStream_t stream = nullptr, TileRange tiles = {}, bool surface_depth = false,
        // Global-shutter camera rays of launch_precompute_camera_rays_oct, or null to compute them
        const float2* camera_rays_oct = nullptr,
        // Optional conservative 2D bounds [C, N, 2] for CTA / 8x8 quadrant AABB culling
        const float* means2d = nullptr,
        const int32_t* radii = nullptr);

    /////////////////////////////////////////////////
    // rasterize_to_pixels_from_world_3dgs - Backward
    /////////////////////////////////////////////////

    template <uint32_t CDIM>
    void launch_rasterize_to_pixels_from_world_3dgs_bwd_kernel(
        // Gaussian parameters
        const float* means,       // [N, 3]
        const float* quats,       // [N, 4]
        const float* scales,      // [N, 3]
        const float* colors,      // [C, N, CDIM]
        const float* opacities,   // [C, N]
        const float* backgrounds, // [C, CDIM] optional - solid color
        const float* bg_images,   // [C, CDIM, H, W] optional - per-pixel background
        const bool* masks,        // optional
        // [C, N] mip filter: opacity factor and world variance added to every squared scale (nullptr: off)
        const float* compensations,
        const float* dilations,
        // dimensions
        uint32_t C,
        uint32_t N,
        uint32_t n_isects,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        // camera
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional
        const float* Ks,        // [C, 3, 3]
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        // intersections
        const int32_t* tile_offsets, // [C, tile_height, tile_width]
        const int32_t* flatten_ids,  // [n_isects]
        // forward outputs
        const float* render_alphas, // [C, image_height, image_width, 1]
        const int32_t* last_ids,    // [C, image_height, image_width]
        // gradients of outputs
        const float* v_render_colors, // [C, CDIM, image_height, image_width]
        const float* v_render_alphas, // [C, image_height, image_width, 1]
        // gradient outputs (pre-allocated, atomic accumulation)
        float* v_means,                       // [N, 3]
        float* v_quats,                       // [N, 4]
        float* v_scales,                      // [N, 3]
        float* v_colors,                      // [C, N, CDIM]
        float* v_opacities,                   // [C, N]
        float* densification_weight,          // [N] or nullptr
        float* densification_error,           // [N] or nullptr
        const float* densification_error_map, // [H, W] or nullptr
        const float* edge_weight_map,         // [H, W] or nullptr
        float* edge_score_out,                // [N] or nullptr
        cudaStream_t stream = nullptr, TileRange tiles = {}, bool surface_depth = false,
        bool value_only_geometry_grad = false,
        // Global-shutter camera rays of launch_precompute_camera_rays_oct, or null to compute them
        const float2* camera_rays_oct = nullptr,
        // Optional conservative 2D bounds [C, N, 2] for CTA / 8x8 quadrant AABB culling
        const float* means2d = nullptr,
        const int32_t* radii = nullptr);

    /////////////////////////////////////////////////
    // rasterize_to_indices_3dgs
    /////////////////////////////////////////////////

} // namespace gsplat_lfs
