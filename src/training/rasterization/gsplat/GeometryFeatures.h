/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "Common.h"
#include "TileBatch.h"

namespace gsplat_lfs {
    // Horizontal pixel-row bands that keep the ray workspace at or below 16 MiB. One band is
    // never thinner than a raster block, so only images wider than 65536 pixels (32768 with
    // origins) exceed it.
    struct RayBandPlan {
        uint32_t rows = 0; // rows per band, a multiple of the raster block size
        size_t pixels = 0; // pixels in the largest band
        size_t bytes = 0;  // workspace for the largest band
    };

    inline RayBandPlan plan_ray_bands(const uint32_t image_width, const uint32_t image_height,
                                      const uint32_t block_size, const bool with_origins) {
        constexpr size_t kMaxBandBytes = size_t{16} << 20;
        const size_t pixel_bytes = (with_origins ? 2u : 1u) * sizeof(float4);
        const size_t row_bytes = static_cast<size_t>(image_width) * pixel_bytes;
        const size_t fit_rows = row_bytes > 0 ? kMaxBandBytes / row_bytes / block_size * block_size : 0;
        const size_t image_rows =
            (static_cast<size_t>(image_height) + block_size - 1u) / block_size * block_size;
        size_t rows = fit_rows > block_size ? fit_rows : block_size;
        rows = rows < image_rows ? rows : image_rows;
        RayBandPlan plan;
        plan.rows = static_cast<uint32_t>(rows);
        plan.pixels = static_cast<size_t>(image_width) * (rows < image_height ? rows : image_height);
        plan.bytes = plan.pixels * pixel_bytes;
        return plan;
    }

    // Whether any tile of the range has pixels in rows [y_begin, y_end).
    inline bool tile_range_touches_rows(const TileRange tiles, const uint32_t tile_width,
                                        const uint32_t tile_size, const uint32_t y_begin,
                                        const uint32_t y_end) {
        if (tiles.end == UINT32_MAX)
            return true;
        if (tiles.end <= tiles.begin || tile_width == 0u)
            return false;
        const uint64_t first_row = static_cast<uint64_t>(tiles.begin / tile_width) * tile_size;
        const uint64_t last_row = (static_cast<uint64_t>((tiles.end - 1u) / tile_width) + 1u) * tile_size;
        return first_row < y_end && last_row > y_begin;
    }

    // Camera-space unit rays of one camera, octahedral-encoded, one per pixel in row order. They
    // depend on the intrinsics alone, so every pose can share them. decode_camera_ray_oct in
    // FromWorldRay.cuh reads them back.
    void launch_precompute_camera_rays_oct(const float* K, CameraModelType model, const float* radial,
                                           const float* tangential, const float* thin_prism,
                                           uint32_t image_width, uint32_t image_height,
                                           float2* oct_out, cudaStream_t stream);

    // World rays for a global-shutter forward pass, stored in the render targets that pass
    // overwrites, so they need no memory of their own. Three or more channels: direction in
    // colour planes 0..2, validity (1 or 0) in alpha. One channel: x in colour (NaN when the ray
    // is invalid), y in alpha, the bits of z in last_ids. Masked tiles and tiles outside the
    // range are not written.
    void launch_precompute_world_rays_fwd(const float* viewmats, const float* Ks,
                                          CameraModelType model, const float* radial,
                                          const float* tangential, const float* thin_prism,
                                          uint32_t C, uint32_t image_width, uint32_t image_height,
                                          uint32_t tile_size, uint32_t channels, const bool* masks,
                                          float* render_colors, float* render_alphas,
                                          int32_t* last_ids, cudaStream_t stream, TileRange tiles);

    // World rays of camera 0 for pixel rows [y_begin, y_end). ray_d_out holds the direction and,
    // in w, the validity (1 or 0). ray_o_out holds the per-pixel origin; rolling shutter needs it
    // and global shutter leaves it null. Skipped tiles are not written.
    void launch_precompute_world_rays_band(const float* viewmats0, const float* viewmats1,
                                           const float* Ks, CameraModelType model, ShutterType rs_type,
                                           const float* radial, const float* tangential,
                                           const float* thin_prism, uint32_t image_width,
                                           uint32_t image_height, uint32_t tile_size,
                                           uint32_t y_begin, uint32_t y_end, const bool* masks,
                                           float4* ray_d_out, float4* ray_o_out,
                                           cudaStream_t stream, TileRange tiles);

    // Geometry channels use camera Z for pinhole cameras and radial distance for
    // fisheye/panoramic cameras. Normals are camera-space, facing the camera.
    // Colour channels 0..2 belong to spherical harmonics and are left untouched.
    void geometry_features_fwd(const float* means, const float* quats, const float* scales,
                               const float* viewmats, float* features,
                               uint32_t N, uint32_t C, uint32_t channels,
                               CameraModelType model, cudaStream_t stream);
    void geometry_features_bwd(const float* means, const float* quats, const float* scales,
                               const float* viewmats, const float* grad_features,
                               float* grad_means, float* grad_quats,
                               uint32_t N, uint32_t C, uint32_t channels,
                               CameraModelType model, cudaStream_t stream);
    void flatten_scale_grad(const float* scales, float* grad_scales, uint32_t N,
                            float weight, cudaStream_t stream);
    // camera_rays_oct, when given, holds the rays of launch_precompute_camera_rays_oct for the same
    // camera and is decoded instead of unprojecting every pixel again.
    void geometry_camera_rays(float* rays, uint32_t width, uint32_t height,
                              const float* K, CameraModelType model, const float* radial,
                              const float* tangential, const float* thin_prism, cudaStream_t stream,
                              const float2* camera_rays_oct = nullptr);
    void expected_depth_bwd(const float* depth_accum, const float* alpha,
                            float* grad_depth, float* grad_alpha, uint32_t pixels, cudaStream_t stream);
} // namespace gsplat_lfs
