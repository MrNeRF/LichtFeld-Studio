/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "helper_math.h"
#include "lfs/training/splat_dilation.hpp"
#include <cstdint>

#define DEF inline constexpr

enum class DensificationType : int { None = 0,
                                     MCMC = 1,
                                     MRNF = 2 };

namespace fast_lfs::rasterization {
    // dL/dalpha of the background blend (output = color + (1 - alpha) * bg).
    // A precomputed map wins; otherwise the blend backward derives it per pixel
    // from the image gradient and the background (CHW image, else solid color)
    // and adds the optional extra alpha gradient.
    struct BackgroundAlphaGradient {
        const float* grad_alpha_map = nullptr;
        const float* bg_color = nullptr;
        const float* bg_image = nullptr;
        const float* grad_alpha_extra = nullptr;
    };

    // Per-view SteadySplats Eq. 7 loss. Its target is each pixel's expected
    // splat color, which the blend backward derives from the forward image,
    // its final transmittance and the background, so the forward image must
    // still hold the raw render. The caller zeros loss_out; the blend adds
    // weighted loss. Background contributes to the photometric adjoint only.
    // Pixels are averaged uniformly, or with pixel_weight (e.g. the crop box ROI)
    // as weight * w_p / sum(w), the weighted mean the photometric loss uses.
    struct ColorVarianceLoss {
        float weight = 0.0f;
        const float* pixel_weight = nullptr;
        const float* pixel_weight_sum = nullptr; // device scalar, required with pixel_weight
        float* loss_out = nullptr;
    };

    // Local truncated per-ray depth concentration on smooth solid interiors.
    // Consumes the forward unnormalized depth sum (sum_i w_i z_i) alongside
    // alpha in a standalone backward kernel without leaving blend_backward_subtile_cu.
    struct DepthCoherenceLoss {
        const float* depth_map = nullptr;
        float weight = 0.0f;
        // SERV-inspired foreground depth-spill opacity carve weight (0 disables).
        // Adapted from SERV by Juan Rafael Salas Molina (https://juanrafaelsalas.github.io/serv/):
        // penalizes broad translucent foreground veils sitting strictly in front of a smooth rear
        // opaque surface, gated by exact rear composited mass B_i = max(0, T_after - T_final),
        // base opacity, and projected minor-axis breadth (pure opacity-only gradient).
        float foreground_spill_weight = 0.0f;
        // Optional [n_visible] float buffer receiving pure foreground-spill opacity gradients
        // separately from photometric grad_geom.opacity so SignedEvidence observes only photometric votes.
        float* grad_opacity_spill = nullptr;
        // Optional LiDAR depth map [H, W] (0 where invalid): when valid at a pixel,
        // replaces the 4-neighbor jump-gated rendered depth target with the 5-tap min LiDAR
        // camera-z depth and adds a direct line-of-sight opacity penalty for splats in front of LiDAR.
        // When `lidar_depth_is_radial` is true (e.g. undistorted fisheye cube-face subviews where
        // the LiDAR projector writes radial Euclidean distance), each sampled depth is converted
        // back to camera z-depth via `z = r / sqrt(1 + ((x+0.5-cx)/fx)^2 + ((y+0.5-cy)/fy)^2)`.
        const float* lidar_depth_map = nullptr;
        const std::uint8_t* lidar_los_block_mask = nullptr;
        float lidar_los_weight = 0.0f;
        const float* lidar_solid_depth_map = nullptr;
        float lidar_solid_weight = 0.0f;
        // Optional positive-only measured LiDAR surface depth [H, W] (> 0.25) used to run
        // front-surface band_tau completeness alongside SfM/sentinel lidar_solid_depth_map
        // after the early LiDAR depth-prior phase without modifying sky/FG seal labels.
        const float* lidar_band_depth_map = nullptr;
        float lidar_band_weight = 0.0f;
        // Tangential gap-closing weight for front-surface band_tau -> grad_conic on measured
        // solid LiDAR walls only (0 disables; never fires on sentinels, sky, or masked pixels).
        float lidar_band_conic_scale = 0.0f;
        // Optional valid-pixel mask [H, W] float32: pixels with mask < 0.5 (or NaN) are skipped
        // so ignored pixels produce exact 0.0f gradient from all zconc/LOS/solid/band/sky terms.
        const float* valid_pixel_mask = nullptr;
        // Independent valid-pixel mask [H, W] float32 strictly for MRNF ignored-pixel visibility
        // (_blend_peak / dens_weight / dens_error), active on all steps regardless of zconc/LiDAR.
        const float* mrnf_valid_pixel_mask = nullptr;
        const bool* lidar_solid_band_mask = nullptr;
        int lidar_solid_band_mask_n = 0;
        // Optional capture-volume protection for SfM sentinel (-2.0f) sky carving:
        // when sky_carve_cap_radius > 0, splats inside [0, r] get 0 carve gradient and
        // ramp smoothly over [r, 2*r] unless multi-view free-space evidence confirms
        // them as sky-dominant floaters (sky >= 2 && sky > 2 * fg).
        float3 sky_carve_cap_center = {0.0f, 0.0f, 0.0f};
        float sky_carve_cap_radius = 0.0f;
        const int* sfm_sky_vote_fg = nullptr;
        const int* sfm_sky_vote_sky = nullptr;
        int sfm_sky_vote_n = 0;
        bool lidar_depth_is_radial = false;
        float lidar_ray_fx = 0.0f;
        float lidar_ray_fy = 0.0f;
        float lidar_ray_cx = 0.0f;
        float lidar_ray_cy = 0.0f;
    };
} // namespace fast_lfs::rasterization

namespace fast_lfs::rasterization::config {
    // rendering constants
    DEF float dilation = lfs::training::kSplatDilation;                // Standard dilation when mip_filter OFF
    DEF float dilation_mip_filter = lfs::training::kMipFilterDilation; // Smaller dilation when mip_filter ON
    DEF float min_alpha_threshold_rcp = 255.0f;
    DEF float min_alpha_threshold = 1.0f / min_alpha_threshold_rcp; // 0.00392156862
    DEF float max_fragment_alpha = 0.999f;                          // 0.99f in original 3dgs
    DEF float min_cov2d_determinant = 1e-6f;
    DEF float transmittance_threshold = 1e-4f;
    DEF float max_raw_scale = 20.0f;  // exp(40) ≈ 2.35e17, safe margin before overflow
    DEF float max_blend_color = 4.0f; // SH output is typically < 2.0
    // block size constants
    DEF int block_size_preprocess = 256;
    // 256 matches joint-Adam quant block size so blockIdx.x == splat_block for bounds.
    DEF int block_size_preprocess_backward = 256;
    DEF int block_size_create_instances = 256;
    DEF int block_size_extract_instance_ranges = 256;
    DEF int tile_width = 16;
    DEF int tile_height = 16;
    DEF int block_size_blend = tile_width * tile_height;
    // Four warps with two pixels per thread cover all 8×4 sub-tiles without a
    // 256-thread block.
    DEF int block_size_blend_backward = 128;
    // Forward blend uses 256 threads (8 warps, one 8x4 sub-tile per warp,
    // 1 pixel per thread) with 256-splat batches to cut barrier stalls.
    DEF int block_size_blend_forward = 256;
    // Forward blend fetch batch (multiple of 32, <= block_size_blend_forward).
    DEF int blend_batch_size = 256;
    // Warp sub-tile geometry for forward/backward blend culling (32 threads = 1 warp).
    DEF int warp_subtile_width = 8;
    DEF int warp_subtile_height = 4;

    // SH coefficient swizzle (vksplat float4 layout): 32 primitives per block, 12 float4 slots
    // per primitive packing 15 float3 SH-rest coefficients with 3 floats of tail padding.
    DEF unsigned int sh_reorder_size = 32u;
    DEF unsigned int sh_rest_float4_per_primitive = 12u;
} // namespace fast_lfs::rasterization::config

namespace config = fast_lfs::rasterization::config;

#undef DEF
