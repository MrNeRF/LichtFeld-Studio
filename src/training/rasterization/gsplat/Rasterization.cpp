/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "Rasterization.h"
#include "Common.h"
#include "GeometryFeatures.h"
#include "Ops.h"
#include "SphericalHarmonics.h"
#include "core/error.hpp"

#include <cassert>
#include <climits>
#include <cstdio>
#include <cuda_runtime.h>
#include <format>

namespace gsplat_lfs {

    namespace {
        void validate_raster_bounds(const uint32_t C,
                                    const uint32_t image_width,
                                    const uint32_t image_height,
                                    const uint32_t tile_size,
                                    const char* api_name) {
            if (C != 1u) {
                throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::InvalidArgument,
                    .domain = lfs::ErrorDomain::Rendering,
                    .user_message = "gsplat from-world rasterization requires a single camera (C == 1).",
                    .detail = std::format("{}: unsupported camera count C={}", api_name, C),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }
            if (tile_size == 0u || (tile_size > 16u && (tile_size % 16u) != 0u)) {
                throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::InvalidArgument,
                    .domain = lfs::ErrorDomain::Rendering,
                    .user_message = "Invalid gsplat macro-bin tile size.",
                    .detail = std::format("{}: tile_size={} must be in 1..16 or a multiple of 16", api_name, tile_size),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }
            const uint64_t pixels = static_cast<uint64_t>(image_width) * image_height;
            if (pixels > static_cast<uint64_t>(INT32_MAX)) {
                throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::BoundsViolation,
                    .domain = lfs::ErrorDomain::Rendering,
                    .user_message = "Render dimensions exceed supported gsplat image size.",
                    .detail = std::format("{}: image {}x{} exceeds INT32_MAX pixels", api_name, image_width, image_height),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }
        }
        void dispatch_rasterize_fwd(
            const float* means,
            const float* quats,
            const float* scales,
            const float* colors,
            const float* opacities,
            const float* backgrounds,
            const float* bg_images,
            const bool* masks,
            const float* compensations,
            const float* dilations,
            uint32_t C,
            uint32_t N,
            uint32_t n_isects,
            uint32_t channels,
            uint32_t image_width,
            uint32_t image_height,
            uint32_t tile_size,
            const float* viewmats0,
            const float* viewmats1,
            const float* Ks,
            CameraModelType camera_model,
            const UnscentedTransformParameters& ut_params,
            ShutterType rs_type,
            const float* radial_coeffs,
            const float* tangential_coeffs,
            const float* thin_prism_coeffs,
            const int32_t* tile_offsets,
            const int32_t* flatten_ids,
            float* renders,
            float* alphas,
            int32_t* last_ids,
            cudaStream_t stream,
            TileRange tiles,
            bool surface_depth,
            const float2* camera_rays_oct,
            const float* means2d,
            const int32_t* radii) {
#define __LAUNCH_KERNEL__(CDIM)                                                       \
    case CDIM:                                                                        \
        launch_rasterize_to_pixels_from_world_3dgs_fwd_kernel<CDIM>(                  \
            means, quats, scales, colors, opacities,                                  \
            backgrounds, bg_images, masks, compensations, dilations,                  \
            C, N, n_isects,                                                           \
            image_width, image_height, tile_size,                                     \
            viewmats0, viewmats1, Ks, camera_model,                                   \
            ut_params, rs_type,                                                       \
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,                      \
            tile_offsets, flatten_ids,                                                \
            renders, alphas, last_ids, stream, tiles, surface_depth, camera_rays_oct, \
            means2d, radii);                                                          \
        break;

            switch (channels) {
                __LAUNCH_KERNEL__(1)
                __LAUNCH_KERNEL__(3)
                __LAUNCH_KERNEL__(4)
                __LAUNCH_KERNEL__(8)
            default:
                fprintf(stderr, "GSPLAT ERROR: Unsupported number of channels: %u\n", channels);
                assert(false && "Unsupported number of channels");
            }
#undef __LAUNCH_KERNEL__
        }

        void dispatch_rasterize_bwd(
            const float* means,
            const float* quats,
            const float* scales,
            const float* colors,
            const float* opacities,
            const float* backgrounds,
            const float* bg_images,
            const bool* masks,
            const float* compensations,
            const float* dilations,
            uint32_t C,
            uint32_t N,
            uint32_t n_isects,
            uint32_t channels,
            uint32_t image_width,
            uint32_t image_height,
            uint32_t tile_size,
            const float* viewmats0,
            const float* viewmats1,
            const float* Ks,
            CameraModelType camera_model,
            const UnscentedTransformParameters& ut_params,
            ShutterType rs_type,
            const float* radial_coeffs,
            const float* tangential_coeffs,
            const float* thin_prism_coeffs,
            const int32_t* tile_offsets,
            const int32_t* flatten_ids,
            const float* render_alphas,
            const int32_t* last_ids,
            const float* v_render_colors,
            const float* v_render_alphas,
            float* v_means,
            float* v_quats,
            float* v_scales,
            float* v_colors,
            float* v_opacities,
            float* densification_weight,
            float* densification_error,
            const float* densification_error_map,
            const float* edge_weight_map,
            float* edge_score_out,
            cudaStream_t stream,
            TileRange tiles,
            bool surface_depth,
            bool value_only_geometry_grad,
            const float2* camera_rays_oct,
            const float* means2d,
            const int32_t* radii) {
#define __LAUNCH_KERNEL__(CDIM)                                                                                       \
    case CDIM:                                                                                                        \
        launch_rasterize_to_pixels_from_world_3dgs_bwd_kernel<CDIM>(                                                  \
            means, quats, scales, colors, opacities,                                                                  \
            backgrounds, bg_images, masks, compensations, dilations,                                                  \
            C, N, n_isects,                                                                                           \
            image_width, image_height, tile_size,                                                                     \
            viewmats0, viewmats1, Ks, camera_model,                                                                   \
            ut_params, rs_type,                                                                                       \
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,                                                      \
            tile_offsets, flatten_ids,                                                                                \
            render_alphas, last_ids,                                                                                  \
            v_render_colors, v_render_alphas,                                                                         \
            v_means, v_quats, v_scales, v_colors, v_opacities,                                                        \
            densification_weight, densification_error,                                                                \
            densification_error_map,                                                                                  \
            edge_weight_map, edge_score_out, stream, tiles, surface_depth, value_only_geometry_grad, camera_rays_oct, \
            means2d, radii);                                                                                          \
        break;

            switch (channels) {
                __LAUNCH_KERNEL__(1)
                __LAUNCH_KERNEL__(3)
                __LAUNCH_KERNEL__(4)
                __LAUNCH_KERNEL__(8)
            default:
                fprintf(stderr, "GSPLAT ERROR: Unsupported number of channels: %u\n", channels);
                assert(false && "Unsupported number of channels");
            }
#undef __LAUNCH_KERNEL__
        }
    } // namespace

    //=========================================================================
    // Forward rasterization dispatcher
    //=========================================================================

    void rasterize_to_pixels_from_world_3dgs_fwd(
        const float* means,
        const float* quats,
        const float* scales,
        const float* colors,
        const float* opacities,
        const float* backgrounds,
        const float* bg_images,
        const bool* masks,
        const float* compensations,
        const float* dilations,
        uint32_t C,
        uint32_t N,
        uint32_t n_isects,
        uint32_t channels,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        const int32_t* tile_offsets,
        const int32_t* flatten_ids,
        float* renders,
        float* alphas,
        int32_t* last_ids,
        cudaStream_t stream, TileRange tiles, bool surface_depth,
        const float2* camera_rays_oct) {
        gsplat_lfs::debug_validate_cuda_pointer(means, "means");
        gsplat_lfs::debug_validate_cuda_pointer(quats, "quats");
        gsplat_lfs::debug_validate_cuda_pointer(scales, "scales");
        gsplat_lfs::debug_validate_cuda_pointer(colors, "colors");
        gsplat_lfs::debug_validate_cuda_pointer(opacities, "opacities");
        gsplat_lfs::debug_validate_cuda_pointer(renders, "renders");
        gsplat_lfs::debug_validate_cuda_pointer(alphas, "alphas");
        gsplat_lfs::debug_validate_cuda_pointer(last_ids, "last_ids");
        validate_raster_bounds(C, image_width, image_height, tile_size,
                               "rasterize_to_pixels_from_world_3dgs_fwd");

        dispatch_rasterize_fwd(
            means, quats, scales, colors, opacities,
            backgrounds, bg_images, masks, compensations, dilations,
            C, N, n_isects, channels,
            image_width, image_height, tile_size,
            viewmats0, viewmats1, Ks, camera_model,
            ut_params, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
            tile_offsets, flatten_ids,
            renders, alphas, last_ids, stream, tiles, surface_depth, camera_rays_oct,
            nullptr, nullptr);
    }

    //=========================================================================
    // Backward rasterization dispatcher
    //=========================================================================

    void rasterize_to_pixels_from_world_3dgs_bwd(
        const float* means,
        const float* quats,
        const float* scales,
        const float* colors,
        const float* opacities,
        const float* backgrounds,
        const float* bg_images,
        const bool* masks,
        const float* compensations,
        const float* dilations,
        uint32_t C,
        uint32_t N,
        uint32_t n_isects,
        uint32_t channels,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        const int32_t* tile_offsets,
        const int32_t* flatten_ids,
        const float* render_alphas,
        const int32_t* last_ids,
        const float* v_render_colors,
        const float* v_render_alphas,
        float* v_means,
        float* v_quats,
        float* v_scales,
        float* v_colors,
        float* v_opacities,
        float* densification_weight,
        float* densification_error,
        const float* densification_error_map,
        const float* edge_weight_map,
        float* edge_score_out,
        cudaStream_t stream, TileRange tiles, bool surface_depth, bool value_only_geometry_grad,
        const float2* camera_rays_oct) {
        gsplat_lfs::debug_validate_cuda_pointer(means, "means");
        gsplat_lfs::debug_validate_cuda_pointer(quats, "quats");
        gsplat_lfs::debug_validate_cuda_pointer(scales, "scales");
        gsplat_lfs::debug_validate_cuda_pointer(colors, "colors");
        gsplat_lfs::debug_validate_cuda_pointer(opacities, "opacities");
        gsplat_lfs::debug_validate_cuda_pointer(v_means, "v_means");
        gsplat_lfs::debug_validate_cuda_pointer(v_quats, "v_quats");
        gsplat_lfs::debug_validate_cuda_pointer(v_scales, "v_scales");
        gsplat_lfs::debug_validate_cuda_pointer(v_colors, "v_colors");
        gsplat_lfs::debug_validate_cuda_pointer(v_opacities, "v_opacities");
        validate_raster_bounds(C, image_width, image_height, tile_size,
                               "rasterize_to_pixels_from_world_3dgs_bwd");

        if (n_isects == 0) {
            // Skip kernel launch if no intersections
            return;
        }

        dispatch_rasterize_bwd(
            means, quats, scales, colors, opacities,
            backgrounds, bg_images, masks, compensations, dilations,
            C, N, n_isects, channels,
            image_width, image_height, tile_size,
            viewmats0, viewmats1, Ks, camera_model,
            ut_params, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
            tile_offsets, flatten_ids,
            render_alphas, last_ids,
            v_render_colors, v_render_alphas,
            v_means, v_quats, v_scales, v_colors, v_opacities,
            densification_weight, densification_error,
            densification_error_map,
            edge_weight_map, edge_score_out, stream, tiles, surface_depth,
            value_only_geometry_grad, camera_rays_oct, nullptr, nullptr);
    }

    //=========================================================================
    // High-level fused forward with SH evaluation
    //=========================================================================

    void rasterize_from_world_with_sh_fwd(
        const float* means,
        const float* quats,
        const float* scales,
        const float* opacities,
        const float* sh0,
        const float* shN,
        uint32_t sh_degree,
        uint32_t sh_layout_degree,
        const float* backgrounds,
        const float* bg_images,
        const bool* masks,
        uint32_t N,
        uint32_t C,
        uint32_t K,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        CameraModelType camera_model,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        float scaling_modifier,
        bool calc_compensations,
        int render_mode,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        RasterizeWithSHResult& result,
        cudaStream_t stream,
        const float* sh_value_bounds,
        bool surface_depth,
        const float2* camera_rays_oct) {
        gsplat_lfs::debug_validate_cuda_pointer(means, "means");
        gsplat_lfs::debug_validate_cuda_pointer(quats, "quats");
        gsplat_lfs::debug_validate_cuda_pointer(scales, "scales");
        gsplat_lfs::debug_validate_cuda_pointer(opacities, "opacities");
        gsplat_lfs::debug_validate_cuda_pointer(sh0, "sh0");
        validate_raster_bounds(C, image_width, image_height, tile_size,
                               "rasterize_from_world_with_sh_fwd");
        uint32_t active_tile_size = tile_size;
        uint32_t tile_width = (image_width + active_tile_size - 1u) / active_tile_size;
        uint32_t tile_height = (image_height + active_tile_size - 1u) / active_tile_size;

        // Determine output channels based on render mode
        // render_mode: 0=RGB, 1=D, 2=ED, 3=RGB_D, 4=RGB_ED
        uint32_t channels = 3; // Default RGB
        if (render_mode == 1 || render_mode == 2) {
            channels = 1; // Depth only
        } else if (render_mode == 3 || render_mode == 4) {
            channels = 4; // RGB + Depth
        } else if (render_mode == 5) {
            channels = 8;
        }

        // Use scales directly (scaling_modifier should be applied by caller if needed)
        const float* scaled_scales = scales;

        // Step 1: Projection
        projection_ut_3dgs_fused(
            means, quats, scaled_scales, opacities,
            viewmats0, viewmats1, Ks,
            N, C, image_width, image_height,
            eps2d, near_plane, far_plane, radius_clip,
            calc_compensations, camera_model,
            ut_params, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
            result.radii, result.means2d, result.depths, result.conics,
            result.compensations, result.dilations, stream);

        // Exact global-shutter projection stores narrow-axis slabs in result.conics;
        // rolling-shutter UT stores inverse 2D covariance there and must not pass slabs.
        const float* const slab_ptr =
            (rs_type == ShutterType::GLOBAL && viewmats1 == nullptr) ? result.conics : nullptr;

        // The first call retains the existing speculative warm-cache path unless
        // exact_sort_capacity is requested (e.g. during macro-bin probing).
        auto intersect = [&](uint32_t ts, uint32_t tw, uint32_t th, TileRange tiles,
                             bool exact_sort) {
            return intersect_tile(result.means2d, result.radii, result.depths,
                                  nullptr, nullptr, C, N, ts, tw, th,
                                  true, result.tiles_per_gauss, stream, result.tile_offsets, tiles,
                                  slab_ptr, exact_sort);
        };
        auto whole = intersect(active_tile_size, tile_width, tile_height, {},
                               result.exact_sort_capacity);

        // Before paying for multi-batch TileRange subdivision on dense frames,
        // try coarser macro-bin sizes (e.g., 16 -> 32 -> 64) when opted in and
        // no per-tile mask constrains the bin grid.
        if (whole.n_isects > 0 && whole.n_sort == 0 && masks == nullptr &&
            result.max_auto_tile_size > active_tile_size) {
            uint32_t candidate = active_tile_size;
            while (candidate < result.max_auto_tile_size) {
                if (candidate > UINT32_MAX / 2u) {
                    break;
                }
                const uint32_t next_ts = candidate * 2u;
                if (next_ts > result.max_auto_tile_size || (next_ts % 16u) != 0u) {
                    break;
                }
                const uint32_t next_tw = (image_width + next_ts - 1u) / next_ts;
                const uint32_t next_th = (image_height + next_ts - 1u) / next_ts;
                // Keep at least two macro-bins so we never disable spatial culling or
                // bypass pair-budget batching via the single-tile escape hatch.
                if (static_cast<uint64_t>(next_tw) * next_th < 2u) {
                    break;
                }
                const auto coarsened = intersect(next_ts, next_tw, next_th, {},
                                                 result.exact_sort_capacity);
                active_tile_size = next_ts;
                tile_width = next_tw;
                tile_height = next_th;
                whole = coarsened;
                candidate = next_ts;
                if (whole.n_isects == 0 || whole.n_sort > 0) {
                    break;
                }
            }
        }
        result.tile_size = active_tile_size;

        // Step 3: Evaluate SH directly from means + camera pose with radii > 0 cull
        if (render_mode == 0 || render_mode >= 3) {
            launch_spherical_harmonics_swizzled_fwd_kernel(
                sh_degree, sh_layout_degree, channels,
                means, viewmats0, C, N,
                sh0, shN, nullptr, result.radii,
                result.colors, stream, sh_value_bounds);
        }
        if (channels != 3) {
            geometry_features_fwd(means, quats, scales, viewmats0, result.colors,
                                  N, C, channels, camera_model, stream);
        }

        const float* render_backgrounds = (render_mode == 1 || render_mode == 2) ? nullptr : backgrounds;
        const float* render_bg_images = (render_mode == 1 || render_mode == 2) ? nullptr : bg_images;
        // Certified conservative 2D bounds for CTA / 8x8 quadrant AABB culling (global shutter only).
        const bool use_aabb_cull = (rs_type == ShutterType::GLOBAL && viewmats1 == nullptr);
        const float* const cull_means2d = use_aabb_cull ? result.means2d : nullptr;
        const int32_t* const cull_radii = use_aabb_cull ? result.radii : nullptr;

        auto render = [&](const IntersectTileResult& batch, TileRange tiles) {
            result.isect_ids = batch.isect_ids;
            result.flatten_ids = batch.flatten_ids;
            result.n_sort = batch.n_sort;
            const uint32_t raster_n_isects =
                batch.n_isects == 0 ? 0u : static_cast<uint32_t>(batch.n_sort);
            gsplat_lfs::debug_validate_cuda_pointer(result.colors, "colors");
            gsplat_lfs::debug_validate_cuda_pointer(result.render_colors, "renders");
            gsplat_lfs::debug_validate_cuda_pointer(result.render_alphas, "alphas");
            gsplat_lfs::debug_validate_cuda_pointer(result.last_ids, "last_ids");
            dispatch_rasterize_fwd(
                means, quats, scaled_scales, result.colors, opacities,
                render_backgrounds, render_bg_images, masks, result.compensations, result.dilations,
                C, N, raster_n_isects, channels,
                image_width, image_height, active_tile_size,
                viewmats0, viewmats1, Ks, camera_model,
                ut_params, rs_type,
                radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                result.tile_offsets, result.flatten_ids,
                result.render_colors, result.render_alphas, result.last_ids,
                stream, tiles, surface_depth, camera_rays_oct,
                cull_means2d, cull_radii);
            if (raster_n_isects > 0u) {
                record_intersect_scratch_use(stream);
            }
        };
        result.n_isects = whole.n_isects;
        result.batches.clear();
        if (whole.n_isects == 0 || whole.n_sort > 0) {
            render(whole, {});
            return;
        }
        // Only the exceptional path counts additional ranges. Recursion depth
        // is at most 31; every successful leaf fits the bounded pair cache.
        auto visit = [&](auto&& self, TileRange tiles) -> void {
            const auto batch = intersect(active_tile_size, tile_width, tile_height, tiles,
                                         result.exact_sort_capacity);
            if (batch.n_isects > 0 && batch.n_sort == 0) {
                LFS_ASSERT(tiles.end - tiles.begin > 1);
                const uint32_t mid = tiles.begin + (tiles.end - tiles.begin) / 2;
                self(self, {tiles.begin, mid});
                self(self, {mid, tiles.end});
                return;
            }
            result.batches.push_back({tiles, batch.n_isects});
            render(batch, tiles);
        };
        const uint32_t mid = tile_width * tile_height / 2;
        visit(visit, {0, mid});
        visit(visit, {mid, tile_width * tile_height});
        // All lists have been consumed. Backward replays the saved leaves.
        result.isect_ids = nullptr;
        result.flatten_ids = nullptr;
        result.n_sort = 0;
    }

    //=========================================================================
    // High-level fused backward with SH evaluation
    //=========================================================================

    void rasterize_from_world_with_sh_bwd(
        const float* means,
        const float* quats,
        const float* scales,
        const float* opacities,
        const float* sh0,
        const float* shN,
        uint32_t sh_degree,
        uint32_t sh_layout_degree,
        const float* backgrounds,
        const float* bg_images,
        const bool* masks,
        uint32_t N,
        uint32_t C,
        uint32_t K,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        CameraModelType camera_model,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        float scaling_modifier,
        bool calc_compensations,
        int render_mode,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        const float* render_alphas,
        const int32_t* last_ids,
        const int32_t* tile_offsets,
        const int32_t* flatten_ids,
        uint32_t n_isects,
        const float* colors,
        const float* dirs,
        const int32_t* radii,
        const float* means2d,
        const float* depths,
        const float* compensations,
        const float* dilations,
        const float* v_render_colors,
        const float* v_render_alphas,
        float* v_means,
        float* v_quats,
        float* v_scales,
        float* v_opacities,
        float* v_sh_coeffs,
        float* densification_weight,
        float* densification_error,
        const float* densification_error_map,
        const float* edge_weight_map,
        float* edge_score_out,
        cudaStream_t stream,
        const std::vector<TileBatch>& batches, int32_t* tiles_per_gauss,
        const float* sh_value_bounds,
        const ShGradientTarget& sh_grads,
        bool surface_depth,
        bool value_only_geometry_grad,
        const float* slabs,
        bool exact_sort_capacity,
        const float2* camera_rays_oct) {
        validate_raster_bounds(C, image_width, image_height, tile_size,
                               "rasterize_from_world_with_sh_bwd");
        // Determine output channels
        uint32_t channels = 3;
        if (render_mode == 1 || render_mode == 2) {
            channels = 1;
        } else if (render_mode == 3 || render_mode == 4) {
            channels = 4;
        } else if (render_mode == 5) {
            channels = 8;
        }

        const float* render_backgrounds = (render_mode == 1 || render_mode == 2) ? nullptr : backgrounds;
        const float* render_bg_images = (render_mode == 1 || render_mode == 2) ? nullptr : bg_images;

        const size_t color_values = checked_multiply(
            checked_multiply(static_cast<size_t>(C), static_cast<size_t>(N),
                             "gsplat backward color elements"),
            static_cast<size_t>(channels), "gsplat backward color elements");
        const size_t color_bytes = checked_bytes(
            color_values, sizeof(float), "gsplat backward color gradients");
        // Grow-only TLS high-water — replaces per-backward cudaMallocAsync/Free.
        float* const v_colors =
            static_cast<float*>(ensure_gsplat_color_grad_workspace(color_bytes, stream));
        LFS_CUDA_CHECK_MSG(
            cudaMemsetAsync(v_colors, 0, color_bytes, stream),
            "gsplat backward color-gradient initialization");

        const bool use_aabb_cull = (rs_type == ShutterType::GLOBAL && viewmats1 == nullptr);
        const float* const cull_means2d = use_aabb_cull ? means2d : nullptr;
        const int32_t* const cull_radii = use_aabb_cull ? radii : nullptr;

        auto render_backward = [&](TileRange tiles) {
            if (n_isects == 0u) {
                return;
            }
            gsplat_lfs::debug_validate_cuda_pointer(means, "means");
            gsplat_lfs::debug_validate_cuda_pointer(quats, "quats");
            gsplat_lfs::debug_validate_cuda_pointer(scales, "scales");
            gsplat_lfs::debug_validate_cuda_pointer(colors, "colors");
            gsplat_lfs::debug_validate_cuda_pointer(opacities, "opacities");
            gsplat_lfs::debug_validate_cuda_pointer(v_means, "v_means");
            gsplat_lfs::debug_validate_cuda_pointer(v_quats, "v_quats");
            gsplat_lfs::debug_validate_cuda_pointer(v_scales, "v_scales");
            gsplat_lfs::debug_validate_cuda_pointer(v_colors, "v_colors");
            gsplat_lfs::debug_validate_cuda_pointer(v_opacities, "v_opacities");
            dispatch_rasterize_bwd(
                means, quats, scales, colors, opacities,
                render_backgrounds, render_bg_images, masks, compensations, dilations,
                C, N, n_isects, channels,
                image_width, image_height, tile_size,
                viewmats0, viewmats1, Ks, camera_model,
                ut_params, rs_type,
                radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                tile_offsets, flatten_ids,
                render_alphas, last_ids,
                v_render_colors, v_render_alphas,
                v_means, v_quats, v_scales, v_colors, v_opacities,
                densification_weight, densification_error, densification_error_map,
                edge_weight_map, edge_score_out,
                stream, tiles, surface_depth, value_only_geometry_grad, camera_rays_oct,
                cull_means2d, cull_radii);
            record_intersect_scratch_use(stream);
        };
        if (batches.empty()) {
            render_backward({});
        } else {
            const uint32_t tile_width = (image_width + tile_size - 1) / tile_size;
            const uint32_t tile_height = (image_height + tile_size - 1) / tile_size;
            const float* const slab_ptr =
                (rs_type == ShutterType::GLOBAL && viewmats1 == nullptr) ? slabs : nullptr;
            for (const auto& saved : batches) {
                if (saved.count == 0)
                    continue;
                const auto batch = intersect_tile(means2d, radii, depths, nullptr, nullptr,
                                                  C, N, tile_size, tile_width, tile_height, true,
                                                  tiles_per_gauss, stream, const_cast<int32_t*>(tile_offsets), saved.tiles,
                                                  slab_ptr, exact_sort_capacity,
                                                  static_cast<size_t>(saved.count));
                LFS_ASSERT(batch.n_isects == saved.count && batch.n_sort > 0);
                flatten_ids = batch.flatten_ids;
                n_isects = static_cast<uint32_t>(batch.n_sort);
                render_backward(saved.tiles);
            }
        }

        if (channels != 3) {
            geometry_features_bwd(means, quats, scales, viewmats0, v_colors, v_means, v_quats,
                                  N, C, channels, camera_model, stream);
        }

        // Backward through SH directly from means + camera pose (avoids dirs buffer reads)
        if (render_mode == 0 || render_mode >= 3) {
            launch_spherical_harmonics_swizzled_bwd_from_means_kernel(
                sh_degree, sh_layout_degree, channels,
                means, viewmats0, C, N,
                sh0, shN, nullptr, v_colors,
                static_cast<int32_t>(K),
                false, // compute_v_dirs
                v_sh_coeffs,
                nullptr, // v_dirs
                stream, sh_value_bounds,
                sh_grads.sh0, sh_grads.shN, sh_grads.shN_slots);
        }

        // Apply scaling modifier to scale gradients
        if (scaling_modifier != 1.0f) {
            // TODO: Scale v_scales by scaling_modifier
        }
    }

} // namespace gsplat_lfs
