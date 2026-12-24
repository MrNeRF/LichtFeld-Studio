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
        const float2* camera_rays_oct) {
        validate_raster_bounds(C, image_width, image_height, tile_size,
                               "rasterize_from_world_with_sh_bwd");
        // The rasterizer renders the scales as given; any other modifier would yield wrong scale gradients.
        if (scaling_modifier != 1.0f) {
            throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = "gsplat rasterization supports only scaling_modifier == 1.",
                .detail = std::format("rasterize_from_world_with_sh_bwd: scaling_modifier={}", scaling_modifier),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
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
                const auto batch = intersect_tile(means2d, radii, depths, N,
                                                  tile_size, tile_width, tile_height,
                                                  tiles_per_gauss, const_cast<int32_t*>(tile_offsets),
                                                  stream, saved.tiles, slab_ptr,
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
            launch_spherical_harmonics_swizzled_bwd_kernel(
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
    }

} // namespace gsplat_lfs
