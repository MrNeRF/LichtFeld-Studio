/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "Rasterization.h"
#include "Common.h"
#include "GeometryFeatures.h"
#include "Ops.h"
#include "SphericalHarmonics.h"
#include "core/error.hpp"

#include <climits>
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
    } // namespace

    //=========================================================================
    // High-level fused backward with SH evaluation
    //=========================================================================

    void rasterize_from_world_with_sh_bwd(Workspace& saved, const ShBackwardArgs& args, cudaStream_t stream) {
        validate_raster_bounds(args.view.C, args.view.image_width, args.view.image_height, args.view.tile_size,
                               "rasterize_from_world_with_sh_bwd");
        // The rasterizer renders the scales as given; any other modifier would yield wrong scale gradients.
        if (args.scaling_modifier != 1.0f) {
            throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = "gsplat rasterization supports only scaling_modifier == 1.",
                .detail = std::format("rasterize_from_world_with_sh_bwd: scaling_modifier={}", args.scaling_modifier),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        // Determine output channels
        uint32_t channels = 3;
        if (args.render_mode == 1 || args.render_mode == 2) {
            channels = 1;
        } else if (args.render_mode == 3 || args.render_mode == 4) {
            channels = 4;
        } else if (args.render_mode == 5) {
            channels = 8;
        }

        RasterView view = args.view;
        if (args.render_mode == 1 || args.render_mode == 2) {
            view.backgrounds = nullptr;
            view.bg_images = nullptr;
        }
        const float* slabs = args.slabs;
        if (!view.global_shutter()) { // the 2D bounds and slabs describe one pose
            view.means2d = nullptr;
            view.radii = nullptr;
            slabs = nullptr;
        }

        const size_t color_values = checked_multiply(
            checked_multiply(static_cast<size_t>(view.C), static_cast<size_t>(view.N),
                             "gsplat backward color elements"),
            static_cast<size_t>(channels), "gsplat backward color elements");
        const size_t color_bytes = checked_bytes(
            color_values, sizeof(float), "gsplat backward color gradients");
        // Grow-only high-water — replaces per-backward cudaMallocAsync/Free.
        RasterGradients grads = args.grads;
        grads.v_colors =
            static_cast<float*>(ensure_gsplat_color_grad_workspace(saved, color_bytes, stream));
        LFS_CUDA_CHECK_MSG(
            cudaMemsetAsync(grads.v_colors, 0, color_bytes, stream),
            "gsplat backward color-gradient initialization");

        auto render_backward = [&] {
            if (view.n_isects == 0u) {
                return;
            }
            gsplat_lfs::debug_validate_cuda_pointer(view.means, "means");
            gsplat_lfs::debug_validate_cuda_pointer(view.quats, "quats");
            gsplat_lfs::debug_validate_cuda_pointer(view.scales, "scales");
            gsplat_lfs::debug_validate_cuda_pointer(view.colors, "colors");
            gsplat_lfs::debug_validate_cuda_pointer(view.opacities, "opacities");
            gsplat_lfs::debug_validate_cuda_pointer(grads.v_means, "v_means");
            gsplat_lfs::debug_validate_cuda_pointer(grads.v_quats, "v_quats");
            gsplat_lfs::debug_validate_cuda_pointer(grads.v_scales, "v_scales");
            gsplat_lfs::debug_validate_cuda_pointer(grads.v_colors, "v_colors");
            gsplat_lfs::debug_validate_cuda_pointer(grads.v_opacities, "v_opacities");
            launch_rasterize_bwd(saved, view, channels, grads, stream);
            record_intersect_scratch_use(saved, stream);
        };
        if (args.batches.empty()) {
            render_backward();
        } else {
            const uint32_t tile_width = (view.image_width + view.tile_size - 1) / view.tile_size;
            const uint32_t tile_height = (view.image_height + view.tile_size - 1) / view.tile_size;
            for (const auto& planned : args.batches) {
                if (planned.count == 0)
                    continue;
                const auto batch = intersect_tile(saved, args.view.means2d, args.view.radii, args.depths, view.N,
                                                  view.tile_size, tile_width, tile_height,
                                                  args.tiles_per_gauss, const_cast<int32_t*>(view.tile_offsets),
                                                  stream, planned.tiles, slabs,
                                                  static_cast<size_t>(planned.count));
                LFS_ASSERT(batch.n_isects == planned.count && batch.n_sort > 0);
                view.flatten_ids = batch.flatten_ids;
                view.n_isects = static_cast<uint32_t>(batch.n_sort);
                view.tiles = planned.tiles;
                render_backward();
            }
        }

        if (channels != 3) {
            geometry_features_bwd(view.means, view.quats, view.scales, view.viewmats0,
                                  grads.v_colors, grads.v_means, grads.v_quats,
                                  view.N, view.C, channels, view.camera_model, stream);
        }

        // Backward through SH directly from means + camera pose (avoids dirs buffer reads)
        if (args.render_mode == 0 || args.render_mode >= 3) {
            launch_spherical_harmonics_swizzled_bwd_kernel(
                args.sh_degree, args.sh_layout_degree, channels,
                view.means, view.viewmats0, view.C, view.N,
                args.sh0, args.shN, nullptr, grads.v_colors,
                static_cast<int32_t>(args.K),
                false, // compute_v_dirs
                args.v_sh_coeffs,
                nullptr, // v_dirs
                stream, args.sh_value_bounds,
                args.sh_grads.sh0, args.sh_grads.shN, args.sh_grads.shN_slots);
        }
    }

} // namespace gsplat_lfs
