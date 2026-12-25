/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "Common.h"
#include "TileBatch.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace gsplat_lfs {

    /// Every pixel sees the scene from one pose, so slabs and 2D culling bounds are valid.
    [[nodiscard]] inline bool is_global_shutter_launch(const ShutterType rs_type, const float* viewmats1) {
        return rs_type == ShutterType::GLOBAL && viewmats1 == nullptr;
    }
    [[nodiscard]] inline bool is_perfect_pinhole_launch(const CameraModelType camera_model, const float* radial_coeffs,
                                                        const float* tangential_coeffs, const float* thin_prism_coeffs) {
        return camera_model == CameraModelType::PINHOLE && radial_coeffs == nullptr &&
               tangential_coeffs == nullptr && thin_prism_coeffs == nullptr;
    }

    /// One camera view of the Gaussians, as both rasterizer passes read it. Optional inputs are null when unused.
    struct RasterView {
        const float* means = nullptr;       // [N, 3]
        const float* quats = nullptr;       // [N, 4]
        const float* scales = nullptr;      // [N, 3]
        const float* colors = nullptr;      // [C, N, channels]
        const float* opacities = nullptr;   // [C, N]
        const float* backgrounds = nullptr; // [C, channels] optional solid color
        const float* bg_images = nullptr;   // [C, 3, H, W] optional per-pixel background
        const bool* masks = nullptr;        // [C, tile_height, tile_width] optional
        // [C, N] mip filter: opacity factor and world variance added to every squared scale
        const float* compensations = nullptr;
        const float* dilations = nullptr;

        uint32_t C = 1; // only one camera is supported
        uint32_t N = 0;
        uint32_t n_isects = 0;
        uint32_t image_width = 0;
        uint32_t image_height = 0;
        uint32_t tile_size = 0;

        const float* viewmats0 = nullptr; // [C, 4, 4]
        const float* viewmats1 = nullptr; // [C, 4, 4] optional end pose
        const float* Ks = nullptr;        // [C, 3, 3]
        CameraModelType camera_model = CameraModelType::PINHOLE;
        ShutterType rs_type = ShutterType::GLOBAL;
        const float* radial_coeffs = nullptr;
        const float* tangential_coeffs = nullptr;
        const float* thin_prism_coeffs = nullptr;

        const int32_t* tile_offsets = nullptr; // [C, tile_height * tile_width + 1]
        const int32_t* flatten_ids = nullptr;  // [n_isects]
        // [C, N, 2] optional conservative 2D bounds for culling
        const float* means2d = nullptr;
        const int32_t* radii = nullptr;
        // Global-shutter camera rays of launch_precompute_camera_rays_oct, or null to compute them
        const float2* camera_rays_oct = nullptr;
        TileRange tiles = {};
        bool surface_depth = false;

        [[nodiscard]] bool global_shutter() const { return is_global_shutter_launch(rs_type, viewmats1); }
        [[nodiscard]] bool perfect_pinhole() const {
            return is_perfect_pinhole_launch(camera_model, radial_coeffs, tangential_coeffs, thin_prism_coeffs);
        }
    };

    struct RasterOutputs {
        float* colors = nullptr;     // [C, channels, H, W]
        float* alphas = nullptr;     // [C, H, W, 1]
        int32_t* last_ids = nullptr; // [C, H, W]
    };

    struct RasterGradients {
        // images of the forward pass
        const float* render_alphas = nullptr; // [C, H, W, 1]
        const int32_t* last_ids = nullptr;    // [C, H, W]
        // gradients of the forward outputs
        const float* v_render_colors = nullptr; // [C, channels, H, W]
        const float* v_render_alphas = nullptr; // [C, H, W, 1] optional
        // pre-allocated, accumulated
        float* v_means = nullptr;     // [N, 3]
        float* v_quats = nullptr;     // [N, 4]
        float* v_scales = nullptr;    // [N, 3]
        float* v_colors = nullptr;    // [C, N, channels]
        float* v_opacities = nullptr; // [C, N]
        // densification statistics, optional
        float* densification_weight = nullptr;          // [N]
        float* densification_error = nullptr;           // [N]
        const float* densification_error_map = nullptr; // [H, W]
        const float* edge_weight_map = nullptr;         // [H, W]
        float* edge_score_out = nullptr;                // [N]
        bool value_only_geometry_grad = false;
    };

    /// channels is 1, 3, 4 or 8. Throws std::invalid_argument for anything else.
    void launch_rasterize_fwd(Workspace& saved, const RasterView& view, uint32_t channels, const RasterOutputs& out,
                              cudaStream_t stream = nullptr);
    void launch_rasterize_bwd(Workspace& saved, const RasterView& view, uint32_t channels, const RasterGradients& grads,
                              cudaStream_t stream = nullptr);

} // namespace gsplat_lfs
