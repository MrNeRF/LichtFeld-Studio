/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_types.h"
#include "lfs/training/ops/adam.hpp"
#include "lfs/training/ops/raster.hpp"

namespace lfs::gpu_ops {
    enum class GsplatRenderMode { RGB = 0,
                                  D = 1,
                                  ED = 2,
                                  RGB_D = 3,
                                  RGB_ED = 4,
                                  RGB_D_N = 5 };

    struct GsplatParams {
        HW full_image;
        Intrinsics intrinsics;
        int tile_x = 0, tile_y = 0, tile_w = 0, tile_h = 0;
        ShParams sh;
        core::CameraModelType camera_model = core::CameraModelType::PINHOLE;
        GsplatRenderMode render_mode = GsplatRenderMode::RGB;
        // Only 1 is supported. gsplat_render refuses other values.
        float scaling_modifier = 1.f;
        bool antialiased = false;
        // Also fill GsplatSaved::camera_rays ([H,W,3] camera-space rays) without geometry outputs.
        bool camera_rays = false;
        // Depth of the splat surface along each pixel's ray instead of the splat center.
        // Needs GsplatRasterOps::surface_depth.
        bool surface_depth = false;
    };

    // Resolve each gradient at its existing accumulation point. In particular,
    // SH-rest storage stays unallocated until the first active SH backward.
    struct GsplatGradients {
        void* owner;
        Out (*get)(void*, AdamSlot);
        core::Tensor depth, normal;
        float flatten_weight = 0.f;
        // BackwardAdam::value_only_geometry_grad. Needs GsplatRasterOps::value_only_geometry_grad.
        bool value_only_geometry_grad = false;
        // The next two need GsplatRasterOps::sh_color_gradient.
        // Non-null: the backward writes no SH-rest gradient and binds the color gradients here instead, for
        // AdamOps::step_sh_lazy. They stay valid until this frame's owner runs its next backward; the step must
        // come first, and before anything moves, adds or removes splats.
        ShColorGradient* sh_color_gradient = nullptr;
        // No optimizer step follows: the SH-rest gradient is neither resolved nor written.
        bool discard_sh_rest = false;
    };

    struct GsplatSaved {
        State backend;
        core::Tensor camera_rays;
        bool equirectangular = false;
    };

    struct GsplatRasterOps {
        State (*create)();
        RasterResult (*forward)(GsplatSaved&, const SplatInputs&, In view,
                                In radial, In tangential, In bg_color, In bg_image,
                                const GsplatParams&, const RenderOutputs&);
        void (*backward)(GsplatSaved&, In grad_image, In grad_alpha,
                         const GsplatGradients&, Out densification, In error_map, In edge_map,
                         Out edge_scores, Out max_screen_share);
        void (*release)(GsplatSaved&) noexcept;

        // Rasterizer-owned VRAM rows. Image and alpha are the bound outputs.
        void (*record_vram)(
            const GsplatSaved&, In image, In alpha,
            In gt_tile, In bg_tile, In error_map);
        // Drops cached camera and output tensors. True when every cache is gone.
        bool (*release_caches)(GsplatSaved&) noexcept;
        // FastRasterOps::pop_scores for a live RGB forward frame.
        void (*pop_scores)(const GsplatSaved&, In bg_color, In bg_image, Out scores) = nullptr;

        // What this backend implements, with the rule of the FastRasterOps flags. The macro-bin tuner and the
        // camera ray cache live inside a backend and need no field here.
        bool surface_depth = false;
        bool value_only_geometry_grad = false;
        bool sh_color_gradient = false;

        // FastRasterOps::begin_loss_phase and loss_phase_available_bytes for a live forward frame.
        StepScratchAllocator (*begin_loss_phase)(GsplatSaved&) = nullptr;
        size_t (*loss_phase_available_bytes)(const GsplatSaved&) = nullptr;
    };
} // namespace lfs::gpu_ops
