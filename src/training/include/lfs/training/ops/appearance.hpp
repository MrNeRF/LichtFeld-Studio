/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/ops/bilateral.hpp"
#include "lfs/training/ops/ppisp.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

// The appearance models beside PPISPOps and BilateralOps: half-precision images, fused passes, and gradients that
// only some pixels may train. The components fall back to those tables on a device without AppearanceOps.
namespace lfs::gpu_ops {

    // Sealed pixels show a synthetic background wherever the render is not yet solid, so there only rays that
    // saturate the seal train the appearance parameters. The image gradient stays complete.
    struct AppearanceGate {
        Tensor seal;  // UInt8 [full_height, full_width]; invalid: every pixel trains
        Tensor alpha; // Float32 [tile_height, tile_width]
        int full_width = 0;
        int full_height = 0;
        int tile_x_offset = 0;
        int tile_y_offset = 0;
    };

    // Pixels train at this opacity and above.
    inline constexpr float kAppearanceSolidAlpha = 0.995f;

    [[nodiscard]] inline bool appearance_gate_valid(const AppearanceGate& gate, const int tile_width, const int tile_height) {
        return !gate.seal.is_valid() ||
               (gate.alpha.is_valid() && gate.full_width > 0 && gate.full_height > 0 && gate.tile_x_offset >= 0 &&
                gate.tile_y_offset >= 0 && tile_width > 0 && tile_height > 0 &&
                static_cast<int64_t>(gate.tile_x_offset) + tile_width <= gate.full_width &&
                static_cast<int64_t>(gate.tile_y_offset) + tile_height <= gate.full_height);
    }

    // Where the pixels sample the bilateral grid.
    struct AppearanceCoordinates {
        Tensor uv; // Float32 [H, W, 2]; invalid: the pixel's place in the image
        bool periodic = false;
    };

    // The PPISP parameters of one frame. The indices point into these tensors.
    struct AppearanceFrame {
        Tensor exposure, vignetting, color, crf;
        int cameras = 0;
        int frames = 0;
        int camera_index = -1;
        int frame_index = -1;
    };

    struct AppearanceAdamGroup {
        Out parameter, moment1, moment2, gradient;
        Out steps; // Int32 per value; bound, only values with a gradient are stepped and counted
        float lr_scale = 1.0f;
    };

    struct ExposureWarmStart {
        In raw_rgb, target; // [3, H, W]; Float32, and Float32 or UInt8
        In alpha;           // Float32; may be invalid, as may the two below
        In mask;            // Float32, UInt8 or Bool
        In roi_weight;      // Float32
        const AppearanceGate& gate;
        bool segment_and_ignore;
        int frame_index;
        int min_valid_pixels;
        float damping;
        float max_abs_ev;
    };

    // Images are contiguous [3, H, W] unless the grid layout says otherwise. Colour images may be Float16; outputs may
    // be their input when both have the same type. Gradients of parameters are accumulated.
    struct AppearanceOps {
        void (*ppisp_forward)(const AppearanceFrame&, In rgb, Out corrected, int x_offset, int y_offset,
                              int full_width, int full_height, bool clamp_01);
        // Invalid gradient bindings skip that output. A valid add_grad is added to grad_rgb.
        void (*ppisp_backward)(const AppearanceFrame&, In rgb, In grad_output, const PPISPOutputs& gradients,
                               Out grad_rgb, bool restoring_highlight_clamp, const AppearanceGate&, In add_grad);
        // An invalid parameter binding skips that group; zero_gradient clears the gradients of the others.
        void (*ppisp_adam)(const std::array<AppearanceAdamGroup, 3>&, const PPISPAdamUpdateParams&, bool zero_gradient);
        // Adam, then alpha <= 0 and falloff >= min_falloff at bound_r2.
        void (*vignetting_step)(const AppearanceAdamGroup&, const PPISPAdamUpdateParams&, float bound_r2,
                                float min_falloff, bool include_center_offset, bool zero_gradient);
        // Regularizers add to the gradients and to the loss [1]. Invalid bindings skip that output.
        void (*frame_mean_regularization)(In exposure, In color, Out exposure_gradient, Out color_gradient, Out loss,
                                          float exposure_mean, float color_mean);
        void (*vignetting_regularization)(In parameters, Out gradient, Out loss, float center, float channel,
                                          float non_positive, float magnitude, float magnitude_r2);
        void (*crf_regularization)(In parameters, Out gradient, Out loss, float channel);
        // Sets a frame's exposure from its first render. warm_started and exposure_steps are Int32 per frame.
        void (*warm_start_exposure)(const ExposureWarmStart&, Out exposure, Out warm_started, In exposure_steps,
                                    Out scratch);
        size_t warm_start_scratch_values; // Int32

        // Grid bindings have shape [N, C, L, H, W].
        void (*grid_forward)(In grid, In rgb, In shared_offset, Out output, const GridSliceParams&,
                             const AppearanceCoordinates&, bool clamp_01);
        void (*grid_backward)(In grid, In rgb, In grad_output, In shared_offset, Out grad_grid, Out grad_rgb,
                              const GridSliceParams&, const AppearanceCoordinates&, const AppearanceGate&, In add_grad);
        // PPISP, then the grid, without the image between them. The backward gives the gradient of that image.
        void (*fused_forward)(const AppearanceFrame&, In grid, In rgb, In shared_offset, Out output, GridTransform,
                              const AppearanceCoordinates&, bool clamp_01);
        void (*fused_backward)(const AppearanceFrame&, In grid, In rgb, In grad_output, In shared_offset, Out grad_grid,
                               Out grad_middle, GridTransform, const AppearanceCoordinates&, const AppearanceGate&);
        void (*grid_tv_forward)(In grids, Out loss, Out reduction_temp, int norm_n, bool periodic);
        void (*grid_tv_backward)(In grids, Out gradients, float weight, int norm_n, bool periodic);
        // Moves the channel means of one image onto the identity. A valid `mean` receives what they were.
        void (*grid_project)(Out grid, In identity, Out mean);
        void (*grid_adam)(Out grid, Out moment1, Out moment2, Out gradient, const AdamUpdateParams&,
                          float moment1_scale, float moment2_scale, bool zero_gradient);
    };

} // namespace lfs::gpu_ops
