/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "lfs/kernels/appearance_gradient_gate.hpp"
#include "lfs/kernels/float_image_view.hpp"
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    // Forward pass (CHW layout, matches rasterizer output) on a full-width row band
    // [y_offset, y_offset + band_height) of an image with full_height rows; vignetting uses
    // full-image coordinates so banded output is bit-identical to the full-image pass.
    // Exact same-dtype aliasing (rgb_in.data == rgb_out.data && rgb_in.fp16 == rgb_out.fp16) is supported;
    // mixed-width aliasing and partial buffer overlap are unsupported.
    void launch_ppisp_forward_chw_region(const float* exposure_params, const float* vignetting_params,
                                         const float* color_params, const float* crf_params, FloatImageView rgb_in,
                                         MutableFloatImageView rgb_out, int band_height, int width, int y_offset,
                                         int full_height, int num_cameras, int num_frames, int camera_idx,
                                         int frame_idx, cudaStream_t stream = nullptr, bool clamp_01 = false);

    // Backward pass (CHW layout). grad_rgb_in may alias grad_rgb_out, or be null when only the
    // parameter gradients are needed. grad_vignetting_params / grad_crf_params may also be null
    // to skip computing/accumulating camera-level parameter gradients. When add_grad_in is non-null
    // (and grad_rgb_in is non-null), grad_rgb_in[i] = dL/drgb_in[i] + add_grad_in[i] (fused raw-grad add).
    void launch_ppisp_backward_chw(const float* exposure_params, const float* vignetting_params,
                                   const float* color_params, const float* crf_params, FloatImageView rgb_in,
                                   const float* grad_rgb_out, float* grad_exposure_params,
                                   float* grad_vignetting_params, float* grad_color_params, float* grad_crf_params,
                                   float* grad_rgb_in, int height, int width, int num_cameras, int num_frames,
                                   int camera_idx, int frame_idx, cudaStream_t stream = nullptr,
                                   bool restoring_highlight_clamp = false, AppearanceGradientGate gate = {},
                                   const float* add_grad_in = nullptr);

    struct PPISPVisitSchedule {
        float peak_lr = 0.f; // zero uses the shared global clock
        float warmup_visits = 0.f;
        float decay_visits = 1.f;
        float final_factor = 1.f;
    };

    struct PPISPAdamGroup {
        float* params = nullptr;
        float* exp_avg = nullptr;
        float* exp_avg_sq = nullptr;
        const float* grad = nullptr;
        int n = 0;
        int32_t* sparse_steps = nullptr;
        float lr_scale = 1.0f;
        float* grad_to_zero = nullptr; // optional: if non-null, zeroed in-register after Adam update
        PPISPVisitSchedule visits{};
    };

    // One launch covering the four PPISP Adam groups. A group with n==0 is skipped.
    void launch_ppisp_adam_update_batched(PPISPAdamGroup exposure, PPISPAdamGroup vignetting,
                                          PPISPAdamGroup color, PPISPAdamGroup crf, float lr, float beta1,
                                          float beta2, float bc1_rcp, float bc2_sqrt_rcp, float eps,
                                          cudaStream_t stream = nullptr);

    // Per-block partial of the exposure warm-start reduction.
    struct PPISPWarmStartPartial {
        float ev_sum = 0.0f;
        int32_t count = 0;
    };
    inline constexpr int kPPISPWarmStartMaxBlocks = 1024;

    // One-shot GPU analytical exposure warm-start from unclipped opaque pixels on a frame's first draw.
    // partials is uninitialised scratch for kPPISPWarmStartMaxBlocks entries, used on stream only.
    // Without it a single block scans the whole image.
    void launch_ppisp_warm_start_exposure_f32(const float* raw_rgb, const float* gt_rgb, const float* alpha,
                                              const float* mask_f32, const uint8_t* mask_u8, const float* roi_weight,
                                              bool segment_and_ignore, float* exposure_params, int32_t* warm_started,
                                              const int32_t* exposure_steps, int frame_idx, int num_pixels,
                                              int width, int min_valid_pixels, float damping, float max_abs_ev,
                                              cudaStream_t stream = nullptr, AppearanceGradientGate gate = {},
                                              PPISPWarmStartPartial* partials = nullptr,
                                              float* reset_exp_avg = nullptr, float* reset_exp_avg_sq = nullptr,
                                              int32_t* reset_exposure_steps = nullptr);

    void launch_ppisp_warm_start_exposure_u8(const float* raw_rgb, const uint8_t* gt_rgb, const float* alpha,
                                             const float* mask_f32, const uint8_t* mask_u8, const float* roi_weight,
                                             bool segment_and_ignore, float* exposure_params, int32_t* warm_started,
                                             const int32_t* exposure_steps, int frame_idx, int num_pixels,
                                             int width, int min_valid_pixels, float damping, float max_abs_ev,
                                             cudaStream_t stream = nullptr, AppearanceGradientGate gate = {},
                                             PPISPWarmStartPartial* partials = nullptr,
                                             float* reset_exp_avg = nullptr, float* reset_exp_avg_sq = nullptr,
                                             int32_t* reset_exposure_steps = nullptr);

    // Fused vignetting regulariser. Layout [num_cameras, 3, 5]. Null grad or loss
    // skips that output. Grad is accumulated (+=). Caller zeros *loss if writing it.
    // vig_magnitude weights mean(alpha^2) (or mean((alpha * r2^(a+1))^2) when vig_magnitude_r2 > 0).
    void launch_ppisp_vignetting_reg(const float* vignetting_params, float* vignetting_grad, float* loss,
                                     int num_cameras, float vig_center, float vig_channel, float vig_non_pos,
                                     float vig_magnitude, cudaStream_t stream = nullptr,
                                     float vig_magnitude_r2 = 0.0f);

    // Smooth-L1 pull of the frame means toward zero: exposure [N] with beta 0.1, and the 8 ZCA colour
    // offsets of colour [N, 8] with beta 0.005. A weight <= 0 skips its term. Null grads or loss skip
    // those outputs. Grads and loss are accumulated (+=).
    void launch_ppisp_frame_mean_reg(const float* exposure_params, const float* color_params, float* exposure_grad,
                                     float* color_grad, float* loss, int num_frames, float exposure_mean,
                                     float color_mean, cudaStream_t stream = nullptr, bool sparse = false);

    void launch_ppisp_rig_reg(const float* exposure, const float* color, float* exposure_grad, float* color_grad,
                              float* loss, int active, int partner, cudaStream_t stream);

    // Cross-channel CRF variance (biased) averaged over [num_cameras, 4]. Layout [num_cameras, 3, 4].
    // Null grad or loss skips that output. Grad and loss are accumulated (+=).
    void launch_ppisp_crf_reg(const float* crf_params, float* crf_grad, float* loss, int num_cameras,
                              float crf_channel, cudaStream_t stream = nullptr);

    // Adam on the vignetting group [num_cameras, 3, 5], then each channel's alphas are projected onto
    // alpha <= 0 with falloff 1 + a0 r^2 + a1 r^4 + a2 r^6 >= min_falloff at r^2 = eff_r2.
    // When include_center_offset is true, eff_r = sqrt(bound_r2) + hypot(cx, cy) so center shifts
    // cannot push active pixels below min_falloff.
    void launch_ppisp_vignetting_step(float* params, float* exp_avg, float* exp_avg_sq, const float* grad,
                                      int num_cameras, float lr, float beta1, float beta2, float bc1_rcp,
                                      float bc2_sqrt_rcp, float eps, float bound_r2, float min_falloff,
                                      cudaStream_t stream = nullptr, bool include_center_offset = false,
                                      float* grad_to_zero = nullptr);

    // Project vignetting parameters [num_cameras, 3, 5] in-place onto the configured bounds
    // without advancing Adam or touching optimizer moments.
    void launch_ppisp_vignetting_project(float* params, int num_cameras, float bound_r2, float min_falloff,
                                         cudaStream_t stream = nullptr, bool include_center_offset = false);

    // Subtract per-vector mean of exposure [N] and colour [N, 8] in one launch.
    void launch_ppisp_project_mean(float* exposure_params, float* color_params, int num_frames,
                                   cudaStream_t stream = nullptr);

    // Subtract FP64 mean over stepped coordinates (steps[i] > 0) from exposure_params [N],
    // leaving zero-step frames untouched. Sets *error = 1 and leaves params unmodified on nonfinite input.
    void launch_ppisp_project_visited_exposure(float* exposure_params, const int32_t* exposure_steps,
                                               int num_frames, int32_t* error, cudaStream_t stream = nullptr);

    // Initialize parameters to identity
    void launch_ppisp_init_identity(float* exposure, float* vignetting, float* color, float* crf, int num_cameras,
                                    int num_frames, cudaStream_t stream = nullptr);

} // namespace lfs::training::kernels
