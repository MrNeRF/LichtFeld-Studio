/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "lfs/kernels/appearance_gradient_gate.hpp"
#include "lfs/kernels/float_image_view.hpp"
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    // Forward pass (CHW layout, matches rasterizer output).
    // Exact same-dtype aliasing (rgb_in.data == rgb_out.data && rgb_in.fp16 == rgb_out.fp16) is supported;
    // mixed-width aliasing and partial buffer overlap are unsupported.
    void launch_ppisp_forward_chw(const float* exposure_params, const float* vignetting_params,
                                  const float* color_params, const float* crf_params, FloatImageView rgb_in,
                                  MutableFloatImageView rgb_out, int height, int width, int num_cameras, int num_frames,
                                  int camera_idx, int frame_idx, cudaStream_t stream = nullptr,
                                  bool clamp_01 = false);

    // Forward pass on a full-width row band [y_offset, y_offset + band_height) of an
    // image with full_height rows; vignetting uses full-image coordinates so banded
    // output is bit-identical to the full-image pass.
    void launch_ppisp_forward_chw_region(const float* exposure_params, const float* vignetting_params,
                                         const float* color_params, const float* crf_params, FloatImageView rgb_in,
                                         MutableFloatImageView rgb_out, int band_height, int width, int y_offset,
                                         int full_height, int num_cameras, int num_frames, int camera_idx,
                                         int frame_idx, cudaStream_t stream = nullptr, bool clamp_01 = false);

    // Backward pass (CHW layout)
    void launch_ppisp_backward_chw(const float* exposure_params, const float* vignetting_params,
                                   const float* color_params, const float* crf_params, FloatImageView rgb_in,
                                   const float* grad_rgb_out, float* grad_exposure_params,
                                   float* grad_vignetting_params, float* grad_color_params, float* grad_crf_params,
                                   float* grad_rgb_in, int height, int width, int num_cameras, int num_frames,
                                   int camera_idx, int frame_idx, cudaStream_t stream = nullptr,
                                   bool restoring_highlight_clamp = false, AppearanceGradientGate gate = {});

    // Adam optimizer update
    void launch_ppisp_adam_update(float* params, float* exp_avg, float* exp_avg_sq, const float* grad, int num_elements,
                                  float lr, float beta1, float beta2, float bc1_rcp, float bc2_sqrt_rcp, float eps,
                                  cudaStream_t stream = nullptr);

    struct PPISPAdamGroup {
        float* params = nullptr;
        float* exp_avg = nullptr;
        float* exp_avg_sq = nullptr;
        const float* grad = nullptr;
        int n = 0;
        int32_t* sparse_steps = nullptr;
        float lr_scale = 1.0f;
    };

    // One launch covering the four PPISP Adam groups. A group with n==0 is skipped.
    void launch_ppisp_adam_update_batched(PPISPAdamGroup exposure, PPISPAdamGroup vignetting,
                                          PPISPAdamGroup color, PPISPAdamGroup crf, float lr, float beta1,
                                          float beta2, float bc1_rcp, float bc2_sqrt_rcp, float eps,
                                          cudaStream_t stream = nullptr);

    // One-shot GPU analytical exposure warm-start from unclipped opaque pixels on a frame's first draw.
    void launch_ppisp_warm_start_exposure_f32(const float* raw_rgb, const float* gt_rgb, const float* alpha,
                                              const float* mask_f32, const uint8_t* mask_u8, const float* roi_weight,
                                              bool segment_and_ignore, float* exposure_params, int32_t* warm_started,
                                              const int32_t* exposure_steps, int frame_idx, int num_pixels,
                                              int width, int min_valid_pixels, float damping, float max_abs_ev,
                                              cudaStream_t stream = nullptr, AppearanceGradientGate gate = {});

    void launch_ppisp_warm_start_exposure_u8(const float* raw_rgb, const uint8_t* gt_rgb, const float* alpha,
                                             const float* mask_f32, const uint8_t* mask_u8, const float* roi_weight,
                                             bool segment_and_ignore, float* exposure_params, int32_t* warm_started,
                                             const int32_t* exposure_steps, int frame_idx, int num_pixels,
                                             int width, int min_valid_pixels, float damping, float max_abs_ev,
                                             cudaStream_t stream = nullptr, AppearanceGradientGate gate = {});

    // Fused vignetting regulariser. Layout [num_cameras, 3, 5]. Null grad or loss
    // skips that output. Grad is accumulated (+=). Caller zeros *loss if writing it.
    // vig_magnitude weights mean(alpha^2) (or mean((alpha * r2^(a+1))^2) when vig_magnitude_r2 > 0).
    void launch_ppisp_vignetting_reg(const float* vignetting_params, float* vignetting_grad, float* loss,
                                     int num_cameras, float vig_center, float vig_channel, float vig_non_pos,
                                     float vig_magnitude, cudaStream_t stream = nullptr,
                                     float vig_magnitude_r2 = 0.0f);

    // Adam on the vignetting group [num_cameras, 3, 5], then each channel's alphas are projected onto
    // alpha <= 0 with falloff 1 + a0 r^2 + a1 r^4 + a2 r^6 >= min_falloff at r^2 = eff_r2.
    // When include_center_offset is true, eff_r = sqrt(bound_r2) + hypot(cx, cy) so center shifts
    // cannot push active pixels below min_falloff.
    void launch_ppisp_vignetting_step(float* params, float* exp_avg, float* exp_avg_sq, const float* grad,
                                      int num_cameras, float lr, float beta1, float beta2, float bc1_rcp,
                                      float bc2_sqrt_rcp, float eps, float bound_r2, float min_falloff,
                                      cudaStream_t stream = nullptr, bool include_center_offset = false);

    // Subtract per-vector mean of exposure [N] and colour [N, 8] in one launch.
    void launch_ppisp_project_mean(float* exposure_params, float* color_params, int num_frames,
                                   cudaStream_t stream = nullptr);

    // Initialize parameters to identity
    void launch_ppisp_init_identity(float* exposure, float* vignetting, float* color, float* crf, int num_cameras,
                                    int num_frames, cudaStream_t stream = nullptr);

} // namespace lfs::training::kernels
