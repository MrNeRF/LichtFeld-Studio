/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "lfs/kernels/appearance_gradient_gate.hpp"
#include "lfs/kernels/float_image_view.hpp"
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    struct GridCoordinates {
        const float2* uv = nullptr;
        bool periodic = false;
    };

    // Slice forwards support exact same-dtype in-place aliasing (rgb.data == output.data && rgb.fp16 == output.fp16);
    // mixed-width aliasing and partial buffer overlap are unsupported.
    // Slice backwards may write grad_rgb over grad_output (exact same-address aliasing): the grid gradient is
    // taken before grad_rgb is overwritten.

    // HWC layout kernels

    void launch_bilateral_grid_slice_forward(
        const float* grid, FloatImageView rgb, MutableFloatImageView output,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, GridCoordinates coords = {}, bool clamp_01 = false);

    void launch_bilateral_grid_slice_backward(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, GridCoordinates coords = {}, AppearanceGradientGate gate = {});

    void launch_bilateral_grid_slice_backward_add(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate,
        const float* add_grad_in);

    // CHW layout kernels (zero-copy for rasterizer output)

    void launch_bilateral_grid_slice_forward_chw(
        const float* grid, FloatImageView rgb, MutableFloatImageView output,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, GridCoordinates coords = {}, bool clamp_01 = false);

    void launch_bilateral_grid_slice_backward_chw(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, GridCoordinates coords = {}, AppearanceGradientGate gate = {});

    void launch_bilateral_grid_slice_backward_chw_add(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate,
        const float* add_grad_in);

    void launch_bilateral_grid_slice_forward_exposure_chroma(
        const float* grid, FloatImageView rgb, MutableFloatImageView output,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, GridCoordinates coords = {}, bool clamp_01 = false);

    void launch_bilateral_grid_slice_backward_exposure_chroma(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, GridCoordinates coords = {}, AppearanceGradientGate gate = {});

    void launch_bilateral_grid_slice_backward_exposure_chroma_add(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate,
        const float* add_grad_in);

    void launch_bilateral_grid_slice_forward_exposure_chroma_chw(
        const float* grid, FloatImageView rgb, MutableFloatImageView output,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, GridCoordinates coords = {}, bool clamp_01 = false);

    void launch_bilateral_grid_slice_backward_exposure_chroma_chw(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, GridCoordinates coords = {}, AppearanceGradientGate gate = {});

    void launch_bilateral_grid_slice_backward_exposure_chroma_chw_add(
        const float* grid, FloatImageView rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream, GridCoordinates coords, AppearanceGradientGate gate,
        const float* add_grad_in);

    // Fused PPISP -> BilateralGrid CHW forward & backward (eliminates intermediate FP16 image
    // roundtrip in forward and eliminates the 2nd ppisp_fwd replay + FP16 buffer in backward).
    struct PPISPParamsView {
        const float* exposure = nullptr;
        const float* vignetting = nullptr;
        const float* color = nullptr;
        const float* crf = nullptr;
        int camera_idx = -1;
        int frame_idx = -1;
    };

    void launch_ppisp_bilateral_slice_forward_chw(
        PPISPParamsView ppisp,
        const float* grid, FloatImageView raw_rgb, MutableFloatImageView output,
        int L, int H, int W, int h, int w,
        const float* shared_offset, bool exposure_chroma,
        cudaStream_t stream = nullptr, GridCoordinates coords = {}, bool clamp_01 = false);

    void launch_ppisp_bilateral_slice_backward_chw(
        PPISPParamsView ppisp,
        const float* grid, FloatImageView raw_rgb, const float* grad_output,
        float* grad_grid, float* grad_mid_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset, bool exposure_chroma,
        cudaStream_t stream = nullptr, GridCoordinates coords = {}, AppearanceGradientGate gate = {});

    // Scatter gradients for arbitrary source coordinates and reference comparisons.
    void launch_bilateral_grid_slice_backward_reference(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, GridCoordinates coords = {});

    void launch_bilateral_grid_slice_backward_chw_reference(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, GridCoordinates coords = {});

    void launch_bilateral_grid_slice_backward_exposure_chroma_reference(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, GridCoordinates coords = {});

    void launch_bilateral_grid_slice_backward_exposure_chroma_chw_reference(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream = nullptr, GridCoordinates coords = {});

    // TV loss kernels. norm_n is the divisor for the (C * N) normalisation;
    // pass 0 to use N (the number of images in this launch).

    void launch_bilateral_grid_tv_forward(
        const float* grids, float* tv_loss, float* temp_buffer,
        int N, int C, int L, int H, int W, int norm_n,
        cudaStream_t stream = nullptr, bool periodic = false);

    void launch_bilateral_grid_tv_backward(
        const float* grids, float grad_output, float* grad_grids,
        int N, int C, int L, int H, int W, int norm_n,
        cudaStream_t stream = nullptr, bool periodic = false);

    // Utility kernels

    void launch_bilateral_grid_init_identity(
        float* grids, int N, int L, int H, int W,
        cudaStream_t stream = nullptr);

    void launch_bilateral_grid_project_mean(
        float* grids, const float* mean, const float* identity,
        int N, int C, int L, int H, int W, int per_image,
        cudaStream_t stream = nullptr);

    // Fused single-launch mean computation + in-place projection for a single image slice [C, L, H, W].
    // Optionally writes the pre-projection per-channel means into mean_out [C] when non-null.
    void launch_bilateral_grid_project_slice_in_place(
        float* grid_slice, const float* identity, float* mean_out,
        int C, int L, int H, int W,
        cudaStream_t stream = nullptr);

    void launch_bilateral_grid_update_shared_offset(
        float* channel_sum, float* shared_offset,
        const float* identity, const float* mean_old, const float* mean_new,
        int C, float spatial, float inv_n_spatial,
        cudaStream_t stream = nullptr);

    void launch_bilateral_grid_accumulate_grad(
        float* dst, const float* src, int num_elements,
        cudaStream_t stream = nullptr);

    void launch_bilateral_grid_adam_update(
        float* grid, float* exp_avg, float* exp_avg_sq, const float* grad_grid,
        int num_elements, float lr, float beta1, float beta2,
        float bias_corr1_rcp, float bias_corr2_sqrt_rcp, float eps,
        cudaStream_t stream = nullptr,
        float moment_scale_avg = 1.0f, float moment_scale_avg_sq = 1.0f,
        float* grad_to_zero = nullptr);

    void launch_bilateral_grid_scale_moments(
        float* exp_avg, float* exp_avg_sq, int num_elements,
        float scale_avg, float scale_avg_sq,
        cudaStream_t stream = nullptr);

} // namespace lfs::training::kernels
