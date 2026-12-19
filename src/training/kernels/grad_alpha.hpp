/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    // Computes grad_alpha[h,w] = -sum_c(grad_image[..., c, ...] * bg_color[c]).
    void launch_fused_grad_alpha(
        const float* grad_image,
        const float* bg_color,
        float* grad_alpha,
        int H, int W,
        bool is_chw_layout,
        cudaStream_t stream = nullptr);

    // Computes grad_alpha[h,w] = -sum_c(grad_image[c,h,w] * bg_image[c,h,w]).
    void launch_fused_grad_alpha_with_image(
        const float* grad_image,
        const float* bg_image,
        float* grad_alpha,
        int H, int W,
        cudaStream_t stream = nullptr);

    // Computes output[c,h,w] = image[c,h,w] + (1 - alpha[h,w]) * bg_color[c].
    void launch_fused_background_blend(
        const float* image,
        const float* alpha,
        const float* bg_color,
        float* output,
        int H, int W,
        cudaStream_t stream = nullptr);

    // Computes output[c,h,w] = image[c,h,w] + (1 - alpha[h,w]) * bg_image[c,h,w].
    void launch_fused_background_blend_with_image(
        const float* image,
        const float* alpha,
        const float* bg_image,
        float* output,
        int H, int W,
        cudaStream_t stream = nullptr);

    // In-place inverse of launch_fused_background_blend.
    void launch_fused_background_unblend(
        float* image,
        const float* alpha,
        const float* bg_color,
        int H, int W,
        cudaStream_t stream = nullptr);

    // In-place inverse of launch_fused_background_blend_with_image.
    void launch_fused_background_unblend_with_image(
        float* image,
        const float* alpha,
        const float* bg_image,
        int H, int W,
        cudaStream_t stream = nullptr);

    /**
     * @brief Add gradients from src to dst buffer (dst += src)
     *
     * Simple element-wise addition for gradient accumulation.
     * Both buffers must have the same number of elements.
     *
     * @param dst Destination gradient buffer, modified in-place
     * @param src Source gradient buffer
     * @param n_elements Total number of float elements
     * @param stream CUDA stream
     */
    void launch_grad_accumulate(
        float* dst,
        const float* src,
        int64_t n_elements,
        cudaStream_t stream = nullptr);

    /**
     * @brief Compute L2 norm of each row and add to destination buffer
     *
     * For each Gaussian, computes ||grad_means[i]||_2 and adds it to densification_info[i].
     * This avoids allocating a temporary tensor for the norm result.
     *
     * @param densification_info Destination buffer [N], modified in-place (adds norm)
     * @param grad_means Source gradient buffer [N, 3]
     * @param N Number of Gaussians
     * @param stream CUDA stream
     */
    void launch_grad_norm_accumulate(
        float* densification_info,
        const float* grad_means,
        int64_t N,
        cudaStream_t stream = nullptr);

    /**
     * @brief Bilinear resize for [C, H, W] float32 tensors
     *
     * High-quality bilinear interpolation for resizing images.
     * Used for resizing background images to match camera dimensions.
     *
     * @param src Source tensor [C, src_H, src_W]
     * @param dst Destination tensor [C, dst_H, dst_W]
     * @param C Number of channels (typically 3)
     * @param src_H Source height
     * @param src_W Source width
     * @param dst_H Destination height
     * @param dst_W Destination width
     * @param stream CUDA stream
     */
    void launch_bilinear_resize_chw(
        const float* src,
        float* dst,
        int C,
        int src_H, int src_W,
        int dst_H, int dst_W,
        cudaStream_t stream = nullptr);

    // Generate random per-pixel RGB background [3, H, W] with values in [0, 1]
    void launch_random_background(
        float* output,
        int H, int W,
        uint64_t seed,
        cudaStream_t stream = nullptr);

    // Fill constant RGB background [3, H, W] with a coherent per-iteration color (r, g, b)
    void launch_solid_color_background(
        float* output,
        int H, int W,
        float r, float g, float b,
        cudaStream_t stream = nullptr);

    // Write or accumulate a transmittance-gated alpha-closing gradient on pixels whose GT color
    // matches the SolidColor background (max-channel diff < 0.14) and whose rendered transmittance
    // T = 1 - alpha exceeds 0.05 (ramping smoothly across [0.05, 0.20]). When `accumulate` is false,
    // writes every pixel (0.0f outside the active window) so callers can reuse an unzeroed buffer.
    void launch_solid_color_transmittance_penalty(
        const void* gt_chw,
        bool gt_is_u8,
        const float* alpha,
        const float* support,
        float* grad_alpha,
        size_t n_pixels,
        float bg_r, float bg_g, float bg_b,
        float weight,
        bool accumulate = true,
        cudaStream_t stream = nullptr);

} // namespace lfs::training::kernels
