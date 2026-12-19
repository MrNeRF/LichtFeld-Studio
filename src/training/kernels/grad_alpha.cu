/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda/sh_layout.cuh"
#include "core/cuda_error.hpp"
#include "grad_alpha.hpp"
#include <cmath>
#include <cstdint>

#include "kernel_stream.hpp"

namespace lfs::training::kernels {

    namespace {
        constexpr int kThreadsPerBlock = 256;

        [[nodiscard]] inline unsigned int num_blocks_1d(const int total) {
            return static_cast<unsigned int>((total + kThreadsPerBlock - 1) / kThreadsPerBlock);
        }

        [[nodiscard]] inline unsigned int num_blocks_1d(const int64_t total) {
            return static_cast<unsigned int>((total + kThreadsPerBlock - 1) / kThreadsPerBlock);
        }

        template <bool kUseImage, bool kSubtract>
        __global__ void fused_background_compose_kernel(
            const float* __restrict__ image,
            const float* __restrict__ alpha,
            const float* __restrict__ background,
            float* __restrict__ output,
            int H, int W) {
            const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int total = H * W;
            if (idx >= total)
                return;

            const int HW = total;
            const float alpha_complement = 1.0f - alpha[idx];
            const float sign = kSubtract ? -1.0f : 1.0f;

            if constexpr (kUseImage) {
                output[0 * HW + idx] = image[0 * HW + idx] + sign * alpha_complement * background[0 * HW + idx];
                output[1 * HW + idx] = image[1 * HW + idx] + sign * alpha_complement * background[1 * HW + idx];
                output[2 * HW + idx] = image[2 * HW + idx] + sign * alpha_complement * background[2 * HW + idx];
            } else {
                output[0 * HW + idx] = image[0 * HW + idx] + sign * alpha_complement * background[0];
                output[1 * HW + idx] = image[1 * HW + idx] + sign * alpha_complement * background[1];
                output[2 * HW + idx] = image[2 * HW + idx] + sign * alpha_complement * background[2];
            }
        }
    } // namespace

    __global__ void fused_grad_alpha_chw_kernel(
        const float* __restrict__ grad_image, // [3, H, W]
        const float* __restrict__ bg_color,   // [3]
        float* __restrict__ grad_alpha,       // [H, W]
        int H, int W) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total = H * W;

        if (idx >= total)
            return;

        int HW = H * W;
        float sum = grad_image[0 * HW + idx] * bg_color[0] +
                    grad_image[1 * HW + idx] * bg_color[1] +
                    grad_image[2 * HW + idx] * bg_color[2];

        grad_alpha[idx] = -sum;
    }

    __global__ void fused_grad_alpha_hwc_kernel(
        const float* __restrict__ grad_image, // [H, W, 3]
        const float* __restrict__ bg_color,   // [3]
        float* __restrict__ grad_alpha,       // [H, W]
        int H, int W) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total = H * W;

        if (idx >= total)
            return;

        int base = idx * 3;
        float r = grad_image[base + 0];
        float g = grad_image[base + 1];
        float b = grad_image[base + 2];

        float sum = r * bg_color[0] + g * bg_color[1] + b * bg_color[2];

        grad_alpha[idx] = -sum;
    }

    __global__ void fused_grad_alpha_hwc_vectorized_kernel(
        const float* __restrict__ grad_image,    // [H, W, 3]
        const float3* __restrict__ bg_color_vec, // [1] as float3
        float* __restrict__ grad_alpha,          // [H, W]
        int H, int W) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total = H * W;

        if (idx >= total)
            return;

        const float3* grad_vec = reinterpret_cast<const float3*>(grad_image);
        float3 grad_rgb = grad_vec[idx];
        float3 bg_rgb = bg_color_vec[0];

        float sum = grad_rgb.x * bg_rgb.x + grad_rgb.y * bg_rgb.y + grad_rgb.z * bg_rgb.z;

        grad_alpha[idx] = -sum;
    }

    void launch_fused_grad_alpha(
        const float* grad_image,
        const float* bg_color,
        float* grad_alpha,
        int H, int W,
        bool is_chw_layout,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int total = H * W;
        const unsigned int blocks = num_blocks_1d(total);

        if (is_chw_layout) {
            fused_grad_alpha_chw_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
                grad_image, bg_color, grad_alpha, H, W);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.fused_chw");
        } else {
            bool is_aligned = (reinterpret_cast<uintptr_t>(grad_image) % 16 == 0) &&
                              (reinterpret_cast<uintptr_t>(bg_color) % 16 == 0);

            if (is_aligned) {
                fused_grad_alpha_hwc_vectorized_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
                    grad_image,
                    reinterpret_cast<const float3*>(bg_color),
                    grad_alpha,
                    H, W);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.fused_hwc_vec");
            } else {
                fused_grad_alpha_hwc_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
                    grad_image, bg_color, grad_alpha, H, W);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.fused_hwc");
            }
        }
    }

    __global__ void fused_grad_alpha_with_image_kernel(
        const float* __restrict__ grad_image,
        const float* __restrict__ bg_image,
        float* __restrict__ grad_alpha,
        int H, int W) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total = H * W;

        if (idx >= total)
            return;

        int HW = H * W;

        float sum = 0.0f;
        for (int c = 0; c < 3; ++c) {
            sum += grad_image[c * HW + idx] * bg_image[c * HW + idx];
        }
        grad_alpha[idx] = -sum;
    }

    void launch_fused_grad_alpha_with_image(
        const float* grad_image,
        const float* bg_image,
        float* grad_alpha,
        int H, int W,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int total = H * W;
        const unsigned int blocks = num_blocks_1d(total);

        fused_grad_alpha_with_image_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            grad_image, bg_image, grad_alpha, H, W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.fused_with_image");
    }

    void launch_fused_background_blend(
        const float* image,
        const float* alpha,
        const float* bg_color,
        float* output,
        int H, int W,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int total = H * W;
        const unsigned int blocks = num_blocks_1d(total);
        fused_background_compose_kernel<false, false><<<blocks, kThreadsPerBlock, 0, stream>>>(
            image, alpha, bg_color, output, H, W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.bg_blend");
    }

    void launch_fused_background_blend_with_image(
        const float* image,
        const float* alpha,
        const float* bg_image,
        float* output,
        int H, int W,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int total = H * W;
        const unsigned int blocks = num_blocks_1d(total);
        fused_background_compose_kernel<true, false><<<blocks, kThreadsPerBlock, 0, stream>>>(
            image, alpha, bg_image, output, H, W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.bg_blend_image");
    }

    void launch_fused_background_unblend(
        float* image,
        const float* alpha,
        const float* bg_color,
        int H, int W,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int total = H * W;
        const unsigned int blocks = num_blocks_1d(total);
        fused_background_compose_kernel<false, true><<<blocks, kThreadsPerBlock, 0, stream>>>(
            image, alpha, bg_color, image, H, W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.bg_unblend");
    }

    void launch_fused_background_unblend_with_image(
        float* image,
        const float* alpha,
        const float* bg_image,
        int H, int W,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int total = H * W;
        const unsigned int blocks = num_blocks_1d(total);
        fused_background_compose_kernel<true, true><<<blocks, kThreadsPerBlock, 0, stream>>>(
            image, alpha, bg_image, image, H, W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.bg_unblend_image");
    }

    // ==================== Gradient Accumulation ====================
    // Simple element-wise addition: dst += src
    __global__ void grad_accumulate_kernel(
        float* __restrict__ dst,
        const float* __restrict__ src,
        int64_t n_elements) {
        int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= n_elements)
            return;

        dst[idx] += src[idx];
    }

    void launch_grad_accumulate(
        float* dst,
        const float* src,
        int64_t n_elements,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const unsigned int blocks = num_blocks_1d(n_elements);
        grad_accumulate_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            dst, src, n_elements);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.grad_accumulate");
    }

    // ==================== Gradient Norm Accumulate ====================
    // Computes ||grad_means[i]||_2 and adds to densification_info[i]
    __global__ void grad_norm_accumulate_kernel(
        float* __restrict__ densification_info, // [N]
        const float* __restrict__ grad_means,   // [N, 3]
        int64_t N) {
        int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= N)
            return;

        // Load gradient components
        int64_t base = idx * 3;
        float gx = grad_means[base + 0];
        float gy = grad_means[base + 1];
        float gz = grad_means[base + 2];

        // Compute L2 norm
        float norm = sqrtf(gx * gx + gy * gy + gz * gz);

        // Add to densification info
        densification_info[idx] += norm;
    }

    void launch_grad_norm_accumulate(
        float* densification_info,
        const float* grad_means,
        int64_t N,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const unsigned int blocks = num_blocks_1d(N);
        grad_norm_accumulate_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            densification_info, grad_means, N);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.grad_norm_accumulate");
    }

    // ==================== Bilinear Resize for CHW Tensors ====================
    // Resizes [C, H, W] float32 tensors using bilinear interpolation
    __global__ void bilinear_resize_chw_kernel(
        const float* __restrict__ src, // [C, src_H, src_W]
        float* __restrict__ dst,       // [C, dst_H, dst_W]
        int C,
        int src_H, int src_W,
        int dst_H, int dst_W) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total = dst_H * dst_W;

        if (idx >= total)
            return;

        int dst_y = idx / dst_W;
        int dst_x = idx % dst_W;

        // Compute source coordinates with half-pixel offset for proper alignment
        float src_y = (dst_y + 0.5f) * (float(src_H) / float(dst_H)) - 0.5f;
        float src_x = (dst_x + 0.5f) * (float(src_W) / float(dst_W)) - 0.5f;

        // Clamp to valid range
        src_y = fmaxf(0.0f, fminf(src_y, float(src_H - 1)));
        src_x = fmaxf(0.0f, fminf(src_x, float(src_W - 1)));

        // Get integer coordinates and interpolation weights
        int y0 = int(src_y);
        int x0 = int(src_x);
        int y1 = min(y0 + 1, src_H - 1);
        int x1 = min(x0 + 1, src_W - 1);

        float wy = src_y - float(y0);
        float wx = src_x - float(x0);

        // Precompute weights
        float w00 = (1.0f - wy) * (1.0f - wx);
        float w01 = (1.0f - wy) * wx;
        float w10 = wy * (1.0f - wx);
        float w11 = wy * wx;

        int src_HW = src_H * src_W;
        int dst_HW = dst_H * dst_W;

        // Bilinear interpolation for each channel
        for (int c = 0; c < C; ++c) {
            const float* src_c = src + c * src_HW;
            float val = w00 * src_c[y0 * src_W + x0] +
                        w01 * src_c[y0 * src_W + x1] +
                        w10 * src_c[y1 * src_W + x0] +
                        w11 * src_c[y1 * src_W + x1];
            dst[c * dst_HW + idx] = val;
        }
    }

    void launch_bilinear_resize_chw(
        const float* src,
        float* dst,
        int C,
        int src_H, int src_W,
        int dst_H, int dst_W,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int total = dst_H * dst_W;
        const unsigned int blocks = num_blocks_1d(total);
        bilinear_resize_chw_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            src, dst, C, src_H, src_W, dst_H, dst_W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.bilinear_resize_chw");
    }

    __device__ __forceinline__ uint32_t pcg_hash(uint32_t v) {
        uint32_t state = v * 747796405u + 2891336453u;
        uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
    }

    __device__ __forceinline__ float uint_to_float(uint32_t v) {
        return static_cast<float>(v) * (1.0f / 4294967296.0f);
    }

    __global__ void random_background_kernel(
        float* __restrict__ output,
        const int HW,
        const uint32_t seed) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;

        if (idx >= HW)
            return;

        const uint32_t base = seed ^ static_cast<uint32_t>(idx);
        output[idx] = uint_to_float(pcg_hash(base));
        output[HW + idx] = uint_to_float(pcg_hash(base + 0x9E3779B9u));
        output[2 * HW + idx] = uint_to_float(pcg_hash(base + 0x6C8E9CF9u));
    }

    void launch_random_background(
        float* output,
        const int H, const int W,
        const uint64_t seed,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int HW = H * W;
        const unsigned int blocks = num_blocks_1d(HW);
        random_background_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            output, HW, static_cast<uint32_t>(seed));
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.random_background");
    }

    __global__ void solid_color_background_kernel(
        float* __restrict__ output,
        const int HW,
        const float r,
        const float g,
        const float b) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= HW)
            return;
        output[idx] = r;
        output[HW + idx] = g;
        output[2 * HW + idx] = b;
    }

    void launch_solid_color_background(
        float* output,
        const int H, const int W,
        const float r, const float g, const float b,
        cudaStream_t stream) {
        if (H <= 0 || W <= 0)
            return;
        stream = resolve_stream(stream);
        const int HW = H * W;
        const unsigned int blocks = num_blocks_1d(HW);
        solid_color_background_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            output, HW, r, g, b);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.solid_color_background");
    }

    template <bool GtU8, bool Accumulate>
    __global__ void solid_color_transmittance_penalty_kernel(
        const void* __restrict__ gt_chw,
        const float* __restrict__ alpha,
        const float* __restrict__ support,
        float* __restrict__ grad_alpha,
        const size_t n_pixels,
        const float bg_r, const float bg_g, const float bg_b,
        const float weight) {
        const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                           static_cast<size_t>(threadIdx.x);
        if (idx >= n_pixels)
            return;
        float delta = 0.0f;
        const float sup = support ? support[idx] : 1.0f;
        const float a = alpha[idx];
        const float T = 1.0f - a;
        if ((sup > 0.0f) && isfinite(sup) && isfinite(a) && T > 0.05f) {
            float gr = 0.0f, gg = 0.0f, gb = 0.0f;
            if constexpr (GtU8) {
                const auto* p = static_cast<const uint8_t*>(gt_chw);
                constexpr float kInv255 = 1.0f / 255.0f;
                gr = static_cast<float>(p[idx]) * kInv255;
                gg = static_cast<float>(p[n_pixels + idx]) * kInv255;
                gb = static_cast<float>(p[2 * n_pixels + idx]) * kInv255;
            } else {
                const auto* p = static_cast<const float*>(gt_chw);
                gr = p[idx];
                gg = p[n_pixels + idx];
                gb = p[2 * n_pixels + idx];
            }
            const float dr = fabsf(gr - bg_r);
            const float dg = fabsf(gg - bg_g);
            const float db = fabsf(gb - bg_b);
            if ((dr < 0.14f) && (dg < 0.14f) && (db < 0.14f)) {
                const float d = fmaxf(fmaxf(dr, dg), db);
                const float ts = fminf(fmaxf((0.14f - d) / 0.06f, 0.0f), 1.0f);
                const float s = ts * ts * (3.0f - 2.0f * ts);
                const float u = fminf(fmaxf((T - 0.05f) / 0.15f, 0.0f), 1.0f);
                const float g_t = u * u * (3.0f - 2.0f * u);
                delta = -weight * sup * s * g_t;
            }
        }
        if constexpr (Accumulate) {
            if (delta != 0.0f)
                grad_alpha[idx] += delta;
        } else {
            grad_alpha[idx] = delta;
        }
    }

    namespace {
        template <bool GtU8, bool Accumulate>
        void dispatch_solid_color_transmittance_penalty(
            const void* gt_chw,
            const float* alpha,
            const float* support,
            float* grad_alpha,
            const size_t n_pixels,
            const float bg_r, const float bg_g, const float bg_b,
            const float weight,
            const unsigned int blocks,
            cudaStream_t stream) {
            solid_color_transmittance_penalty_kernel<GtU8, Accumulate><<<blocks, kThreadsPerBlock, 0, stream>>>(
                gt_chw, alpha, support, grad_alpha, n_pixels, bg_r, bg_g, bg_b, weight);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.solid_color_transmittance_penalty");
        }
    } // namespace

    void launch_solid_color_transmittance_penalty(
        const void* gt_chw,
        const bool gt_is_u8,
        const float* alpha,
        const float* support,
        float* grad_alpha,
        const size_t n_pixels,
        const float bg_r, const float bg_g, const float bg_b,
        const float weight,
        const bool accumulate,
        cudaStream_t stream) {
        if (gt_chw == nullptr || alpha == nullptr || grad_alpha == nullptr ||
            n_pixels == 0 || !(weight > 0.0f) || !std::isfinite(weight)) {
            return;
        }
        stream = resolve_stream(stream);
        const unsigned int blocks = static_cast<unsigned int>((n_pixels + kThreadsPerBlock - 1) / kThreadsPerBlock);
        if (gt_is_u8) {
            if (accumulate)
                dispatch_solid_color_transmittance_penalty<true, true>(
                    gt_chw, alpha, support, grad_alpha, n_pixels, bg_r, bg_g, bg_b, weight, blocks, stream);
            else
                dispatch_solid_color_transmittance_penalty<true, false>(
                    gt_chw, alpha, support, grad_alpha, n_pixels, bg_r, bg_g, bg_b, weight, blocks, stream);
        } else {
            if (accumulate)
                dispatch_solid_color_transmittance_penalty<false, true>(
                    gt_chw, alpha, support, grad_alpha, n_pixels, bg_r, bg_g, bg_b, weight, blocks, stream);
            else
                dispatch_solid_color_transmittance_penalty<false, false>(
                    gt_chw, alpha, support, grad_alpha, n_pixels, bg_r, bg_g, bg_b, weight, blocks, stream);
        }
    }

} // namespace lfs::training::kernels
