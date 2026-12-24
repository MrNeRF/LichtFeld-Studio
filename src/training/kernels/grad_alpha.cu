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

        [[nodiscard]] inline unsigned int num_blocks_1d(const size_t total) {
            return static_cast<unsigned int>((total + kThreadsPerBlock - 1u) / kThreadsPerBlock);
        }

        [[nodiscard]] inline bool is_aligned_16(const void* ptr) noexcept {
            return (reinterpret_cast<uintptr_t>(ptr) & uintptr_t{15u}) == 0u;
        }

        template <bool kUseImage, bool kSubtract>
        __global__ __launch_bounds__(kThreadsPerBlock, 4) void fused_background_compose_kernel(
            const float* __restrict__ image,
            const float* __restrict__ alpha,
            const float* __restrict__ background,
            float* __restrict__ output,
            const size_t HW) {
            const size_t idx =
                static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
            if (idx >= HW)
                return;

            const float alpha_complement = 1.0f - alpha[idx];
            const float sign = kSubtract ? -1.0f : 1.0f;
            const float factor = sign * alpha_complement;

            if constexpr (kUseImage) {
                output[0 * HW + idx] = image[0 * HW + idx] + factor * background[0 * HW + idx];
                output[1 * HW + idx] = image[1 * HW + idx] + factor * background[1 * HW + idx];
                output[2 * HW + idx] = image[2 * HW + idx] + factor * background[2 * HW + idx];
            } else {
                const float bg0 = __ldg(background + 0);
                const float bg1 = __ldg(background + 1);
                const float bg2 = __ldg(background + 2);
                output[0 * HW + idx] = image[0 * HW + idx] + factor * bg0;
                output[1 * HW + idx] = image[1 * HW + idx] + factor * bg1;
                output[2 * HW + idx] = image[2 * HW + idx] + factor * bg2;
            }
        }

        template <bool kUseImage, bool kSubtract>
        __global__ __launch_bounds__(kThreadsPerBlock, 4) void fused_background_compose_vec4_kernel(
            const float* __restrict__ image,
            const float* __restrict__ alpha,
            const float* __restrict__ background,
            float* __restrict__ output,
            const size_t HW4) {
            const size_t idx =
                static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
            if (idx >= HW4)
                return;

            const float4 a4 = reinterpret_cast<const float4*>(alpha)[idx];
            const float sign = kSubtract ? -1.0f : 1.0f;
            const float f0 = sign * (1.0f - a4.x);
            const float f1 = sign * (1.0f - a4.y);
            const float f2 = sign * (1.0f - a4.z);
            const float f3 = sign * (1.0f - a4.w);

            const auto* const img4 = reinterpret_cast<const float4*>(image);
            auto* const out4 = reinterpret_cast<float4*>(output);

            if constexpr (kUseImage) {
                const auto* const bg4 = reinterpret_cast<const float4*>(background);
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const size_t off = static_cast<size_t>(c) * HW4 + idx;
                    const float4 im = img4[off];
                    const float4 bg = bg4[off];
                    out4[off] = make_float4(
                        im.x + f0 * bg.x, im.y + f1 * bg.y, im.z + f2 * bg.z, im.w + f3 * bg.w);
                }
            } else {
                const float bg[3] = {__ldg(background + 0), __ldg(background + 1), __ldg(background + 2)};
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const size_t off = static_cast<size_t>(c) * HW4 + idx;
                    const float4 im = img4[off];
                    const float b = bg[c];
                    out4[off] = make_float4(
                        im.x + f0 * b, im.y + f1 * b, im.z + f2 * b, im.w + f3 * b);
                }
            }
        }

#define LFS_DEFINE_BG_COMPOSE_LAUNCHER(NAME, USE_IMG, SUBTRACT, TAG)                              \
    void NAME(const float* image, const float* alpha, const float* background, float* output,     \
              const int H, const int W, cudaStream_t stream) {                                    \
        if (H <= 0 || W <= 0)                                                                     \
            return;                                                                               \
        stream = resolve_stream(stream);                                                          \
        const size_t HW = static_cast<size_t>(H) * static_cast<size_t>(W);                        \
        const bool can_vec4 = (HW % 4u == 0u) &&                                                  \
                              is_aligned_16(image) && is_aligned_16(alpha) &&                     \
                              is_aligned_16(output) && (!(USE_IMG) || is_aligned_16(background)); \
        if (can_vec4) {                                                                           \
            const size_t HW4 = HW / 4u;                                                           \
            fused_background_compose_vec4_kernel<USE_IMG, SUBTRACT>                               \
                <<<num_blocks_1d(HW4), kThreadsPerBlock, 0, stream>>>(                            \
                    image, alpha, background, output, HW4);                                       \
            LFS_CUDA_LAUNCH_CHECK(stream, TAG);                                                   \
        } else {                                                                                  \
            fused_background_compose_kernel<USE_IMG, SUBTRACT>                                    \
                <<<num_blocks_1d(HW), kThreadsPerBlock, 0, stream>>>(                             \
                    image, alpha, background, output, HW);                                        \
            LFS_CUDA_LAUNCH_CHECK(stream, TAG);                                                   \
        }                                                                                         \
    }

        LFS_DEFINE_BG_COMPOSE_LAUNCHER(dispatch_bg_blend, false, false, "training.grad_alpha.bg_blend")
        LFS_DEFINE_BG_COMPOSE_LAUNCHER(dispatch_bg_blend_image, true, false, "training.grad_alpha.bg_blend_image")
        LFS_DEFINE_BG_COMPOSE_LAUNCHER(dispatch_bg_unblend, false, true, "training.grad_alpha.bg_unblend")
        LFS_DEFINE_BG_COMPOSE_LAUNCHER(dispatch_bg_unblend_image, true, true, "training.grad_alpha.bg_unblend_image")
#undef LFS_DEFINE_BG_COMPOSE_LAUNCHER

        __global__ __launch_bounds__(kThreadsPerBlock, 4) void fused_grad_alpha_chw_vec4_kernel(
            const float* __restrict__ grad_image,
            const float* __restrict__ bg_color,
            float* __restrict__ grad_alpha,
            const size_t HW4) {
            const size_t idx =
                static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
            if (idx >= HW4)
                return;
            const auto* const g4 = reinterpret_cast<const float4*>(grad_image);
            const float4 r = g4[0 * HW4 + idx];
            const float4 g = g4[1 * HW4 + idx];
            const float4 b = g4[2 * HW4 + idx];
            const float b0 = __ldg(bg_color + 0);
            const float b1 = __ldg(bg_color + 1);
            const float b2 = __ldg(bg_color + 2);
            reinterpret_cast<float4*>(grad_alpha)[idx] = make_float4(
                -(r.x * b0 + g.x * b1 + b.x * b2),
                -(r.y * b0 + g.y * b1 + b.y * b2),
                -(r.z * b0 + g.z * b1 + b.z * b2),
                -(r.w * b0 + g.w * b1 + b.w * b2));
        }

        __global__ __launch_bounds__(kThreadsPerBlock, 4) void fused_grad_alpha_with_image_vec4_kernel(
            const float* __restrict__ grad_image,
            const float* __restrict__ bg_image,
            float* __restrict__ grad_alpha,
            const size_t HW4) {
            const size_t idx =
                static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
            if (idx >= HW4)
                return;
            const auto* const g4 = reinterpret_cast<const float4*>(grad_image);
            const auto* const b4 = reinterpret_cast<const float4*>(bg_image);
            const float4 gr = g4[0 * HW4 + idx];
            const float4 gg = g4[1 * HW4 + idx];
            const float4 gb = g4[2 * HW4 + idx];
            const float4 br = b4[0 * HW4 + idx];
            const float4 bg = b4[1 * HW4 + idx];
            const float4 bb = b4[2 * HW4 + idx];
            reinterpret_cast<float4*>(grad_alpha)[idx] = make_float4(
                -(gr.x * br.x + gg.x * bg.x + gb.x * bb.x),
                -(gr.y * br.y + gg.y * bg.y + gb.y * bb.y),
                -(gr.z * br.z + gg.z * bg.z + gb.z * bb.z),
                -(gr.w * br.w + gg.w * bg.w + gb.w * bb.w));
        }

        __global__ __launch_bounds__(kThreadsPerBlock, 4) void grad_accumulate_vec4_kernel(
            float* __restrict__ dst,
            const float* __restrict__ src,
            const int64_t n_vec4,
            const int64_t n_elements) {
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
            if (idx < n_vec4) {
                auto* const d4 = reinterpret_cast<float4*>(dst);
                const auto* const s4 = reinterpret_cast<const float4*>(src);
                const float4 dv = d4[idx];
                const float4 sv = s4[idx];
                d4[idx] = make_float4(dv.x + sv.x, dv.y + sv.y, dv.z + sv.z, dv.w + sv.w);
            } else if (idx == n_vec4) {
                for (int64_t tail = n_vec4 * 4; tail < n_elements; ++tail) {
                    dst[tail] += src[tail];
                }
            }
        }

        __global__ __launch_bounds__(kThreadsPerBlock, 4) void grad_norm_accumulate_vec4_kernel(
            float* __restrict__ densification_info,
            const float* __restrict__ grad_means,
            const int64_t n_vec4,
            const int64_t N) {
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
            if (idx < n_vec4) {
                const auto* const g4 = reinterpret_cast<const float4*>(grad_means);
                const float4 v0 = g4[3 * idx + 0];
                const float4 v1 = g4[3 * idx + 1];
                const float4 v2 = g4[3 * idx + 2];
                auto* const d4 = reinterpret_cast<float4*>(densification_info);
                float4 acc = d4[idx];
                acc.x += sqrtf(v0.x * v0.x + v0.y * v0.y + v0.z * v0.z);
                acc.y += sqrtf(v0.w * v0.w + v1.x * v1.x + v1.y * v1.y);
                acc.z += sqrtf(v1.z * v1.z + v1.w * v1.w + v2.x * v2.x);
                acc.w += sqrtf(v2.y * v2.y + v2.z * v2.z + v2.w * v2.w);
                d4[idx] = acc;
            } else if (idx == n_vec4) {
                for (int64_t i = n_vec4 * 4; i < N; ++i) {
                    const int64_t base = i * 3;
                    const float gx = grad_means[base + 0];
                    const float gy = grad_means[base + 1];
                    const float gz = grad_means[base + 2];
                    densification_info[i] += sqrtf(gx * gx + gy * gy + gz * gz);
                }
            }
        }

        __global__ __launch_bounds__(kThreadsPerBlock, 4) void solid_color_background_vec4_kernel(
            float* __restrict__ output,
            const size_t HW4,
            const float r,
            const float g,
            const float b) {
            const size_t idx =
                static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
            if (idx >= HW4)
                return;
            auto* const out4 = reinterpret_cast<float4*>(output);
            out4[0 * HW4 + idx] = make_float4(r, r, r, r);
            out4[1 * HW4 + idx] = make_float4(g, g, g, g);
            out4[2 * HW4 + idx] = make_float4(b, b, b, b);
        }
    } // namespace

    __global__ __launch_bounds__(kThreadsPerBlock, 4) void fused_grad_alpha_chw_kernel(
        const float* __restrict__ grad_image, // [3, H, W]
        const float* __restrict__ bg_color,   // [3]
        float* __restrict__ grad_alpha,       // [H, W]
        int H, int W) {
        const size_t idx =
            static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
        const size_t HW = static_cast<size_t>(H) * static_cast<size_t>(W);
        if (idx >= HW)
            return;

        const float b0 = __ldg(bg_color + 0);
        const float b1 = __ldg(bg_color + 1);
        const float b2 = __ldg(bg_color + 2);
        const float sum = grad_image[0 * HW + idx] * b0 +
                          grad_image[1 * HW + idx] * b1 +
                          grad_image[2 * HW + idx] * b2;
        grad_alpha[idx] = -sum;
    }

    __global__ __launch_bounds__(kThreadsPerBlock, 4) void fused_grad_alpha_hwc_kernel(
        const float* __restrict__ grad_image, // [H, W, 3]
        const float* __restrict__ bg_color,   // [3]
        float* __restrict__ grad_alpha,       // [H, W]
        int H, int W) {
        const size_t idx =
            static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
        const size_t total = static_cast<size_t>(H) * static_cast<size_t>(W);
        if (idx >= total)
            return;

        const size_t base = idx * 3u;
        const float r = grad_image[base + 0u];
        const float g = grad_image[base + 1u];
        const float b = grad_image[base + 2u];
        const float sum = r * __ldg(bg_color + 0) +
                          g * __ldg(bg_color + 1) +
                          b * __ldg(bg_color + 2);
        grad_alpha[idx] = -sum;
    }

    __global__ __launch_bounds__(kThreadsPerBlock, 4) void fused_grad_alpha_hwc_vectorized_kernel(
        const float* __restrict__ grad_image,    // [H, W, 3]
        const float3* __restrict__ bg_color_vec, // [1] as float3
        float* __restrict__ grad_alpha,          // [H, W]
        int H, int W) {
        const size_t idx =
            static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
        const size_t total = static_cast<size_t>(H) * static_cast<size_t>(W);
        if (idx >= total)
            return;

        const float3 grad_rgb = reinterpret_cast<const float3*>(grad_image)[idx];
        const float3 bg_rgb = bg_color_vec[0];
        const float sum = grad_rgb.x * bg_rgb.x + grad_rgb.y * bg_rgb.y + grad_rgb.z * bg_rgb.z;
        grad_alpha[idx] = -sum;
    }

    void launch_fused_grad_alpha(
        const float* grad_image,
        const float* bg_color,
        float* grad_alpha,
        int H, int W,
        bool is_chw_layout,
        cudaStream_t stream) {
        if (H <= 0 || W <= 0)
            return;
        stream = resolve_stream(stream);
        const size_t total = static_cast<size_t>(H) * static_cast<size_t>(W);

        if (is_chw_layout) {
            if ((total % 4u == 0u) && is_aligned_16(grad_image) && is_aligned_16(grad_alpha)) {
                const size_t HW4 = total / 4u;
                fused_grad_alpha_chw_vec4_kernel<<<num_blocks_1d(HW4), kThreadsPerBlock, 0, stream>>>(
                    grad_image, bg_color, grad_alpha, HW4);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.fused_chw");
            } else {
                fused_grad_alpha_chw_kernel<<<num_blocks_1d(total), kThreadsPerBlock, 0, stream>>>(
                    grad_image, bg_color, grad_alpha, H, W);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.fused_chw");
            }
        } else {
            const bool is_aligned = is_aligned_16(grad_image) && is_aligned_16(bg_color);
            if (is_aligned) {
                fused_grad_alpha_hwc_vectorized_kernel<<<num_blocks_1d(total), kThreadsPerBlock, 0, stream>>>(
                    grad_image,
                    reinterpret_cast<const float3*>(bg_color),
                    grad_alpha,
                    H, W);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.fused_hwc_vec");
            } else {
                fused_grad_alpha_hwc_kernel<<<num_blocks_1d(total), kThreadsPerBlock, 0, stream>>>(
                    grad_image, bg_color, grad_alpha, H, W);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.fused_hwc");
            }
        }
    }

    __global__ __launch_bounds__(kThreadsPerBlock, 4) void fused_grad_alpha_with_image_kernel(
        const float* __restrict__ grad_image,
        const float* __restrict__ bg_image,
        float* __restrict__ grad_alpha,
        int H, int W) {
        const size_t idx =
            static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
        const size_t HW = static_cast<size_t>(H) * static_cast<size_t>(W);
        if (idx >= HW)
            return;

        const float sum = grad_image[0 * HW + idx] * bg_image[0 * HW + idx] +
                          grad_image[1 * HW + idx] * bg_image[1 * HW + idx] +
                          grad_image[2 * HW + idx] * bg_image[2 * HW + idx];
        grad_alpha[idx] = -sum;
    }

    void launch_fused_grad_alpha_with_image(
        const float* grad_image,
        const float* bg_image,
        float* grad_alpha,
        int H, int W,
        cudaStream_t stream) {
        if (H <= 0 || W <= 0)
            return;
        stream = resolve_stream(stream);
        const size_t total = static_cast<size_t>(H) * static_cast<size_t>(W);
        if ((total % 4u == 0u) &&
            is_aligned_16(grad_image) && is_aligned_16(bg_image) && is_aligned_16(grad_alpha)) {
            const size_t HW4 = total / 4u;
            fused_grad_alpha_with_image_vec4_kernel<<<num_blocks_1d(HW4), kThreadsPerBlock, 0, stream>>>(
                grad_image, bg_image, grad_alpha, HW4);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.fused_with_image");
        } else {
            fused_grad_alpha_with_image_kernel<<<num_blocks_1d(total), kThreadsPerBlock, 0, stream>>>(
                grad_image, bg_image, grad_alpha, H, W);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.fused_with_image");
        }
    }

    void launch_fused_background_blend(
        const float* image,
        const float* alpha,
        const float* bg_color,
        float* output,
        int H, int W,
        cudaStream_t stream) {
        dispatch_bg_blend(image, alpha, bg_color, output, H, W, stream);
    }

    void launch_fused_background_blend_with_image(
        const float* image,
        const float* alpha,
        const float* bg_image,
        float* output,
        int H, int W,
        cudaStream_t stream) {
        dispatch_bg_blend_image(image, alpha, bg_image, output, H, W, stream);
    }

    void launch_fused_background_unblend(
        float* image,
        const float* alpha,
        const float* bg_color,
        int H, int W,
        cudaStream_t stream) {
        dispatch_bg_unblend(image, alpha, bg_color, image, H, W, stream);
    }

    void launch_fused_background_unblend_with_image(
        float* image,
        const float* alpha,
        const float* bg_image,
        int H, int W,
        cudaStream_t stream) {
        dispatch_bg_unblend_image(image, alpha, bg_image, image, H, W, stream);
    }

    // ==================== Gradient Accumulation ====================
    __global__ __launch_bounds__(kThreadsPerBlock, 4) void grad_accumulate_kernel(
        float* __restrict__ dst,
        const float* __restrict__ src,
        int64_t n_elements) {
        const int64_t idx =
            static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
        if (idx >= n_elements)
            return;

        dst[idx] += src[idx];
    }

    void launch_grad_accumulate(
        float* dst,
        const float* src,
        int64_t n_elements,
        cudaStream_t stream) {
        if (n_elements <= 0)
            return;
        stream = resolve_stream(stream);
        if (is_aligned_16(dst) && is_aligned_16(src) && n_elements >= 4) {
            const int64_t n_vec4 = n_elements / 4;
            const size_t threads_needed = static_cast<size_t>(n_vec4 + ((n_elements & 3) ? 1 : 0));
            grad_accumulate_vec4_kernel<<<num_blocks_1d(threads_needed), kThreadsPerBlock, 0, stream>>>(
                dst, src, n_vec4, n_elements);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.grad_accumulate");
        } else {
            grad_accumulate_kernel<<<num_blocks_1d(static_cast<size_t>(n_elements)), kThreadsPerBlock, 0, stream>>>(
                dst, src, n_elements);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.grad_accumulate");
        }
    }

    // ==================== Gradient Norm Accumulate ====================
    __global__ __launch_bounds__(kThreadsPerBlock, 4) void grad_norm_accumulate_kernel(
        float* __restrict__ densification_info, // [N]
        const float* __restrict__ grad_means,   // [N, 3]
        int64_t N) {
        const int64_t idx =
            static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
        if (idx >= N)
            return;

        const int64_t base = idx * 3;
        const float gx = grad_means[base + 0];
        const float gy = grad_means[base + 1];
        const float gz = grad_means[base + 2];
        densification_info[idx] += sqrtf(gx * gx + gy * gy + gz * gz);
    }

    void launch_grad_norm_accumulate(
        float* densification_info,
        const float* grad_means,
        int64_t N,
        cudaStream_t stream) {
        if (N <= 0)
            return;
        stream = resolve_stream(stream);
        if (is_aligned_16(densification_info) && is_aligned_16(grad_means) && N >= 4) {
            const int64_t n_vec4 = N / 4;
            const size_t threads_needed = static_cast<size_t>(n_vec4 + ((N & 3) ? 1 : 0));
            grad_norm_accumulate_vec4_kernel<<<num_blocks_1d(threads_needed), kThreadsPerBlock, 0, stream>>>(
                densification_info, grad_means, n_vec4, N);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.grad_norm_accumulate");
        } else {
            grad_norm_accumulate_kernel<<<num_blocks_1d(static_cast<size_t>(N)), kThreadsPerBlock, 0, stream>>>(
                densification_info, grad_means, N);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.grad_norm_accumulate");
        }
    }

    // ==================== Bilinear Resize for CHW Tensors ====================
    template <int kStaticC>
    __global__ __launch_bounds__(kThreadsPerBlock, 4) void bilinear_resize_chw_kernel(
        const float* __restrict__ src, // [C, src_H, src_W]
        float* __restrict__ dst,       // [C, dst_H, dst_W]
        const int C,
        const int src_H, const int src_W,
        const int dst_H, const int dst_W,
        const float scale_y, const float scale_x) {
        const size_t idx =
            static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
        const size_t dst_HW = static_cast<size_t>(dst_H) * static_cast<size_t>(dst_W);
        if (idx >= dst_HW)
            return;

        const int dst_y = static_cast<int>(idx / static_cast<size_t>(dst_W));
        const int dst_x = static_cast<int>(idx - static_cast<size_t>(dst_y) * static_cast<size_t>(dst_W));

        float src_y = (static_cast<float>(dst_y) + 0.5f) * scale_y - 0.5f;
        float src_x = (static_cast<float>(dst_x) + 0.5f) * scale_x - 0.5f;

        src_y = fmaxf(0.0f, fminf(src_y, static_cast<float>(src_H - 1)));
        src_x = fmaxf(0.0f, fminf(src_x, static_cast<float>(src_W - 1)));

        const int y0 = static_cast<int>(src_y);
        const int x0 = static_cast<int>(src_x);
        const int y1 = min(y0 + 1, src_H - 1);
        const int x1 = min(x0 + 1, src_W - 1);

        const float wy = src_y - static_cast<float>(y0);
        const float wx = src_x - static_cast<float>(x0);

        const float w00 = (1.0f - wy) * (1.0f - wx);
        const float w01 = (1.0f - wy) * wx;
        const float w10 = wy * (1.0f - wx);
        const float w11 = wy * wx;

        const size_t src_HW = static_cast<size_t>(src_H) * static_cast<size_t>(src_W);
        const size_t o00 = static_cast<size_t>(y0) * src_W + x0;
        const size_t o01 = static_cast<size_t>(y0) * src_W + x1;
        const size_t o10 = static_cast<size_t>(y1) * src_W + x0;
        const size_t o11 = static_cast<size_t>(y1) * src_W + x1;

        const int channels = (kStaticC > 0) ? kStaticC : C;
#pragma unroll
        for (int c = 0; c < channels; ++c) {
            const float* const src_c = src + static_cast<size_t>(c) * src_HW;
            dst[static_cast<size_t>(c) * dst_HW + idx] =
                w00 * __ldg(src_c + o00) +
                w01 * __ldg(src_c + o01) +
                w10 * __ldg(src_c + o10) +
                w11 * __ldg(src_c + o11);
        }
    }

    void launch_bilinear_resize_chw(
        const float* src,
        float* dst,
        int C,
        int src_H, int src_W,
        int dst_H, int dst_W,
        cudaStream_t stream) {
        if (C <= 0 || src_H <= 0 || src_W <= 0 || dst_H <= 0 || dst_W <= 0)
            return;
        stream = resolve_stream(stream);
        const size_t total = static_cast<size_t>(dst_H) * static_cast<size_t>(dst_W);
        const float scale_y = static_cast<float>(src_H) / static_cast<float>(dst_H);
        const float scale_x = static_cast<float>(src_W) / static_cast<float>(dst_W);
        if (C == 3) {
            bilinear_resize_chw_kernel<3><<<num_blocks_1d(total), kThreadsPerBlock, 0, stream>>>(
                src, dst, 3, src_H, src_W, dst_H, dst_W, scale_y, scale_x);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.bilinear_resize_chw");
        } else {
            bilinear_resize_chw_kernel<0><<<num_blocks_1d(total), kThreadsPerBlock, 0, stream>>>(
                src, dst, C, src_H, src_W, dst_H, dst_W, scale_y, scale_x);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.bilinear_resize_chw");
        }
    }

    __device__ __forceinline__ uint32_t pcg_hash(uint32_t v) {
        uint32_t state = v * 747796405u + 2891336453u;
        uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
    }

    __device__ __forceinline__ float uint_to_float(uint32_t v) {
        return static_cast<float>(v) * (1.0f / 4294967296.0f);
    }

    __global__ __launch_bounds__(kThreadsPerBlock, 4) void random_background_kernel(
        float* __restrict__ output,
        const size_t HW,
        const uint32_t seed) {
        const size_t idx =
            static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
        if (idx >= HW)
            return;

        const uint32_t base = seed ^ static_cast<uint32_t>(idx);
        output[idx] = uint_to_float(pcg_hash(base));
        output[HW + idx] = uint_to_float(pcg_hash(base + 0x9E3779B9u));
        output[2u * HW + idx] = uint_to_float(pcg_hash(base + 0x6C8E9CF9u));
    }

    void launch_random_background(
        float* output,
        const int H, const int W,
        const uint64_t seed,
        cudaStream_t stream) {
        if (H <= 0 || W <= 0)
            return;
        stream = resolve_stream(stream);
        const size_t HW = static_cast<size_t>(H) * static_cast<size_t>(W);
        random_background_kernel<<<num_blocks_1d(HW), kThreadsPerBlock, 0, stream>>>(
            output, HW, static_cast<uint32_t>(seed));
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.random_background");
    }

    __global__ __launch_bounds__(kThreadsPerBlock, 4) void solid_color_background_kernel(
        float* __restrict__ output,
        const size_t HW,
        const float r,
        const float g,
        const float b) {
        const size_t idx =
            static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
        if (idx >= HW)
            return;
        output[idx] = r;
        output[HW + idx] = g;
        output[2u * HW + idx] = b;
    }

    void launch_solid_color_background(
        float* output,
        const int H, const int W,
        const float r, const float g, const float b,
        cudaStream_t stream) {
        if (H <= 0 || W <= 0)
            return;
        stream = resolve_stream(stream);
        const size_t HW = static_cast<size_t>(H) * static_cast<size_t>(W);
        if ((HW % 4u == 0u) && is_aligned_16(output)) {
            const size_t HW4 = HW / 4u;
            solid_color_background_vec4_kernel<<<num_blocks_1d(HW4), kThreadsPerBlock, 0, stream>>>(
                output, HW4, r, g, b);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.solid_color_background");
        } else {
            solid_color_background_kernel<<<num_blocks_1d(HW), kThreadsPerBlock, 0, stream>>>(
                output, HW, r, g, b);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.solid_color_background");
        }
    }

    template <bool GtU8, bool Accumulate>
    __global__ __launch_bounds__(kThreadsPerBlock, 4) void solid_color_transmittance_penalty_kernel(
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
        const float a = alpha[idx];
        const float T = 1.0f - a;
        if (isfinite(a) && T > 0.05f) {
            const float sup = support ? support[idx] : 1.0f;
            if ((sup > 0.0f) && isfinite(sup)) {
                float gr = 0.0f, gg = 0.0f, gb = 0.0f;
                if constexpr (GtU8) {
                    const auto* p = static_cast<const uint8_t*>(gt_chw);
                    constexpr float kInv255 = 1.0f / 255.0f;
                    gr = static_cast<float>(p[idx]) * kInv255;
                    gg = static_cast<float>(p[n_pixels + idx]) * kInv255;
                    gb = static_cast<float>(p[2u * n_pixels + idx]) * kInv255;
                } else {
                    const auto* p = static_cast<const float*>(gt_chw);
                    gr = p[idx];
                    gg = p[n_pixels + idx];
                    gb = p[2u * n_pixels + idx];
                }
                const float dr = fabsf(gr - bg_r);
                const float dg = fabsf(gg - bg_g);
                const float db = fabsf(gb - bg_b);
                if ((dr < 0.14f) && (dg < 0.14f) && (db < 0.14f)) {
                    const float d = fmaxf(fmaxf(dr, dg), db);
                    const float ts = fminf(fmaxf((0.14f - d) * (1.0f / 0.06f), 0.0f), 1.0f);
                    const float s = ts * ts * (3.0f - 2.0f * ts);
                    const float u = fminf(fmaxf((T - 0.05f) * (1.0f / 0.15f), 0.0f), 1.0f);
                    const float g_t = u * u * (3.0f - 2.0f * u);
                    delta = -weight * sup * s * g_t;
                }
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
        const unsigned int blocks = num_blocks_1d(n_pixels);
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
