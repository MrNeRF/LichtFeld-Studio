/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mask_preprocess.hpp"

#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "training/kernels/warp_reduce.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace lfs::training::kernels {

    using lfs::gpu_ops::MaskOpacityMode;
    using lfs::gpu_ops::MaskPhotoMode;
    namespace {

        constexpr int kBlock = 256;
        constexpr int kMaxReduceBlocks = 1024;

        [[nodiscard]] inline int num_blocks_1d(const int total) {
            return (total + kBlock - 1) / kBlock;
        }

        [[nodiscard]] inline int reduce_blocks(const int total) {
            return std::min(num_blocks_1d(total), kMaxReduceBlocks);
        }

        /// mask_as_float from trainer: UInt8/Bool → (v>0)?1:0; Float32 pass-through.
        template <typename MaskT>
        __device__ __forceinline__ float mask_as_float(const MaskT* mask, const int idx) {
            if constexpr (std::is_same_v<std::remove_cv_t<MaskT>, uint8_t>) {
                return mask[idx] != 0 ? 1.0f : 0.0f;
            } else {
                return mask[idx];
            }
        }

        template <typename MaskT>
        __device__ __forceinline__ float photo_weight(const MaskT value, const MaskPhotoMode mode) {
            if (mode == MaskPhotoMode::SegmentAndIgnore) {
                // Comparing authored bytes avoids an unnecessary conversion and
                // exactly matches the normalized domain at the band midpoints.
                if constexpr (std::is_same_v<MaskT, uint8_t>)
                    return value > 250 ? 1.0f : 0.0f;
                else
                    return value > kMaskKeepMin ? 1.0f : 0.0f;
            }
            // BinaryGt0 matches the reference weight composition:
            //   UInt8/Bool → (v != 0) as float; Float32 → pass-through.
            if constexpr (std::is_same_v<MaskT, uint8_t>) {
                return value != 0 ? 1.0f : 0.0f;
            } else {
                return value;
            }
        }

        /// Background weight for opacity penalty (pre-power).
        template <typename MaskT>
        __device__ __forceinline__ float opacity_bg(
            const MaskT* mask,
            const int idx,
            const MaskOpacityMode mode) {
            if (mode == MaskOpacityMode::SegmentAndIgnore) {
                if constexpr (std::is_same_v<std::remove_cv_t<MaskT>, uint8_t>) {
                    return mask[idx] >= 128 && mask[idx] <= 250 ? 1.0f : 0.0f;
                } else {
                    const float v = mask[idx];
                    return (v >= kMaskSegmentMin && v <= kMaskKeepMin) ? 1.0f : 0.0f;
                }
            }
            return 1.0f - mask_as_float(mask, idx);
        }

        template <typename MaskT>
        __global__ void fuse_photometric_mask_weight_kernel(
            const MaskT* __restrict__ mask,
            const float* __restrict__ roi_weight,
            float* __restrict__ out,
            const int n,
            const MaskPhotoMode mode,
            const bool aligned) {
            const int first = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) * kLanes;
            if (first >= n)
                return;
            const int count = min(n - first, kLanes);
            MaskT samples[kLanes];
            load_lanes(mask + first, count, aligned, samples);
            float weights[kLanes];
#pragma unroll
            for (int k = 0; k < kLanes; ++k)
                weights[k] = photo_weight(samples[k], mode);
            if (roi_weight != nullptr && !all_lanes_zero(weights)) {
                float roi[kLanes];
                load_lanes(roi_weight + first, count, aligned, roi);
#pragma unroll
                for (int k = 0; k < kLanes; ++k)
                    weights[k] *= roi[k];
            }
            store_lanes(out + first, count, aligned, weights);
        }

        template <typename MaskT>
        __global__ void zero_where_photometric_weight_is_zero_kernel(
            float* __restrict__ values,
            const MaskT* __restrict__ mask,
            const int n,
            const MaskPhotoMode mode,
            const bool aligned) {
            const int first = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) * kLanes;
            if (first >= n)
                return;
            const int count = min(n - first, kLanes);
            MaskT samples[kLanes];
            load_lanes(mask + first, count, aligned, samples);
            bool excluded[kLanes];
#pragma unroll
            for (int k = 0; k < kLanes; ++k)
                excluded[k] = photo_weight(samples[k], mode) <= 0.0f;
            if (excluded[0] && excluded[1] && excluded[2] && excluded[3]) {
                store_lanes(values + first, count, aligned, {0.0f, 0.0f, 0.0f, 0.0f});
                return;
            }
#pragma unroll
            for (int k = 0; k < kLanes; ++k)
                if (k < count && excluded[k])
                    values[first + k] = 0.0f;
        }

        template <typename MaskT>
        __global__ void fuse_mask_opacity_penalty_kernel(
            const float* __restrict__ alpha,
            const MaskT* __restrict__ mask,
            const float* __restrict__ roi_weight,
            float* __restrict__ grad_alpha,
            float* __restrict__ partial_sums,
            const int n,
            const float power,
            const float grad_scale,
            const MaskOpacityMode mode) {
            float local_sum = 0.0f;
            for (int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < n;
                 idx += blockDim.x * gridDim.x) {
                float bg = opacity_bg(mask, idx, mode);
                // pow(0, p)=0, pow(1,p)=1; soft masks use powf.
                float pen = (bg <= 0.0f) ? 0.0f : ((bg >= 1.0f && power > 0.0f) ? 1.0f : powf(bg, power));
                if (roi_weight != nullptr) {
                    pen *= roi_weight[idx];
                }
                grad_alpha[idx] = pen * grad_scale;
                local_sum += alpha[idx] * pen;
            }
            local_sum = lfs::core::warp_ops::block_reduce_sum(local_sum);
            if (threadIdx.x == 0) {
                partial_sums[blockIdx.x] = local_sum;
            }
        }

        __global__ void final_mean_scale_reduce_kernel(
            const float* __restrict__ partial_sums,
            float* __restrict__ loss_out,
            const int num_blocks,
            const float scale,
            const int n) {
            float sum = 0.0f;
            for (int i = static_cast<int>(threadIdx.x); i < num_blocks; i += blockDim.x) {
                sum += partial_sums[i];
            }
            sum = lfs::core::warp_ops::block_reduce_sum(sum);
            if (threadIdx.x == 0) {
                loss_out[0] = scale * (sum / static_cast<float>(n));
            }
        }

        template <typename MaskT>
        __global__ void fuse_alpha_consistent_kernel(
            const float* __restrict__ alpha,
            const MaskT* __restrict__ mask,
            const float* __restrict__ roi_weight,
            float* __restrict__ grad_alpha,
            float* __restrict__ partial_sums,
            const int n,
            const float grad_scale) {
            float local_sum = 0.0f;
            for (int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < n;
                 idx += blockDim.x * gridDim.x) {
                const float mf = mask_as_float(mask, idx);
                const float diff = alpha[idx] - mf;
                // Match Tensor::sign: +1 / -1 / 0
                const float s = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
                const float abs_d = fabsf(diff);
                float roi = 1.0f;
                if (roi_weight != nullptr) {
                    roi = roi_weight[idx];
                }
                grad_alpha[idx] = s * roi * grad_scale;
                local_sum += abs_d * roi;
            }
            local_sum = lfs::core::warp_ops::block_reduce_sum(local_sum);
            if (threadIdx.x == 0) {
                partial_sums[blockIdx.x] = local_sum;
            }
        }

        template <typename MaskT>
        __device__ __forceinline__ bool is_user_mask_ignored(const MaskT value, const MaskPhotoMode mode) {
            if (mode == MaskPhotoMode::SegmentAndIgnore) {
                if constexpr (std::is_same_v<MaskT, uint8_t>)
                    return value < 128u;
                else
                    return !isfinite(value) || value < kMaskSegmentMin;
            }
            if constexpr (std::is_same_v<MaskT, uint8_t>)
                return value == 0u;
            else
                return !isfinite(value) || value < 0.5f;
        }

        template <typename MaskT>
        __global__ void erode_ignore_halo_h_kernel(
            const MaskT* __restrict__ mask,
            float* __restrict__ temp,
            const int H,
            const int W,
            const int radius,
            const MaskPhotoMode mode) {
            const int x = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            const int y = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
            if (x >= W || y >= H)
                return;
            const int row = y * W;
            const int x0 = max(0, x - radius);
            const int x1 = min(W - 1, x + radius);
            float keep = 1.0f;
            for (int sx = x0; sx <= x1; ++sx) {
                if (is_user_mask_ignored(mask[row + sx], mode)) {
                    keep = 0.0f;
                    break;
                }
            }
            temp[row + x] = keep;
        }

        __global__ void erode_ignore_halo_v_mul_kernel(
            const float* __restrict__ temp,
            const float* __restrict__ base_weight,
            float* __restrict__ out,
            const int H,
            const int W,
            const int radius) {
            const int x = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            const int y = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
            if (x >= W || y >= H)
                return;
            const int y0 = max(0, y - radius);
            const int y1 = min(H - 1, y + radius);
            float keep = 1.0f;
            for (int sy = y0; sy <= y1; ++sy) {
                if (temp[sy * W + x] <= 0.0f) {
                    keep = 0.0f;
                    break;
                }
            }
            const int idx = y * W + x;
            out[idx] = keep > 0.0f ? base_weight[idx] : 0.0f;
        }

        template <typename MaskT>
        void launch_erode_ignore_halo(
            const MaskT* mask,
            const float* base_weight,
            float* temp,
            float* out,
            const int H,
            const int W,
            const int radius,
            const MaskPhotoMode mode,
            cudaStream_t stream) {
            stream = resolve_stream(stream);
            if (H <= 0 || W <= 0 || radius <= 0)
                return;
            const dim3 block(16, 16);
            const dim3 grid(static_cast<unsigned int>((W + 15) / 16),
                            static_cast<unsigned int>((H + 15) / 16));
            erode_ignore_halo_h_kernel<MaskT><<<grid, block, 0, stream>>>(
                mask, temp, H, W, radius, mode);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.erode_normal_halo_h");
            erode_ignore_halo_v_mul_kernel<<<grid, block, 0, stream>>>(
                temp, base_weight, out, H, W, radius);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.erode_normal_halo_v");
        }

        template <typename MaskT>
        void launch_photo(
            const MaskT* mask,
            const float* roi,
            float* out,
            const int H,
            const int W,
            const MaskPhotoMode mode,
            cudaStream_t stream) {
            stream = resolve_stream(stream);
            const int n = H * W;
            if (n <= 0)
                return;
            fuse_photometric_mask_weight_kernel<MaskT><<<lane_blocks(n, kBlock), kBlock, 0, stream>>>(
                mask, roi, out, n, mode, lanes_aligned(mask, roi, out));
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.photo_weight");
        }

        template <typename MaskT>
        void launch_zero_excluded(
            float* values,
            const MaskT* mask,
            const int H,
            const int W,
            const MaskPhotoMode mode,
            cudaStream_t stream) {
            stream = resolve_stream(stream);
            const int n = H * W;
            if (n <= 0)
                return;
            zero_where_photometric_weight_is_zero_kernel<MaskT><<<lane_blocks(n, kBlock), kBlock, 0, stream>>>(
                values, mask, n, mode, lanes_aligned(values, mask));
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.zero_excluded");
        }

        template <typename MaskT>
        void launch_opacity(
            const float* alpha,
            const MaskT* mask,
            const float* roi,
            float* grad_alpha,
            float* reduce_temp,
            float* loss_out,
            const int H,
            const int W,
            const float power,
            const float scale,
            const MaskOpacityMode mode,
            cudaStream_t stream) {
            stream = resolve_stream(stream);
            const int n = H * W;
            if (n <= 0) {
                return;
            }
            if (scale == 0.0f) {
                // Still zero grads for a clean steady state.
                LFS_CUDA_CHECK(cudaMemsetAsync(grad_alpha, 0, static_cast<size_t>(n) * sizeof(float), stream));
                LFS_CUDA_CHECK(cudaMemsetAsync(loss_out, 0, sizeof(float), stream));
                return;
            }
            const int blocks = reduce_blocks(n);
            const float grad_scale = scale / static_cast<float>(n);
            fuse_mask_opacity_penalty_kernel<MaskT><<<blocks, kBlock, 0, stream>>>(
                alpha, mask, roi, grad_alpha, reduce_temp, n, power, grad_scale, mode);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.opacity_penalty");
            final_mean_scale_reduce_kernel<<<1, kBlock, 0, stream>>>(
                reduce_temp, loss_out, blocks, scale, n);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.opacity_reduce");
        }

        template <typename MaskT>
        void launch_alpha_cons(
            const float* alpha,
            const MaskT* mask,
            const float* roi,
            float* grad_alpha,
            float* reduce_temp,
            float* loss_out,
            const int H,
            const int W,
            const float weight,
            cudaStream_t stream) {
            stream = resolve_stream(stream);
            const int n = H * W;
            if (n <= 0)
                return;
            const int blocks = reduce_blocks(n);
            const float grad_scale = weight / static_cast<float>(n);
            fuse_alpha_consistent_kernel<MaskT><<<blocks, kBlock, 0, stream>>>(
                alpha, mask, roi, grad_alpha, reduce_temp, n, grad_scale);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.alpha_consistent");
            final_mean_scale_reduce_kernel<<<1, kBlock, 0, stream>>>(
                reduce_temp, loss_out, blocks, weight, n);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.alpha_reduce");
        }

        // Shadow crush thresholds: real dark surfaces in properly exposed frames (wrought iron,
        // bicycle tires) sit at >= 0.075 (19/255), whereas shadows crushed into the 8-bit black
        // floor sit at 0.008..0.045 (2..11/255).
        constexpr float kCensorLo0 = 6.0f / 255.0f;
        constexpr float kCensorLo1 = 14.0f / 255.0f;
        // Highlight clip thresholds: sensor-saturated white pixels (all 3 channels >= 246/255,
        // leaving saturated primaries like (255, 0, 0) untouched) carry zero reliable texture or
        // contrast for decoupled raw D-SSIM and gradient-residual losses.
        constexpr float kCensorHi0 = 246.0f / 255.0f;
        constexpr float kCensorHi1 = 252.0f / 255.0f;
        // Soft one-sided Tobit hinge weights: Adam is scale-invariant on uncontested pixels (so
        // uncontested white overcast skies and genuinely black interiors still converge cleanly),
        // while on contested indoor-outdoor boundaries well-exposed views (1.0x L1+SSIM+grad)
        // decisively outvote clipped views (~8:1) instead of painting two-sided black/white smoke.
        constexpr float kShadowHingeScale = 0.12f;
        constexpr float kHighlightHingeScale = 0.15f;

        __device__ __forceinline__ float smoothstep01(const float edge0, const float edge1, const float x) {
            const float t = fminf(1.0f, fmaxf(0.0f, (x - edge0) / (edge1 - edge0)));
            return t * t * (3.0f - 2.0f * t);
        }

        template <typename TargetT>
        __device__ __forceinline__ float gt_unit(const TargetT value) {
            if constexpr (std::is_same_v<TargetT, uint8_t>) {
                constexpr float kInv255 = 1.0f / 255.0f;
                return static_cast<float>(value) * kInv255;
            } else {
                return value;
            }
        }

        // One channel in this range proves the pixel is unclipped without reading the other two:
        // max(r,g,b) >= channel > kCensorLo1 and min(r,g,b) <= channel <= kCensorHi0. The lower
        // bound sits above kCensorLo1 so the shadow smoothstep saturates to exactly 1 there.
        constexpr float kUnclippedLo = 14.5f / 255.0f;
        __device__ __forceinline__ bool channel_rules_out_clipping(const float channel) {
            return channel >= kUnclippedLo && channel <= kCensorHi0;
        }

        __device__ __forceinline__ float load_base_weight(const float* base_f32, const uint8_t* base_u8, const int p) {
            if (base_f32 != nullptr) {
                return base_f32[p];
            }
            if (base_u8 != nullptr) {
                return base_u8[p] != 0 ? 1.0f : 0.0f;
            }
            return 1.0f;
        }

        template <typename TargetT>
        __global__ void apply_censored_clipping_weight_kernel(
            const float* __restrict__ base_f32,
            const uint8_t* __restrict__ base_u8,
            const TargetT* __restrict__ gt_rgb,
            float* __restrict__ out,
            const int n,
            const bool aligned) {
            const int first = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) * kLanes;
            if (first >= n)
                return;
            const int count = min(n - first, kLanes);
            float weights[kLanes] = {1.0f, 1.0f, 1.0f, 1.0f};
            if (base_f32 != nullptr) {
                load_lanes(base_f32 + first, count, aligned, weights);
            } else if (base_u8 != nullptr) {
                uint8_t base[kLanes];
                load_lanes(base_u8 + first, count, aligned, base);
#pragma unroll
                for (int k = 0; k < kLanes; ++k)
                    weights[k] = base[k] != 0 ? 1.0f : 0.0f;
            }
            if (all_lanes_zero(weights)) {
                store_lanes(out + first, count, aligned, weights);
                return;
            }

            TargetT r[kLanes];
            load_lanes(gt_rgb + first, count, aligned, r);
            bool unclipped = true;
#pragma unroll
            for (int k = 0; k < kLanes; ++k)
                unclipped &= k >= count || channel_rules_out_clipping(gt_unit(r[k]));
            if (!unclipped) {
                TargetT g[kLanes], b[kLanes];
                load_lanes(gt_rgb + n + first, count, aligned, g);
                load_lanes(gt_rgb + 2 * static_cast<size_t>(n) + first, count, aligned, b);
                // Censor both crushed shadows (c_max near 0) and sensor-clipped white highlights
                // (c_min near 1) from photometric L1/D-SSIM and raw gradient-residual supervision,
                // while keeping saturated colors (e.g. (1, 0, 0) where c_max=1, c_min=0) at full weight.
#pragma unroll
                for (int k = 0; k < kLanes; ++k) {
                    const float c_max = fmaxf(gt_unit(r[k]), fmaxf(gt_unit(g[k]), gt_unit(b[k])));
                    const float c_min = fminf(gt_unit(r[k]), fminf(gt_unit(g[k]), gt_unit(b[k])));
                    const float w_shadow = smoothstep01(kCensorLo0, kCensorLo1, c_max);
                    const float w_highlight = 1.0f - smoothstep01(kCensorHi0, kCensorHi1, c_min);
                    weights[k] = weights[k] * w_shadow * w_highlight;
                }
            }
            store_lanes(out + first, count, aligned, weights);
        }

        template <typename TargetT>
        __global__ void add_censored_clipping_hinge_kernel(
            FloatImageView corrected,
            const TargetT* __restrict__ gt_rgb,
            const float* __restrict__ base_f32,
            const uint8_t* __restrict__ base_u8,
            float* __restrict__ grad_corrected,
            float* __restrict__ partial_sums,
            const int n,
            const float grad_scale) {
            float local_sum = 0.0f;
            for (int p = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
                 p < n;
                 p += blockDim.x * gridDim.x) {
                const float m = load_base_weight(base_f32, base_u8, p);
                if (m <= 0.0f)
                    continue;
                const float r = gt_unit(gt_rgb[p]);
                if (channel_rules_out_clipping(r))
                    continue;
                const float g = gt_unit(gt_rgb[n + p]);
                const float b = gt_unit(gt_rgb[2 * n + p]);
                const float c_max = fmaxf(r, fmaxf(g, b));
                const float c_min = fminf(r, fminf(g, b));
                const float shadow_pen = 1.0f - smoothstep01(kCensorLo0, kCensorLo1, c_max);
                const float hi_pen = smoothstep01(kCensorHi0, kCensorHi1, c_min);
                if (shadow_pen > 0.0f) {
                    const float w = m * shadow_pen * kShadowHingeScale;
                    const float gt_arr[3] = {r, g, b};
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        const int idx = c * n + p;
                        const float yh = corrected.load(static_cast<size_t>(idx));
                        const float gt_c = gt_arr[c];
                        if (yh > gt_c) {
                            local_sum += w * (yh - gt_c);
                            grad_corrected[idx] += grad_scale * w;
                        }
                    }
                }
                if (hi_pen > 0.0f) {
                    const float w = m * hi_pen * kHighlightHingeScale;
                    const float gt_arr[3] = {r, g, b};
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        const int idx = c * n + p;
                        const float yh = corrected.load(static_cast<size_t>(idx));
                        const float gt_c = gt_arr[c];
                        if (yh < gt_c) {
                            local_sum += w * (gt_c - yh);
                            grad_corrected[idx] -= grad_scale * w;
                        }
                    }
                }
            }
            local_sum = lfs::core::warp_ops::block_reduce_sum(local_sum);
            if (threadIdx.x == 0) {
                partial_sums[blockIdx.x] = local_sum;
            }
        }

        template <typename TargetT>
        void launch_censored_weight(
            const float* base_f32,
            const uint8_t* base_u8,
            const TargetT* gt_rgb,
            float* out,
            const int H,
            const int W,
            cudaStream_t stream) {
            stream = resolve_stream(stream);
            const int n = H * W;
            if (n <= 0)
                return;
            apply_censored_clipping_weight_kernel<TargetT><<<lane_blocks(n, kBlock), kBlock, 0, stream>>>(
                base_f32, base_u8, gt_rgb, out, n,
                lanes_aligned(base_f32, base_u8, gt_rgb, gt_rgb + n, gt_rgb + 2 * static_cast<size_t>(n), out));
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.censored_weight");
        }

        template <typename TargetT>
        void launch_censored_hinge(
            FloatImageView corrected,
            const TargetT* gt_rgb,
            const float* base_f32,
            const uint8_t* base_u8,
            float* grad_corrected,
            float* reduce_temp,
            float* loss_out,
            const int H,
            const int W,
            const float weight,
            cudaStream_t stream) {
            stream = resolve_stream(stream);
            const int n = H * W;
            if (n <= 0 || weight <= 0.0f) {
                LFS_CUDA_CHECK(cudaMemsetAsync(loss_out, 0, sizeof(float), stream));
                return;
            }
            const int blocks = reduce_blocks(n);
            const int total_values = 3 * n;
            const float grad_scale = weight / static_cast<float>(total_values);
            add_censored_clipping_hinge_kernel<TargetT><<<blocks, kBlock, 0, stream>>>(
                corrected, gt_rgb, base_f32, base_u8, grad_corrected, reduce_temp, n, grad_scale);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.censored_hinge");
            final_mean_scale_reduce_kernel<<<1, kBlock, 0, stream>>>(
                reduce_temp, loss_out, blocks, weight, total_values);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.censored_hinge_reduce");
        }

    } // namespace

    void launch_zero_where_photometric_weight_is_zero_u8(
        float* values,
        const uint8_t* mask,
        const int H,
        const int W,
        const MaskPhotoMode mode,
        cudaStream_t stream) {
        launch_zero_excluded(values, mask, H, W, mode, stream);
    }

    void launch_zero_where_photometric_weight_is_zero_f32(
        float* values,
        const float* mask,
        const int H,
        const int W,
        const MaskPhotoMode mode,
        cudaStream_t stream) {
        launch_zero_excluded(values, mask, H, W, mode, stream);
    }

    void launch_fuse_photometric_mask_weight_u8(
        const uint8_t* mask,
        const float* roi_weight,
        float* out,
        const int H,
        const int W,
        const MaskPhotoMode mode,
        cudaStream_t stream) {
        launch_photo(mask, roi_weight, out, H, W, mode, stream);
    }

    void launch_fuse_photometric_mask_weight_f32(
        const float* mask,
        const float* roi_weight,
        float* out,
        const int H,
        const int W,
        const MaskPhotoMode mode,
        cudaStream_t stream) {
        launch_photo(mask, roi_weight, out, H, W, mode, stream);
    }

    void launch_erode_normal_ignore_halo_u8(
        const uint8_t* mask,
        const float* base_weight,
        float* temp,
        float* out,
        const int H,
        const int W,
        const int radius,
        const MaskPhotoMode mode,
        cudaStream_t stream) {
        launch_erode_ignore_halo(mask, base_weight, temp, out, H, W, radius, mode, stream);
    }

    void launch_erode_normal_ignore_halo_f32(
        const float* mask,
        const float* base_weight,
        float* temp,
        float* out,
        const int H,
        const int W,
        const int radius,
        const MaskPhotoMode mode,
        cudaStream_t stream) {
        launch_erode_ignore_halo(mask, base_weight, temp, out, H, W, radius, mode, stream);
    }

    void launch_fuse_mask_opacity_penalty_u8(
        const float* alpha,
        const uint8_t* mask,
        const float* roi_weight,
        float* grad_alpha,
        float* reduce_temp,
        float* loss_out,
        const int H,
        const int W,
        const float power,
        const float scale,
        const MaskOpacityMode mode,
        cudaStream_t stream) {
        launch_opacity(alpha, mask, roi_weight, grad_alpha, reduce_temp, loss_out,
                       H, W, power, scale, mode, stream);
    }

    void launch_fuse_mask_opacity_penalty_f32(
        const float* alpha,
        const float* mask,
        const float* roi_weight,
        float* grad_alpha,
        float* reduce_temp,
        float* loss_out,
        const int H,
        const int W,
        const float power,
        const float scale,
        const MaskOpacityMode mode,
        cudaStream_t stream) {
        launch_opacity(alpha, mask, roi_weight, grad_alpha, reduce_temp, loss_out,
                       H, W, power, scale, mode, stream);
    }

    void launch_fuse_alpha_consistent_u8(
        const float* alpha,
        const uint8_t* mask,
        const float* roi_weight,
        float* grad_alpha,
        float* reduce_temp,
        float* loss_out,
        const int H,
        const int W,
        const float weight,
        cudaStream_t stream) {
        launch_alpha_cons(alpha, mask, roi_weight, grad_alpha, reduce_temp, loss_out,
                          H, W, weight, stream);
    }

    void launch_fuse_alpha_consistent_f32(
        const float* alpha,
        const float* mask,
        const float* roi_weight,
        float* grad_alpha,
        float* reduce_temp,
        float* loss_out,
        const int H,
        const int W,
        const float weight,
        cudaStream_t stream) {
        launch_alpha_cons(alpha, mask, roi_weight, grad_alpha, reduce_temp, loss_out,
                          H, W, weight, stream);
    }

    void launch_apply_censored_clipping_weight_f32(
        const float* base_f32,
        const uint8_t* base_u8,
        const float* gt_rgb,
        float* out,
        const int H,
        const int W,
        cudaStream_t stream) {
        launch_censored_weight(base_f32, base_u8, gt_rgb, out, H, W, stream);
    }

    void launch_apply_censored_clipping_weight_u8(
        const float* base_f32,
        const uint8_t* base_u8,
        const uint8_t* gt_rgb,
        float* out,
        const int H,
        const int W,
        cudaStream_t stream) {
        launch_censored_weight(base_f32, base_u8, gt_rgb, out, H, W, stream);
    }

    void launch_add_censored_clipping_hinge_f32(
        FloatImageView corrected,
        const float* gt_rgb,
        const float* base_f32,
        const uint8_t* base_u8,
        float* grad_corrected,
        float* reduce_temp,
        float* loss_out,
        const int H,
        const int W,
        const float weight,
        cudaStream_t stream) {
        launch_censored_hinge(corrected, gt_rgb, base_f32, base_u8, grad_corrected, reduce_temp, loss_out,
                              H, W, weight, stream);
    }

    void launch_add_censored_clipping_hinge_u8(
        FloatImageView corrected,
        const uint8_t* gt_rgb,
        const float* base_f32,
        const uint8_t* base_u8,
        float* grad_corrected,
        float* reduce_temp,
        float* loss_out,
        const int H,
        const int W,
        const float weight,
        cudaStream_t stream) {
        launch_censored_hinge(corrected, gt_rgb, base_f32, base_u8, grad_corrected, reduce_temp, loss_out,
                              H, W, weight, stream);
    }

} // namespace lfs::training::kernels
