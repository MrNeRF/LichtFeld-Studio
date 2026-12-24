/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    struct CoarseStage {
        int factor = 1;            // 1 (full), 2 (half), or 4 (quarter)
        float cap_fraction = 1.0f; // DashGaussian growth cap: 0.15 at d=4, 0.35 at d=2, 1.0 at d=1
        int width = 0;
        int height = 0;
    };

    [[nodiscard]] inline int coarse_curriculum_end_iter(const int total_iters) noexcept {
        if (total_iters <= 0)
            return 0;
        return static_cast<int>(std::lround(0.15 * static_cast<double>(total_iters)));
    }

    // Coarse-to-fine resolution curriculum schedule:
    // - When disabled or invalid dims: {1, 1.0f, full_w, full_h}.
    // - If max(full_w, full_h) >= 1600 and iter < round(0.06 * T): d = 4, cap = 0.15.
    // - Else if iter < round(0.15 * T): d = 2, cap = 0.35.
    // - Else: d = 1, cap = 1.0.
    [[nodiscard]] inline CoarseStage coarse_curriculum_stage(
        const int iter,
        const int total_iters,
        const int full_w,
        const int full_h,
        const bool enabled) noexcept {
        if (!enabled || total_iters <= 0 || full_w <= 0 || full_h <= 0) {
            return CoarseStage{1, 1.0f, full_w, full_h};
        }
        const int quarter_end = static_cast<int>(std::lround(0.06 * static_cast<double>(total_iters)));
        const int half_end = coarse_curriculum_end_iter(total_iters);
        if (std::max(full_w, full_h) >= 1600 && iter < quarter_end && full_w >= 4 && full_h >= 4) {
            return CoarseStage{4, 0.15f, std::max(1, full_w / 4), std::max(1, full_h / 4)};
        }
        if (iter < half_end && full_w >= 2 && full_h >= 2) {
            return CoarseStage{2, 0.35f, std::max(1, full_w / 2), std::max(1, full_h / 2)};
        }
        return CoarseStage{1, 1.0f, full_w, full_h};
    }

    // Exact box/area downsampling launchers (fast 2x2 and 4x4 paths for exact multiples,
    // exact INTER_AREA fractional-overlap box average for odd dimensions).
    void launch_coarse_downsample_chw_f32(
        const float* d_src_chw,
        float* d_dst_chw,
        int channels,
        int src_h,
        int src_w,
        int dst_h,
        int dst_w,
        bool renormalize_normals = false,
        cudaStream_t stream = nullptr);

    void launch_coarse_downsample_chw_u8(
        const uint8_t* d_src_chw,
        uint8_t* d_dst_chw,
        int channels,
        int src_h,
        int src_w,
        int dst_h,
        int dst_w,
        cudaStream_t stream = nullptr);

    // Averages only finite positive depth pixels (d > 0) within each output footprint;
    // outputs 0 when no valid depth falls inside the footprint.
    void launch_coarse_downsample_hw_depth_f32(
        const float* d_src_hw,
        float* d_dst_hw,
        int src_h,
        int src_w,
        int dst_h,
        int dst_w,
        cudaStream_t stream = nullptr);

    void launch_coarse_downsample_hw_bool(
        const uint8_t* d_src_hw,
        uint8_t* d_dst_hw,
        int src_h,
        int src_w,
        int dst_h,
        int dst_w,
        cudaStream_t stream = nullptr);

    // Single-frame transient GPU Tensor wrappers (0 persistent VRAM, < 4 MB transient scratch).
    // Supports [C,H,W] and [1,C,H,W] (Float32 or UInt8) for images; returns src unchanged if already (dst_h, dst_w).
    [[nodiscard]] lfs::core::Tensor coarse_downsample_image(
        const lfs::core::Tensor& src,
        int dst_h,
        int dst_w,
        cudaStream_t stream = nullptr);

    // Supports [H,W], [1,H,W], [1,1,H,W] (Float32, UInt8, or Bool).
    [[nodiscard]] lfs::core::Tensor coarse_downsample_mask(
        const lfs::core::Tensor& src,
        int dst_h,
        int dst_w,
        cudaStream_t stream = nullptr);

    // Supports [H,W], [1,H,W], [1,1,H,W] (Float32); ignores non-positive/non-finite depth holes.
    [[nodiscard]] lfs::core::Tensor coarse_downsample_depth(
        const lfs::core::Tensor& src,
        int dst_h,
        int dst_w,
        cudaStream_t stream = nullptr);

    // Supports [3,H,W] and [1,3,H,W] (Float32); renormalizes non-zero normal vectors to unit length.
    [[nodiscard]] lfs::core::Tensor coarse_downsample_normals(
        const lfs::core::Tensor& src,
        int dst_h,
        int dst_w,
        cudaStream_t stream = nullptr);

} // namespace lfs::training::kernels
