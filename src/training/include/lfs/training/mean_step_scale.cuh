/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// r_i = clamp(geomean(exp(scaling_raw)) / median, r_min, r_max); apply to the Adam
// step (not the raw grad). Null/inside-hull mask keeps r_i = 1.
namespace lfs::training {

    inline constexpr float kPerSplatMeanStepRatioMin = 1.0f;
    // Cap far-field per-splat mobility so isolated large-kNN peripheral points cannot teleport
    // dozens of meters per refine window into the scene or underground while distant background
    // ridges/skylines still retain 16x ordinary step mobility (alongside ray_depth_step).
    inline constexpr float kPerSplatMeanStepRatioMax = 16.0f;

#ifdef __CUDACC__
    __device__ __forceinline__ float per_splat_mean_step_ratio(
        const float s0,
        const float s1,
        const float s2,
        const float median_splat_extent) {
        if (!(median_splat_extent > 0.0f)) {
            return 1.0f;
        }
        const float s_i = expf((s0 + s1 + s2) * (1.0f / 3.0f));
        return fminf(fmaxf(s_i / median_splat_extent, kPerSplatMeanStepRatioMin), kPerSplatMeanStepRatioMax);
    }
#endif

} // namespace lfs::training
