/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    // Final/diagnostic slots at the front of the partials buffer. kSlotCount
    // must stay even: the double-precision block partials start right after
    // the float slots and need 8-byte alignment.
    namespace normal_consistency_slots {
        constexpr int kValid = 0;
        constexpr int kSumAlpha = 1;
        constexpr int kCount = 2;
        constexpr int kMeanCos = 3;
        constexpr int kInvNorm = 4;
        constexpr int kSlotCount = 6;
    } // namespace normal_consistency_slots

    // A pixel participates only when the surface is solid and locally smooth:
    // expected depth is meaningless at low alpha, and tangents straddling a
    // depth discontinuity produce garbage normals that would dominate the loss.
    constexpr float kNormalConsistencyMinAlpha = 0.5f;
    constexpr float kNormalConsistencyMaxRelDepthJump = 0.05f;
    constexpr float kNormalConsistencyMinValidCount = 64.0f;
    constexpr float kNormalConsistencyMinValidWeight = 16.0f;

    [[nodiscard]] size_t normal_consistency_partial_count(size_t num_pixels);

    // Depth-normal consistency: alpha-weighted cosine between the rendered
    // normal map and the normal derived from the rendered expected depth
    // (E = accum/alpha, unprojected through the intrinsics, central-difference
    // cross product, oriented toward the camera with a detached sign):
    //   Standard (robust_surface=false, depth_grad_scale=1.0): analytical gradient
    //   of L = weight * sum(sg(alpha) * (1 - cos(n_render, n_depth))) / max(sum(sg(alpha)), 1)
    //   (per-pixel alpha weight and denominator are detached, matching the autograd test contract).
    //   Robust surrogate mode (robust_surface=true): attaches detached geometry weights
    //   w_geom = planarity_w * cos^2(incidence) * (1 - min(r_max / depth_ref, 1)^2)^2
    //   normalized by pre-weight sum(alpha) (continuous across depth_ref; zero gradient
    //   for r_max >= depth_ref) and optionally scales depth/alpha gradients by
    //   depth_grad_scale while keeping rendered-normal gradients at 1.0.
    // Passing grad_depth_accum = nullptr and grad_alpha = nullptr runs pure
    // one-way stop-gradient orientation alignment: n_render -> sg(n_depth).
    // All non-null grad buffers must be pre-initialized (zeroed or holding other
    // loss gradients); this kernel accumulates into them.
    void launch_normal_consistency_loss(
        const float* rendered_normal,      // [3*H*W] CHW accumulated normals
        const float* rendered_depth_accum, // [H*W] accumulated depth
        const float* rendered_alpha,       // [H*W]
        float* grad_normal,                // [3*H*W] CHW, accumulated into
        float* grad_depth_accum,           // [H*W], accumulated into (optional: nullptr detaches depth)
        float* grad_alpha,                 // [H*W], accumulated into (optional: nullptr detaches alpha)
        float* loss_out,                   // [1], written
        float* partial_sums,               // [normal_consistency_partial_count(num_pixels)]
        int width,
        int height,
        float fx,
        float fy,
        float cx,
        float cy,
        float weight,
        cudaStream_t stream = nullptr,
        const float* pixel_weight = nullptr,
        const float* camera_rays = nullptr, // optional [H,W,3], Z or radial convention
        bool wrap_horizontal = false,
        int finite_diff_stride = 1,
        bool robust_surface_weighting = false,
        float depth_grad_scale = 1.0f,
        float depth_ref = 0.0f);

    // Prior-supervised depth normals: alpha-weighted cosine between the prior
    // normal map and the normal derived from rendered expected depth. Gradients
    // flow only through n_depth into grad_depth_accum / grad_alpha.
    // All grad buffers must be pre-initialized; this kernel accumulates.
    void launch_normal_prior_depth_loss(
        const float* prior_normal,         // [3*H*W] CHW prior normals
        const float* rendered_depth_accum, // [H*W] accumulated depth
        const float* rendered_alpha,       // [H*W]
        float* grad_depth_accum,           // [H*W], accumulated into
        float* grad_alpha,                 // [H*W], accumulated into
        float* loss_out,                   // [1], written
        float* partial_sums,               // [normal_consistency_partial_count(num_pixels)]
        int width,
        int height,
        float fx,
        float fy,
        float cx,
        float cy,
        float weight,
        cudaStream_t stream = nullptr,
        const float* pixel_weight = nullptr,
        const float* camera_rays = nullptr, // optional [H,W,3], Z or radial convention
        bool wrap_horizontal = false,
        const float* confidence = nullptr);

} // namespace lfs::training::kernels
