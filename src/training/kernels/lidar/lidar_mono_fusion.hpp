/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include "training/kernels/depth_loss.hpp"

#include <cuda_runtime.h>
#include <utility>

namespace lfs::training {

    struct LidarMonoDepthFusionConfig {
        float mono_weight_scale = 0.20f;
        float edge_rel_thresh = 0.06f;
        int sky_erode_radius = 2;
        int mask_erode_radius = 16;
        float min_depth_m = 0.30f;
        float max_depth_m = 150.0f;
        float far_taper_m = 35.0f;
        float min_anchor_corr = 0.85f;
        int min_anchor_inliers = 100;
    };

    struct LidarMonoNormalFusionConfig {
        float mono_weight_scale = 0.35f;
        float edge_rel_thresh = 0.08f;
        int mask_erode_radius = 16;
        float min_prior_norm = 0.5f;
        float min_alignment_cos = 0.50f;
    };

    // Fits a per-view robust RANSAC anchor mapping monocular depth `mono_depth`
    // directly into the metric radial meter space of `lidar_depth` using a fast
    // strided GPU sample gather (~2048 interior non-edge pixels).
    [[nodiscard]] kernels::DepthAnchor fit_lidar_mono_depth_anchor(
        const core::Tensor& lidar_depth,
        const core::Tensor& mono_depth,
        const LidarMonoDepthFusionConfig& cfg = {},
        cudaStream_t stream = nullptr,
        const float* base_weight = nullptr);

    // Checks directional alignment between GPU-projected LiDAR normals and decoded
    // camera-space monocular normals on overlapping valid pixels. Returns
    // {mean_cosine, overlap_sample_count}.
    [[nodiscard]] std::pair<float, int> measure_lidar_mono_normal_alignment(
        const core::Tensor& lidar_normal,
        const core::Tensor& mono_normal,
        float min_prior_norm = 0.5f,
        cudaStream_t stream = nullptr,
        const float* base_weight = nullptr);

    // Produces a fused metric depth map [H, W] and per-pixel weight [H, W]:
    // - Where `lidar_depth > 0`: keeps exact LiDAR metric depth at weight `base_weight * 1.0`.
    // - Where `lidar_depth <= 0` (LiDAR blind spots): fills interior non-sky, non-edge pixels
    //   using `anchor(mono_depth)` at distance-tapered weight `base_weight * mono_weight_scale`.
    void fuse_lidar_mono_depth(
        const core::Tensor& lidar_depth,
        const core::Tensor& mono_depth,
        const float* base_weight,
        const kernels::DepthAnchor& anchor,
        core::Tensor& fused_depth_out,
        core::Tensor& fused_weight_out,
        const LidarMonoDepthFusionConfig& cfg = {},
        cudaStream_t stream = nullptr);

    // Produces a fused camera-space normal map [3, H, W] and per-pixel confidence [H, W]:
    // - Where `||lidar_normal|| >= min_prior_norm`: keeps exact LiDAR normal at
    //   `lidar_normal_conf` (or 1.0 when null).
    // - Elsewhere: fills non-edge, non-sky pixels with unit `mono_normal` at `mono_weight_scale`.
    // Masked pixels (`base_weight <= 0`) always receive 0.
    void fuse_lidar_mono_normals(
        const core::Tensor& lidar_normal,
        const core::Tensor& mono_normal,
        const core::Tensor& mono_depth,
        const float* base_weight,
        core::Tensor& fused_normal_out,
        core::Tensor& fused_weight_out,
        const LidarMonoNormalFusionConfig& cfg = {},
        cudaStream_t stream = nullptr,
        const float* lidar_normal_conf = nullptr);

    // Tightens `fg_bwd_mask_inout` [H, W] UInt8 (0 = open sky for skysphere backward,
    // 255 = foreground) by marking interior non-sky pixels where every pixel in a
    // `(2*erode_radius+1)` window has valid `mono_depth > 0` as foreground (255).
    // Never modifies forward sealing masks so rooflines/branches never pick up halos.
    void refine_sky_bwd_mask_with_mono_depth(
        const core::Tensor& mono_depth,
        core::Tensor& fg_bwd_mask_inout,
        int erode_radius = 2,
        cudaStream_t stream = nullptr);

} // namespace lfs::training
