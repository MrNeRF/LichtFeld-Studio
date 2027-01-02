/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/tsdf_camera_model.cuh"

#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training {

    struct DepthSeedCandidate {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float nx = 0.0f;
        float ny = 0.0f;
        float nz = 1.0f;
        float r = 0.5f;
        float g = 0.5f;
        float b = 0.5f;
        float residual = 0.0f;
        float depth_conf = 1.0f;
        float normal_conf = 1.0f;
        uint32_t valid_observers = 0;
    };

    enum class DepthSeedRayState : uint8_t {
        Unknown = 0,
        Finite = 1,
        Infinity = 2,
    };

    struct DepthSeedViewGpu {
        tsdf_cam::TsdfCameraModel cam{};
        const float* depth = nullptr;     // [H, W] float32 prior
        const float* normal = nullptr;    // [3, H, W] float32 OpenCV camera-space unit normals
        const float* rgb = nullptr;       // [3, H, W] float32 RGB in [0, 1]
        const float* mask = nullptr;      // [H, W] float32 in [0, 1] (nullptr => all valid)
        const uint8_t* ray_state = nullptr; // optional [H, W] DepthSeedRayState
        int width = 0;
        int height = 0;
        int anchor_model = 0;             // 0 = disparity, 1 = linear depth
        float anchor_scale = 0.0f;
        float anchor_shift = 0.0f;
        float anchor_floor = 0.0f;
        bool use_optical_axis_depth = false;
        bool quantized_depth = false;        // True for integer PNG depth maps normalized to [0, 1]
        bool normal_was_world_space = false; // If true, loader rotated via fixed cam.w2c (undo with cam.w2c on RS)
        bool has_aperture_guard = false;
        float aperture_cx_px = 0.0f;
        float aperture_cy_px = 0.0f;
        float aperture_r2_px = 0.0f;
        // Optional smooth cross-validated camera-space log-depth residual field (13-DOF degree-2 ray + log-depth).
        bool has_depth_cal = false;
        float depth_cal_beta[13] = {0.0f};
        float depth_cal_sigma_rel = 0.03f; // Measured per-camera held-out relative MAD (defaults to 0.03)
        float depth_cal_ref_length = 1.0f; // Scene-derived reference depth scale (similarity-invariant log-depth)
    };

    namespace depth_seed_kernels {

        // Compute exact (d1 + d2) / 2 nearest-neighbor spacing for `n_samples` uniformly strided
        // rows of `d_means` [n_points, 3] against all `n_points` finite points.
        bool launch_sfm_sample_spacing(
            const float* d_means,
            uint32_t n_points,
            uint32_t n_samples,
            float* d_out_spacings,
            cudaStream_t stream);

        // Materialize accepted seeds directly into flat Gaussian parameter buffers on GPU.
        // Outputs normalized wxyz shortest-arc quaternions (+Z -> normal), log scales,
        // logit opacity, and SH0 DC coefficients.
        bool launch_materialize_seeds(
            const DepthSeedCandidate* d_seeds,
            uint32_t n_seeds,
            float log_sigma_t,
            float log_sigma_n,
            float raw_opacity,
            float* d_means,
            float* d_sh0,
            float* d_scaling_raw,
            float* d_rotation_raw,
            float* d_opacity_raw,
            cudaStream_t stream);

    } // namespace depth_seed_kernels

} // namespace lfs::training
