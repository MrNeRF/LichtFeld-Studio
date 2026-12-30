/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    struct CameraPoseAdamStep {
        int row = 0;
        int draw = 0;
        int first_draw = 0;
        int draw_count = 1;
        float lr_rotation = 0.0f;           // radians per step
        float lr_translation = 0.0f;        // scene units per step
        float lr_shared_rot = 0.0f;         // radians per step for shared inter-lens rotation residual rho (0 = frozen)
        float max_shared_rot = 0.00872665f; // 0.5 deg clamp on |rho|
        float lr_shared_trans = 0.0f;       // scene units per step for shared inter-lens translation delta_o (0 = frozen)
        float max_shared_trans = 0.015f;    // 15 mm clamp on |delta_o|
        float lr_sec_trans = 0.0f;          // scene units per step for bounded per-rig secondary translation slack
        float max_sec_trans = 0.006f;       // 6 mm clamp on |dt2_local|
        float sec_trans_spring = 0.005f;    // elastic L2 decay toward 0 on dt2_local
        float shared_spring = 0.0f;         // decoupled L2 decay of both shared calibration residuals
        float body_spring = 0.0f;           // optional proximal L2 decay toward initial rig body pose (0 = disabled)
        float max_body_rot = 0.0f;          // optional trust-region clamp on |body rot| in rad (0 = disabled)
        float max_body_trans = 0.0f;        // optional trust-region clamp on |body trans| in scene units (0 = disabled)
        bool has_opposing_z_bound = false;  // host-qualified back-to-back opposing rig constraint
        float shared_z_upper = 1e30f;       // group-wide upper bound on shared_trans.z (used when tree is null)
        float beta1 = 0.9f;
        float beta2 = 0.999f;
        float eps = 1e-8f;
    };

    // Refresh a coupled row from the current offsets without touching optimizer state.
    void launch_camera_pose_recompose(
        const float* w2c0, const float* offsets, const float* draw_to_owner,
        const float* lens_to_owner, const float* draw_offset, const uint8_t* draw_lens_slot,
        const float* shared_rho, const float* shared_trans, const float* sec_trans,
        float* w2c, float* cam_position, int row, int first_draw, int draw_count, cudaStream_t stream);

    // One Adam step of camera `row`'s offset (offsets, adam_m, adam_v [N, 6], steps [N]) from the rasterizer's gradient of
    // the pose it drew, compose(w2c0[row], offset) (camera_pose_math.hpp). Supports optional rigid multi-lens coupling
    // (lens_to_owner [total_draws, 9], draw_offset [total_draws, 3], draw_lens_slot [total_draws]), shared 3-DoF inter-lens
    // rotation residual (shared_rho), shared 3-DoF inter-lens translation residual (shared_trans), and bounded per-rig
    // secondary-lens micro-translation slack (sec_trans [N, 3]) for walking/rolling-shutter motion. Writes refined poses to
    // w2c [draw_count, 16] and per-draw optical centers to cam_position [draw_count, 3]. Skips a non-finite gradient.
    void launch_camera_pose_adam_step(
        const float* w2c0,
        float* offsets,
        float* adam_m,
        float* adam_v,
        float* steps,
        const float* draw_to_owner,
        const float* grad_w2c,
        const float* grad_cam_position,
        float* w2c,
        float* cam_position,
        const CameraPoseAdamStep& step,
        cudaStream_t stream,
        const float* lens_to_owner = nullptr,
        const float* draw_offset = nullptr,
        const uint8_t* draw_lens_slot = nullptr,
        float* shared_rho = nullptr,
        float* shared_m = nullptr,
        float* shared_v = nullptr,
        float* shared_step = nullptr,
        float* shared_trans = nullptr,
        float* shared_trans_m = nullptr,
        float* shared_trans_v = nullptr,
        float* shared_trans_step = nullptr,
        float* sec_trans = nullptr,
        float* sec_trans_m = nullptr,
        float* sec_trans_v = nullptr,
        float* sec_trans_step = nullptr,
        float* z_bound_tree = nullptr,
        int z_bound_tree_pow2 = 0);

} // namespace lfs::training::kernels
