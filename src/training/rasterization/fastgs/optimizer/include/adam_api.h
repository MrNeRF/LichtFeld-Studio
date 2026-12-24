/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace fast_lfs::optimizer {

    struct JointContiguousBatchEntry {
        float* param = nullptr;
        std::uint8_t* packed = nullptr;
        float* bounds = nullptr;
        const float* grad = nullptr;
        int n_prims = 0;
        int n_attr = 0;
        float lr = 0.0f;
        float bias_correction1_rcp = 1.0f;
        float bias_correction2_sqrt_rcp = 1.0f;
        // per-splat mean-step scaling applies to this entry (Means only)
        int apply_mean_step = 0;
        // screen-share hinge applies to this entry (Scaling only)
        int apply_screen_share = 0;
    };

    // Ray-depth coordinate around the unfused Adam step (lfs/training/ray_depth_step.cuh).
    struct RayDepthStepArgs {
        float* state = nullptr;           // [n, kStateStride]
        float* means = nullptr;           // [n, 3]
        float* log_scales = nullptr;      // [n, 3]
        const float* rotations = nullptr; // [n, 4]
        const float* means_grad = nullptr;
        const float* camera = nullptr; // [3], world
        float far_limit = 0.0f;        // the rasterizer's far plane, world units
        float* proposals = nullptr;    // [n]: dt, or kNotObserved
        int n = 0;
        float lr = 0.0f;
        float mean_lr = 0.0f; // position learning rate, world units
        const bool* frozen_mask = nullptr;
        int frozen_mask_size = 0;
        float frozen_lr_scale = 0.0f;
        const bool* crop_damping_mask = nullptr;
        int crop_damping_mask_size = 0;
        float cropbox_lr_scale = 1.0f;
        // Per-splat mean-step ratio of far rows; null when off.
        const bool* mean_step_far_mask = nullptr;
        int mean_step_far_mask_n = 0;
        float mean_step_median_extent = 0.0f;
    };

    // Before the step: steps 1-7 from the rendered parameters into proposals.
    void ray_depth_propose(const RayDepthStepArgs& args, cudaStream_t stream);
    // After the step: the move and the observer statistics.
    void ray_depth_commit(const RayDepthStepArgs& args, cudaStream_t stream);

    // Pure CUDA interface - no torch dependencies

    // Non-fused joint (u,log_s) Adam step for contiguous [n_prims, n_attr] parameters.
    // Launches one 256-thread block per joint-bounds block (blockIdx.x is the bounds row).
    // bits is the joint codec cell width (8 or 16). Swizzled shN uses
    // adam_step_shN_joint_from_grad instead of this contiguous step.
    void adam_step_joint_contiguous_raw(
        float* param,
        std::uint8_t* packed,
        float* bounds,
        const float* param_grad,
        const bool* frozen_mask,
        int frozen_mask_size,
        float frozen_lr_scale,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        int n_prims,
        int n_attr,
        int bits,
        float lr,
        float beta1,
        float beta2,
        float eps,
        float bias_correction1_rcp,
        float bias_correction2_sqrt_rcp,
        cudaStream_t stream = nullptr,
        const float* screen_share_max = nullptr,
        int screen_share_n = 0,
        float screen_share_limit = 0.0f,
        float screen_share_penalty = 0.0f,
        bool zero_grad = false);

    // One launch over a fixed-size value batch of contiguous joint params
    // (means/sh0/scale/rot/opa).
    void adam_step_joint_contiguous_batched(
        const JointContiguousBatchEntry* host_entries,
        int n_entries,
        const bool* frozen_mask,
        int frozen_mask_size,
        float frozen_lr_scale,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        float beta1,
        float beta2,
        float eps,
        cudaStream_t stream = nullptr,
        const float* mean_step_scale_raw = nullptr,
        int mean_step_scale_n = 0,
        float mean_step_median_extent = 0.0f,
        const bool* mean_step_far_mask = nullptr,
        int mean_step_far_mask_n = 0,
        const float* screen_share_max = nullptr,
        int screen_share_n = 0,
        float screen_share_limit = 0.0f,
        float screen_share_penalty = 0.0f,
        bool zero_grad = false);

    // Standalone closed-form lazy 16-bit joint Adam step for Sh0 (3) + Rotation (4)
    // sharing geom_last_step (compatible with FastGS flush_lazy_geom_cu).
    void adam_step_lazy_sh0_rot(
        const JointContiguousBatchEntry& sh0,
        const JointContiguousBatchEntry& rotation,
        std::uint16_t* geom_last_step,
        int geom_last_step_n,
        std::uint32_t current_step,
        const bool* frozen_mask,
        int frozen_mask_size,
        float frozen_lr_scale,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        float beta1,
        float beta2,
        float eps,
        bool zero_grad,
        cudaStream_t stream = nullptr);

    // Standalone closed-form flush for lazy Sh0 + Rotation rows up to current_step.
    void flush_lazy_geom_raw(
        float* sh0_param,
        std::uint8_t* sh0_packed,
        const float* sh0_bounds,
        float sh0_step_size,
        float sh0_bc2_sqrt_rcp,
        float* rot_param,
        std::uint8_t* rot_packed,
        const float* rot_bounds,
        float rot_step_size,
        float rot_bc2_sqrt_rcp,
        std::uint16_t* geom_last_step,
        int geom_last_step_n,
        std::uint32_t current_step,
        const bool* frozen_mask,
        int frozen_mask_size,
        float frozen_lr_scale,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        int n_prims,
        float beta1,
        float beta2,
        float eps,
        cudaStream_t stream = nullptr);

    // 3DGUT color gradients from which the SH-rest gradient is rebuilt inside the optimizer kernel, instead of
    // being written to and read back from a swizzled buffer (192 bytes per primitive at degree 3).
    struct ShNColorGradSource {
        const float* color_grad = nullptr; // [N, color_stride] dL/dcolor, RGB first
        std::uint32_t color_stride = 3;
        const float* means = nullptr;   // [N, 3] world positions the colors were evaluated at
        const float* viewmat = nullptr; // [4, 4] row-major world-to-camera
    };

    // Standalone joint 8-bit shN Adam over a swizzled fp32 gradient buffer.
    // Reuses apply_shN_grads_packed_joint (same device code as fused FastGS).
    // Grid is ceil(n_prims/256) blocks of 256 threads; blockIdx.x is the bounds row.
    // active_sh_bases is 4/9/16 for SH degree 1/2/3. sh_value_bits is 0 (fp32),
    // 16 with bounds (q16), or 16 without bounds (IEEE f16 swizzle).
    // A non-null color_source replaces shN_grad, which may then be null, and zero_grad.
    void adam_step_shN_joint_from_grad(
        float* param,
        std::uint8_t* packed,
        float* bounds,
        float* sh_value_bounds,
        const float* shN_grad,
        const bool* frozen_mask,
        int frozen_mask_size,
        float frozen_lr_scale,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        int n_prims,
        int sh_layout_slots,
        int active_sh_bases,
        int sh_value_bits,
        int sh_value_n_cells,
        float step_size,
        float beta1,
        float beta2,
        float eps,
        float bias_correction2_sqrt_rcp,
        cudaStream_t stream = nullptr,
        bool zero_grad = false,
        std::uint16_t* lazy_last_step = nullptr,
        int lazy_last_step_n = 0,
        std::uint32_t current_step = 0u,
        const ShNColorGradSource* color_source = nullptr);

    void tighten_shN_joint_bounds_raw(
        std::uint8_t* packed,
        float* bounds,
        int n_prims,
        int sh_layout_slots,
        cudaStream_t stream = nullptr);

    void flush_lazy_shN_raw(
        float* param,
        std::uint8_t* packed,
        float* bounds,
        float* sh_value_bounds,
        const bool* frozen_mask,
        int frozen_mask_size,
        float frozen_lr_scale,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        int n_prims,
        int sh_layout_slots,
        int active_sh_bases,
        int sh_value_bits,
        int sh_value_n_cells,
        float step_size,
        float beta1,
        float beta2,
        float eps,
        float bias_correction2_sqrt_rcp,
        std::uint16_t* lazy_last_step,
        int lazy_last_step_n,
        std::uint32_t current_step,
        cudaStream_t stream = nullptr);

    struct JointZeroBatchEntry {
        std::uint8_t* packed = nullptr;
        float* bounds = nullptr;
        int n_attr = 0;
        int bits = 16;
    };

    // Joint (u,log_s) densify reset: encode true (m,v)=(0,0). Widens block
    // bounds to include 0 when needed and re-encodes the block.
    // Contiguous params: n_attr cells/row, bits 8 or 16. n_prims = live N.
    void joint_encode_zero_rows_at_indices(
        std::uint8_t* packed,
        float* bounds, // float4 per 256-splat block (mutable — may widen)
        const int64_t* indices_device,
        const int n_indices,
        const int n_attr,
        const int bits,
        const int n_prims,
        cudaStream_t stream = nullptr);

    // Same for swizzled shN: walks float4 slots via shAt layout.
    void joint_encode_zero_shN_at_indices(
        std::uint8_t* packed,
        float* bounds,
        const int64_t* indices_device,
        const int n_indices,
        const int slots_per_primitive,
        const int bits,
        const int n_prims,
        cudaStream_t stream = nullptr);

    // Batched reset across contiguous groups + optional swizzled shN sharing one
    // flags/block_touched allocation and one mark launch.
    void joint_encode_zero_all_groups_at_indices(
        const JointZeroBatchEntry* contig_entries,
        int n_contig,
        std::uint8_t* shN_packed,
        float* shN_bounds,
        int shN_slots_per_primitive,
        int shN_bits,
        const int64_t* indices_device,
        int n_indices,
        int n_prims,
        cudaStream_t stream = nullptr);

    // Contiguous tail range reset [start_prim, start_prim + count): no flags
    // buffer, no index upload, launches only on touched blocks.
    void joint_encode_zero_rows_range(
        std::uint8_t* packed,
        float* bounds,
        int start_prim,
        int count,
        int n_attr,
        int bits,
        int n_prims,
        cudaStream_t stream = nullptr);

    void joint_encode_zero_shN_range(
        std::uint8_t* packed,
        float* bounds,
        int start_prim,
        int count,
        int slots_per_primitive,
        int bits,
        int n_prims,
        cudaStream_t stream = nullptr);

    void fill_u16_at_indices(
        std::uint16_t* data,
        const int64_t* indices_device,
        int n_indices,
        int n_prims,
        std::uint16_t value,
        cudaStream_t stream = nullptr);

    void fill_u16_range(
        std::uint16_t* data,
        int start,
        int count,
        std::uint16_t value,
        cudaStream_t stream = nullptr);

    // re-encode gathered joint rows under destination block bounds.
    void joint_transcode_gathered_rows_at_indices(
        std::uint8_t* packed,
        const float* bounds,
        const int64_t* indices_device,
        const int n_new,
        const int old_N,
        const int n_attr,
        const int bits,
        cudaStream_t stream = nullptr);

} // namespace fast_lfs::optimizer
