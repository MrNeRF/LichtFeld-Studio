// densification_kernels.cu
/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "densification_kernels.hpp"
#include "lfs/cuda_scratch.hpp"
#include "lfs/training/screen_share.cuh"
#include <algorithm>
#include <cub/cub.cuh>
#include <exception>
#include <limits>
#include <memory>
#include <vector>

#include "kernel_stream.hpp"

namespace lfs::training::kernels {

    // ============================================================================
    // Helper functions
    // ============================================================================

    __device__ inline float sigmoid(float x) {
        return 1.0f / (1.0f + expf(-x));
    }

    __device__ inline float inverse_sigmoid(float y) {
        // logit(y) = log(y / (1-y))
        // Clamp to avoid infinities
        y = fmaxf(1e-7f, fminf(1.0f - 1e-7f, y));
        return logf(y / (1.0f - y));
    }

    /**
     * @brief Convert quaternion to rotation matrix
     *
     * Quaternion format: [w, x, y, z]
     * Output: 3x3 rotation matrix stored row-major in R[9]
     */
    __device__ inline void quat_to_rotmat(const float* q, float* R) {
        float w = q[0], x = q[1], y = q[2], z = q[3];
        const float inverse_norm = fminf(rsqrtf(w * w + x * x + y * y + z * z), 1e12f);
        w *= inverse_norm;
        x *= inverse_norm;
        y *= inverse_norm;
        z *= inverse_norm;

        // R = [[1-2(y²+z²), 2(xy-wz), 2(xz+wy)],
        //      [2(xy+wz), 1-2(x²+z²), 2(yz-wx)],
        //      [2(xz-wy), 2(yz+wx), 1-2(x²+y²)]]

        R[0] = 1.0f - 2.0f * (y * y + z * z); // r00
        R[1] = 2.0f * (x * y - w * z);        // r01
        R[2] = 2.0f * (x * z + w * y);        // r02

        R[3] = 2.0f * (x * y + w * z);        // r10
        R[4] = 1.0f - 2.0f * (x * x + z * z); // r11
        R[5] = 2.0f * (y * z - w * x);        // r12

        R[6] = 2.0f * (x * z - w * y);        // r20
        R[7] = 2.0f * (y * z + w * x);        // r21
        R[8] = 1.0f - 2.0f * (x * x + y * y); // r22
    }

    // ============================================================================
    // Duplicate Gaussians Kernels (Split into two to avoid warp divergence)
    // ============================================================================

    // ============================================================================
    // Launch functions
    // ============================================================================

    // ============================================================================
    // In-place Long-Axis-Split Kernel
    // ============================================================================

    // Helper function to get the maximum value index in an array of size 3
    __device__ uint3 get_max_value_index(const float* arr) {

        float v0 = arr[0], v1 = arr[1], v2 = arr[2];
        float max_value = fmaxf(v0, fmaxf(v1, v2));

        if (max_value == v0) {
            return make_uint3(0, 1, 2);
        }
        if (max_value == v1) {
            return make_uint3(1, 0, 2);
        }
        return make_uint3(2, 0, 1);
    }

    __global__ void long_axis_split_gaussians_inplace_kernel(
        float* __restrict__ positions,        // [N, 3] - modified in-place
        float* __restrict__ rotations,        // [N, 4] - unchanged
        float* __restrict__ scales,           // [N, 3] - modified in-place
        const float* __restrict__ sh0,        // [N, 3] - read only
        const float* __restrict__ shN,        // [N, shN_dim] - read only
        float* __restrict__ opacities,        // [N, 1] - modified in-place
        float* __restrict__ second_positions, // [num_split, 3]
        float* __restrict__ second_rotations, // [num_split, 4]
        float* __restrict__ second_scales,    // [num_split, 3]
        float* __restrict__ second_sh0,       // [num_split, 3]
        float* __restrict__ second_shN,       // [num_split, shN_dim]
        float* __restrict__ second_opacities, // [num_split, 1]
        const int64_t* __restrict__ split_indices,
        int num_split,
        int shN_dim,
        float conserve_axis_scale,
        bool preserve_opacity,
        const bool* __restrict__ surfel_split_mask,
        size_t surfel_split_mask_size,
        const lfs::training::mrnf_strategy::CameraClearanceParams camera_clearance,
        const lfs::training::mrnf_strategy::SupportEnvelopeParams support_envelope,
        bool coverage_conserving_3d) {
        int split_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (split_idx >= num_split)
            return;

        int src_idx = split_indices[split_idx];
        const bool row_preserve =
            preserve_opacity &&
            (surfel_split_mask == nullptr ||
             (src_idx >= 0 && static_cast<size_t>(src_idx) < surfel_split_mask_size && surfel_split_mask[src_idx]));
        // True 3D overlap-compensated coverage-conserving subdivision:
        // - Active for non-planar/porous rows at cap in LiDAR surfel mode, and
        // - Active for SfM skysphere/solid mode (coverage_conserving_3d) so splitting an opaque
        //   street/wall/pole Gaussian preserves composite center opacity (~0.897 vs 0.548) instead
        //   of punching coverage holes that trigger muddy hole-filling layers.
        const bool row_porous_cap_3d =
            (!row_preserve && coverage_conserving_3d) ||
            (preserve_opacity && !row_preserve && conserve_axis_scale > 0.0f);

        // Load original data
        float pos[3], quat[4], scale[3], opacity;
        pos[0] = positions[src_idx * 3 + 0];
        pos[1] = positions[src_idx * 3 + 1];
        pos[2] = positions[src_idx * 3 + 2];

        quat[0] = rotations[src_idx * 4 + 0];
        quat[1] = rotations[src_idx * 4 + 1];
        quat[2] = rotations[src_idx * 4 + 2];
        quat[3] = rotations[src_idx * 4 + 3];

        scale[0] = scales[src_idx * 3 + 0];
        scale[1] = scales[src_idx * 3 + 1];
        scale[2] = scales[src_idx * 3 + 2];

        opacity = opacities[src_idx];

        // Convert quaternion to rotation matrix
        float R[9];
        quat_to_rotmat(quat, R);

        // Identify greater axis (stored at 'x')
        uint3 scale_idxs = get_max_value_index(scale);
        unsigned int longest_idx = scale_idxs.x;
        float offset_magnitude =
            expf(scale[longest_idx]) * ((row_preserve || row_porous_cap_3d) ? SURFEL_SPLIT_OFFSET_SCALE : 0.5f);

        // New scale and opacity of both children.
        float new_scale[3];
        float new_opacity;
        if (row_preserve || row_porous_cap_3d) {
            // Coverage-conserving subdivision (2D surfel on planar, true 3D on non-planar/porous at cap):
            // - Pair area: 2 * 0.60 * 0.85 = 1.02x parent area (no bloated overlap).
            // - Planar surfels keep thin normal axis unchanged (enforce_flat_scales maintains flatness);
            //   non-planar/porous 3D splits shrink both cross-axes by 0.85 to preserve 3D isotropy.
            // - At parent center (offset ±0.45σ, child sigma 0.60σ), Gaussian overlap factor is
            //   g = exp(-0.5 * (0.45 / 0.60)^2) = 0.75483960.
            //   Setting 1 - (1 - g * o_child)^2 = o gives o_child = (1 - sqrt(1 - o)) / g,
            //   computed stably via -expm1(-0.5 * softplus(x)) and capped at SURFEL_SPLIT_MAX_OPACITY (0.85)
            //   to preserve healthy sigmoid gradients while delivering 0.872 center composite opacity.
            const unsigned int smallest_idx = scale[scale_idxs.y] <= scale[scale_idxs.z] ? scale_idxs.y : scale_idxs.z;
            const unsigned int middle_idx = smallest_idx == scale_idxs.y ? scale_idxs.z : scale_idxs.y;
            new_scale[longest_idx] = scale[longest_idx] + logf(SURFEL_SPLIT_LONG_SCALE);
            // At capacity (conserve_axis_scale > 0), preserve the middle axis on 3D coverage-
            // conserving splits so side-view integrated opacity stays ~95%+ while still raising
            // center opacity via overlap-compensated child opacity.
            const bool keep_mid_axis = (!row_preserve && coverage_conserving_3d && conserve_axis_scale > 0.0f);
            new_scale[middle_idx] =
                keep_mid_axis ? scale[middle_idx] : (scale[middle_idx] + logf(SURFEL_SPLIT_MID_SCALE));
            new_scale[smallest_idx] =
                row_preserve ? scale[smallest_idx] : (scale[smallest_idx] + logf(SURFEL_SPLIT_MID_SCALE));
            constexpr float kCenterGauss = 0.75483960f; // exp(-0.5 * (0.45 / 0.60)^2)
            const float softplus_x = fmaxf(opacity, 0.0f) + log1pf(expf(-fabsf(opacity)));
            const float one_minus_s = -expm1f(-0.5f * softplus_x);
            const float max_child_op = (!preserve_opacity && coverage_conserving_3d) ? 0.90f : SURFEL_SPLIT_MAX_OPACITY;
            const float o_child = fminf(max_child_op, fmaxf(1e-5f, one_minus_s / kCenterGauss));
            new_opacity = logf(o_child / (1.0f - o_child));
        } else if (conserve_axis_scale > 0.0f) {
            // Scale the longest and smallest axes by f and retain the middle axis.
            // Set child opacity to 1 - sqrt(1 - parent_opacity), preserving
            // combined opacity for two coincident children.
            const unsigned int smallest_idx = scale[scale_idxs.y] <= scale[scale_idxs.z] ? scale_idxs.y : scale_idxs.z;
            const unsigned int middle_idx = smallest_idx == scale_idxs.y ? scale_idxs.z : scale_idxs.y;
            const float log_f = logf(conserve_axis_scale);
            new_scale[longest_idx] = scale[longest_idx] + log_f;
            new_scale[middle_idx] = scale[middle_idx];
            new_scale[smallest_idx] = scale[smallest_idx] + log_f;
            const float softplus_x = fmaxf(opacity, 0.0f) + log1pf(expf(-fabsf(opacity)));
            const float softplus_neg_x = fmaxf(-opacity, 0.0f) + log1pf(expf(-fabsf(opacity)));
            const float log_s = -0.5f * softplus_x;
            new_opacity = -softplus_neg_x - log1pf(expf(log_s)) - log_s;
        } else {
            new_scale[longest_idx] = scale[longest_idx] + logf(0.5f);
            new_scale[scale_idxs.y] = scale[scale_idxs.y] + logf(LONG_AXIS_SPLIT_CROSS_AXIS_SCALE);
            new_scale[scale_idxs.z] = scale[scale_idxs.z] + logf(LONG_AXIS_SPLIT_CROSS_AXIS_SCALE);
            new_opacity = inverse_sigmoid(sigmoid(opacity) * LONG_AXIS_SPLIT_OPACITY_SCALE);
        }

        // Compute offset for first split (copy 0)
        // Directly in global coordinates
        float global_offset[3];
        global_offset[0] = R[longest_idx] * offset_magnitude;
        global_offset[1] = R[longest_idx + 3] * offset_magnitude;
        global_offset[2] = R[longest_idx + 6] * offset_magnitude;

        float p0[3] = {pos[0] + global_offset[0], pos[1] + global_offset[1], pos[2] + global_offset[2]};
        float p1[3] = {pos[0] - global_offset[0], pos[1] - global_offset[1], pos[2] - global_offset[2]};
        if (camera_clearance.spheres != nullptr && camera_clearance.num_spheres > 0) {
            if (lfs::training::mrnf_strategy::any_camera_clearance_penetration_increases(
                    camera_clearance, pos[0], pos[1], pos[2], p0[0], p0[1], p0[2])) {
                p0[0] = pos[0];
                p0[1] = pos[1];
                p0[2] = pos[2];
            }
            if (lfs::training::mrnf_strategy::any_camera_clearance_penetration_increases(
                    camera_clearance, pos[0], pos[1], pos[2], p1[0], p1[1], p1[2])) {
                p1[0] = pos[0];
                p1[1] = pos[1];
                p1[2] = pos[2];
            }
        }
        if (support_envelope.grid != nullptr) {
            if (lfs::training::mrnf_strategy::support_envelope_blocks_descent(
                    support_envelope, pos, p0, nullptr)) {
                p0[0] = pos[0];
                p0[1] = pos[1];
                p0[2] = pos[2];
            }
            if (lfs::training::mrnf_strategy::support_envelope_blocks_descent(
                    support_envelope, pos, p1, nullptr)) {
                p1[0] = pos[0];
                p1[1] = pos[1];
                p1[2] = pos[2];
            }
        }

        // Write first split result back to original position (in-place)
        positions[src_idx * 3 + 0] = p0[0];
        positions[src_idx * 3 + 1] = p0[1];
        positions[src_idx * 3 + 2] = p0[2];

        scales[src_idx * 3 + 0] = new_scale[0];
        scales[src_idx * 3 + 1] = new_scale[1];
        scales[src_idx * 3 + 2] = new_scale[2];

        opacities[src_idx] = new_opacity;

        // Write second split result to output arrays
        second_positions[split_idx * 3 + 0] = p1[0];
        second_positions[split_idx * 3 + 1] = p1[1];
        second_positions[split_idx * 3 + 2] = p1[2];

        second_rotations[split_idx * 4 + 0] = quat[0];
        second_rotations[split_idx * 4 + 1] = quat[1];
        second_rotations[split_idx * 4 + 2] = quat[2];
        second_rotations[split_idx * 4 + 3] = quat[3];

        second_scales[split_idx * 3 + 0] = new_scale[0];
        second_scales[split_idx * 3 + 1] = new_scale[1];
        second_scales[split_idx * 3 + 2] = new_scale[2];

        // Copy SH coefficients
        second_sh0[split_idx * 3 + 0] = sh0[src_idx * 3 + 0];
        second_sh0[split_idx * 3 + 1] = sh0[src_idx * 3 + 1];
        second_sh0[split_idx * 3 + 2] = sh0[src_idx * 3 + 2];

        for (int i = 0; i < shN_dim; ++i) {
            second_shN[split_idx * shN_dim + i] = shN[src_idx * shN_dim + i];
        }

        second_opacities[split_idx] = new_opacity;
    }

    void launch_long_axis_split_gaussians_inplace(
        float* positions,
        float* rotations,
        float* scales,
        const float* sh0,
        const float* shN,
        float* opacities,
        float* second_positions,
        float* second_rotations,
        float* second_scales,
        float* second_sh0,
        float* second_shN,
        float* second_opacities,
        const int64_t* split_indices,
        int num_split,
        int shN_dim,
        cudaStream_t stream,
        float conserve_axis_scale,
        bool preserve_opacity,
        const bool* surfel_split_mask,
        size_t surfel_split_mask_size,
        const lfs::training::mrnf_strategy::CameraClearanceParams* camera_clearance,
        const lfs::training::mrnf_strategy::SupportEnvelopeParams* support_envelope,
        bool coverage_conserving_3d) {
        stream = resolve_stream(stream);
        if (num_split == 0)
            return;

        const int block_size = 256;
        const int num_blocks = (num_split + block_size - 1) / block_size;
        const lfs::training::mrnf_strategy::CameraClearanceParams clearance_arg =
            camera_clearance ? *camera_clearance : lfs::training::mrnf_strategy::CameraClearanceParams{};
        const lfs::training::mrnf_strategy::SupportEnvelopeParams envelope_arg =
            support_envelope ? *support_envelope : lfs::training::mrnf_strategy::SupportEnvelopeParams{};

        long_axis_split_gaussians_inplace_kernel<<<num_blocks, block_size, 0, stream>>>(
            positions, rotations, scales, sh0, shN, opacities,
            second_positions, second_rotations, second_scales,
            second_sh0, second_shN, second_opacities,
            split_indices, num_split, shN_dim, conserve_axis_scale, preserve_opacity,
            surfel_split_mask, surfel_split_mask_size, clearance_arg, envelope_arg,
            coverage_conserving_3d);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.long_axis_split_inplace");
    }

    __global__ void slab_split_gaussians_inplace_kernel(
        float* __restrict__ positions,
        float* __restrict__ rotations,
        float* __restrict__ scales,
        const float* __restrict__ sh0,
        const float* __restrict__ shN,
        float* __restrict__ opacities,
        float* __restrict__ second_positions,
        float* __restrict__ second_rotations,
        float* __restrict__ second_scales,
        float* __restrict__ second_sh0,
        float* __restrict__ second_shN,
        float* __restrict__ second_opacities,
        const int64_t* __restrict__ split_indices,
        int num_split,
        int shN_dim,
        const bool* __restrict__ slab_split_mask,
        size_t slab_split_mask_size,
        bool alternate_rod_mid_axis,
        float conserve_axis_scale,
        bool preserve_opacity,
        const bool* __restrict__ surfel_split_mask,
        size_t surfel_split_mask_size,
        const lfs::training::mrnf_strategy::CameraClearanceParams camera_clearance,
        const lfs::training::mrnf_strategy::SupportEnvelopeParams support_envelope) {
        const int split_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (split_idx >= num_split)
            return;

        const int64_t src_idx = split_indices[split_idx];
        const bool row_slab =
            slab_split_mask != nullptr && src_idx >= 0 &&
            static_cast<size_t>(src_idx) < slab_split_mask_size && slab_split_mask[src_idx];
        const bool row_preserve =
            !row_slab && preserve_opacity &&
            (surfel_split_mask == nullptr ||
             (src_idx >= 0 && static_cast<size_t>(src_idx) < surfel_split_mask_size && surfel_split_mask[src_idx]));
        const bool row_porous_cap_3d =
            !row_slab && preserve_opacity && !row_preserve && conserve_axis_scale > 0.0f;

        float pos[3], quat[4], scale[3];
        pos[0] = positions[src_idx * 3 + 0];
        pos[1] = positions[src_idx * 3 + 1];
        pos[2] = positions[src_idx * 3 + 2];

        quat[0] = rotations[src_idx * 4 + 0];
        quat[1] = rotations[src_idx * 4 + 1];
        quat[2] = rotations[src_idx * 4 + 2];
        quat[3] = rotations[src_idx * 4 + 3];

        scale[0] = scales[src_idx * 3 + 0];
        scale[1] = scales[src_idx * 3 + 1];
        scale[2] = scales[src_idx * 3 + 2];

        const float opacity = opacities[src_idx];

        float R[9];
        quat_to_rotmat(quat, R);

        const uint3 scale_idxs = get_max_value_index(scale);
        const unsigned int longest_idx = scale_idxs.x;
        const unsigned int smallest_idx = scale[scale_idxs.y] <= scale[scale_idxs.z] ? scale_idxs.y : scale_idxs.z;
        const unsigned int middle_idx = smallest_idx == scale_idxs.y ? scale_idxs.z : scale_idxs.y;

        unsigned int split_axis = longest_idx;
        float offset_magnitude = 0.0f;
        float new_scale[3] = {scale[0], scale[1], scale[2]};
        float new_opacity = opacity;
        float slab_t = 0.0f;

        if (row_slab) {
            // Analytical mass-and-center-alpha-conserving subdivision for persistently oversized
            // foreground slabs and thin rod-like poles/signposts:
            //   t = 1 - sqrt(1 - p),  q = min(p, 0.985),
            //   a = clamp(p / (2q - 0.5 t^2), 0.50, 0.68),  d = a * sqrt(2 * log(q / t)).
            // Preserves ~99% composite center opacity and ~100% alpha mass without holes while
            // shrinking broad slabs and alternating rod middle-axis splits on poles/wires.
            const float s_max = expf(fminf(scale[longest_idx], 20.0f));
            const float s_mid = expf(fminf(scale[middle_idx], 20.0f));
            const float s_min = expf(fminf(scale[smallest_idx], 20.0f));
            // Alternate middle-axis splits on both cylindrical rods AND elongated flat ribbons
            // (s_mid / s_max < 0.65 where longest-axis splitting does not immediately swap axes)
            // so thin vertical poles/sign edges and narrow horizontal strips refine cleanly in 2D.
            const bool rod_or_ribbon =
                (s_mid < 0.65f * s_max) && ((s_min > 0.40f * s_mid) || (s_mid > 0.15f * s_max));
            split_axis = (rod_or_ribbon && alternate_rod_mid_axis) ? middle_idx : longest_idx;

            const float p = fminf(fmaxf(sigmoid(opacity), 1e-4f), 0.995f);
            const float softplus_x = fmaxf(opacity, 0.0f) + log1pf(expf(-fabsf(opacity)));
            const float t = fminf(fmaxf(-expm1f(-0.5f * softplus_x), 1e-4f), 0.992f);
            slab_t = t;
            const float q = fminf(p, 0.985f);
            const float denom = fmaxf(2.0f * q - 0.5f * t * t, 1e-4f);
            const float b = (split_axis == longest_idx && s_mid > 0.20f * s_max) ? 0.90f : 1.0f;
            const float a = fminf(fmaxf(p / (b * denom), 0.50f), 0.76f);
            const float ratio = fmaxf(q / fmaxf(t, 1e-5f), 1.001f);
            const float d = fminf(a * sqrtf(2.0f * logf(ratio)), 0.66f);

            new_scale[split_axis] = scale[split_axis] + logf(a);
            if (b < 1.0f) {
                new_scale[middle_idx] = scale[middle_idx] + logf(b);
            }
            new_opacity = inverse_sigmoid(q);
            offset_magnitude = expf(fminf(scale[split_axis], 20.0f)) * d;
        } else if (row_preserve || row_porous_cap_3d) {
            offset_magnitude = expf(scale[longest_idx]) * SURFEL_SPLIT_OFFSET_SCALE;
            new_scale[longest_idx] = scale[longest_idx] + logf(SURFEL_SPLIT_LONG_SCALE);
            new_scale[middle_idx] = scale[middle_idx] + logf(SURFEL_SPLIT_MID_SCALE);
            new_scale[smallest_idx] =
                row_preserve ? scale[smallest_idx] : (scale[smallest_idx] + logf(SURFEL_SPLIT_MID_SCALE));
            constexpr float kCenterGauss = 0.75483960f;
            const float softplus_x = fmaxf(opacity, 0.0f) + log1pf(expf(-fabsf(opacity)));
            const float one_minus_s = -expm1f(-0.5f * softplus_x);
            const float o_child = fminf(SURFEL_SPLIT_MAX_OPACITY, fmaxf(1e-5f, one_minus_s / kCenterGauss));
            new_opacity = logf(o_child / (1.0f - o_child));
        } else if (conserve_axis_scale > 0.0f) {
            offset_magnitude = expf(scale[longest_idx]) * 0.5f;
            const float log_f = logf(conserve_axis_scale);
            new_scale[longest_idx] = scale[longest_idx] + log_f;
            new_scale[middle_idx] = scale[middle_idx];
            new_scale[smallest_idx] = scale[smallest_idx] + log_f;
            const float softplus_x = fmaxf(opacity, 0.0f) + log1pf(expf(-fabsf(opacity)));
            const float softplus_neg_x = fmaxf(-opacity, 0.0f) + log1pf(expf(-fabsf(opacity)));
            const float log_s = -0.5f * softplus_x;
            new_opacity = -softplus_neg_x - log1pf(expf(log_s)) - log_s;
        } else {
            offset_magnitude = expf(scale[longest_idx]) * 0.5f;
            new_scale[longest_idx] = scale[longest_idx] + logf(0.5f);
            new_scale[scale_idxs.y] = scale[scale_idxs.y] + logf(LONG_AXIS_SPLIT_CROSS_AXIS_SCALE);
            new_scale[scale_idxs.z] = scale[scale_idxs.z] + logf(LONG_AXIS_SPLIT_CROSS_AXIS_SCALE);
            new_opacity = inverse_sigmoid(sigmoid(opacity) * LONG_AXIS_SPLIT_OPACITY_SCALE);
        }

        float global_offset[3];
        global_offset[0] = R[split_axis] * offset_magnitude;
        global_offset[1] = R[split_axis + 3] * offset_magnitude;
        global_offset[2] = R[split_axis + 6] * offset_magnitude;

        float p0[3] = {pos[0] + global_offset[0], pos[1] + global_offset[1], pos[2] + global_offset[2]};
        float p1[3] = {pos[0] - global_offset[0], pos[1] - global_offset[1], pos[2] - global_offset[2]};
        bool recentered = false;
        if (camera_clearance.spheres != nullptr && camera_clearance.num_spheres > 0) {
            if (lfs::training::mrnf_strategy::any_camera_clearance_penetration_increases(
                    camera_clearance, pos[0], pos[1], pos[2], p0[0], p0[1], p0[2])) {
                p0[0] = pos[0];
                p0[1] = pos[1];
                p0[2] = pos[2];
                recentered = true;
            }
            if (lfs::training::mrnf_strategy::any_camera_clearance_penetration_increases(
                    camera_clearance, pos[0], pos[1], pos[2], p1[0], p1[1], p1[2])) {
                p1[0] = pos[0];
                p1[1] = pos[1];
                p1[2] = pos[2];
                recentered = true;
            }
        }
        if (support_envelope.grid != nullptr) {
            if (lfs::training::mrnf_strategy::support_envelope_blocks_descent(
                    support_envelope, pos, p0, nullptr)) {
                p0[0] = pos[0];
                p0[1] = pos[1];
                p0[2] = pos[2];
                recentered = true;
            }
            if (lfs::training::mrnf_strategy::support_envelope_blocks_descent(
                    support_envelope, pos, p1, nullptr)) {
                p1[0] = pos[0];
                p1[1] = pos[1];
                p1[2] = pos[2];
                recentered = true;
            }
        }
        if (row_slab && recentered) {
            // Preserve exact non-inflating composite center alpha (1 - (1 - t)^2 = p) when a
            // safety guard collapses child separation back to the parent center.
            new_opacity = inverse_sigmoid(slab_t);
        }

        positions[src_idx * 3 + 0] = p0[0];
        positions[src_idx * 3 + 1] = p0[1];
        positions[src_idx * 3 + 2] = p0[2];

        scales[src_idx * 3 + 0] = new_scale[0];
        scales[src_idx * 3 + 1] = new_scale[1];
        scales[src_idx * 3 + 2] = new_scale[2];

        opacities[src_idx] = new_opacity;

        second_positions[split_idx * 3 + 0] = p1[0];
        second_positions[split_idx * 3 + 1] = p1[1];
        second_positions[split_idx * 3 + 2] = p1[2];

        second_rotations[split_idx * 4 + 0] = quat[0];
        second_rotations[split_idx * 4 + 1] = quat[1];
        second_rotations[split_idx * 4 + 2] = quat[2];
        second_rotations[split_idx * 4 + 3] = quat[3];

        second_scales[split_idx * 3 + 0] = new_scale[0];
        second_scales[split_idx * 3 + 1] = new_scale[1];
        second_scales[split_idx * 3 + 2] = new_scale[2];

        second_sh0[split_idx * 3 + 0] = sh0[src_idx * 3 + 0];
        second_sh0[split_idx * 3 + 1] = sh0[src_idx * 3 + 1];
        second_sh0[split_idx * 3 + 2] = sh0[src_idx * 3 + 2];

        for (int i = 0; i < shN_dim; ++i) {
            second_shN[split_idx * shN_dim + i] = shN[src_idx * shN_dim + i];
        }

        second_opacities[split_idx] = new_opacity;
    }

    void launch_slab_split_gaussians_inplace(
        float* positions,
        float* rotations,
        float* scales,
        const float* sh0,
        const float* shN,
        float* opacities,
        float* second_positions,
        float* second_rotations,
        float* second_scales,
        float* second_sh0,
        float* second_shN,
        float* second_opacities,
        const int64_t* split_indices,
        int num_split,
        int shN_dim,
        const bool* slab_split_mask,
        size_t slab_split_mask_size,
        bool alternate_rod_mid_axis,
        cudaStream_t stream,
        float conserve_axis_scale,
        bool preserve_opacity,
        const bool* surfel_split_mask,
        size_t surfel_split_mask_size,
        const lfs::training::mrnf_strategy::CameraClearanceParams* camera_clearance,
        const lfs::training::mrnf_strategy::SupportEnvelopeParams* support_envelope) {
        stream = resolve_stream(stream);
        if (num_split == 0)
            return;

        const int block_size = 256;
        const int num_blocks = (num_split + block_size - 1) / block_size;
        const lfs::training::mrnf_strategy::CameraClearanceParams clearance_arg =
            camera_clearance ? *camera_clearance : lfs::training::mrnf_strategy::CameraClearanceParams{};
        const lfs::training::mrnf_strategy::SupportEnvelopeParams envelope_arg =
            support_envelope ? *support_envelope : lfs::training::mrnf_strategy::SupportEnvelopeParams{};

        slab_split_gaussians_inplace_kernel<<<num_blocks, block_size, 0, stream>>>(
            positions, rotations, scales, sh0, shN, opacities,
            second_positions, second_rotations, second_scales,
            second_sh0, second_shN, second_opacities,
            split_indices, num_split, shN_dim,
            slab_split_mask, slab_split_mask_size, alternate_rod_mid_axis,
            conserve_axis_scale, preserve_opacity,
            surfel_split_mask, surfel_split_mask_size, clearance_arg, envelope_arg);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.slab_split_inplace");
    }

    // Adam scale rows a launch zeroes, passed by value: no device table, no H2D copy.
    // Longer lists are zeroed in further launches of this many rows each.
    constexpr int kAdamScaleTableSize = 16;
    struct AdamScalePtrTable {
        float* ptrs[kAdamScaleTableSize];
    };

    namespace {
        // Rows [first, first + count) of the host list, count <= kAdamScaleTableSize.
        AdamScalePtrTable adam_scale_table(float* const* ptrs, const int first, const int count) {
            AdamScalePtrTable table{};
            for (int a = 0; a < count; ++a) {
                table.ptrs[a] = ptrs[first + a];
            }
            return table;
        }
    } // namespace

    __global__ void zero_adam_scales_kernel(
        const int64_t* __restrict__ indices,
        size_t n_indices,
        const AdamScalePtrTable adam_scales,
        int n_adam_scales,
        size_t N) {

        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n_indices)
            return;
        const int64_t t = indices[i];
        if (t < 0 || static_cast<size_t>(t) >= N)
            return;
        const size_t dst = static_cast<size_t>(t);
        // Fixed trip count: constant indices read the table from the parameter bank.
#pragma unroll
        for (int a = 0; a < kAdamScaleTableSize; ++a) {
            float* scales = adam_scales.ptrs[a];
            if (a < n_adam_scales && scales != nullptr) {
                scales[dst] = 0.0f;
            }
        }
    }

    namespace {
        // Zeroes Adam scale rows [first, n_adam_scales) at the indices, one launch per table.
        void zero_adam_scales_from(const int64_t* indices, const size_t n_indices, float* const* adam_scale_ptrs,
                                   const int first, const int n_adam_scales, const size_t N, cudaStream_t stream) {
            const int block = 256;
            const int grid = static_cast<int>((n_indices + block - 1) / block);
            for (int begin = first; begin < n_adam_scales; begin += kAdamScaleTableSize) {
                const int count = std::min(kAdamScaleTableSize, n_adam_scales - begin);
                zero_adam_scales_kernel<<<grid, block, 0, stream>>>(
                    indices, n_indices, adam_scale_table(adam_scale_ptrs, begin, count), count, N);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.zero_adam_scales");
            }
        }
    } // namespace

    __global__ void fill_free_slots_fused_kernel(
        const int64_t* __restrict__ target_indices,
        size_t n_fill,
        const float* __restrict__ src_means,
        const float* __restrict__ src_rotations,
        const float* __restrict__ src_scales,
        const float* __restrict__ src_sh0,
        const float* __restrict__ src_opacities,
        float* __restrict__ dst_means,
        float* __restrict__ dst_rotations,
        float* __restrict__ dst_scales,
        float* __restrict__ dst_sh0,
        float* __restrict__ dst_opacities,
        int opacity_dim,
        const AdamScalePtrTable adam_scales,
        int n_adam_scales,
        bool* __restrict__ free_mask,
        size_t N) {

        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n_fill)
            return;

        const int64_t t = target_indices[i];
        if (t < 0 || static_cast<size_t>(t) >= N)
            return;
        const size_t dst = static_cast<size_t>(t);

        dst_means[dst * 3 + 0] = src_means[i * 3 + 0];
        dst_means[dst * 3 + 1] = src_means[i * 3 + 1];
        dst_means[dst * 3 + 2] = src_means[i * 3 + 2];

        dst_rotations[dst * 4 + 0] = src_rotations[i * 4 + 0];
        dst_rotations[dst * 4 + 1] = src_rotations[i * 4 + 1];
        dst_rotations[dst * 4 + 2] = src_rotations[i * 4 + 2];
        dst_rotations[dst * 4 + 3] = src_rotations[i * 4 + 3];

        dst_scales[dst * 3 + 0] = src_scales[i * 3 + 0];
        dst_scales[dst * 3 + 1] = src_scales[i * 3 + 1];
        dst_scales[dst * 3 + 2] = src_scales[i * 3 + 2];

        // sh0 is 3 floats/row whether layout is [N,3] or [N,1,3]
        dst_sh0[dst * 3 + 0] = src_sh0[i * 3 + 0];
        dst_sh0[dst * 3 + 1] = src_sh0[i * 3 + 1];
        dst_sh0[dst * 3 + 2] = src_sh0[i * 3 + 2];

        if (opacity_dim == 1) {
            dst_opacities[dst] = src_opacities[i]; // [N,1] still one float per row when col=1
        } else {
            dst_opacities[dst] = src_opacities[i];
        }

        // Fixed trip count: constant indices read the table from the parameter bank.
#pragma unroll
        for (int a = 0; a < kAdamScaleTableSize; ++a) {
            float* scales = adam_scales.ptrs[a];
            if (a < n_adam_scales && scales != nullptr) {
                scales[dst] = 0.0f;
            }
        }

        if (free_mask != nullptr) {
            free_mask[dst] = false;
        }
    }

    void launch_fill_free_slots_fused(
        const int64_t* target_indices,
        size_t n_fill,
        const float* src_means,
        const float* src_rotations,
        const float* src_scales,
        const float* src_sh0,
        const float* src_opacities,
        float* dst_means,
        float* dst_rotations,
        float* dst_scales,
        float* dst_sh0,
        float* dst_opacities,
        int opacity_dim,
        float* const* adam_scale_ptrs,
        int n_adam_scales,
        bool* free_mask,
        size_t N,
        cudaStream_t stream) {

        stream = resolve_stream(stream);
        if (n_fill == 0)
            return;

        const int n_scales = adam_scale_ptrs != nullptr ? std::max(n_adam_scales, 0) : 0;
        const int n_table = std::min(n_scales, kAdamScaleTableSize);
        const int block = 256;
        const int grid = static_cast<int>((n_fill + block - 1) / block);
        fill_free_slots_fused_kernel<<<grid, block, 0, stream>>>(
            target_indices, n_fill,
            src_means, src_rotations, src_scales, src_sh0, src_opacities,
            dst_means, dst_rotations, dst_scales, dst_sh0, dst_opacities,
            opacity_dim, adam_scale_table(adam_scale_ptrs, 0, n_table), n_table, free_mask, N);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.fill_free_slots_fused");
        zero_adam_scales_from(target_indices, n_fill, adam_scale_ptrs, n_table, n_scales, N, stream);
    }

    void launch_zero_adam_scales_at_indices(
        const int64_t* indices,
        size_t n_indices,
        float* const* adam_scale_ptrs,
        int n_adam_scales,
        size_t N,
        cudaStream_t stream) {

        stream = resolve_stream(stream);
        if (n_indices == 0 || n_adam_scales <= 0)
            return;
        zero_adam_scales_from(indices, n_indices, adam_scale_ptrs, 0, n_adam_scales, N, stream);
    }

    __global__ void packed_refine_counts_kernel(
        const bool* __restrict__ bool0,
        size_t n_bool0,
        const bool* __restrict__ bool1,
        size_t n_bool1,
        const float* __restrict__ float0,
        size_t n_float0,
        const float* __restrict__ float1,
        size_t n_float1,
        int64_t* __restrict__ out_counts4) {

        // Grid-stride count of the four arrays; each block adds its partial sums
        // into the zeroed outputs (integer sums, so the order does not matter).
        typedef cub::BlockReduce<int64_t, 256> BlockReduce;
        __shared__ typename BlockReduce::TempStorage temp;

        const size_t start = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
        int64_t local0 = 0, local1 = 0, local2 = 0, local3 = 0;

        if (bool0 != nullptr) {
            for (size_t i = start; i < n_bool0; i += stride)
                local0 += bool0[i] ? 1 : 0;
        }
        if (bool1 != nullptr) {
            for (size_t i = start; i < n_bool1; i += stride)
                local1 += bool1[i] ? 1 : 0;
        }
        if (float0 != nullptr) {
            for (size_t i = start; i < n_float0; i += stride)
                local2 += (float0[i] > 0.0f) ? 1 : 0;
        }
        if (float1 != nullptr) {
            for (size_t i = start; i < n_float1; i += stride)
                local3 += (float1[i] > 0.0f) ? 1 : 0;
        }

        int64_t sums[4];
        sums[0] = BlockReduce(temp).Sum(local0);
        __syncthreads();
        sums[1] = BlockReduce(temp).Sum(local1);
        __syncthreads();
        sums[2] = BlockReduce(temp).Sum(local2);
        __syncthreads();
        sums[3] = BlockReduce(temp).Sum(local3);

        if (threadIdx.x == 0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (sums[k] != 0)
                    atomicAdd(reinterpret_cast<unsigned long long*>(out_counts4 + k),
                              static_cast<unsigned long long>(sums[k]));
            }
        }
    }

    void launch_packed_refine_counts(
        const bool* bool0,
        size_t n_bool0,
        const bool* bool1,
        size_t n_bool1,
        const float* float0,
        size_t n_float0,
        const float* float1,
        size_t n_float1,
        int64_t* out_counts4,
        cudaStream_t stream) {

        stream = resolve_stream(stream);
        LFS_CUDA_CHECK_MSG(cudaMemsetAsync(out_counts4, 0, 4 * sizeof(int64_t), stream),
                           "packed refine counts reset");
        size_t max_n = 0;
        if (bool0 != nullptr)
            max_n = std::max(max_n, n_bool0);
        if (bool1 != nullptr)
            max_n = std::max(max_n, n_bool1);
        if (float0 != nullptr)
            max_n = std::max(max_n, n_float0);
        if (float1 != nullptr)
            max_n = std::max(max_n, n_float1);
        constexpr size_t kBlock = 256;
        constexpr size_t kItemsPerThread = 16;
        const size_t wanted = (max_n + kBlock * kItemsPerThread - 1) / (kBlock * kItemsPerThread);
        const int blocks = static_cast<int>(std::clamp<size_t>(wanted, 1, 256));
        packed_refine_counts_kernel<<<blocks, kBlock, 0, stream>>>(
            bool0, n_bool0, bool1, n_bool1,
            float0, n_float0, float1, n_float1,
            out_counts4);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.packed_refine_counts");
    }

    // Exact order statistic without sorting: three radix passes over float keys.
    // - kPositiveOnly == true: 31-bit unsigned IEEE-754 positive keys (11/10/10 bits,
    //   all 2048 Pass-0 bins active -> 2x finer exponent+mantissa binning).
    // - kPositiveOnly == false: 32-bit cub::DeviceRadixSort ordered keys (11/11/10 bits,
    //   preserving exact NaN and signed-zero ordering).
    // Matching keys compact into a fixed 512 KiB L2-resident buffer (131,072 uint32) so
    // later passes run linearly from L2 instead of re-streaming 33 MB @ 4K, with an exact
    // overflow fallback when a single bin exceeds capacity.
    namespace radix_select {
        constexpr int kBins = 2048;
        constexpr int kThreads = 256;
        constexpr unsigned int kCompactCap = 131072u; // 512 KiB L2-resident compaction buffer

        template <bool kPositiveOnly>
        __host__ __device__ constexpr int digit_shift(const int pass) {
            if constexpr (kPositiveOnly)
                return pass == 0 ? 20 : (pass == 1 ? 10 : 0);
            else
                return pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        }

        template <bool kPositiveOnly>
        __host__ __device__ constexpr int digit_bits(const int pass) {
            if constexpr (kPositiveOnly)
                return pass == 0 ? 11 : 10;
            else
                return pass == 2 ? 10 : 11;
        }

        struct State {
            unsigned int total;
            unsigned int rank;
            unsigned int prefix;
            float value;
            unsigned int compact_count;
            unsigned int compact_valid; // 0 = overflow/full scan, 1 = pass-1 compacted, 2 = pass-0 compacted
        };

        template <bool kPositiveOnly>
        __device__ __forceinline__ unsigned int encode_key(const float v) {
            const unsigned int bits = __float_as_uint(v);
            if constexpr (kPositiveOnly)
                return bits;
            else
                return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        }

        template <bool kPositiveOnly>
        __device__ __forceinline__ float decode_key(const unsigned int key) {
            if constexpr (kPositiveOnly)
                return __uint_as_float(key);
            else
                return __uint_as_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
        }

        __device__ __forceinline__ void warp_compact_key(
            const bool matched, const unsigned int key,
            State* __restrict__ state, unsigned int* __restrict__ compact_buf) {
            const unsigned int match_mask = __ballot_sync(0xffffffffu, matched);
            if (match_mask == 0u)
                return;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int leader = __ffs(match_mask) - 1;
            unsigned int base = 0u;
            if (lane == leader) {
                base = atomicAdd(&state->compact_count, static_cast<unsigned int>(__popc(match_mask)));
            }
            base = __shfl_sync(0xffffffffu, base, leader);
            if (matched) {
                const unsigned int lane_mask = (1u << lane) - 1u;
                const unsigned int dst = base + static_cast<unsigned int>(__popc(match_mask & lane_mask));
                if (dst < kCompactCap) {
                    compact_buf[dst] = key;
                }
            }
        }

        template <bool kPositiveOnly, int kPass, bool kIndexed = false>
        __global__ __launch_bounds__(kThreads, 4) void histogram_kernel(
            const float* __restrict__ values,
            const uint32_t* __restrict__ indices,
            const size_t n,
            State* __restrict__ state,
            unsigned int* __restrict__ hist,
            unsigned int* __restrict__ compact_buf) {
            constexpr int bins = 1 << digit_bits<kPositiveOnly>(kPass);
            __shared__ unsigned int shared_hist[bins];
            for (int b = static_cast<int>(threadIdx.x); b < bins; b += kThreads) {
                shared_hist[b] = 0u;
            }
            __syncthreads();

            constexpr int shift = digit_shift<kPositiveOnly>(kPass);
            constexpr unsigned int digit_mask = (1u << digit_bits<kPositiveOnly>(kPass)) - 1u;
            constexpr int fixed_shift = shift + digit_bits<kPositiveOnly>(kPass);
            const unsigned int fixed = kPass == 0 ? 0u : (state->prefix >> fixed_shift);
            const unsigned int compact_mode = kPass == 0 ? (n <= kCompactCap ? 2u : 0u) : state->compact_valid;
            const size_t stride = static_cast<size_t>(gridDim.x) * kThreads;

            if constexpr (kPass == 0) {
                unsigned int counted = 0u;
                const bool do_compact = (compact_mode == 2u);
                for (size_t base_i = static_cast<size_t>(blockIdx.x) * kThreads; base_i < n; base_i += stride) {
                    const size_t i = base_i + threadIdx.x;
                    bool matched = false;
                    unsigned int key = 0u;
                    if (i < n) {
                        const float v = kIndexed ? values[indices[i]] : values[i];
                        if (!kPositiveOnly || v > 0.0f) {
                            matched = true;
                            key = encode_key<kPositiveOnly>(v);
                            ++counted;
                            atomicAdd(&shared_hist[(key >> shift) & digit_mask], 1u);
                        }
                    }
                    if (do_compact) {
                        warp_compact_key(matched, key, state, compact_buf);
                    }
                }
                if constexpr (kPositiveOnly) {
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        counted += __shfl_down_sync(0xffffffffu, counted, offset);
                    }
                    if ((threadIdx.x & 31) == 0 && counted != 0u) {
                        atomicAdd(&state->total, counted);
                    }
                }
            } else if constexpr (kPass == 1) {
                if (compact_mode == 2u) {
                    const unsigned int count = min(state->compact_count, kCompactCap);
                    for (unsigned int i = static_cast<unsigned int>(blockIdx.x) * kThreads + threadIdx.x;
                         i < count; i += static_cast<unsigned int>(gridDim.x) * kThreads) {
                        const unsigned int key = compact_buf[i];
                        if ((key >> fixed_shift) == fixed) {
                            atomicAdd(&shared_hist[(key >> shift) & digit_mask], 1u);
                        }
                    }
                } else {
                    const bool do_compact = (compact_mode == 1u);
                    for (size_t base_i = static_cast<size_t>(blockIdx.x) * kThreads; base_i < n; base_i += stride) {
                        const size_t i = base_i + threadIdx.x;
                        bool matched = false;
                        unsigned int key = 0u;
                        if (i < n) {
                            const float v = kIndexed ? values[indices[i]] : values[i];
                            if (!kPositiveOnly || v > 0.0f) {
                                key = encode_key<kPositiveOnly>(v);
                                if ((key >> fixed_shift) == fixed) {
                                    matched = true;
                                    atomicAdd(&shared_hist[(key >> shift) & digit_mask], 1u);
                                }
                            }
                        }
                        if (do_compact) {
                            warp_compact_key(matched, key, state, compact_buf);
                        }
                    }
                }
            } else {
                // kPass == 2: read linearly from L2-resident compact_buf whenever available.
                if (compact_mode != 0u) {
                    const unsigned int count = min(state->compact_count, kCompactCap);
                    for (unsigned int i = static_cast<unsigned int>(blockIdx.x) * kThreads + threadIdx.x;
                         i < count; i += static_cast<unsigned int>(gridDim.x) * kThreads) {
                        const unsigned int key = compact_buf[i];
                        if ((key >> fixed_shift) == fixed) {
                            atomicAdd(&shared_hist[(key >> shift) & digit_mask], 1u);
                        }
                    }
                } else {
                    for (size_t i = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x; i < n; i += stride) {
                        const float v = kIndexed ? values[indices[i]] : values[i];
                        if (kPositiveOnly && !(v > 0.0f))
                            continue;
                        const unsigned int key = encode_key<kPositiveOnly>(v);
                        if ((key >> fixed_shift) == fixed) {
                            atomicAdd(&shared_hist[(key >> shift) & digit_mask], 1u);
                        }
                    }
                }
            }

            __syncthreads();
            for (int b = static_cast<int>(threadIdx.x); b < bins; b += kThreads) {
                if (shared_hist[b] != 0u) {
                    atomicAdd(&hist[b], shared_hist[b]);
                }
            }
        }

        // Scan contiguous groups of bins in parallel. Integer prefix sums keep
        // the exact rank/tie ordering without any input-sized scratch storage.
        template <bool kPositiveOnly, int kPass>
        __global__ void pick_kernel(const size_t n,
                                    State* __restrict__ state,
                                    unsigned int* __restrict__ hist) {
            constexpr int bins = 1 << digit_bits<kPositiveOnly>(kPass);
            constexpr int items = bins / kThreads;
            using Scan = cub::BlockScan<unsigned int, kThreads>;
            __shared__ typename Scan::TempStorage scan_storage;
            // Publish an immutable snapshot: the winning thread writes the
            // global state for the next pass, never the rank being scanned.
            __shared__ unsigned int rank, prefix;
            if (threadIdx.x == 0) {
                if constexpr (kPass == 0) {
                    if constexpr (!kPositiveOnly) {
                        state->total = static_cast<unsigned int>(n);
                    }
                    rank = state->total / 2u;
                    prefix = 0u;
                    if (n <= kCompactCap) {
                        state->compact_valid = 2u;
                    } else {
                        state->compact_count = 0u;
                        state->compact_valid = 0u;
                    }
                } else {
                    rank = state->rank;
                    prefix = state->prefix;
                }
            }
            __syncthreads();
            unsigned int counts[items], below[items];
#pragma unroll
            for (int i = 0; i < items; ++i) {
                counts[i] = hist[threadIdx.x * items + i];
            }
            Scan(scan_storage).ExclusiveSum(counts, below);
            // All histogram loads and state reads must finish before either
            // buffer is overwritten by the selected lane.
            __syncthreads();
            for (int b = static_cast<int>(threadIdx.x); b < bins; b += kThreads) {
                hist[b] = 0u;
            }
#pragma unroll
            for (int i = 0; i < items; ++i) {
                if (rank >= below[i] && rank - below[i] < counts[i]) {
                    const unsigned int digit = static_cast<unsigned int>(threadIdx.x) * items + i;
                    const unsigned int selected = prefix | (digit << digit_shift<kPositiveOnly>(kPass));
                    state->prefix = selected;
                    state->rank = rank - below[i];
                    if constexpr (kPass == 0) {
                        if (n > kCompactCap) {
                            state->compact_valid = (counts[i] <= kCompactCap) ? 1u : 0u;
                        }
                    }
                    if constexpr (kPass == 2) {
                        state->value = decode_key<kPositiveOnly>(selected);
                    }
                }
            }
            if constexpr (kPass == 2) {
                if (threadIdx.x == 0 && state->total == 0u) {
                    state->value = 0.0f;
                }
            }
        }

        template <bool kPositiveOnly, bool kIndexed = false>
        void run(const float* values, const size_t n, State* state, unsigned int* hist,
                 unsigned int* compact_buf, cudaStream_t stream,
                 const uint32_t* indices = nullptr) {
            const int blocks = static_cast<int>(std::clamp<size_t>(
                (n + static_cast<size_t>(kThreads) * 16 - 1) / (static_cast<size_t>(kThreads) * 16), 1, 256));
            const int compact_blocks = static_cast<int>(std::clamp<size_t>(
                (std::min<size_t>(n, kCompactCap) + static_cast<size_t>(kThreads) * 8 - 1) /
                    (static_cast<size_t>(kThreads) * 8),
                1, 128));
            histogram_kernel<kPositiveOnly, 0, kIndexed><<<blocks, kThreads, 0, stream>>>(
                values, indices, n, state, hist, compact_buf);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.radix_select.histogram0");
            pick_kernel<kPositiveOnly, 0><<<1, kThreads, 0, stream>>>(n, state, hist);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.radix_select.pick0");
            const int pass1_blocks = (n <= kCompactCap) ? compact_blocks : blocks;
            histogram_kernel<kPositiveOnly, 1, kIndexed><<<pass1_blocks, kThreads, 0, stream>>>(
                values, indices, n, state, hist, compact_buf);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.radix_select.histogram1");
            pick_kernel<kPositiveOnly, 1><<<1, kThreads, 0, stream>>>(n, state, hist);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.radix_select.pick1");
            histogram_kernel<kPositiveOnly, 2, kIndexed><<<blocks, kThreads, 0, stream>>>(
                values, indices, n, state, hist, compact_buf);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.radix_select.histogram2");
            pick_kernel<kPositiveOnly, 2><<<1, kThreads, 0, stream>>>(n, state, hist);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.radix_select.pick2");
        }

        constexpr std::size_t kHeaderBytes = sizeof(State) + sizeof(unsigned int) * kBins;
        constexpr std::size_t kWorkspaceBytes = kHeaderBytes + sizeof(unsigned int) * kCompactCap;

        // The state, histogram, and 512 KiB L2 compaction buffer of one thread on one device.
        // Every pick pass clears the bins it read, so the next run only clears State (24 bytes).
        struct ThreadWorkspace {
            State* state = nullptr;
            unsigned int* hist = nullptr;
            unsigned int* compact_buf = nullptr;
            cudaEvent_t done = nullptr;    // recorded after the last run's last reader
            cudaStream_t stream = nullptr; // stream of the last run
            bool used = false;

            ThreadWorkspace() = default;
            ThreadWorkspace(const ThreadWorkspace&) = delete;
            ThreadWorkspace& operator=(const ThreadWorkspace&) = delete;
            ~ThreadWorkspace() {
                // Thread exit or process teardown: the runtime may already be gone,
                // so failures are dropped and cleared instead of raised.
                if (state != nullptr) {
                    (void)cudaFree(state);
                }
                if (done != nullptr) {
                    (void)cudaEventDestroy(done);
                }
                (void)cudaGetLastError();
            }
        };

        ThreadWorkspace& thread_workspace(cudaStream_t stream) {
            thread_local std::vector<std::unique_ptr<ThreadWorkspace>> per_device;
            int device = 0;
            LFS_CUDA_CHECK_MSG(cudaGetDevice(&device), "radix select workspace device");
            if (per_device.size() <= static_cast<std::size_t>(device)) {
                per_device.resize(static_cast<std::size_t>(device) + 1);
            }
            auto& slot = per_device[static_cast<std::size_t>(device)];
            if (!slot) {
                auto created = std::make_unique<ThreadWorkspace>();
                LFS_CUDA_CHECK_MSG(cudaEventCreateWithFlags(&created->done, cudaEventDisableTiming),
                                   "radix select workspace event");
                void* memory = nullptr;
                LFS_CUDA_CHECK_MSG(cudaMalloc(&memory, kWorkspaceBytes), "radix select workspace");
                created->state = static_cast<State*>(memory);
                created->hist = reinterpret_cast<unsigned int*>(static_cast<char*>(memory) + sizeof(State));
                created->compact_buf = reinterpret_cast<unsigned int*>(static_cast<char*>(memory) + kHeaderBytes);
                LFS_CUDA_CHECK_MSG(cudaMemsetAsync(memory, 0, kHeaderBytes, stream),
                                   "radix select workspace clear");
                slot = std::move(created);
            }
            return *slot;
        }

        // One run's use of the thread's workspace. A run on another stream than the
        // last waits for the last one's readers. The scope must cover every launch
        // that reads the state; an exception inside it leaves the histogram cleared.
        // A run captured into a graph owns a stream-ordered workspace instead: its
        // replays must not share the thread's, and its events stay in the graph.
        class Workspace {
        public:
            State* state = nullptr;
            unsigned int* hist = nullptr;
            unsigned int* compact_buf = nullptr;

            explicit Workspace(cudaStream_t stream)
                : stream_(stream),
                  exceptions_(std::uncaught_exceptions()) {
                if (capturing(stream)) {
                    captured_ = cuda_scratch::DeviceBuffer(kWorkspaceBytes, stream, "training.radix_select.workspace");
                    LFS_CUDA_CHECK_MSG(cudaMemsetAsync(captured_.get(), 0, kHeaderBytes, stream),
                                       "radix select workspace clear");
                    state = captured_.as<State>();
                    hist = reinterpret_cast<unsigned int*>(captured_.as<char>() + sizeof(State));
                    compact_buf = reinterpret_cast<unsigned int*>(captured_.as<char>() + kHeaderBytes);
                    return;
                }
                slot_ = &thread_workspace(stream);
                if (slot_->used && slot_->stream != stream) {
                    LFS_CUDA_CHECK_MSG(cudaStreamWaitEvent(stream, slot_->done, 0), "radix select workspace handoff");
                }
                LFS_CUDA_CHECK_MSG(cudaMemsetAsync(slot_->state, 0, sizeof(State), stream),
                                   "radix select state clear");
                state = slot_->state;
                hist = slot_->hist;
                compact_buf = slot_->compact_buf;
            }
            Workspace(const Workspace&) = delete;
            Workspace& operator=(const Workspace&) = delete;
            ~Workspace() {
                if (slot_ == nullptr) {
                    return;
                }
                // A run cut short may leave counted bins behind.
                if (std::uncaught_exceptions() > exceptions_) {
                    (void)cudaMemsetAsync(slot_->hist, 0, sizeof(unsigned int) * kBins, stream_);
                }
                if (cudaEventRecord(slot_->done, stream_) == cudaSuccess) {
                    slot_->stream = stream_;
                    slot_->used = true;
                    return;
                }
                // Without the event the next run cannot order itself after this one.
                (void)cudaGetLastError();
                (void)cudaStreamSynchronize(stream_);
                (void)cudaGetLastError();
                slot_->used = false;
            }

        private:
            // A failed query takes the stream-ordered path, which is always safe.
            [[nodiscard]] static bool capturing(cudaStream_t stream) {
                cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return true;
                }
                return status != cudaStreamCaptureStatusNone;
            }

            ThreadWorkspace* slot_ = nullptr;
            cuda_scratch::DeviceBuffer captured_;
            cudaStream_t stream_;
            int exceptions_;
        };
    } // namespace radix_select

    __global__ void div_by_positive_median_or_zero_kernel(
        float* __restrict__ data, size_t n, const radix_select::State* __restrict__ median) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n)
            return;
        const float v = data[i];
        if (median->total == 0u || isnan(v)) {
            data[i] = 0.0f;
            return;
        }
        data[i] = v / fmaxf(median->value, 1e-9f);
    }

    float launch_select_median(const float* values, const size_t n, cudaStream_t stream) {
        stream = resolve_stream(stream);
        if (n == 0 || values == nullptr) {
            return 0.0f;
        }
        LFS_ASSERT_MSG(n <= static_cast<size_t>(std::numeric_limits<unsigned int>::max()),
                       "median selection input exceeds the 32-bit count limit");
        radix_select::Workspace workspace(stream);
        radix_select::run<false>(values, n, workspace.state, workspace.hist, workspace.compact_buf, stream);
        radix_select::State result{};
        LFS_CUDA_CHECK_MSG(
            cudaMemcpyAsync(&result, workspace.state, sizeof(result), cudaMemcpyDeviceToHost, stream),
            "median selection readback");
        LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "median selection sync");
        return result.value;
    }

    float launch_select_positive_median(const float* values, const size_t n, cudaStream_t stream) {
        stream = resolve_stream(stream);
        if (n == 0 || values == nullptr) {
            return 0.0f;
        }
        LFS_ASSERT_MSG(n <= static_cast<size_t>(std::numeric_limits<unsigned int>::max()),
                       "positive-median input exceeds the 32-bit count limit");
        radix_select::Workspace workspace(stream);
        radix_select::run<true>(values, n, workspace.state, workspace.hist, workspace.compact_buf, stream);
        radix_select::State result{};
        LFS_CUDA_CHECK_MSG(
            cudaMemcpyAsync(&result, workspace.state, sizeof(result), cudaMemcpyDeviceToHost, stream),
            "positive median readback");
        LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "positive median sync");
        return result.total == 0u ? 0.0f : result.value;
    }

    void launch_normalize_by_positive_median(float* data, size_t n, cudaStream_t stream) {
        stream = resolve_stream(stream);
        if (n == 0 || data == nullptr)
            return;
        LFS_ASSERT_MSG(n <= static_cast<size_t>(std::numeric_limits<unsigned int>::max()),
                       "positive-median input exceeds the 32-bit count limit");

        // radix_select<true> already skips NaN via `!(v > 0.0f)`, and div_by_positive_median_or_zero_kernel
        // zeroes NaNs in the same pass, eliminating the standalone zero_nan_kernel launch (-33 MB @ 4K).
        radix_select::Workspace workspace(stream);
        radix_select::run<true>(data, n, workspace.state, workspace.hist, workspace.compact_buf, stream);
        constexpr int block = 256;
        const int grid = static_cast<int>((n + block - 1) / block);
        div_by_positive_median_or_zero_kernel<<<grid, block, 0, stream>>>(data, n, workspace.state);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.div_by_median");
    }

    __global__ void accumulate_edge_scores_sparse_kernel(
        float* __restrict__ view_scores,
        float* __restrict__ score_sum,
        const bool* __restrict__ frozen_mask,
        const size_t frozen_n,
        const uint32_t* __restrict__ visible_indices,
        const size_t n_visible,
        const radix_select::State* __restrict__ median) {
        const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (k >= n_visible)
            return;
        const uint32_t prim = visible_indices[k];
        const float val = view_scores[prim];
        if (val == 0.0f)
            return;
        view_scores[prim] = 0.0f;
        if (median->total == 0u || isnan(val))
            return;
        if (frozen_mask != nullptr && prim < frozen_n && frozen_mask[prim])
            return;
        score_sum[prim] += val / fmaxf(median->value, 1e-9f);
    }

    void launch_normalize_and_accumulate_edge_scores_sparse(
        float* view_scores,
        float* score_sum,
        const bool* frozen_mask,
        const size_t frozen_n,
        const uint32_t* visible_indices,
        const size_t n_visible,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        if (n_visible == 0 || view_scores == nullptr || score_sum == nullptr || visible_indices == nullptr)
            return;
        LFS_ASSERT_MSG(n_visible <= static_cast<size_t>(std::numeric_limits<unsigned int>::max()),
                       "positive-median input exceeds the 32-bit count limit");

        radix_select::Workspace workspace(stream);
        radix_select::run<true, true>(view_scores, n_visible, workspace.state, workspace.hist, workspace.compact_buf,
                                      stream, visible_indices);
        constexpr int kBlock = 256;
        const int grid = static_cast<int>((n_visible + kBlock - 1) / kBlock);
        accumulate_edge_scores_sparse_kernel<<<grid, kBlock, 0, stream>>>(
            view_scores, score_sum, frozen_mask, frozen_n, visible_indices, n_visible, workspace.state);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.accumulate_edge_scores_sparse");
    }

    namespace {
        __global__ void accumulate_projected_screen_share_kernel(
            const int32_t* __restrict__ radii, const float* __restrict__ means2d,
            float* shares, size_t n, uint32_t width, uint32_t height) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n || radii[2 * i] <= 0 || radii[2 * i + 1] <= 0)
                return;
            const float x = means2d[2 * i], y = means2d[2 * i + 1];
            const float rx = radii[2 * i], ry = radii[2 * i + 1];
            const float dx = fmaxf(0.f, fminf(float(width), x + rx) - fmaxf(0.f, x - rx));
            const float dy = fmaxf(0.f, fminf(float(height), y + ry) - fmaxf(0.f, y - ry));
            const float share = (dx / float(width)) * (dy / float(height));
            // One writer per splat, once per frame on the training stream.
            // Retain the maximum across views until the strategy resets it.
            shares[i] = fmaxf(shares[i], share);
        }
    } // namespace

    void launch_accumulate_projected_screen_share(
        const int32_t* radii, const float* means2d,
        float* shares, size_t n, uint32_t width, uint32_t height, cudaStream_t stream) {
        if (n == 0 || width == 0 || height == 0)
            return;
        accumulate_projected_screen_share_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
            radii, means2d, shares, n, width, height);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.accumulate_projected_screen_share");
    }

    namespace {
        __global__ void clip_log_scale_by_screen_share_kernel(
            float* __restrict__ log_scales,
            const float* __restrict__ max_share,
            const bool* __restrict__ frozen_mask,
            size_t frozen_n,
            float limit,
            size_t n) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            if (frozen_mask != nullptr && i < frozen_n && frozen_mask[i])
                return;
            const float share = max_share[i];
            if (!(share > limit))
                return;
            const float delta = fminf(logf(share / limit), logf(1.5f));
            float scale[3] = {
                log_scales[i * 3 + 0],
                log_scales[i * 3 + 1],
                log_scales[i * 3 + 2]};
            const unsigned int axis = get_max_value_index(scale).x;
            log_scales[i * 3 + axis] -= delta;
        }
    } // namespace

    void launch_clip_log_scale_by_screen_share(
        float* log_scales,
        const float* max_share,
        const bool* frozen_mask,
        size_t frozen_n,
        float limit,
        size_t n,
        cudaStream_t stream) {
        LFS_ASSERT_MSG(log_scales != nullptr && max_share != nullptr,
                       "screen-share clip requires log_scales and max_share");
        if (n == 0 || !(limit > 0.0f) || !(limit < 1.0f))
            return;
        stream = lfs::resolve_stream(stream);
        constexpr int kBlock = 256;
        const int blocks = static_cast<int>((n + kBlock - 1) / kBlock);
        clip_log_scale_by_screen_share_kernel<<<blocks, kBlock, 0, stream>>>(
            log_scales, max_share, frozen_mask, frozen_n, limit, n);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.clip_screen_share");
    }

} // namespace lfs::training::kernels
