// densification_kernels.hpp
/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/camera_clearance.cuh"
#include "lfs/training/support_envelope.cuh"
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    /**
     * @brief Custom CUDA kernels for Gaussian densification (LAS path).
     *
     * Long-axis split densification kernels minimize intermediate allocations.
     */

    /**
     * @brief In-place Long-Axis-Split selected Gaussians
     *
     * Modifies original Gaussians in-place for first split result,
     * writes second split result to separate output arrays.
     *
     * This kernel is designed for soft-deletion mode where kept Gaussians
     * remain in their original positions (no compaction).
     *
     * Output layout:
     * - First split result: written back to original positions (in-place)
     * - Second split result: written to second_* arrays [num_split, ...]
     *
     * @param positions Input/output positions [N, 3] - modified in-place for split Gaussians
     * @param rotations Input/output rotations [N, 4] - unchanged (same rotation for both splits)
     * @param scales Input/output scales [N, 3] - modified in-place for split Gaussians
     * @param sh0 Input SH degree 0 [N, 3] - unchanged
     * @param shN Input SH higher degrees [N, shN_dim] - unchanged
     * @param opacities Input/output opacities [N, 1]
     * @param second_positions Output positions for second split [num_split, 3]
     * @param second_rotations Output rotations for second split [num_split, 4]
     * @param second_scales Output scales for second split [num_split, 3]
     * @param second_sh0 Output SH degree 0 for second split [num_split, 3]
     * @param second_shN Output SH higher degrees for second split [num_split, shN_dim]
     * @param second_opacities Output opacities for second split [num_split, 1]
     * @param split_indices Indices of Gaussians to split [num_split]
     * @param num_split Number of Gaussians to split
     * @param shN_dim SH higher degree dimension
     * @param stream CUDA stream
     * @param conserve_axis_scale 0: the long axis halves, the two shorter axes take
     *        LONG_AXIS_SPLIT_CROSS_AXIS_SCALE and both children LONG_AXIS_SPLIT_OPACITY_SCALE x the
     *        parent's opacity. > 0: the longest and the smallest axis take this factor, the middle
     *        axis is kept, and each child gets opacity 1 - sqrt(1 - o), so that the two children
     *        composite back to the parent's opacity o.
     */
    inline constexpr float LONG_AXIS_SPLIT_CROSS_AXIS_SCALE = 0.85f;
    inline constexpr float LONG_AXIS_SPLIT_OPACITY_SCALE = 0.6f;
    inline constexpr float SURFEL_SPLIT_LONG_SCALE = 0.60f;
    inline constexpr float SURFEL_SPLIT_MID_SCALE = 0.85f;
    inline constexpr float SURFEL_SPLIT_OFFSET_SCALE = 0.45f;
    inline constexpr float SURFEL_SPLIT_MAX_OPACITY = 0.85f;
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
        cudaStream_t stream = nullptr,
        float conserve_axis_scale = 0.0f,
        bool preserve_opacity = false,
        const bool* surfel_split_mask = nullptr,
        size_t surfel_split_mask_size = 0,
        const lfs::training::mrnf_strategy::CameraClearanceParams* camera_clearance = nullptr,
        const lfs::training::mrnf_strategy::SupportEnvelopeParams* support_envelope = nullptr,
        bool coverage_conserving_3d = false);

    // Sibling in-place split kernel for mixed regular + persistent-oversize slab reserve batches.
    // Rows with slab_split_mask[src_idx] == true use analytical mass-and-center-alpha-conserving
    // subdivision (and alternate rod middle-axis splits on thin poles/posts); all other rows
    // execute the exact same rule as launch_long_axis_split_gaussians_inplace.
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
        cudaStream_t stream = nullptr,
        float conserve_axis_scale = 0.0f,
        bool preserve_opacity = false,
        const bool* surfel_split_mask = nullptr,
        size_t surfel_split_mask_size = 0,
        const lfs::training::mrnf_strategy::CameraClearanceParams* camera_clearance = nullptr,
        const lfs::training::mrnf_strategy::SupportEnvelopeParams* support_envelope = nullptr);

    /**
     * fused free-slot write.
     *
     * For each i in [0, n_fill): writes child row i into param row target_indices[i]
     * (means/rot/scale/sh0/opacity), zeros up to 12 Adam per-primitive scale buffers
     * at that index, and sets free_mask[target]=false.
     *
     * sh0 layout: source is always 3 floats per row (flat). Destination is either
     * [N,3] (sh0_dst_stride3=true) or [N,1,3] contiguous (false → write 3 floats at
     * index*3 still works for [N,1,3] since middle dim is 1).
     * opacity_dim: 0 → [N], 1 → [N,1].
     * adam_scale_ptrs: nullable array of length n_adam_scales; each is [N] float.
     */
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
        cudaStream_t stream = nullptr);

    /**
     * Zero Adam per-primitive scales at indices (quantized moments dequant to 0).
     * Used for parent-split reset without a full free-slot write.
     */
    void launch_zero_adam_scales_at_indices(
        const int64_t* indices,
        size_t n_indices,
        float* const* adam_scale_ptrs,
        int n_adam_scales,
        size_t N,
        cudaStream_t stream = nullptr);

    /**
     * pack up to 4 host-needed counts into one device buffer for a
     * single D2H. Each input may be null (skipped → out[i]=0).
     *   slot 0/1: count of true bools over n_bool0/1
     *   slot 2/3: count of strictly-positive floats over n_f0/1
     */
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
        cudaStream_t stream = nullptr);

    /**
     * Zero NaNs, then divide data in-place by max(median, 1e-9) where the
     * median is the (count/2)-th smallest positive value, found by an exact
     * radix select (no sort, no per-element scratch). All-zero when no value
     * is positive.
     */
    void launch_normalize_by_positive_median(
        float* data,
        size_t n,
        cudaStream_t stream = nullptr);

    /**
     * Sparse equivalent of normalize_by_positive_median + zero_frozen + score_sum.add_(view_scores)
     * + view_scores.zero_() when only indices in visible_indices[0..n_visible) can be non-zero.
     * Leaves view_scores completely zeroed after completion.
     */
    void launch_normalize_and_accumulate_edge_scores_sparse(
        float* view_scores,
        float* score_sum,
        const bool* frozen_mask,
        size_t frozen_n,
        const uint32_t* visible_indices,
        size_t n_visible,
        cudaStream_t stream = nullptr);

    /// Exact (n/2)-th smallest of all n values in cub::DeviceRadixSort float
    /// order. Synchronizes the stream to return the value.
    [[nodiscard]] float launch_select_median(const float* values, size_t n, cudaStream_t stream);

    /// The median launch_normalize_by_positive_median divides by, without
    /// touching the values: 0 when none is positive. Synchronizes the stream.
    [[nodiscard]] float launch_select_positive_median(const float* values, size_t n, cudaStream_t stream);

    /// Accumulate the image-clipped projected bounding rectangle area / image area.
    /// radii and means2d are [N, 2]; zero radii exclude culled splats. Call once
    /// per completed training frame, independently of tile batching.
    void launch_accumulate_projected_screen_share(
        const int32_t* radii, const float* means2d,
        float* shares, size_t n, uint32_t width, uint32_t height, cudaStream_t stream);

    /// Subtract min(log(share/limit), log(1.5)) from the longest log-scale axis
    /// when share > limit. The other two axes are left unchanged.
    void launch_clip_log_scale_by_screen_share(
        float* log_scales, // [N, 3]
        const float* max_share,
        const bool* frozen_mask,
        size_t frozen_n,
        float limit,
        size_t n,
        cudaStream_t stream = nullptr);

} // namespace lfs::training::kernels
