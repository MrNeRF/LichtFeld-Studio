/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"

#include <cstddef>
#include <vector>

namespace lfs::training::losses {

    /// Lazy workspace for ROI/segment mask preprocess (allocation-free steady state).
    struct MaskPreprocessWorkspace {
        lfs::core::Tensor photometric_weight;   // [H,W] Float32
        lfs::core::Tensor censored_weight;      // [H,W] Float32
        lfs::core::Tensor normal_erode_temp;    // [H,W] Float32
        lfs::core::Tensor normal_weight;        // [H,W] Float32
        lfs::core::Tensor grad_alpha;           // [H,W] Float32
        lfs::core::Tensor loss_scalar;          // [1] Float32
        lfs::core::Tensor censored_loss_scalar; // [1] Float32
        lfs::core::Tensor reduce_temp;          // [1024] Float32

        // Reserve the photometric plane alone. Alpha and clipping have independent lifetimes.
        void ensure_size(size_t height, size_t width);
    };

    struct MaskOpacityPenalty {
        lfs::core::Tensor loss;
        lfs::core::Tensor grad_alpha;
    };

    // -------------------------------------------------------------------------
    // Fused single-kernel preprocess path.
    // -------------------------------------------------------------------------

    /// Fuse SegmentAndIgnore photometric band remap (or BinaryGt0) + optional ROI
    /// into `ws.photometric_weight`. Returns a view of that buffer.
    /// `require_float` also materializes binary byte masks for normal kernels.
    /// When `user_mask` is invalid, returns `roi_weight` (or empty) without writes.
    [[nodiscard]] lfs::core::Tensor fuse_photometric_mask_weight(
        MaskPreprocessWorkspace& ws,
        const lfs::core::Tensor& user_mask,
        const lfs::core::Tensor& roi_weight,
        bool segment_and_ignore,
        bool require_float = false);

    /// Zeroes `values` [H,W] wherever the mask gives no photometric weight.
    void zero_where_unweighted(lfs::core::Tensor& values, const lfs::core::Tensor& mask, bool segment_and_ignore);

    /// Canny edge guidance excludes masked pixels before positive-median normalization.
    void compute_edge_weight_map(const lfs::core::Tensor& image,
                                 const lfs::core::Tensor& mask,
                                 bool segment_and_ignore,
                                 lfs::core::Tensor& edges,
                                 bool normalize_median = true);

    /// Erode the ignore band of `user_mask` by `radius` pixels (without eroding image
    /// borders or ROI validity) and gate `base_normal_weight` into `ws.normal_weight`.
    /// Prevents patch-based normal priors from bleeding across masked-out occluder edges.
    [[nodiscard]] lfs::core::Tensor erode_normal_ignore_halo(
        MaskPreprocessWorkspace& ws,
        const lfs::core::Tensor& base_normal_weight,
        const lfs::core::Tensor& user_mask,
        bool segment_and_ignore,
        int radius);

    /// Fuse Segment / SegmentAndIgnore opacity-penalty band + pow + mean/grad.
    [[nodiscard]] MaskOpacityPenalty fuse_mask_opacity_penalty(
        MaskPreprocessWorkspace& ws,
        const lfs::core::Tensor& alpha,
        const lfs::core::Tensor& mask_raw,
        const lfs::core::Tensor& roi_weight,
        float power,
        float scale,
        bool segment_and_ignore);

    /// Fuse AlphaConsistent abs/sign + mean + grad (weight typically 10.0f).
    [[nodiscard]] MaskOpacityPenalty fuse_alpha_consistent(
        MaskPreprocessWorkspace& ws,
        const lfs::core::Tensor& alpha,
        const lfs::core::Tensor& mask,
        const lfs::core::Tensor& roi_weight,
        float weight);

    /// Multiply an optional base photometric weight [H,W] by smooth GT shadow/highlight
    /// sensor-clipping weights into `ws.censored_weight`. Leaves `base_weight` unmodified.
    [[nodiscard]] lfs::core::Tensor apply_censored_clipping_weight(
        MaskPreprocessWorkspace& ws,
        const lfs::core::Tensor& base_weight,
        const lfs::core::Tensor& gt_image);

    /// Accumulate one-sided shadow/highlight clipping hinge gradient directly into
    /// `grad_corrected` [3,H,W] and return the GPU scalar hinge loss [1].
    [[nodiscard]] lfs::core::Tensor add_censored_clipping_hinge(
        MaskPreprocessWorkspace& ws,
        const lfs::core::Tensor& corrected,
        const lfs::core::Tensor& gt_image,
        const lfs::core::Tensor& base_weight,
        lfs::core::Tensor& grad_corrected,
        float weight);

} // namespace lfs::training::losses
