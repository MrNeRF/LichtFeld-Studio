/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/tensor.hpp"

namespace lfs::core::cuda {

    /// MRNF initial scales on the current stream. Every row of `scaling` [N, 3] receives, in all three
    /// columns, log(clamp((d1 + d2) / 4, 1e-3, max_scale)) where d1 and d2 are the exact distances to the
    /// two nearest other points of `means` [N, 3] and max_scale is a tenth of the median per-axis extent
    /// of the central 75% of finite coordinates (at least 1e-3). Requires N >= 3.
    LFS_CUDA_API void mrnf_knn_log_scales(const Tensor& means, Tensor& scaling);

    /// Mean Euclidean distance to up to 3 nearest non-coincident (d^2 > 1e-8) points among the 4
    /// closest points of `means` [N, 3] (including self), written to `out_distances` [N] Float32.
    /// Points with no neighbor beyond 1e-8 receive 0.01f. Matches CPU nanoflann reference.
    LFS_CUDA_API void mean_knn_distances(const Tensor& means, Tensor& out_distances);

    /// Estimate unit surface normals [N, 3] Float32 on GPU via k-nearest-neighbor local PCA
    /// using the Morton BVH over `means` [N, 3]. Falls back to (0, 1, 0) for degenerate neighborhoods.
    /// If `out_planarity` is non-null (Float32 [N] CUDA), writes local planarity clamp(1 - lam0 / lam1, 0, 1).
    /// If `out_linearity` is non-null (Float32 [N] CUDA), writes local linearity clamp((lam2 - lam1) / lam2, 0, 1).
    /// If `out_major_axis` is non-null (Float32 [N, 3] CUDA), writes unit principal eigenvector e2.
    LFS_CUDA_API void estimate_knn_normals(
        const Tensor& means,
        Tensor& out_normals,
        Tensor* out_planarity = nullptr,
        Tensor* out_linearity = nullptr,
        Tensor* out_major_axis = nullptr);

    /// Orient Gaussians as flat surfels aligned to surface normals (`normals` [N, 3], or estimated
    /// via GPU kNN PCA when invalid/empty). When `geometry_adaptive` is true (and N >= 32),
    /// initializes 1D linear structures (linearity >= 0.60) as needles aligned to their principal
    /// axis, planar surfaces (planarity >= 0.65) as flat discs aligned to surface normal, and
    /// remaining volumetric/corner points isotropically.
    LFS_CUDA_API void init_flat_surfel_rotations_and_scales(
        const Tensor& means,
        const Tensor& normals,
        Tensor& scaling,
        Tensor& rotation,
        float flat_ratio,
        float tangent_scale_mult = 1.0f,
        float min_scale = 1e-4f,
        bool geometry_adaptive = false,
        bool prefer_planar_over_rod = false);

    /// Enforce disk-like flatness in-place on log-scales [N, 3]: clamps each non-frozen Gaussian's
    /// smallest log-scale axis s_min <= max(s_mid + log(max_flatness_ratio), min_log_scale),
    /// where s_mid is the median of the three log-scale axes. When `active_mask` is valid/non-empty,
    /// only rows with `i < active_mask.numel() && active_mask[i]` are clamped. When
    /// `skip_rods_and_isotropic` is true, 1D rods (s_max / s_mid >= 2.5) and near-isotropic
    /// volumetric blobs (s_mid / s_min < 1.25 and s_max / s_mid < 1.25) are spared so twigs,
    /// wires, foliage, and unoriented blobs are never pinched into arbitrary-axis blades.
    /// No-op if max_flatness_ratio <= 0 or >= 1.
    LFS_CUDA_API void enforce_flat_scales(
        Tensor& scaling,
        const Tensor& frozen_mask,
        float max_flatness_ratio,
        float min_log_scale = -11.512925f,
        const Tensor& active_mask = Tensor(),
        bool skip_rods_and_isotropic = false);

    /// Normalize or repair degenerate/overflowed quaternions on non-deleted, non-frozen rows only.
    /// Soft-deleted rows (`deleted_mask[i] == true`) are never modified so MRNF's zero-quaternion
    /// forward-culling tombstone invariant is preserved.
    LFS_CUDA_API void sanitize_live_rotations(
        Tensor& rotation,
        const Tensor& frozen_mask,
        const Tensor& deleted_mask);

} // namespace lfs::core::cuda
