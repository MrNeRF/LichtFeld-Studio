/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/splat_transform_math.hpp"
#include <cstddef>
#include <cuda_runtime.h>

namespace lfs::core::cuda {
    void transform_splat_geometry(const splat_transform::LinearTransform& matrix,
                                  const float* scales, const float* rotations,
                                  float* out_scales, float* out_rotations,
                                  std::size_t count, cudaStream_t stream);
    // Per-axis min/max over finite rows that `deleted` (nullable) keeps, reduced
    // into six device words of `scratch`. False when no row qualifies.
    bool splat_position_bounds(const float* means, const unsigned char* deleted, std::size_t count,
                               unsigned* scratch, float out_min[3], float out_max[3], cudaStream_t stream);

    // Smoothly contracts finite live Gaussians beyond r0 = 0.5 * r_c into the interior of the
    // skybox sphere (radius < r_c) using the C^1 monotone map g(r) = r_c - r0^2 / r and exact
    // local Jacobian covariance transform via splat_transform::affine_geometry.
    // `linear_m2s` is the row-major 3x3 linear part L of model_to_skybox, `trans_m2s` its translation t,
    // and `linear_s2m` is L^{-1}. When `is_identity` is true, L = L^{-1} = I and t = 0.
    // Writes 1 to `out_moved[i]` (when non-null) for each contracted row and 0 otherwise.
    void contract_splats_into_skybox_cuda(
        float* means,
        float* scales_raw,
        float* rotations_raw,
        const unsigned char* deleted,
        unsigned char* out_moved,
        std::size_t count,
        const float center[3],
        float r_c,
        float r0,
        const double linear_m2s[9],
        const double trans_m2s[3],
        const double linear_s2m[9],
        bool is_identity,
        cudaStream_t stream);
} // namespace lfs::core::cuda
