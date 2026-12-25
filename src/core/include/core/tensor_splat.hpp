/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/export.hpp"
#include "core/skybox_contraction.hpp"
#include "core/splat_transform_math.hpp"
#include "core/tensor_fwd.hpp"
namespace lfs::core {
    // Transform covariance axes by a row-major affine linear part. Inputs are
    // Float32 [N,3] log scales and [N,4] wxyz quaternions. Outputs must be
    // contiguous and distinct; input/output aliasing is supported.
    LFS_CORE_API void affine_splat_geometry(const splat_transform::LinearTransform& linear,
                                            const Tensor& scales, const Tensor& rotations,
                                            Tensor& output_scales, Tensor& output_rotations);
    // Same covariance transform with one row-major Float32 [N,9] matrix per splat.
    LFS_CORE_API void affine_splat_geometry(const Tensor& linear,
                                            const Tensor& scales, const Tensor& rotations,
                                            Tensor& output_scales, Tensor& output_rotations);
    // Contracts the rows beyond the inner radius in place and returns a Bool [N] mask of those it moved.
    // `deleted` is a Bool [N] mask of rows to leave alone, or an invalid tensor. All rows are contiguous Float32.
    LFS_CORE_API Tensor contract_splat_rows(const splat_transform::SkyboxContraction& contraction,
                                            Tensor& means, Tensor& scales, Tensor& rotations, const Tensor& deleted);
} // namespace lfs::core
