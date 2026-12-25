/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/cuda_types.hpp"
#include "core/skybox_contraction.hpp"
#include "core/splat_transform_math.hpp"
#include <cstddef>

namespace lfs::core::cuda {
    void transform_splat_geometry(const splat_transform::LinearTransform& matrix,
                                  const float* scales, const float* rotations,
                                  float* out_scales, float* out_rotations,
                                  std::size_t count, cudaStream_t stream, const float* matrices = nullptr);

    // Runs splat_transform::contract_splat over the rows that `deleted` (nullable) keeps and writes 1 to
    // `moved` for each row it moved, 0 for the others.
    void contract_splats_into_skybox(const splat_transform::SkyboxContraction& params,
                                     float* means, float* scales, float* rotations,
                                     const unsigned char* deleted, unsigned char* moved,
                                     std::size_t count, cudaStream_t stream);
} // namespace lfs::core::cuda
