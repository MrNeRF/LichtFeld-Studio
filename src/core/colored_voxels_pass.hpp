/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/colored_voxels.hpp"
#include "core/tensor.hpp"

#include <optional>

// The parts the host and CUDA surface passes share. Tensors stay on the device they come from.
namespace lfs::core::voxel {

    struct SurfaceFilter {
        Tensor values; // One per surface; a surface above the limit is an outlier.
        float limit = 0;
    };
    // Surfaces far larger than the others; empty when there are too few to tell.
    [[nodiscard]] std::optional<float> surfaceAreaLimit(const Tensor& log_area);
    // Surfaces far from the median center of [6, N] bounds.
    [[nodiscard]] std::optional<SurfaceFilter> surfaceRadiusFilter(const Tensor& bounds);
    // The grid around [6, N] bounds.
    [[nodiscard]] Grid surfaceGridOf(const Tensor& bounds, const CollisionSettings& settings, const SurfaceOptions& options);
    [[nodiscard]] bool hasCrop(const SurfaceOptions& options);

#if LFS_HAS_CUDA
    // Expects the settings and source shapes voxelizeColors() has checked.
    [[nodiscard]] ColoredVoxels voxelizeColorsCuda(const SplatData& data, const CollisionSettings& settings, const glm::mat4& world,
                                                   std::stop_token stop, const ProgressCallback& progress, const SurfaceOptions& options);
#endif

} // namespace lfs::core::voxel
