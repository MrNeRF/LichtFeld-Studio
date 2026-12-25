/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lidar_priors.hpp"

#include "core/tensor_backend.hpp"
#include "lfs/training/ops/registry.hpp"

namespace lfs::training {

    std::unique_ptr<LidarPriors> LidarPriors::create(const core::Tensor& points, const core::Tensor& normals,
                                                     const core::Tensor& reflectivity,
                                                     const gpu_ops::LidarConfig& config) {
        const auto* const ops = training_ops(core::default_gpu_backend()).lidar;
        if (!ops)
            return nullptr;
        auto state = ops->create();
        if (!ops->initialize(*state, points, normals, reflectivity, config))
            return nullptr;
        return std::unique_ptr<LidarPriors>(new LidarPriors(*ops, std::move(state)));
    }

    void LidarPriors::for_each_splat_mask(const std::function<void(core::Tensor&)>& visit, const std::size_t rows) {
        auto& splats = masks();
        for (auto* const mask : {&splats.core, &splats.raw_support, &splats.solid_band, &splats.bridge_candidate,
                                 &splats.flat_class, &splats.planar_surfel, &splats.zone_b_supported,
                                 &splats.zone_flags})
            if (mask->is_valid() && mask->ndim() > 0 && mask->shape()[0] == rows && mask->is_contiguous())
                visit(*mask);
    }

} // namespace lfs::training
