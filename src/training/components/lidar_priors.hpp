/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include "lfs/training/ops/lidar.hpp"

#include <cstddef>
#include <functional>
#include <memory>

namespace lfs::training {

    // The LiDAR cloud of a capture as training supervises with it: the backend's LidarOps with their state.
    class LidarPriors {
    public:
        // Null when the backend has no LiDAR ops or cannot use the cloud.
        [[nodiscard]] static std::unique_ptr<LidarPriors> create(const core::Tensor& points,
                                                                 const core::Tensor& normals,
                                                                 const core::Tensor& reflectivity,
                                                                 const gpu_ops::LidarConfig& config);

        [[nodiscard]] const gpu_ops::LidarOps& ops() const noexcept { return *ops_; }
        [[nodiscard]] gpu_ops::BackendState& state() noexcept { return *state_; }
        [[nodiscard]] gpu_ops::LidarInfo info() const { return ops_->info(*state_); }
        [[nodiscard]] bool has_support_shell() const { return info().support_shell; }
        [[nodiscard]] bool has_solid_field() const { return info().solid_field; }
        [[nodiscard]] gpu_ops::LidarSplatMasks& masks() { return ops_->splat_masks(*state_); }
        // A Float32 view into projection scratch, invalid when it does not fit.
        [[nodiscard]] core::Tensor borrow_scratch(const std::size_t offset, const core::TensorShape& shape) {
            return ops_->borrow_scratch(*state_, offset, shape);
        }

        // Visits every per-splat mask of `rows` rows, so that they move with the splats.
        void for_each_splat_mask(const std::function<void(core::Tensor&)>& visit, std::size_t rows);

    private:
        LidarPriors(const gpu_ops::LidarOps& ops, gpu_ops::State state)
            : ops_(&ops),
              state_(std::move(state)) {}

        const gpu_ops::LidarOps* ops_;
        gpu_ops::State state_;
    };

} // namespace lfs::training
