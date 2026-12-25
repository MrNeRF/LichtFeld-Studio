/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/splat_data.hpp"
#include "core/temporal_motion.hpp"
#include "core/tensor.hpp"
#include "lfs/training/ops/temporal.hpp"
#include "optimizer/adam_optimizer.hpp"

#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>
#include <vector>

namespace lfs::training {
    // A model moved by the temporal motion of its splats. Tests render posed() and chain the gradients the optimizer
    // of posed() collected back to the canonical splats and their motion.
    class MovingSplats {
    public:
        MovingSplats(const lfs::gpu_ops::TemporalOps& ops, const core::SplatData& model, std::span<const core::TemporalMotion> rows,
                     const double seconds)
            : ops_(ops),
              seconds_(seconds),
              means_(model.means_raw()),
              rotations_(model.rotation_raw()),
              logits_(model.opacity_raw()) {
            static_assert(std::is_trivially_copyable_v<core::TemporalMotion> && sizeof(core::TemporalMotion) % sizeof(int32_t) == 0);
            auto host = core::Tensor::empty({rows.size(), kWords}, core::Device::CPU, core::DataType::Int32);
            std::memcpy(host.ptr<int32_t>(), rows.data(), rows.size_bytes());
            motion_ = host.to(core::Device::GPU);
            motion_gradient_ = core::Tensor::zeros_like(motion_);
            means_gradient_ = core::Tensor::zeros_like(means_);
            rotations_gradient_ = core::Tensor::zeros_like(rotations_);
            logits_gradient_ = core::Tensor::zeros_like(logits_);
            auto means = core::Tensor::empty(means_.shape(), core::Device::GPU);
            auto rotations = core::Tensor::empty(rotations_.shape(), core::Device::GPU);
            auto logits = core::Tensor::empty(logits_.shape(), core::Device::GPU);
            ops_.deform({means_, rotations_, logits_}, motion_, seconds_, {means, rotations, logits}, 1.0, 0.0);
            posed_ = core::SplatData(model.get_max_sh_degree(), means, model.sh0_raw(), model.shN_raw(), model.scaling_raw(),
                                     rotations, logits, model.get_scene_scale());
        }

        [[nodiscard]] core::SplatData& posed() { return posed_; }

        void accumulate(AdamOptimizer& optimizer) {
            ops_.backward({means_, rotations_, logits_}, motion_, seconds_,
                          {optimizer.get_grad(ParamType::Means), optimizer.get_grad(ParamType::Rotation),
                           optimizer.get_grad(ParamType::Opacity)},
                          {means_gradient_, rotations_gradient_, logits_gradient_}, motion_gradient_);
        }

        [[nodiscard]] std::vector<float> means_gradient() const { return means_gradient_.cpu().to_vector(); }
        [[nodiscard]] std::vector<float> rotations_gradient() const { return rotations_gradient_.cpu().to_vector(); }
        [[nodiscard]] std::vector<float> logits_gradient() const { return logits_gradient_.cpu().to_vector(); }
        [[nodiscard]] std::vector<core::TemporalMotion> motion_gradient() const {
            const auto host = motion_gradient_.cpu();
            std::vector<core::TemporalMotion> rows(host.size(0));
            std::memcpy(static_cast<void*>(rows.data()), host.ptr<int32_t>(), rows.size() * sizeof(core::TemporalMotion));
            return rows;
        }

    private:
        static constexpr size_t kWords = sizeof(core::TemporalMotion) / sizeof(int32_t);
        const lfs::gpu_ops::TemporalOps& ops_;
        double seconds_;
        core::Tensor means_, rotations_, logits_, motion_;
        core::Tensor means_gradient_, rotations_gradient_, logits_gradient_, motion_gradient_;
        core::SplatData posed_;
    };
} // namespace lfs::training
