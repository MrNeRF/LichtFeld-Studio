/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include "lfs/training/ops/appearance.hpp"

namespace lfs::training {

    // `gradient` ([3, h, w] or [h, w, 3]) with the pixels cleared that may not train the appearance parameters.
    [[nodiscard]] inline lfs::core::Tensor gated_gradient(const lfs::core::Tensor& gradient,
                                                          const gpu_ops::AppearanceGate& gate) {
        const bool chw = gradient.shape()[0] == 3;
        const size_t height = gradient.shape()[chw ? 1 : 0];
        const size_t width = gradient.shape()[chw ? 2 : 1];
        const auto y = static_cast<size_t>(gate.tile_y_offset);
        const auto x = static_cast<size_t>(gate.tile_x_offset);
        const auto seal = gate.seal.reshape({gate.full_height, gate.full_width})
                              .slice(0, y, y + height)
                              .slice(1, x, x + width);
        const auto trains = seal.eq(0).logical_or(
            gate.alpha.reshape({static_cast<int>(height), static_cast<int>(width)}).ge(gpu_ops::kAppearanceSolidAlpha));
        return gradient.mul(trains.to(lfs::core::DataType::Float32).unsqueeze(chw ? 0 : 2));
    }

} // namespace lfs::training
