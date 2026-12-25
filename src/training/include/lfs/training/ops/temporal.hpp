/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/ops/types.hpp"

#include <cstdint>

namespace lfs::gpu_ops {

    // Means Float32 [N, 3], rotations Float32 [N, 4] in WXYZ, raw opacities Float32 [N].
    struct TemporalRowsIn {
        In means, rotations, logits;
    };
    struct TemporalRowsOut {
        Out means, rotations, logits;
    };

    struct TemporalAdamRates {
        double anchor = 1.6e-4;
        double base_angular = 1e-3;
        double base_linear = 1.6e-4;
        double residual_angular = 1e-3;
        double residual_linear = 1.6e-4;
        double center = 1.6e-4;
        double duration = 5e-3;
    };

    struct TemporalAdamStep {
        TemporalAdamRates rates;
        std::uint64_t step = 1; // one-based
        double scene_extent = 1.0;
    };

    // Motion tensors are Int32 [N, words of one TemporalMotion row]: the raw bytes of the rows, in the order of the
    // splats. The caller renders the deformed rows, captures their gradients with BackwardAdamParam::gradient or
    // GsplatGradients, and chains them back here.
    struct TemporalOps {
        // The canonical rows moved to `seconds`.
        void (*deform)(const TemporalRowsIn& canonical, In motion, double seconds,
                       const TemporalRowsOut& deformed, double clip_opacity, double opacity_cutoff) = nullptr;

        // Adds to canonical_gradient and motion_gradient, which the caller zeroes.
        void (*backward)(const TemporalRowsIn& canonical, In motion, double seconds,
                         const TemporalRowsIn& deformed_gradient, const TemporalRowsOut& canonical_gradient,
                         Out motion_gradient) = nullptr;

        // One Adam step on the motion. Clears the gradient. Moments start at zero.
        void (*step)(Out motion, Out gradient, Out first_moment, Out second_moment,
                     const TemporalAdamStep&) = nullptr;
    };

} // namespace lfs::gpu_ops
