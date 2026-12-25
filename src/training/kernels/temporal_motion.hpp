/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "components/temporal_motion.hpp"
#include "lfs/training/ops/temporal.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace lfs::training {
    // Matches the contiguous row layout at the native rasterizer boundary.
    template <typename T>
    struct TemporalRasterRows {
        T* means;     // [N, 3]
        T* rotations; // [N, 4], WXYZ
        T* logits;    // [N]
    };

    void deform_temporal_rows(TemporalRasterRows<const float> canonical, const TemporalMotion* motion,
                              std::size_t count, double seconds, TemporalRasterRows<float> deformed,
                              cudaStream_t stream, double clip_opacity = 1.0, double opacity_cutoff = 0.0);

    // Accumulates gradients into the caller's zero-initialized buffers. Scene
    // appearance and scale gradients are unaffected by the temporal transform.
    void backward_temporal_rows(TemporalRasterRows<const float> canonical, const TemporalMotion* motion,
                                std::size_t count, double seconds, TemporalRasterRows<const float> deformed_grad,
                                TemporalRasterRows<float> canonical_grad, TemporalMotion* motion_grad,
                                cudaStream_t stream);

    using gpu_ops::TemporalAdamRates;
    using gpu_ops::TemporalAdamStep;

    // Buffers share the motion row order. Moments start at zero, and each
    // successful step consumes the accumulated gradient.
    void step_temporal_motion(TemporalMotion* motion, TemporalMotion* gradient,
                              TemporalMotion* first_moment, TemporalMotion* second_moment,
                              std::size_t count, const TemporalAdamStep& step, cudaStream_t stream);
} // namespace lfs::training
