/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cuda_runtime.h>

namespace lfs::training {
    enum class LossTerm {
        Total, RegionWeight, Photometric, Mask, Depth, Normal, Consistency, PriorDepth,
        Variance, Scale, Opacity, Erank, Dc, ShRest, Bilateral, Ppisp, Sparsity, Count
    };
    constexpr int loss_count = static_cast<int>(LossTerm::Count);
    struct LossInputs {
        const float* ptr[loss_count]{};
    };

    void pack_losses(LossInputs inputs, float* output, float weight, bool reset, cudaStream_t stream);
    void sample_splats(const float* logits, const float* scales, const bool* deleted, size_t count,
                       float* samples, int n, cudaStream_t stream);
} // namespace lfs::training
