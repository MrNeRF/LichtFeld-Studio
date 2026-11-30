/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/nn/ops.hpp"

#include <cstddef>

namespace lfs::core::nn {
    struct RGBConvParams {
        std::array<float, 3> shift, scale;
        bool official_scaling;
    };
    struct PoolReduceParams {
        int y0, y1, x0, x1;
        float inverse_count;
        const Tensor* weights = nullptr;
        int weights_width = 0, weights_y0 = 0, weights_x0 = 0;
    };

    // Optional per-model execution binding. The model owns all buffers and views.
    struct LpipsDispatch {
        void (*weight_taps)(const Tensor&, Tensor&);
        void (*rgb_conv)(const Tensor&, const Tensor&, const Tensor&, Tensor&, const RGBConvParams&);
        void (*convolution)(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                            Tensor&, Tensor&, const Conv2dParams&);
        void (*pool_reduce)(const Tensor&, const Tensor&, const Tensor&, Tensor&, Tensor&, Tensor&,
                            const PoolReduceParams&);
        // Run exclusively on a worker queue to overlap independent CPU metrics.
        bool prefer_independent_queue = false;
        // Bytes the fast path holds per crop pixel, for its tile size; 0 keeps the exact path's count. The fixed bytes,
        // held whatever the crop, come off the budget before its pixels share it.
        std::size_t fast_bytes_per_pixel = 0;
        std::size_t fast_fixed_bytes = 0;
    };

} // namespace lfs::core::nn
