/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/ops/mrnf.hpp"

namespace lfs::training::portable {
    // MrnfOps::percentile_bounds, included_percentile_bounds and kth_largest by radix selection on the GPU: a few
    // KB of scratch and one small readback instead of a sort or a copy of all values.
    gpu_ops::Bounds percentile_bounds(gpu_ops::In means, float percentile);
    gpu_ops::Bounds included_percentile_bounds(gpu_ops::In means, gpu_ops::In include, float percentile);
    float kth_largest(gpu_ops::In values, gpu_ops::In include, size_t k);
} // namespace lfs::training::portable
