/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"

#include <cstdint>
#include <functional>
#include <memory>

namespace lfs::gpu_ops {

    using Tensor = core::Tensor;
    using In = const Tensor&;
    using Out = Tensor&;

    // Concrete members exist only in the backend implementation.
    struct BackendState {
        virtual ~BackendState() = default;
    };
    using State = std::unique_ptr<BackendState>;

    // Storage borrowed between raster forward and backward. Native arenas retain
    // their own allocation. Tensor-backed arenas also retain a queue-visible lease.
    struct StepScratch {
        char* native = nullptr;
        Tensor storage;
    };
    using StepScratchAllocator = std::function<StepScratch(size_t)>;

    struct HW {
        int h = 0;
        int w = 0;
    };

    struct Intrinsics {
        float fx = 0.f;
        float fy = 0.f;
        float cx = 0.f;
        float cy = 0.f;
    };

    enum class ShStorage { Float32,
                           IeeeFloat16,
                           Q16 };

    // Lazy Adam: a row without a gradient is left alone and catches up in closed form when it next
    // contributes, or when the caller settles all rows before the whole model is read.
    // last_step is UInt8 [rows, 2], one 16-bit little-endian tag per row: the step the row was last brought up
    // to, 0 for a row that never stepped and 1 + (step - 1) % 65535 for step >= 1. A row that waited more than
    // 4096 steps counts as 4096. Invalid: dense step, every row on every step.
    struct LazyRows {
        Tensor last_step;
        std::uint32_t current_step = 0;
    };

} // namespace lfs::gpu_ops
