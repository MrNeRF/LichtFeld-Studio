/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"

#include <cstddef>

namespace lfs::training::kernels {

    // [rows >= 2, N] is a weight row, then an error row. [N] is the error row alone, for strategies that never
    // read the weight.
    struct DensificationRows {
        float* weight = nullptr;
        float* error = nullptr;
    };

    // The rows covering n splats; none when the statistics do not cover them.
    [[nodiscard]] inline DensificationRows densification_rows(const core::Tensor& info, const std::size_t n) {
        if (!info.is_valid() || info.numel() == 0 || info.dtype() != core::DataType::Float32 || n == 0)
            return {};
        auto* const data = const_cast<float*>(info.ptr<float>());
        if (info.ndim() == 2 && info.shape()[0] >= 2 && info.shape()[1] >= n)
            return {data, data + info.shape()[1]};
        if (info.ndim() == 1 && info.shape()[0] >= n)
            return {nullptr, data};
        return {};
    }

} // namespace lfs::training::kernels
