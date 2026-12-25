/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cuda_runtime.h>
#include <type_traits>

namespace lfs::training::kernels {
    template <typename T>
    __device__ inline void adam_update_scalar(T& value, T& first, T& second, T gradient,
                                              T lr, T beta1, T beta2, T bias1, T bias2, T epsilon) {
        first = beta1 * first + (T{1} - beta1) * gradient;
        second = beta2 * second + (T{1} - beta2) * gradient * gradient;
        const T denominator = [&] {
            if constexpr (std::is_same_v<T, float>)
                return sqrtf(second / bias2) + epsilon;
            else
                return sqrt(second / bias2) + epsilon;
        }();
        value -= lr * (first / bias1) / denominator;
    }
} // namespace lfs::training::kernels
