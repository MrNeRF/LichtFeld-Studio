/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>

namespace lfs::training::kernels {

    inline constexpr float kSealSolidAlpha = 0.995f;

    struct AppearanceGradientGate {
        const uint8_t* seal = nullptr;
        const float* alpha = nullptr;
        int full_width = 0;
        int full_height = 0;
        int tile_x_offset = 0;
        int tile_y_offset = 0;
    };

    [[nodiscard]] inline bool appearance_gradient_gate_valid(const AppearanceGradientGate& gate,
                                                             const int tile_width, const int tile_height) {
        return !gate.seal ||
               (gate.alpha && gate.full_width > 0 && gate.full_height > 0 && gate.tile_x_offset >= 0 &&
                gate.tile_y_offset >= 0 && tile_width > 0 && tile_height > 0 &&
                static_cast<int64_t>(gate.tile_x_offset) + static_cast<int64_t>(tile_width) <=
                    static_cast<int64_t>(gate.full_width) &&
                static_cast<int64_t>(gate.tile_y_offset) + static_cast<int64_t>(tile_height) <=
                    static_cast<int64_t>(gate.full_height));
    }

#if defined(__CUDACC__)
    [[nodiscard]] __device__ __forceinline__ bool appearance_parameters_trainable(
        const AppearanceGradientGate& gate, const int x, const int y, const int tile_width) {
        const size_t seal_y = static_cast<size_t>(y) + static_cast<size_t>(gate.tile_y_offset);
        const size_t seal_x = static_cast<size_t>(x) + static_cast<size_t>(gate.tile_x_offset);
        const size_t seal_idx = seal_y * static_cast<size_t>(gate.full_width) + seal_x;
        const size_t alpha_idx = static_cast<size_t>(y) * static_cast<size_t>(tile_width) + static_cast<size_t>(x);
        return gate.seal[seal_idx] == 0 || gate.alpha[alpha_idx] >= kSealSolidAlpha;
    }
#endif

} // namespace lfs::training::kernels
