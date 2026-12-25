/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/mask_sampling.hpp"
#include "core/tensor_fwd.hpp"

#include <cstddef>

// Mask images of the current GPU backend. They throw std::runtime_error where it has no image operations.
namespace lfs::training {

    // UInt8 mask bytes as Float32 in [0, 1], in the same shape.
    [[nodiscard]] core::Tensor normalize_mask_bytes(const core::Tensor& bytes);

    [[nodiscard]] core::Tensor resize_mask(const core::Tensor& mask, std::size_t height, std::size_t width,
                                           core::MaskSampling sampling = core::MaskSampling::Continuous);

    // Rounds a Float32 [H, W] mask to the values an 8-bit mask file can hold.
    void quantize_mask_to_byte_grid(core::Tensor& mask);

} // namespace lfs::training
