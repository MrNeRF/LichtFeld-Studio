/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"

#include <cuda_runtime.h>
#include <optional>

namespace lfs::training::kernels {

    // Registers a cross-stream read/write of a possibly borrowed loss-arena view so subsequent
    // arena writes, rebindings, or destruction wait for `consumer_stream` to finish.
    void record_borrowed_loss_view_use(
        const lfs::core::Tensor& view,
        cudaStream_t consumer_stream,
        std::optional<cudaStream_t> original_producer_stream = std::nullopt);

} // namespace lfs::training::kernels
