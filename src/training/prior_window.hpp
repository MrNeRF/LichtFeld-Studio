/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/tensor.hpp"

#include <cassert>
#include <cstddef>
#include <cuda_runtime.h>

namespace lfs::training {

    struct RenderWindow {
        int full_width = 0;
        int full_height = 0;
        int x0 = 0;
        int y0 = 0;
        int width = 0;
        int height = 0;

        [[nodiscard]] bool is_full() const noexcept {
            return x0 == 0 && y0 == 0 && width == full_width && height == full_height;
        }
    };

    // Fits a full-frame depth [H,W] or normal [3,H,W] sidecar to the camera's full
    // render resolution and slices out the active tile window.
    [[nodiscard]] inline core::Tensor fit_prior_to_window(
        core::Tensor prior,
        const bool own_size,
        const int request_h,
        const int request_w,
        const RenderWindow& window,
        cudaStream_t stream) {
        if (!prior.is_valid() || (prior.ndim() != 2 && prior.ndim() != 3) ||
            window.full_width <= 0 || window.full_height <= 0 ||
            window.width <= 0 || window.height <= 0) {
            return prior;
        }
        const bool is_normal = (prior.ndim() == 3);
        const int row_dim = is_normal ? 1 : 0;
        const int col_dim = row_dim + 1;

        if (own_size) {
            prior = is_normal
                        ? core::fit_normal_prior(prior, request_h, request_w,
                                                 window.full_height, window.full_width, stream)
                        : core::fit_depth_prior(prior, request_h, request_w,
                                                window.full_height, window.full_width, stream);
        } else if (prior.shape()[row_dim] != static_cast<std::size_t>(window.full_height) ||
                   prior.shape()[col_dim] != static_cast<std::size_t>(window.full_width)) {
            prior = is_normal
                        ? core::resize_normal_prior(prior, window.full_height, window.full_width, stream)
                        : core::lanczos_resize_grayscale(prior, window.full_height, window.full_width, 2, stream);
        }

        if (window.is_full()) {
            return prior;
        }
        assert(window.x0 >= 0 && window.y0 >= 0 &&
               window.x0 + window.width <= window.full_width &&
               window.y0 + window.height <= window.full_height);
        return prior.slice(row_dim, window.y0, window.y0 + window.height)
            .slice(col_dim, window.x0, window.x0 + window.width)
            .contiguous();
    }

} // namespace lfs::training
