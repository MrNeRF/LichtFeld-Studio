/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <algorithm>
#include <cstddef>

namespace lfs::training {
    // One frame. Loss and backward rewind to the retained forward prefix.
    struct FastGSPhaseMemory {
        size_t rows = 0;
        size_t tile_bytes = 0;
        size_t persistent_primitive_bytes = 0;
        size_t forward_scratch_bytes = 0;
        size_t retained_prefix_bytes = 0;
        size_t loss_scratch_bytes = 0;
        size_t backward_scratch_bytes = 0;
    };

    // Optimizer-scoped upper envelope across all observed frames: retains the
    // worst fixed overhead alongside the worst per-row variable slopes so a
    // subsequent low-visibility or mixed-resolution frame can never underestimate
    // post-growth arena demand at any candidate row count.
    struct FastGSPhaseEnvelope {
        bool has_sample = false;
        double max_tile_bytes = 0.0;
        double max_loss_scratch_bytes = 0.0;
        double max_persistent_per_row = 0.0;
        double max_forward_per_row = 0.0;
        double max_retained_per_row = 0.0;
        double max_backward_per_row = 0.0;

        void record(const FastGSPhaseMemory& sample) noexcept {
            if (!sample.rows)
                return;
            const double inv_n = 1.0 / static_cast<double>(sample.rows);
            has_sample = true;
            max_tile_bytes = std::max(max_tile_bytes, static_cast<double>(sample.tile_bytes));
            max_loss_scratch_bytes = std::max(max_loss_scratch_bytes, static_cast<double>(sample.loss_scratch_bytes));
            max_persistent_per_row =
                std::max(max_persistent_per_row, static_cast<double>(sample.persistent_primitive_bytes) * inv_n);
            max_forward_per_row =
                std::max(max_forward_per_row, static_cast<double>(sample.forward_scratch_bytes) * inv_n);
            max_retained_per_row =
                std::max(max_retained_per_row, static_cast<double>(sample.retained_prefix_bytes) * inv_n);
            max_backward_per_row =
                std::max(max_backward_per_row, static_cast<double>(sample.backward_scratch_bytes) * inv_n);
        }

        [[nodiscard]] bool empty() const noexcept { return !has_sample; }
    };
} // namespace lfs::training
