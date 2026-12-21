/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <array>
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

    // Optimizer-scoped envelope preserving the worst frame-consistent observation
    // for each arena phase so a subsequent low-visibility view never erases an
    // earlier high-instance frame's growth forecast.
    struct FastGSPhaseEnvelope {
        std::array<FastGSPhaseMemory, 3> frames{};

        void record(const FastGSPhaseMemory& sample) noexcept {
            if (!sample.rows)
                return;
            const auto update = [&](FastGSPhaseMemory& slot, const double candidate_score, const double current_score) {
                if (!slot.rows || candidate_score >= current_score)
                    slot = sample;
            };
            const double inv_n = 1.0 / static_cast<double>(sample.rows);
            const auto score_fwd = [](const FastGSPhaseMemory& m) {
                if (!m.rows)
                    return -1.0;
                return static_cast<double>(m.persistent_primitive_bytes + m.forward_scratch_bytes) /
                       static_cast<double>(m.rows);
            };
            const auto score_loss = [](const FastGSPhaseMemory& m) {
                if (!m.rows)
                    return -1.0;
                return static_cast<double>(m.persistent_primitive_bytes + m.retained_prefix_bytes) /
                           static_cast<double>(m.rows) +
                       static_cast<double>(m.tile_bytes + m.loss_scratch_bytes) * 1e-12;
            };
            const auto score_bwd = [](const FastGSPhaseMemory& m) {
                if (!m.rows)
                    return -1.0;
                return static_cast<double>(m.persistent_primitive_bytes + m.retained_prefix_bytes +
                                           m.backward_scratch_bytes) /
                       static_cast<double>(m.rows);
            };
            (void)inv_n;
            update(frames[0], score_fwd(sample), score_fwd(frames[0]));
            update(frames[1], score_loss(sample), score_loss(frames[1]));
            update(frames[2], score_bwd(sample), score_bwd(frames[2]));
        }

        [[nodiscard]] bool empty() const noexcept {
            return frames[0].rows == 0 && frames[1].rows == 0 && frames[2].rows == 0;
        }
    };
} // namespace lfs::training
