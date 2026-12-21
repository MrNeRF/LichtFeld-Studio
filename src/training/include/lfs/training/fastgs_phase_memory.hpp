/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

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
} // namespace lfs::training
