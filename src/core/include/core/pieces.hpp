/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/assert.hpp"

#include <algorithm>
#include <cstddef>
#include <format>

namespace lfs::core {

    // Bytes in one piece of a split GPU copy, fill or byte kernel: a count or offset within a piece fits 31 bits.
    inline constexpr std::size_t kPieceBytes = std::size_t{1} << 31;

    // Calls fn(first, count) for consecutive pieces of [0, total), each of at most `piece` items.
    template <class Fn>
    void for_each_piece(const std::size_t total, const std::size_t piece, Fn&& fn) {
        LFS_ASSERT_MSG(piece > 0, std::format("for_each_piece needs a positive piece size (total={})", total));
        for (std::size_t first = 0; first < total; first += piece)
            fn(first, std::min(piece, total - first));
    }

} // namespace lfs::core
