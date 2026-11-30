/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/pieces.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
    using Pieces = std::vector<std::pair<std::size_t, std::size_t>>;

    Pieces pieces_of(const std::size_t total, const std::size_t piece) {
        Pieces pieces;
        lfs::core::for_each_piece(total, piece, [&](const std::size_t first, const std::size_t count) {
            pieces.emplace_back(first, count);
        });
        return pieces;
    }

    TEST(ForEachPiece, EmptyTotalCallsNothing) { EXPECT_TRUE(pieces_of(0, 7).empty()); }

    TEST(ForEachPiece, TotalBelowThePieceIsOnePiece) { EXPECT_EQ(pieces_of(5, 7), (Pieces{{0, 5}})); }

    TEST(ForEachPiece, ExactMultipleGivesFullPieces) {
        EXPECT_EQ(pieces_of(21, 7), (Pieces{{0, 7}, {7, 7}, {14, 7}}));
        EXPECT_EQ(pieces_of(7, 7), (Pieces{{0, 7}}));
    }

    TEST(ForEachPiece, RemainderIsTheLastPiece) { EXPECT_EQ(pieces_of(23, 7), (Pieces{{0, 7}, {7, 7}, {14, 7}, {21, 2}})); }

    // Every piece but the last is full, each starts where the previous one ends, and the counts sum to the total.
    TEST(ForEachPiece, PiecesAreContiguousAndCoverTheTotal) {
        for (const std::size_t piece : {std::size_t{1}, std::size_t{3}, std::size_t{64}, std::size_t{1000}}) {
            for (const std::size_t total : {std::size_t{1}, std::size_t{2}, std::size_t{63}, std::size_t{64},
                                            std::size_t{65}, std::size_t{999}, std::size_t{4097}}) {
                const Pieces pieces = pieces_of(total, piece);
                std::size_t next = 0;
                for (std::size_t i = 0; i < pieces.size(); ++i) {
                    const auto [first, count] = pieces[i];
                    EXPECT_EQ(first, next) << "piece " << i << " of " << total << " in pieces of " << piece;
                    EXPECT_GT(count, 0u);
                    EXPECT_LE(count, piece);
                    if (i + 1 < pieces.size())
                        EXPECT_EQ(count, piece) << "piece " << i << " of " << total << " in pieces of " << piece;
                    next = first + count;
                }
                EXPECT_EQ(next, total) << total << " in pieces of " << piece;
            }
        }
    }

    TEST(ForEachPiece, RefusesAnEmptyPiece) {
        EXPECT_THROW(lfs::core::for_each_piece(5, 0, [](std::size_t, std::size_t) {}), std::runtime_error);
    }
} // namespace
