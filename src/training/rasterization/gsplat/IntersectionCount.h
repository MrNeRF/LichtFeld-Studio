/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>

namespace gsplat_lfs {

    inline constexpr int64_t kMaxIntersectionCount = std::numeric_limits<int32_t>::max();
    // Each sorted intersection entry uses a 32-bit tile key (or 16-bit packed into
    // the 32-bit key buffer) plus a 32-bit primitive id (16 B/pair double-buffered).
    inline constexpr size_t kIntersectionPairBytes = sizeof(uint32_t) + sizeof(int32_t);

    // Aggregate counts stay int64: oversized ranges are subdivided into whole tiles.
    // A negative GPU count still indicates an internal error.
    inline lfs::Status validate_intersection_count(const int64_t count) {
        if (count >= 0) {
            return {};
        }
        return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
            .code = lfs::ErrorCode::Internal,
            .domain = lfs::ErrorDomain::Rendering,
            .user_message = "gsplat produced an invalid negative intersection count.",
            .detail = std::format("gsplat intersection count {} is negative", count),
            .detection = LFS_SOURCE_SITE_CURRENT(),
        }));
    }

    inline lfs::Status validate_visible_count(const uint32_t visible,
                                              const int64_t n_isects,
                                              const uint32_t n_elements) {
        if (visible <= n_elements && static_cast<int64_t>(visible) <= n_isects) {
            return {};
        }
        return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
            .code = lfs::ErrorCode::Internal,
            .domain = lfs::ErrorDomain::Rendering,
            .user_message = "gsplat produced an invalid visible primitive count.",
            .detail = std::format(
                "gsplat visible count {} inconsistent with n_elements={} and n_isects={}",
                visible, n_elements, n_isects),
            .detection = LFS_SOURCE_SITE_CURRENT(),
        }));
    }

    // VMM rounds physical capacity up; keep sentinel padding representable in
    // signed offsets AND within this batch budget. The caller subdivides ranges
    // above budget and replays undersized speculative fills before accepting them.
    inline constexpr size_t intersection_sort_capacity(const size_t capacity, const size_t batch_budget) {
        return std::min({capacity, batch_budget, static_cast<size_t>(kMaxIntersectionCount)});
    }

} // namespace gsplat_lfs
