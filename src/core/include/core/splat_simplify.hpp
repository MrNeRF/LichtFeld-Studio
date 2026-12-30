/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/splat_simplify_types.hpp"

#include <expected>
#include <memory>
#include <span>
#include <string_view>

namespace lfs::core {

    class SplatData;
    class Camera;

    LFS_CORE_API bool valid_sparse_view(const Camera& camera);

    LFS_CORE_API SplatSimplifyMethod parse_simplify_method(std::string_view method);
    LFS_CORE_API int simplify_target_count(int count, const SplatSimplifyOptions& options);
    LFS_CORE_API bool simplify_requires_views(int count, const SplatSimplifyOptions& options);

    LFS_CORE_API std::expected<std::unique_ptr<SplatData>, std::string> simplify_splats(
        const SplatData& input,
        const SplatSimplifyOptions& options = {},
        SplatSimplifyProgressCallback progress = {},
        std::span<const double> visibility = {});

} // namespace lfs::core
