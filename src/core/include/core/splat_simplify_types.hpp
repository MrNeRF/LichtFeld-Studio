/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <functional>
#include <string>

namespace lfs::core {

    enum class SplatSimplifyMethod { Voxel,
                                     Sparse,
                                     SparseMerge };

    struct SplatSimplifyOptions {
        double ratio = 0.5;
        float lod_base = 2.0f;
        float opacity_prune_threshold = 0.1f;
        SplatSimplifyMethod method = SplatSimplifyMethod::Voxel;
    };

    using SplatSimplifyProgressCallback = std::function<bool(float progress, const std::string& stage)>;

} // namespace lfs::core
