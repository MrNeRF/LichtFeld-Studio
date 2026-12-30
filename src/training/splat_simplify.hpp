/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "core/camera.hpp"
#include "core/error.hpp"
#include "core/splat_simplify.hpp"

namespace lfs::training {
    // Owned, static input and camera snapshots in the same model frame.
    lfs::Result<std::unique_ptr<core::SplatData>> simplify_model(
        core::SplatData& model, const core::SplatSimplifyOptions& options,
        std::span<const std::shared_ptr<core::Camera>> views,
        core::SplatSimplifyProgressCallback progress = {});
} // namespace lfs::training
