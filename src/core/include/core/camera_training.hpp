/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/export.hpp"

#include <expected>

namespace lfs::core {

    class Camera;

    [[nodiscard]] LFS_CORE_API std::expected<double, lfs::Error>
    temporalObservationTime(const Camera* camera);

} // namespace lfs::core
