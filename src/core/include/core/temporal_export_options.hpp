/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include <optional>

namespace lfs::core {
    struct TemporalExportOptions {
        std::optional<double> fps;
        std::optional<double> motion_tolerance;
        std::optional<double> opacity_tolerance;
    };
} // namespace lfs::core
