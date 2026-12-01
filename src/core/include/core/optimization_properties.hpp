/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include <span>
#include <string_view>

namespace lfs::core::param {

    struct OptimizationParameters;
    struct TemporalCalibrationProperty {
        std::string_view id;
        bool OptimizationParameters::* field;
    };
    LFS_CORE_API std::span<const TemporalCalibrationProperty> temporal_calibration_properties();

    LFS_CORE_API void register_optimization_properties();
    LFS_CORE_API void ensure_optimization_properties_registered();

} // namespace lfs::core::param
