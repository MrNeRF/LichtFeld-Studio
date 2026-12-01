/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/temporal_splat_row.hpp"
#include <string_view>

namespace lfs::io {
    struct TemporalPlySignature {
        bool has_motion = false;
        bool has_time = false;

        void observe(std::string_view name) {
            has_motion |= name.starts_with("zeta_base_") || name.starts_with("zeta_c0_") ||
                          name.starts_with("zeta_c1_") || name.starts_with("zeta_c2_");
            has_time |= name == "time_seconds" || name == "log_duration" || name == "is_static";
        }

        [[nodiscard]] bool is_temporal() const { return has_motion && has_time; }
    };

    inline constexpr std::string_view temporal_ply_range_comment = "lichtfeld_time_range";

    inline constexpr std::array<std::string_view, std::tuple_size_v<core::TemporalSplatRow>>
        temporal_ply_property_names{
            "time_seconds",
            "log_duration",
            "is_static",
            "anchor_x",
            "anchor_y",
            "anchor_z",
            "zeta_base_r_x",
            "zeta_base_r_y",
            "zeta_base_r_z",
            "zeta_base_t_x",
            "zeta_base_t_y",
            "zeta_base_t_z",
            "zeta_c0_r_x",
            "zeta_c0_r_y",
            "zeta_c0_r_z",
            "zeta_c0_t_x",
            "zeta_c0_t_y",
            "zeta_c0_t_z",
            "zeta_c1_r_x",
            "zeta_c1_r_y",
            "zeta_c1_r_z",
            "zeta_c1_t_x",
            "zeta_c1_t_y",
            "zeta_c1_t_z",
            "zeta_c2_r_x",
            "zeta_c2_r_y",
            "zeta_c2_r_z",
            "zeta_c2_t_x",
            "zeta_c2_t_y",
            "zeta_c2_t_z",
        };
} // namespace lfs::io
