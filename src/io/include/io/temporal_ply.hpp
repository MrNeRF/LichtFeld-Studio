/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/temporal_splat_row.hpp"
#include "io/exporter.hpp"
#include <cmath>
#include <filesystem>
#include <format>
#include <limits>
#include <string_view>

namespace lfs::io {
    [[nodiscard]] LFS_IO_API std::optional<bool> encoded_ply_is_temporal(std::istream& stream);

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

    template <typename GetRow>
    lfs::Result<PlyAttributeBlock> temporal_ply_attributes(size_t n, GetRow row_at) {
        constexpr size_t columns = std::tuple_size_v<core::TemporalSplatRow>;
        auto attributes = core::Tensor::empty({n, columns}, core::Device::CPU, core::DataType::Float32);
        auto* values = attributes.ptr<float>();
        for (size_t i = 0; i < n; ++i) {
            const auto row = row_at(i);
            if (row[2] == core::axial_quartic_motion_tag)
                return lfs::make_error({
                    .code = lfs::ErrorCode::Unsupported,
                    .domain = lfs::ErrorDomain::Training,
                    .user_message = "Temporal PLY cannot preserve axial quartic motion",
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            for (size_t column = 0; column < columns; ++column) {
                const double value = row[column];
                if (!(std::abs(value) <= std::numeric_limits<float>::max()))
                    return lfs::make_error({
                        .code = lfs::ErrorCode::InvalidArgument,
                        .domain = lfs::ErrorDomain::Training,
                        .user_message = std::format("Motion field '{}' in row {} cannot be exported as a finite PLY float",
                                                    io::temporal_ply_property_names[column], i),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    });
                const float quantized = static_cast<float>(value);
                if (column == 0 && std::abs(value - static_cast<double>(quantized)) > 1e-4)
                    return lfs::make_error({
                        .code = lfs::ErrorCode::InvalidArgument,
                        .domain = lfs::ErrorDomain::Training,
                        .user_message = std::format(
                            "Motion field '{}' in row {} ({}) loses more than 0.1 ms precision as a 32-bit PLY float; "
                            "normalize capture timestamps near zero or export to .licht",
                            io::temporal_ply_property_names[column], i, value),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    });
                values[i * columns + column] = quantized;
            }
        }
        std::vector<std::string> names(lfs::io::temporal_ply_property_names.begin(),
                                       lfs::io::temporal_ply_property_names.end());
        return PlyAttributeBlock{std::move(attributes), std::move(names)};
    }

    template <typename GetRow>
    lfs::Status save_temporal_ply(const core::SplatData& model, const std::filesystem::path& path,
                                  core::TemporalSplatTimeRange range, size_t n, GetRow row_at,
                                  std::optional<core::ProvenanceStamp> provenance = {}, ExportProgressCallback progress = {}) {
        auto block = temporal_ply_attributes(n, row_at);
        if (!block)
            return lfs::Status::failure(std::move(block.error()));
        const lfs::io::PlySaveOptions options{
            .output_path = path,
            .progress_callback = progress,
            .extra_attributes = {std::move(*block)},
            .temporal_time_range = range,
            .provenance = provenance,
        };
        auto result = lfs::io::save_ply(model, options);
        if (!result)
            return lfs::Status::failure(lfs::io::to_lfs_error(result.error(), LFS_SOURCE_SITE_CURRENT()));
        return {};
    }
} // namespace lfs::io
