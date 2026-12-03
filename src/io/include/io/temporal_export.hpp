/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/events.hpp"
#include "core/temporal_export_options.hpp"
#include "io/error.hpp"

namespace lfs::core {
    class SplatData;
    struct TemporalPlaybackTimeline;
} // namespace lfs::core

namespace lfs::io {
    struct TemporalExportPrecision {
        std::optional<double> motion_error;
        std::optional<double> opacity_error;
        std::shared_ptr<const std::vector<core::TemporalSplatRow>> motion_rows;
        bool omit_timeline = false;
    };

    // Preparation leaves the source model intact and returns only export overrides.
    [[nodiscard]] LFS_IO_API Result<TemporalExportPrecision> prepare_temporal_export(
        const core::SplatData& model, core::ExportFormat format, const core::TemporalExportOptions& options,
        const std::function<bool()>& cancelled = {});

    struct TemporalExportClock {
        double rate;
        int64_t frames;
    };

    [[nodiscard]] LFS_IO_API Result<TemporalExportClock> temporal_export_clock(
        const core::SplatData& model, std::optional<double> fps);
    [[nodiscard]] LFS_IO_API std::string asog_clip_rejection(const core::SplatData& model, const bool* deleted_mask = nullptr);
    [[nodiscard]] LFS_IO_API std::string trigsbin_clip_rejection(const core::TemporalPlaybackTimeline& timeline);

    [[nodiscard]] LFS_IO_API std::string asog_opacity_rejection(const core::SplatData& model, double tolerance);

    [[nodiscard]] LFS_IO_API bool temporal_ply_can_omit_cutoff(
        const core::TemporalPlaybackTimeline& timeline, double tolerance);
} // namespace lfs::io
