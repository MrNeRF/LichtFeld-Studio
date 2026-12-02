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
    };

    // The caller supplies export-owned data. Preparation replaces only the motion
    // and timeline handles, and only after the fit has passed the requested limit.
    [[nodiscard]] LFS_IO_API Result<TemporalExportPrecision> prepare_temporal_export(
        core::SplatData& model, core::ExportFormat format, const core::TemporalExportOptions& options,
        const std::function<bool()>& cancelled = {});

    [[nodiscard]] LFS_IO_API bool temporal_ply_can_omit_cutoff(
        const core::TemporalPlaybackTimeline& timeline, double tolerance);
} // namespace lfs::io
