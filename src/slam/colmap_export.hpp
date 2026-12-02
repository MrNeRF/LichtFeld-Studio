/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <cstddef>
#include <filesystem>
#include <slam/session.hpp>

namespace lfs::slam {
    inline constexpr size_t kDefaultColmapExportMaxPoints = 4'000'000;
    inline constexpr size_t kHardColmapExportMaxPoints = 4'000'000;

    void exportColmapDataset(const Snapshot& state,
                             const std::filesystem::path& output_dir,
                             size_t max_points = kDefaultColmapExportMaxPoints);
} // namespace lfs::slam
