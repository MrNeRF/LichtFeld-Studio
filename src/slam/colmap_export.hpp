/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <cstddef>
#include <filesystem>
#include <slam/session.hpp>

namespace lfs::slam {
    void exportColmapDataset(const Snapshot& state,
                             const std::filesystem::path& output_dir,
                             size_t max_points = 250000);
} // namespace lfs::slam
