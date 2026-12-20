/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <filesystem>

namespace lfs::preprocessing {
    [[nodiscard]] std::filesystem::path video_frames_directory(
        const std::filesystem::path& output, bool masking);
    [[nodiscard]] std::filesystem::path video_mask_path(
        const std::filesystem::path& dataset, const std::filesystem::path& image_name);
} // namespace lfs::preprocessing
