/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <filesystem>
#include <stop_token>

namespace lfs::slam {
    // Explicit offline operation. The input must be independent of evaluated capture.
    void trainVocabulary(const std::filesystem::path& video,
                         const std::filesystem::path& output,
                         int width = 1920, unsigned samples = 24,
                         std::stop_token stop = {});
    void probeFeatureOrdering(const std::filesystem::path& video, const std::filesystem::path& output,
                              size_t frames = 7, size_t repetitions = 4);
} // namespace lfs::slam
