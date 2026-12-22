/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/path_utils.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <string_view>

namespace lfs::io::video {

    // Split Insta360 recordings keep one lens per file: VID_*_00_*.insv and VID_*_10_*.insv.
    // Swaps the lens tag of such a name and returns an empty path for any other file.
    [[nodiscard]] inline std::filesystem::path splitInsvPairedPath(const std::filesystem::path& path,
                                                                   const std::string_view from,
                                                                   const std::string_view to) {
        auto filename = core::path_to_utf8(path.filename());
        const auto tag = filename.rfind(from);
        auto extension = core::path_to_utf8(path.extension());
        std::ranges::transform(extension, extension.begin(), [](const unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (!filename.starts_with("VID_") || extension != ".insv" || tag == std::string::npos)
            return {};
        filename.replace(tag, from.size(), to);
        return path.parent_path() / core::utf8_to_path(filename);
    }

} // namespace lfs::io::video
