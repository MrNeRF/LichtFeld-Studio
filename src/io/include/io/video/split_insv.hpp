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

    // Split Insta360 recordings keep one lens per file: VID_*_00_*.insv / PRO_VID_*_00_*.insv
    // and *_10_*.insv (case-insensitive prefix and extension).
    // Anchors the lens tag match to the underscore-delimited field immediately before the final
    // stem component so arbitrary prefixes or mid-filename occurrences are never rewritten.
    [[nodiscard]] inline std::filesystem::path splitInsvPairedPath(const std::filesystem::path& path,
                                                                   const std::string_view from,
                                                                   const std::string_view to) {
        auto filename = core::path_to_utf8(path.filename());
        auto lower_name = filename;
        std::ranges::transform(lower_name, lower_name.begin(),
                               [](const unsigned char c) { return static_cast<char>(std::tolower(c)); });
        const size_t prefix_len = lower_name.starts_with("pro_vid_") ? 8u
                                  : lower_name.starts_with("vid_")   ? 4u
                                                                     : 0u;
        auto extension = core::path_to_utf8(path.extension());
        std::ranges::transform(extension, extension.begin(),
                               [](const unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (prefix_len == 0 || extension != ".insv" || from.size() < 3 ||
            from.front() != '_' || from.back() != '_') {
            return {};
        }
        const size_t stem_len = filename.size() - extension.size();
        const std::string_view stem(filename.data(), stem_len);
        const size_t last_us = stem.rfind('_');
        if (last_us == std::string_view::npos || last_us + 1 >= stem.size())
            return {};
        const size_t tag_len = from.size() - 2; // e.g. "00" or "10"
        if (last_us < tag_len + 1)
            return {};
        const size_t tag_start = last_us - tag_len - 1; // leading '_' of "_00_"
        if (tag_start < prefix_len - 1 || stem.substr(tag_start, from.size()) != from)
            return {};
        filename.replace(tag_start, from.size(), to);
        return path.parent_path() / core::utf8_to_path(filename);
    }

} // namespace lfs::io::video
