/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include <filesystem>
#include <string>

struct AVFormatContext;

namespace lfs::io::video {

    // Built-in Log profile id the camera explicitly recorded in its metadata, or empty.
    // Bit depth, codec, BT.2020 tags and picture content are never taken as evidence.
    // Reads a few bounded byte ranges of `path` and leaves the demuxer position alone.
    [[nodiscard]] LFS_MEDIA_API std::string detectLogProfile(const AVFormatContext* context,
                                                             const std::filesystem::path& path) noexcept;

} // namespace lfs::io::video
