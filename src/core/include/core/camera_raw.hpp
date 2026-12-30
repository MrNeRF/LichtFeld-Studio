/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <algorithm>
#include <array>
#include <filesystem>
#include <string_view>

namespace lfs::core {

    // Camera RAW files decoded through LibRaw. Many are TIFF containers, so the
    // extension, not the signature, has to select the decoder.
    inline constexpr std::array<std::string_view, 17> CAMERA_RAW_EXTENSIONS{
        ".cr2", ".cr3", ".crw", ".arw", ".srf", ".sr2", ".nef", ".nrw", ".raf",
        ".rw2", ".orf", ".dng", ".rwl", ".pef", ".3fr", ".fff", ".iiq"};

    [[nodiscard]] inline bool is_camera_raw_file(const std::filesystem::path& path) {
        const auto extension = path.extension().native();
        return std::ranges::any_of(CAMERA_RAW_EXTENSIONS, [&](const std::string_view candidate) {
            return std::ranges::equal(extension, candidate, [](const auto a, const char b) {
                return (a >= 'A' && a <= 'Z' ? a - 'A' + 'a' : a) == b;
            });
        });
    }

} // namespace lfs::core
