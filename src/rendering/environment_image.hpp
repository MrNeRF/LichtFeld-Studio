/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/path_utils.hpp"

#include <algorithm>
#include <cctype>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace lfs::rendering {

    struct EnvironmentImage {
        std::filesystem::path path;
        int width = 0;
        int height = 0;
        std::vector<float> pixels; // [height, width, 3]
        // 8/16-bit images (PNG, JPG, ...) already hold display colors: shown as stored, not tonemapped.
        bool display_referred = false;

        [[nodiscard]] bool valid() const {
            return width > 0 && height > 0 &&
                   pixels.size() == static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
        }
    };

    // Radiance (.hdr), OpenEXR and the gallery's float .lfsenv hold scene radiance that the viewport tonemaps;
    // every other image type holds display colors.
    [[nodiscard]] inline bool isDisplayReferredEnvironmentPath(const std::filesystem::path& path) {
        auto extension = lfs::core::path_to_utf8(path.extension());
        std::transform(extension.begin(), extension.end(), extension.begin(),
                       [](const unsigned char value) { return static_cast<char>(std::tolower(value)); });
        return extension != ".hdr" && extension != ".exr" && extension != ".lfsenv" && extension != ".pfm";
    }

    // Shared hot-path view of the process-wide single-entry cache. Callers keep
    // the decoded pixels alive without copying the full float RGB image.
    std::expected<std::shared_ptr<const EnvironmentImage>, std::string>
    loadEnvironmentImageShared(const std::filesystem::path& environment_path);

    // For Radiance HDR, require every scanline without decoding pixels.
    // Other supported image types retain their header-only probe behavior.
    void probeEnvironmentImage(const std::filesystem::path& environment_path);

    // Compatibility/value API for callers that need independent ownership.
    std::expected<EnvironmentImage, std::string> loadEnvironmentImage(const std::filesystem::path& environment_path);
    void releaseEnvironmentImageCache();

} // namespace lfs::rendering
