/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <core/path_utils.hpp>
#include <io/video/video_color.hpp>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace lfs::python {

    // Video path to color_transform, for the videos that do not follow the shared color_transform.
    using ClipColorTransforms = std::map<std::string, std::string>;

    inline void addClipColorTransforms(io::video::VideoColorOptions& options, const ClipColorTransforms& clips) {
        for (const auto& [path, transform] : clips) {
            if (path.empty() || transform.empty())
                throw std::invalid_argument("clip_color_transforms needs a video path and a color transform for each clip");
            try {
                options.setPathOverride(core::utf8_to_path(path), io::video::parseVideoColorOptions(transform));
            } catch (const std::exception& error) {
                throw std::invalid_argument("clip_color_transforms['" + path + "']: " + error.what());
            }
        }
    }

    // color_transform is 'auto', 'original', 'hdr_to_sdr', 'builtin:<id>' or the path of a .cube file.
    [[nodiscard]] inline io::video::VideoColorOptions resolvePythonVideoColorOptions(
        const std::optional<bool> convert_hdr_to_sdr,
        const std::string_view color_transform,
        const io::video::VideoColorMode default_mode,
        const ClipColorTransforms& clip_color_transforms = {}) {
        io::video::VideoColorOptions options;
        if (!color_transform.empty()) {
            if (convert_hdr_to_sdr.has_value())
                throw std::invalid_argument("Specify either color_transform or convert_hdr_to_sdr, not both");
            options = io::video::parseVideoColorOptions(color_transform);
        } else if (convert_hdr_to_sdr.has_value()) {
            options = io::video::VideoColorOptions::fromHdrToSdr(*convert_hdr_to_sdr);
        } else {
            options.mode = default_mode;
        }
        addClipColorTransforms(options, clip_color_transforms);
        return options;
    }

    [[nodiscard]] inline std::optional<io::video::VideoColorOptions> resolveOptionalPythonVideoColorOptions(
        const std::optional<bool> convert_hdr_to_sdr,
        const std::string_view color_transform,
        const ClipColorTransforms& clip_color_transforms = {}) {
        if (!convert_hdr_to_sdr.has_value() && color_transform.empty()) {
            if (!clip_color_transforms.empty())
                throw std::invalid_argument("clip_color_transforms needs a color_transform for the other clips");
            return std::nullopt;
        }
        return resolvePythonVideoColorOptions(
            convert_hdr_to_sdr, color_transform, io::video::VideoColorMode::Original, clip_color_transforms);
    }

} // namespace lfs::python
