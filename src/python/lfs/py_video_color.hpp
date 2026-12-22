/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <io/video/video_color.hpp>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace lfs::python {

    [[nodiscard]] inline io::video::VideoColorOptions resolvePythonVideoColorOptions(
        const std::optional<bool> convert_hdr_to_sdr,
        const std::string_view color_transform,
        const io::video::VideoColorMode default_mode) {
        if (!color_transform.empty()) {
            if (convert_hdr_to_sdr.has_value())
                throw std::invalid_argument("Specify either color_transform or convert_hdr_to_sdr, not both");
            return io::video::parseVideoColorOptions(color_transform);
        }
        if (convert_hdr_to_sdr.has_value())
            return io::video::VideoColorOptions::fromHdrToSdr(*convert_hdr_to_sdr);
        return io::video::VideoColorOptions{default_mode, {}, {}};
    }

    [[nodiscard]] inline std::optional<io::video::VideoColorOptions> resolveOptionalPythonVideoColorOptions(
        const std::optional<bool> convert_hdr_to_sdr,
        const std::string_view color_transform) {
        if (!convert_hdr_to_sdr.has_value() && color_transform.empty())
            return std::nullopt;
        return resolvePythonVideoColorOptions(
            convert_hdr_to_sdr, color_transform, io::video::VideoColorMode::Original);
    }

} // namespace lfs::python
