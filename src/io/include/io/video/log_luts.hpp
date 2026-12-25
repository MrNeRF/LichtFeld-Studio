/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "io/video/cube_lut.hpp"

#include <memory>
#include <span>
#include <string_view>

namespace lfs::io::video {

    // Camera Log encodings converted to Rec.709 from published transfer curves and primaries.
    // These are technical conversions, not reproductions of a manufacturer's look.
    struct LogProfile {
        std::string_view id;
        std::string_view name;
        // The vendor publishes no curve for this encoding, so its closest published relative is used.
        bool approximate = false;
        // The camera records full-range codes, which is assumed when the container states no range.
        bool full_range = false;
    };

    [[nodiscard]] LFS_MEDIA_API std::span<const LogProfile> logProfiles() noexcept;
    [[nodiscard]] LFS_MEDIA_API const LogProfile* findLogProfile(std::string_view id) noexcept;

    // Scene-linear value of a normalized Log code value, 0.18 being middle grey.
    // Throws std::invalid_argument for an unknown profile, like logProfileLut().
    [[nodiscard]] LFS_MEDIA_API double decodeLogValue(std::string_view id, double code);

    // The baked conversion, computed on first use and shared for the rest of the process.
    [[nodiscard]] LFS_MEDIA_API std::shared_ptr<const CubeLut> logProfileLut(std::string_view id);

} // namespace lfs::io::video
