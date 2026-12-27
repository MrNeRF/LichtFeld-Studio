/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "stream.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace lfs::thumbnail {

    enum class LichtPreviewStatus {
        Ok,
        NoPreview,
        InvalidFormat,
        IoError,
    };

    struct LichtPreviewSpan {
        uint64_t offset = 0;
        uint64_t size = 0;
    };

    [[nodiscard]] LichtPreviewStatus locateLichtPreview(ByteReader& reader, LichtPreviewSpan& out_span);
    [[nodiscard]] LichtPreviewStatus locateLichtPreview(ByteReader& reader, LichtPreviewSpan& out_span,
                                                        std::string* out_error);

    [[nodiscard]] LichtPreviewStatus readLichtPreviewBytes(ByteReader& reader, std::vector<uint8_t>& out_png);
    [[nodiscard]] LichtPreviewStatus readLichtPreviewBytes(ByteReader& reader, std::vector<uint8_t>& out_png,
                                                           std::string* out_error);

} // namespace lfs::thumbnail
