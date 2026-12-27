/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>

namespace lfs::thumbnail {

    [[nodiscard]] uint32_t crc32c(const void* data, size_t len, uint32_t seed = 0) noexcept;
    [[nodiscard]] uint32_t crc32_ieee(const void* data, size_t len, uint32_t seed = 0) noexcept;

} // namespace lfs::thumbnail
