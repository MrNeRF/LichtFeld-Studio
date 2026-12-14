/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/cuda/undistort/undistort.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace lfs::vis::gui {
    // Encoded grayscale mask PNG, resolved on the graphics thread. Queued work must not retain a discarded
    // proposal; only an active decoder acquires ownership of its encoded bytes.
    using PreviewMemoryProvider = std::function<std::weak_ptr<const std::vector<std::byte>>(std::string_view)>;
    // Resolves optional undistortion / split-face projection parameters on the graphics thread
    // for `preview://cam=<uid>&face=<idx>&ud=<0|1>` requests.
    using PreviewCameraUndistortResolver =
        std::function<std::optional<lfs::core::UndistortParams>(int cam_uid, int view_index, bool undistort)>;
    enum class PreviewTextureStatus : std::uint8_t {
        Unknown,
        Pending,
        Ready,
        Error
    };
} // namespace lfs::vis::gui
