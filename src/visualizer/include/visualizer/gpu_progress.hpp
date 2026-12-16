/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>

namespace lfs::vis {

    // GPU kernel preparation (PTX-only builds) during deferred startup.
    enum class GpuPrepStage : std::uint8_t {
        Checking,
        WaitingForLock,
        Compiling,
        Finalizing,
    };

    // Determinate progress: completed work only, never interpolated.
    struct GpuProgress {
        float fraction = 0.0f;
        std::uint32_t done = 0;
        std::uint32_t total = 0;
        GpuPrepStage stage = GpuPrepStage::Checking;

        bool operator==(const GpuProgress&) const = default;
    };

} // namespace lfs::vis
