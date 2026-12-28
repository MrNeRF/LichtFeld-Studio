/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "event_bridge.hpp"
#include <memory>

namespace lfs::event {
    class LFS_BRIDGE_API TelemetrySinkBridge {
    public:
        static TelemetrySinkBridge& instance();
        void set(std::shared_ptr<void> sink);
        [[nodiscard]] std::shared_ptr<void> get() const;
        void clear_if_same(const std::shared_ptr<void>& sink);

    private:
        TelemetrySinkBridge() = default;
        mutable std::mutex mutex_;
        std::shared_ptr<void> sink_;
    };
} // namespace lfs::event
