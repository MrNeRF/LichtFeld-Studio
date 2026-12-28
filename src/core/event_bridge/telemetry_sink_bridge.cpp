/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "telemetry_sink_bridge.hpp"

namespace lfs::event {
    TelemetrySinkBridge& TelemetrySinkBridge::instance() {
        static TelemetrySinkBridge bridge;
        return bridge;
    }

    void TelemetrySinkBridge::set(std::shared_ptr<void> sink) {
        std::lock_guard lock(mutex_);
        sink_.swap(sink); // Release the previous owner outside the lock.
    }

    std::shared_ptr<void> TelemetrySinkBridge::get() const {
        std::lock_guard lock(mutex_);
        return sink_;
    }

    void TelemetrySinkBridge::clear_if_same(const std::shared_ptr<void>& sink) {
        std::lock_guard lock(mutex_);
        if (sink_ == sink)
            sink_.reset();
    }
} // namespace lfs::event
