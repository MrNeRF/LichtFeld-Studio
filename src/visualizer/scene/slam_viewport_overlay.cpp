/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "scene/slam_viewport_overlay.hpp"

#include <mutex>

namespace lfs::vis {

    namespace {
        std::mutex& overlayMutex() {
            static std::mutex m;
            return m;
        }

        const void*& overlayOwner() {
            static const void* owner = nullptr;
            return owner;
        }

        SlamLiveOverlayData& overlayStorage() {
            static SlamLiveOverlayData data;
            return data;
        }
    } // namespace

    void setSlamLiveOverlayData(const void* owner, SlamLiveOverlayData data) {
        std::lock_guard lock(overlayMutex());
        overlayOwner() = owner;
        overlayStorage() = std::move(data);
    }

    void clearSlamLiveOverlayData(const void* owner) {
        std::lock_guard lock(overlayMutex());
        if (overlayOwner() == owner) {
            overlayOwner() = nullptr;
            overlayStorage() = SlamLiveOverlayData{};
        }
    }

    SlamLiveOverlayData getSlamLiveOverlayData() {
        std::lock_guard lock(overlayMutex());
        return overlayStorage();
    }

} // namespace lfs::vis
