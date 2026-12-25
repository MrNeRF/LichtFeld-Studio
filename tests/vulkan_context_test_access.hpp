/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "rendering/vulkan_wait.hpp"
#include "window/vulkan_context.hpp"

#include <gtest/gtest.h>

namespace lfs::vis {
    struct VulkanContextTestAccess {
        static void loseDevice(VulkanContext& context) {
            (void)context.mapWaitOutcome(lfs::make_error({.code = ErrorCode::DeviceLost, .domain = ErrorDomain::Vulkan, .detail = "injected device loss", .detection = LFS_SOURCE_SITE_CURRENT()}), "test fence");
        }
        static void setFrameActive(VulkanContext& context, const bool active) {
            context.frame_active_ = active;
        }
        static void quarantine(VulkanContext& context) {
            context.gpu_wait_quarantined_.store(true);
        }
        static void rejectOffscreenFrameBeforeSubmit(VulkanContext& context) {
            context.frame_active_ = true;
            context.frame_rendering_active_ = true;
            context.offscreen_frame_ = true;
            context.framebuffer_resized_ = false;
            context.frame_timeline_waits_valid_ = false;

            auto& cursor = context.frame_timeline_wait_cursors_[VK_NULL_HANDLE];
            ASSERT_EQ(cursor.note(42), lfs::rendering::FrameTimelineWaitAction::Queue);
            // No device or command buffers: reject at the active-slot validation.
            EXPECT_FALSE(context.endFrame());
            EXPECT_FALSE(context.hasActiveFrame());
            EXPECT_FALSE(context.frame_rendering_active_);
            EXPECT_FALSE(context.offscreen_frame_);
            EXPECT_FALSE(context.framebuffer_resized_);
            EXPECT_TRUE(context.frame_timeline_waits_valid_);
            EXPECT_EQ(cursor.note(42), lfs::rendering::FrameTimelineWaitAction::Queue);
        }
    };
} // namespace lfs::vis
