/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/mesh_data.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "rendering/frame_contract.hpp"
#include "rendering/passes/vulkan_viewport_pass.hpp"
#include "window/vulkan_context.hpp"

#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <memory>
#include <string_view>
#include <utility>

namespace {
    using lfs::vis::VulkanContext;

    // A wall that is bright on the left and dark on the right, seen face-on.
    lfs::core::MeshData makeWall(const float distance) {
        using lfs::core::Device;
        using lfs::core::Tensor;
        auto vertices = Tensor::zeros({8, 3}, Device::CPU);
        auto colors = Tensor::ones({8, 4}, Device::CPU);
        auto indices = Tensor::zeros({4, 3}, Device::CPU, lfs::core::DataType::Int32);
        for (int side = 0; side < 2; ++side) {
            for (int corner = 0; corner < 4; ++corner) {
                const int vertex = 4 * side + corner;
                auto* const position = vertices.ptr<float>() + 3 * vertex;
                position[0] = 100.0f * static_cast<float>(side - 1 + corner % 2);
                position[1] = corner < 2 ? -100.0f : 100.0f;
                position[2] = -distance;
                std::fill_n(colors.ptr<float>() + 4 * vertex, 3, side == 0 ? 0.8f : 0.05f);
            }
            for (int i = 0; i < 6; ++i)
                indices.ptr<std::int32_t>()[6 * side + i] = 4 * side + std::array{0, 1, 3, 0, 3, 2}[i];
        }
        lfs::core::MeshData wall(std::move(vertices), std::move(indices));
        wall.colors = std::move(colors);
        wall.compute_normals();
        return wall;
    }

    std::size_t liveBytes(const std::string_view scope) {
        std::size_t bytes = 0;
        for (const auto& row : lfs::diagnostics::VramProfiler::instance().snapshot().rows)
            if (row.scope == scope)
                bytes += row.live_bytes;
        return bytes;
    }

    class CameraEffectsPassTest : public ::testing::Test {
    protected:
        static constexpr float radius = 12.0f; // Target pixels.

        SDL_Window* window = nullptr;
        std::unique_ptr<VulkanContext> context;
        std::unique_ptr<lfs::vis::VulkanViewportPass> pass;
        lfs::core::MeshData wall;

        void SetUp() override {
            if (!SDL_InitSubSystem(SDL_INIT_VIDEO))
                GTEST_SKIP() << SDL_GetError();
            window = SDL_CreateWindow("Camera effects test", 640, 480, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN);
            if (!window)
                GTEST_SKIP() << SDL_GetError();
            context = std::make_unique<VulkanContext>();
            if (!context->init(window, 640, 480))
                GTEST_SKIP() << context->lastError();
            pass = std::make_unique<lfs::vis::VulkanViewportPass>();
            ASSERT_TRUE(pass->init(*context));
        }

        void TearDown() override {
            if (context)
                static_cast<void>(context->waitForSubmittedFrames());
            pass.reset();
            context.reset();
            if (window)
                SDL_DestroyWindow(window);
            SDL_QuitSubSystem(SDL_INIT_VIDEO);
        }

        // Records one live frame of the wall. A focus distance of 0 turns depth of field off.
        VulkanContext::WindowCapture render(const float focus_distance, const float blur_radius = radius, const float haze = 0.0f,
                                            const float output_scale = 1.0f) {
            VulkanContext::Frame frame{};
            EXPECT_TRUE(context->beginFrame({}, frame)) << context->lastError();
            lfs::rendering::FrameView view;
            view.size = {static_cast<int>(frame.extent.width), static_cast<int>(frame.extent.height)};

            lfs::vis::VulkanViewportPassParams params;
            params.frame_slot = frame.frame_slot;
            params.viewport_size = glm::vec2(view.size);
            params.mesh_view_projection = view.getProjectionMatrix() * view.getViewMatrix();
            params.mesh_items.push_back({.mesh = &wall, .light_intensity = 0.0f, .ambient = 1.0f, .backface_culling = false});
            params.camera_effects_frame = &frame;
            params.camera_dof_depth_ready = true;
            params.camera_dof.focal_length_mm = view.focal_length_mm;
            params.camera_dof.near_plane = view.near_plane;
            params.camera_dof.far_plane = view.far_plane;
            params.camera_dof.lens.output_scale = output_scale;
            if (focus_distance > 0.0f) {
                auto& lens = params.camera_dof.lens;
                lens.focus_distance = focus_distance;
                lens.pupil_radius = blur_radius / (view.getCameraIntrinsics().focal_y * std::abs(1.0f / focus_distance - 1.0f / distance));
            }
            if (haze > 0.0f) {
                params.camera_dof.air = {0.5f, 0.5f, 0.5f, haze};
                params.camera_dof.atmosphere = {0.0f, 0.01f, 1.0f, 0.0f};
                params.camera_dof.camera_rotation = {0.0f, 0.0f, 0.0f, 1.0f};
            }
            params.camera_effects_enabled = params.camera_dof.needsDepth();
            pass->prepare(*context, params);
            pass->record(frame.command_buffer, frame.extent, params);
            auto capture = context->captureAndEndActiveFrameRgba();
            EXPECT_TRUE(capture.has_value()) << (capture ? "" : capture.error());
            return capture ? std::move(*capture) : VulkanContext::WindowCapture{};
        }

        void placeWall(const float at) {
            distance = at;
            wall = makeWall(at);
        }

        float distance = 0.0f;
    };

    // Brightness of a pixel in the middle row, right of the edge between the two halves.
    int brightness(const VulkanContext::WindowCapture& image, const float offset) {
        const auto x = static_cast<std::size_t>(static_cast<float>(image.width) * 0.5f + offset);
        return image.rgba.at((static_cast<std::size_t>(image.height / 2) * image.width + x) * 4);
    }

    TEST_F(CameraEffectsPassTest, BlursBothSidesOfTheFocusPlaneByTheLensRadius) {
        for (const auto [wall_distance, focus_distance] : {std::pair(10.0f, 5.0f), std::pair(5.0f, 10.0f)}) {
            for (const float output_scale : {1.0f, 2.0f}) {
                SCOPED_TRACE(testing::Message() << "wall at " << wall_distance << ", supersampling " << output_scale);
                placeWall(wall_distance);
                const auto sharp = render(0.0f);
                ASSERT_GT(sharp.height, 400); // The preview limit of 0.06 of the height is above the test radius.
                const int bright = brightness(sharp, -2.0f);
                const int dark = brightness(sharp, 2.0f);
                ASSERT_GT(bright, dark + 60);

                const auto blurred = render(focus_distance, radius, 0.0f, output_scale);
                ASSERT_EQ(blurred.rgba.size(), sharp.rgba.size());
                EXPECT_NEAR(brightness(blurred, -1.35f * radius), bright, 1);
                EXPECT_NEAR(brightness(blurred, 1.35f * radius), dark, 1);
                EXPECT_LT(brightness(blurred, -0.6f * radius), bright - 4);
                EXPECT_GT(brightness(blurred, 0.6f * radius), dark + 8);
                // An even mix of light at the edge, encoded for display.
                const auto light = [](const int value) { return std::pow((value / 255.0f + 0.055f) / 1.055f, 2.4f); };
                const float middle = 0.5f * (light(brightness(blurred, -0.5f)) + light(brightness(blurred, 0.5f)));
                EXPECT_NEAR(middle, 0.5f * (light(bright) + light(dark)), 0.02f);
                // Away from the edge nothing changes, up to the frame border and its unused padding.
                int largest_change = 0;
                for (std::size_t i = 0; i < sharp.rgba.size(); ++i)
                    if (std::abs(static_cast<float>(i / 4 % sharp.width) - 0.5f * static_cast<float>(sharp.width)) > 1.35f * radius)
                        largest_change = std::max(largest_change, std::abs(blurred.rgba[i] - sharp.rgba[i]));
                EXPECT_LE(largest_change, 1);
            }
        }
    }

    TEST_F(CameraEffectsPassTest, KeepsFocusedPixelsExact) {
        placeWall(5.0f);
        const auto sharp = render(0.0f);
        EXPECT_EQ(render(5.0f + 1e-4f, 0.25f).rgba, sharp.rgba);
        EXPECT_EQ(render(0.0f).rgba, sharp.rgba);
    }

    TEST_F(CameraEffectsPassTest, FreesScratchWhenOnlyHazeOrNothingRemains) {
        constexpr std::string_view scratch = "vulkan.camera.dof_scratch";
        constexpr std::string_view scene_copy = "vulkan.camera.scene_copy";
        auto& profiler = lfs::diagnostics::VramProfiler::instance();
        const bool profiled = profiler.enabled();
        profiler.setEnabled(true);
        placeWall(10.0f);
        // One more frame than slots, so that a slot still in flight is freed too.
        const auto render_all_slots = [&](const float focus_distance, const float haze) {
            for (std::size_t i = 0; i <= context->framesInFlight(); ++i)
                render(focus_distance, radius, haze);
        };
        render_all_slots(0.0f, 0.0f);
        EXPECT_EQ(liveBytes(scratch), 0u);
        for (int repeat = 0; repeat < 2; ++repeat) {
            render_all_slots(5.0f, 0.5f);
            const auto one_slot = lfs::vis::DofSchedule(480).scratchBytes(640, 480);
            EXPECT_GE(liveBytes(scratch), context->framesInFlight() * one_slot);
            render_all_slots(0.0f, 0.5f);
            EXPECT_EQ(liveBytes(scratch), 0u);
            EXPECT_GT(liveBytes(scene_copy), 0u);
            render_all_slots(0.0f, 0.0f);
            EXPECT_EQ(liveBytes(scene_copy), 0u);
        }
        profiler.setEnabled(profiled);
    }
} // namespace
