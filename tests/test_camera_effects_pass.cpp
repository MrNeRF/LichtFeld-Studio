/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/mesh_data.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "rendering/frame_contract.hpp"
#include "rendering/passes/vulkan_viewport_pass.hpp"
#include "rendering/rendering_types.hpp"
#include "window/vulkan_context.hpp"

#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <gtest/gtest.h>
#include <memory>
#include <numbers>
#include <string_view>
#include <utility>
#include <vector>

namespace {
    using lfs::rendering::FrameView;
    using lfs::vis::CameraDepthOfField;
    using lfs::vis::VulkanContext;

    // A rectangle seen face-on. It fills the height by default.
    struct Plate {
        float left = 0.0f; // Scene units.
        float right = 0.0f;
        float distance = 0.0f;
        float brightness = 0.0f;
        float bottom = -100.0f;
        float top = 100.0f;
    };

    lfs::core::MeshData makePlates(const std::vector<Plate>& plates) {
        using lfs::core::Device;
        using lfs::core::Tensor;
        auto vertices = Tensor::zeros({4 * plates.size(), 3}, Device::CPU);
        auto colors = Tensor::ones({4 * plates.size(), 4}, Device::CPU);
        auto indices = Tensor::zeros({2 * plates.size(), 3}, Device::CPU, lfs::core::DataType::Int32);
        for (std::size_t i = 0; i < plates.size(); ++i) {
            for (std::size_t corner = 0; corner < 4; ++corner) {
                const auto vertex = 4 * i + corner;
                auto* const position = vertices.ptr<float>() + 3 * vertex;
                position[0] = corner % 2 == 0 ? plates[i].left : plates[i].right;
                position[1] = corner < 2 ? plates[i].bottom : plates[i].top;
                position[2] = -plates[i].distance;
                std::fill_n(colors.ptr<float>() + 4 * vertex, 3, plates[i].brightness);
            }
            for (std::size_t k = 0; k < 6; ++k)
                indices.ptr<std::int32_t>()[6 * i + k] = static_cast<std::int32_t>(4 * i) + std::array{0, 1, 3, 0, 3, 2}[k];
        }
        lfs::core::MeshData mesh(std::move(vertices), std::move(indices));
        mesh.colors = std::move(colors);
        mesh.compute_normals();
        return mesh;
    }

    // A wall that is bright on the left and dark on the right.
    lfs::core::MeshData makeWall(const float distance) {
        return makePlates({{-100.0f, 0.0f, distance, 0.8f}, {0.0f, 100.0f, distance, 0.05f}});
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

        // Records one frame of the wall. A focus distance of 0 turns depth of field off.
        VulkanContext::WindowCapture render(const float focus_distance, const float blur_radius = radius, const float haze = 0.0f,
                                            const float output_scale = 1.0f,
                                            const std::function<void(FrameView&, CameraDepthOfField&)>& adjust = {}) {
            VulkanContext::Frame frame{};
            EXPECT_TRUE(offscreen ? context->beginOffscreenFrame({640, 480}, {}, frame) : context->beginFrame({}, frame))
                << context->lastError();
            FrameView view;
            view.size = {static_cast<int>(frame.extent.width), static_cast<int>(frame.extent.height)};

            lfs::vis::VulkanViewportPassParams params;
            params.frame_slot = frame.frame_slot;
            params.viewport_size = glm::vec2(view.size);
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
            if (adjust)
                adjust(view, params.camera_dof);
            params.mesh_view_projection = view.getProjectionMatrix() * view.getViewMatrix();
            params.camera_effects_enabled = params.camera_dof.needsDepth();
            params.camera_effects_recorded = &recorded;
            pass->prepare(*context, params);
            pass->record(frame.command_buffer, frame.extent, params);
            auto capture = context->captureAndEndActiveFrameRgba(false, offscreen);
            EXPECT_TRUE(capture.has_value()) << (capture ? "" : capture.error());
            return capture ? std::move(*capture) : VulkanContext::WindowCapture{};
        }

        void placeWall(const float at) {
            distance = at;
            wall = makeWall(at);
        }

        // Distance of a surface with this signed blur radius, when the wall has blur_radius.
        float distanceAt(const float signed_radius, const float focus_distance, const float blur_radius) const {
            return 1.0f / (1.0f / focus_distance - signed_radius / blur_radius * std::abs(1.0f / focus_distance - 1.0f / distance));
        }

        // Size of one pixel at the distance of the wall.
        float pixel() const {
            FrameView view;
            view.size = {640, 480};
            return distance / view.getCameraIntrinsics().focal_x;
        }

        float distance = 0.0f;
        bool offscreen = false;
        bool recorded = false;
    };

    // Brightness of a pixel in the middle row, right of the edge between the two halves.
    int brightness(const VulkanContext::WindowCapture& image, const float offset) {
        const auto x = static_cast<std::size_t>(static_cast<float>(image.width) * 0.5f + offset);
        return image.rgba.at((static_cast<std::size_t>(image.height / 2) * image.width + x) * 4);
    }

    float light(const int value) {
        const float encoded = static_cast<float>(value) / 255.0f;
        return encoded <= 0.04045f ? encoded / 12.92f : std::pow((encoded + 0.055f) / 1.055f, 2.4f);
    }

    double totalLight(const VulkanContext::WindowCapture& image) {
        double sum = 0.0;
        for (std::size_t i = 0; i < image.rgba.size(); i += 4)
            sum += light(image.rgba[i]);
        return sum;
    }

    // Share of a uniform disk of radius 1 beyond a line at distance t from its center.
    double diskShare(const double t) {
        const double x = std::clamp(t, -1.0, 1.0);
        return (std::acos(x) - x * std::sqrt(1.0 - x * x)) / std::numbers::pi;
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

    TEST_F(CameraEffectsPassTest, ApertureSamplesAverageToTheLensDisk) {
        // The cells shift the edge by whole pixels. Ties at pixel centers would bias every sample the same way.
        constexpr float disk = 16.0f;
        for (const auto [wall_distance, focus_distance] : {std::pair(10.0f, 5.0f), std::pair(5.0f, 10.0f), std::pair(5.0f, 5.0f)}) {
            SCOPED_TRACE(testing::Message() << "wall at " << wall_distance << ", focus at " << focus_distance);
            placeWall(wall_distance);
            const auto sharp = render(0.0f);
            const bool focused = wall_distance == focus_distance;
            const auto row = static_cast<std::size_t>(sharp.height / 2) * static_cast<std::size_t>(sharp.width);
            std::vector<double> sum(static_cast<std::size_t>(sharp.width));
            for (const auto& sample : lfs::vis::apertureLattice()) {
                const auto image = render(focus_distance, disk, 0.0f, 1.0f, [&](FrameView& view, CameraDepthOfField& dof) {
                    if (focused)
                        dof.lens.pupil_radius = 0.5f;
                    dof.lens.intrinsics = view.getCameraIntrinsics();
                    const auto camera = dof.lens.apertureCamera(view.rotation, view.translation, sample.position);
                    view.translation = camera.translation;
                    view.intrinsics_override = camera.intrinsics;
                    dof.lens.intrinsics = camera.intrinsics;
                    dof.half_extent = sample.half_extent;
                });
                ASSERT_TRUE(recorded);
                for (std::size_t x = 0; x < sum.size(); ++x)
                    sum[x] += sample.weight * light(image.rgba[(row + x) * 4]);
            }
            const float bright = light(brightness(sharp, -40.0f));
            const float dark = light(brightness(sharp, 40.0f));
            for (int k = -30; k < 30; ++k) {
                const double share = focused ? (k < 0 ? 1.0 : 0.0) : diskShare((k + 0.5) / disk);
                const double coverage = (sum[static_cast<std::size_t>(sharp.width / 2 + k)] - dark) / (bright - dark);
                EXPECT_NEAR(coverage, share, focused ? 0.005 : 0.02) << "pixel " << k;
            }
        }
    }

    TEST_F(CameraEffectsPassTest, HazeFollowsThePrincipalPoint) {
        placeWall(10.0f);
        const auto haze = [&](const glm::vec2 offset) {
            return render(0.0f, radius, 1.0f, 1.0f, [&](FrameView& view, CameraDepthOfField& dof) {
                const glm::vec2 center = 0.5f * glm::vec2(view.size) + offset;
                dof.lens.intrinsics = {50.0f, 50.0f, center.x, center.y}; // Wide, so the haze varies.
            });
        };
        const auto centered = haze({0.0f, 0.0f});
        const auto shifted = haze({60.0f, 40.0f});
        int largest_error = 0;
        int largest_change = 0;
        for (int y = 40; y < centered.height; ++y) {
            for (int x = centered.width / 2 + 60; x < centered.width; ++x) { // The dark half of the wall.
                const auto at = [&](const int px, const int py) { return static_cast<std::size_t>(py * centered.width + px) * 4; };
                largest_error = std::max(largest_error, std::abs(shifted.rgba[at(x, y)] - centered.rgba[at(x - 60, y - 40)]));
                largest_change = std::max(largest_change, std::abs(shifted.rgba[at(x, y)] - centered.rgba[at(x, y)]));
            }
        }
        EXPECT_LE(largest_error, 1);
        EXPECT_GT(largest_change, 8);
    }

    TEST_F(CameraEffectsPassTest, RejectsNonSquarePixels) {
        placeWall(10.0f);
        const auto stretch = [](const float ratio) {
            return [ratio](FrameView& view, CameraDepthOfField& dof) {
                dof.lens.intrinsics = view.getCameraIntrinsics();
                dof.lens.intrinsics.focal_x *= ratio;
            };
        };
        render(5.0f, radius, 0.0f, 1.0f, stretch(1.0f));
        EXPECT_TRUE(recorded);
        render(5.0f, radius, 0.0f, 1.0f, stretch(1.01f));
        EXPECT_FALSE(recorded);
    }

    TEST_F(CameraEffectsPassTest, OffscreenFramesFreeEverySlotTheyUsed) {
        auto& profiler = lfs::diagnostics::VramProfiler::instance();
        const bool profiled = profiler.enabled();
        profiler.setEnabled(true);
        placeWall(10.0f);
        offscreen = true;
        const auto first = render(5.0f);
        for (std::size_t i = 0; i < context->framesInFlight(); ++i)
            EXPECT_EQ(render(5.0f).rgba, first.rgba);
        EXPECT_GE(liveBytes("vulkan.camera.dof_scratch"), context->framesInFlight() * lfs::vis::DofSchedule(480).scratchBytes(640, 480));
        for (std::size_t slot = 0; slot < context->framesInFlight(); ++slot)
            pass->releaseOffscreenResources(slot);
        EXPECT_EQ(liveBytes("vulkan.camera.dof_scratch"), 0u);
        EXPECT_EQ(liveBytes("vulkan.camera.scene_copy"), 0u);
        context->discardOffscreenFrame();
        profiler.setEnabled(profiled);
    }

    TEST_F(CameraEffectsPassTest, BlursANearBarOverASharpBackground) {
        distance = 5.0f;
        const float half_width = 20.0f;
        for (const float blur : {8.0f, 12.0f, 20.0f}) { // The last one needs the second near level.
            SCOPED_TRACE(testing::Message() << "blur radius " << blur);
            wall = makePlates({{-100.0f, 100.0f, 10.0f, 0.05f}, {-half_width * pixel(), half_width * pixel(), distance, 0.8f}});
            const auto sharp = render(0.0f);
            const float bright = light(brightness(sharp, 0.0f));
            const float dark = light(brightness(sharp, 60.0f));
            const auto blurred = render(10.0f, blur);
            for (int k = -50; k < 50; ++k) {
                const float x = static_cast<float>(k) + 0.5f;
                const double coverage = (light(brightness(blurred, x)) - dark) / (bright - dark);
                EXPECT_NEAR(coverage, diskShare((x - half_width) / blur) - diskShare((x + half_width) / blur), 0.06) << "pixel " << k;
            }
        }
    }

    TEST_F(CameraEffectsPassTest, SharpPostDoesNotDarkenTheBlurBehindIt) {
        distance = 10.0f;
        const float post = 5.0f / distance * pixel(); // One pixel at the distance of the post.
        std::vector<Plate> plates{{-30.0f * post, 30.0f * post, 5.0f, 0.0f}};
        for (int i = -10; i < 10; ++i)
            plates.push_back({40.0f * static_cast<float>(i) * pixel(), 40.0f * static_cast<float>(i + 1) * pixel(), distance, i % 2 == 0 ? 0.3f : 0.8f});
        wall = makePlates(plates);
        const auto sharp = render(0.0f);
        const auto blurred = render(5.0f, 20.0f);
        for (int k = -120; k < 120; ++k) {
            const float x = static_cast<float>(k) + 0.5f;
            if (std::abs(x) < 30.0f)
                EXPECT_EQ(brightness(blurred, x), brightness(sharp, x)) << "pixel " << k;
            else
                EXPECT_GE(brightness(blurred, x), brightness(sharp, 100.0f) - 1) << "pixel " << k; // The darker stripe.
        }
    }

    TEST_F(CameraEffectsPassTest, KeepsTheLightOfAOnePixelEmitter) {
        distance = 5.0f;
        for (const auto [focus_distance, background] : {std::pair(10.0f, 10.0f), std::pair(4.0f, 5.001f)}) {
            SCOPED_TRACE(testing::Message() << "focus at " << focus_distance);
            wall = makePlates({{-100.0f, 100.0f, background, 0.0f}, {0.0f, pixel(), distance, 1.0f, 0.0f, pixel()}});
            const double emitted = totalLight(render(0.0f));
            ASSERT_GT(emitted, 0.4);
            EXPECT_NEAR(totalLight(render(focus_distance, 4.0f)) / emitted, 1.0, 0.05);
        }
    }

    TEST_F(CameraEffectsPassTest, FarBlurKeepsItsLightBeforeAFartherBackground) {
        distance = 5.0f;
        constexpr float focus = 4.0f;
        constexpr float blur = 8.0f;
        const float edge = 4.0f * pixel();
        for (const float background_blur : {16.0f, 24.0f}) {
            SCOPED_TRACE(testing::Message() << "background blur " << background_blur);
            const float background = distanceAt(background_blur, focus, blur);
            wall = makePlates({{-100.0f, 100.0f, background, 0.0f}, {-edge, edge, distance, 1.0f, -edge, edge}});
            const double emitted = totalLight(render(0.0f));
            EXPECT_NEAR(totalLight(render(focus, blur)) / emitted, 1.0, 0.08);

            // A dark bar must stay as dark as the lens leaves it.
            wall = makePlates({{-100.0f, 100.0f, background, 0.8f}, {-edge, edge, distance, 0.0f}});
            const auto image = render(focus, blur);
            const float bright = light(brightness(image, 100.0f));
            double darkness = 0.0;
            for (int k = -40; k < 40; ++k)
                darkness += 1.0 - light(brightness(image, static_cast<float>(k) + 0.5f)) / bright;
            EXPECT_NEAR(darkness / 8.0, 1.0, 0.08);
            EXPECT_NEAR(light(brightness(image, 0.5f)) / bright, 1.0 - diskShare(-4.0 / blur) + diskShare(4.0 / blur), 0.05);
        }
    }

    TEST_F(CameraEffectsPassTest, BackgroundCrossesTheFocusPlaneWithoutAJump) {
        distance = 5.0f;
        constexpr float focus = 10.0f;
        const float edge = 4.0f * pixel();
        for (const float blur : {8.0f, 12.0f, 24.0f}) {
            SCOPED_TRACE(testing::Message() << "bar blur " << blur);
            const double expected = 1.0 - diskShare(-4.0 / blur) + diskShare(4.0 / blur);
            float previous = 0.0f;
            for (int step = -10; step <= 10; ++step) {
                const float background_blur = 0.05f * static_cast<float>(step);
                wall = makePlates({{-100.0f, 100.0f, distanceAt(background_blur, focus, blur), 0.8f}, {-edge, edge, distance, 0.0f}});
                const auto image = render(focus, blur);
                const float through = light(brightness(image, 0.5f)) / light(brightness(image, 100.0f));
                EXPECT_NEAR(through, expected, 0.05) << "background blur " << background_blur;
                if (step > -10)
                    EXPECT_NEAR(through, previous, 0.01) << "background blur " << background_blur;
                previous = through;
            }
        }
    }

    TEST_F(CameraEffectsPassTest, StripesContinueBehindANearWire) {
        distance = 5.0f;
        constexpr float focus = 10.0f;
        const float pixel_behind = focus / distance * pixel();
        std::vector<Plate> plates{{-2.0f * pixel(), 2.0f * pixel(), distance, 0.0f}};
        for (int i = -20; i < 20; ++i) // The wire covers the middle of a dark stripe.
            plates.push_back({(8.0f * static_cast<float>(i) - 4.0f) * pixel_behind, (8.0f * static_cast<float>(i) + 4.0f) * pixel_behind,
                              focus, i % 2 == 0 ? 0.05f : 0.8f});
        wall = makePlates(plates);
        const int dark = brightness(render(0.0f), 16.5f);
        for (const float half_extent : {0.0f, 0.125f}) { // The whole disk and one aperture sample.
            SCOPED_TRACE(testing::Message() << "half extent " << half_extent);
            const auto image = render(focus, 12.0f, 0.0f, 1.0f, [&](FrameView&, CameraDepthOfField& dof) {
                dof.half_extent = glm::vec2(half_extent);
            });
            for (int k = -4; k < 4; ++k)
                EXPECT_LE(brightness(image, static_cast<float>(k) + 0.5f), dark + 2) << "pixel " << k;
        }
    }

    TEST_F(CameraEffectsPassTest, LoneLineDoesNotSpreadBehindANearBar) {
        distance = 5.0f;
        constexpr float focus = 10.0f;
        const float pixel_behind = focus / distance * pixel();
        const auto inside = [&](const float line_brightness) { // A one pixel line touches the right edge of the bar.
            wall = makePlates({{-100.0f, 100.0f, focus, 0.8f},
                               {8.0f * pixel_behind, 9.0f * pixel_behind, 0.999f * focus, line_brightness},
                               {-8.0f * pixel(), 8.0f * pixel(), distance, 0.05f}});
            return render(focus, 24.0f);
        };
        const auto plain = inside(0.8f);
        const auto line = inside(0.05f);
        ASSERT_LT(brightness(line, 8.5f), brightness(plain, 8.5f) - 40);
        for (int k = -8; k < 6; ++k) // The two pixels next to the line may continue it.
            EXPECT_GE(brightness(line, static_cast<float>(k) + 0.5f), brightness(plain, static_cast<float>(k) + 0.5f) - 25) << "pixel " << k;
    }

    TEST_F(CameraEffectsPassTest, ApertureSamplesFillTheDiskAtAQuarterPixel) {
        // The ripple between the samples is strongest near this radius and phase.
        constexpr float blur = 10.0f;
        constexpr float phase = 0.25f;
        distance = 5.0f;
        for (const auto [focus_distance, background] : {std::pair(10.0f, 10.0f), std::pair(4.0f, 5.001f)}) {
            SCOPED_TRACE(testing::Message() << "focus at " << focus_distance);
            const float signed_blur = focus_distance < distance ? blur : -blur;
            std::vector<double> sum;
            VulkanContext::WindowCapture image;
            for (const auto& sample : lfs::vis::apertureLattice()) {
                // The raster would snap a point to a pixel. Four pixels share its light instead.
                // The mesh shader shows a brightness b as b / (1 + b).
                const glm::vec2 point = phase + signed_blur * sample.position;
                std::vector<Plate> plates{{-100.0f, 100.0f, background, 0.0f}};
                for (int i = 0; i < 4; ++i) {
                    const glm::vec2 cell = glm::floor(point - 0.5f) + glm::vec2(i % 2, i / 2);
                    const glm::vec2 overlap = 1.0f - glm::abs(cell + 0.5f - point);
                    const float share = 0.9f * overlap.x * overlap.y;
                    plates.push_back({cell.x * pixel(), (cell.x + 1.0f) * pixel(), distance, share / (1.0f - share),
                                      cell.y * pixel(), (cell.y + 1.0f) * pixel()});
                }
                wall = makePlates(plates);
                image = render(focus_distance, blur, 0.0f, 1.0f, [&](FrameView&, CameraDepthOfField& dof) {
                    dof.half_extent = sample.half_extent;
                });
                sum.resize(image.rgba.size() / 4);
                for (std::size_t i = 0; i < sum.size(); ++i)
                    sum[i] += sample.weight * light(image.rgba[4 * i]);
            }
            double count = 0.0;
            double mean = 0.0;
            double squares = 0.0;
            for (int y = 0; y < image.height; ++y) {
                for (int x = 0; x < image.width; ++x) {
                    const glm::vec2 offset(static_cast<float>(x - image.width / 2) + 0.5f, static_cast<float>(image.height / 2 - y) - 0.5f);
                    if (glm::length(offset - phase) > 0.75f * blur)
                        continue;
                    const double value = sum[static_cast<std::size_t>(y * image.width + x)];
                    count += 1.0;
                    mean += value;
                    squares += value * value;
                }
            }
            mean /= count;
            ASSERT_GT(mean, 0.0);
            EXPECT_LE(std::sqrt(squares / count - mean * mean) / mean, 0.05);
        }
    }

    TEST_F(CameraEffectsPassTest, OrthographicBlursBothSidesAndBehindTheEyePlane) {
        constexpr float ortho_scale = 80.0f;
        const auto render_ortho = [&](const float focus_distance, const float blur_radius, const float output_scale = 1.0f) {
            return render(0.0f, 0.0f, 0.0f, output_scale, [&](FrameView& view, CameraDepthOfField& dof) {
                view.orthographic = true;
                view.ortho_scale = ortho_scale;
                view.near_plane = lfs::rendering::ORTHO_NEAR_PLANE;
                dof.near_plane = lfs::rendering::ORTHO_NEAR_PLANE;
                dof.lens.orthographic = true;
                dof.lens.intrinsics = view.getCameraIntrinsics();
                if (blur_radius > 0.0f) {
                    dof.lens.focus_distance = focus_distance;
                    const float delta = std::abs(distance - focus_distance);
                    dof.lens.pupil_radius = blur_radius / (ortho_scale * std::max(delta, 1.0f));
                }
            });
        };

        for (const auto [wall_distance, focus_distance] : {std::pair(10.0f, 5.0f),
                                                           std::pair(5.0f, 10.0f),
                                                           std::pair(-2.0f, -7.0f),
                                                           std::pair(-7.0f, -2.0f),
                                                           std::pair(-3.0f, 0.0f)}) {
            for (const float output_scale : {1.0f, 2.0f}) {
                SCOPED_TRACE(testing::Message() << "ortho wall " << wall_distance << ", focus " << focus_distance
                                                << ", supersampling " << output_scale);
                placeWall(wall_distance);
                const auto sharp = render_ortho(0.0f, 0.0f);
                const int bright = brightness(sharp, -2.0f);
                const int dark = brightness(sharp, 2.0f);
                ASSERT_GT(bright, dark + 60);

                const auto blurred = render_ortho(focus_distance, radius, output_scale);
                ASSERT_TRUE(recorded);
                ASSERT_EQ(blurred.rgba.size(), sharp.rgba.size());
                EXPECT_NEAR(brightness(blurred, -1.35f * radius), bright, 1);
                EXPECT_NEAR(brightness(blurred, 1.35f * radius), dark, 1);
                EXPECT_LT(brightness(blurred, -0.6f * radius), bright - 4);
                EXPECT_GT(brightness(blurred, 0.6f * radius), dark + 8);
                const float middle = 0.5f * (light(brightness(blurred, -0.5f)) + light(brightness(blurred, 0.5f)));
                EXPECT_NEAR(middle, 0.5f * (light(bright) + light(dark)), 0.02f);
            }
        }

        // Focus plane stays pixel-exact even behind the eye plane.
        for (const float focused : {-3.0f, 0.0f, 5.0f}) {
            SCOPED_TRACE(testing::Message() << "ortho focused at " << focused);
            placeWall(focused);
            const auto sharp = render_ortho(0.0f, 0.0f);
            const auto in_focus = render_ortho(focused, radius);
            ASSERT_TRUE(recorded);
            EXPECT_EQ(in_focus.rgba, sharp.rgba);
        }
    }

    TEST_F(CameraEffectsPassTest, OrthographicApertureSamplesAverageToTheLensDisk) {
        constexpr float disk = 16.0f;
        constexpr float ortho_scale = 80.0f;
        for (const auto [wall_distance, focus_distance] : {std::pair(10.0f, 5.0f),
                                                           std::pair(5.0f, 10.0f),
                                                           std::pair(5.0f, 5.0f),
                                                           std::pair(-6.0f, -1.0f),
                                                           std::pair(-2.0f, -2.0f)}) {
            SCOPED_TRACE(testing::Message() << "ortho wall " << wall_distance << ", focus " << focus_distance);
            placeWall(wall_distance);
            const auto sharp = render(0.0f, 0.0f, 0.0f, 1.0f, [&](FrameView& view, CameraDepthOfField& dof) {
                view.orthographic = true;
                view.ortho_scale = ortho_scale;
                view.near_plane = lfs::rendering::ORTHO_NEAR_PLANE;
                dof.near_plane = lfs::rendering::ORTHO_NEAR_PLANE;
                dof.lens.orthographic = true;
            });
            const bool focused = wall_distance == focus_distance;
            const auto row = static_cast<std::size_t>(sharp.height / 2) * static_cast<std::size_t>(sharp.width);
            std::vector<double> sum(static_cast<std::size_t>(sharp.width));
            for (const auto& sample : lfs::vis::apertureLattice()) {
                const auto image = render(0.0f, 0.0f, 0.0f, 1.0f, [&](FrameView& view, CameraDepthOfField& dof) {
                    view.orthographic = true;
                    view.ortho_scale = ortho_scale;
                    view.near_plane = lfs::rendering::ORTHO_NEAR_PLANE;
                    dof.near_plane = lfs::rendering::ORTHO_NEAR_PLANE;
                    dof.lens.orthographic = true;
                    dof.lens.focus_distance = focus_distance;
                    dof.lens.intrinsics = view.getCameraIntrinsics();
                    dof.lens.pupil_radius = focused ? 0.05f : disk / (ortho_scale * std::abs(wall_distance - focus_distance));
                    const auto camera = dof.lens.apertureCamera(view.rotation, view.translation, sample.position);
                    view.ortho_shear = camera.ortho_shear;
                    view.ortho_focus_distance = focus_distance;
                    dof.ortho_shear = camera.ortho_shear;
                    dof.half_extent = sample.half_extent;
                });
                ASSERT_TRUE(recorded);
                for (std::size_t x = 0; x < sum.size(); ++x)
                    sum[x] += sample.weight * light(image.rgba[(row + x) * 4]);
            }
            const float bright = light(brightness(sharp, -40.0f));
            const float dark = light(brightness(sharp, 40.0f));
            for (int k = -30; k < 30; ++k) {
                const double share = focused ? (k < 0 ? 1.0 : 0.0) : diskShare((k + 0.5) / disk);
                const double coverage = (sum[static_cast<std::size_t>(sharp.width / 2 + k)] - dark) / (bright - dark);
                EXPECT_NEAR(coverage, share, focused ? 0.005 : 0.02) << "pixel " << k;
            }
        }
    }

    TEST_F(CameraEffectsPassTest, OrthographicHazeUsesLinearDepth) {
        constexpr float ortho_scale = 80.0f;
        const auto render_haze = [&](const float wall_distance, const float haze_start) {
            placeWall(wall_distance);
            return render(0.0f, 0.0f, 1.0f, 1.0f, [&](FrameView& view, CameraDepthOfField& dof) {
                view.orthographic = true;
                view.ortho_scale = ortho_scale;
                view.near_plane = lfs::rendering::ORTHO_NEAR_PLANE;
                dof.near_plane = lfs::rendering::ORTHO_NEAR_PLANE;
                dof.lens.orthographic = true;
                dof.ortho_extent_world = static_cast<float>(view.size.y) / ortho_scale;
                dof.atmosphere = {haze_start, 0.05f, 1.0f, 0.0f};
            });
        };
        placeWall(10.0f);
        const auto plain = render(0.0f, 0.0f, 0.0f, 1.0f, [&](FrameView& view, CameraDepthOfField&) {
            view.orthographic = true;
            view.ortho_scale = ortho_scale;
            view.near_plane = lfs::rendering::ORTHO_NEAR_PLANE;
        });
        const auto clear = render_haze(3.0f, 10.0f);
        const auto behind_eye = render_haze(-5.0f, 0.0f);
        const auto hazy = render_haze(3.0f, 0.0f);
        const auto farther = render_haze(20.0f, 0.0f);
        EXPECT_NEAR(brightness(clear, 40.0f), brightness(plain, 40.0f), 1);
        EXPECT_NEAR(brightness(behind_eye, 40.0f), brightness(plain, 40.0f), 1);
        EXPECT_GT(brightness(hazy, 40.0f), brightness(plain, 40.0f) + 20);
        EXPECT_GT(brightness(farther, 40.0f), brightness(hazy, 40.0f) + 20);
    }

    TEST(CameraEffectsSettingsTest, LockedFocusPointSupportsSignedOrthographicDepth) {
        lfs::vis::RenderSettings settings;
        settings.focus_point_locked = true;
        settings.focus_distance = 5.0f;
        settings.focus_point = {0.0f, 0.0f, 3.0f}; // Axial depth -3.0 for an identity view.
        settings.orthographic = false;
        EXPECT_FLOAT_EQ(settings.focusDistanceForView(glm::mat4(1.0f)), 5.0f);
        settings.orthographic = true;
        EXPECT_FLOAT_EQ(settings.focusDistanceForView(glm::mat4(1.0f)), -3.0f);
        settings.focus_point = {0.0f, 0.0f, 0.0f};
        EXPECT_FLOAT_EQ(settings.focusDistanceForView(glm::mat4(1.0f)), 0.0f);
    }

    TEST_F(CameraEffectsPassTest, FarEdgeFallsOffWithoutRings) {
        distance = 5.0f;
        constexpr float focus = 4.0f;
        for (const float blur : {8.0f, 15.0f}) {
            SCOPED_TRACE(testing::Message() << "far blur radius " << blur);
            // Bright blurred plate on the left against an empty infinite black background on the right.
            wall = makePlates({{-100.0f, 0.0f, distance, 0.8f}});
            const auto image = render(focus, blur);
            const float bright = light(brightness(image, -100.0f));
            ASSERT_GT(bright, 0.3f);
            float previous = 1.0f;
            for (int k = 0; k < 60; ++k) {
                const float share = light(brightness(image, static_cast<float>(k) + 0.5f)) / bright;
                // Strictly monotone falloff: no concentric ripple crests into the black background.
                EXPECT_LE(share, previous + 0.005f) << "pixel " << k;
                EXPECT_NEAR(share, diskShare((static_cast<float>(k) + 0.5) / blur), 0.07) << "pixel " << k;
                previous = share;
            }
            // No leaked grey halo past the true blur reach (+4 px for upsampling tail).
            for (int k = static_cast<int>(std::ceil(blur)) + 6; k < 60; ++k)
                EXPECT_LE(brightness(image, static_cast<float>(k) + 0.5f), 2) << "leaked halo at pixel " << k;
        }
    }

    TEST_F(CameraEffectsPassTest, OrthographicFarEdgeFallsOffWithoutRings) {
        constexpr float ortho_scale = 80.0f;
        distance = 5.0f;
        constexpr float focus = 2.0f;
        constexpr float blur = 15.0f;
        wall = makePlates({{-100.0f, 0.0f, distance, 0.8f}});
        const auto image = render(0.0f, 0.0f, 0.0f, 1.0f, [&](FrameView& view, CameraDepthOfField& dof) {
            view.orthographic = true;
            view.ortho_scale = ortho_scale;
            view.near_plane = lfs::rendering::ORTHO_NEAR_PLANE;
            dof.near_plane = lfs::rendering::ORTHO_NEAR_PLANE;
            dof.lens.orthographic = true;
            dof.lens.focus_distance = focus;
            dof.lens.intrinsics = view.getCameraIntrinsics();
            dof.lens.pupil_radius = blur / (ortho_scale * (distance - focus));
        });
        ASSERT_TRUE(recorded);
        const float bright = light(brightness(image, -100.0f));
        ASSERT_GT(bright, 0.3f);
        float previous = 1.0f;
        for (int k = 0; k < 60; ++k) {
            const float share = light(brightness(image, static_cast<float>(k) + 0.5f)) / bright;
            EXPECT_LE(share, previous + 0.005f) << "pixel " << k;
            EXPECT_NEAR(share, diskShare((static_cast<float>(k) + 0.5) / blur), 0.07) << "pixel " << k;
            previous = share;
        }
        for (int k = static_cast<int>(std::ceil(blur)) + 6; k < 60; ++k)
            EXPECT_LE(brightness(image, static_cast<float>(k) + 0.5f), 2) << "leaked halo at pixel " << k;
    }

    TEST_F(CameraEffectsPassTest, FarBokehDiskIsFlatWithoutHollowRing) {
        distance = 5.0f;
        constexpr float focus = 4.0f;
        for (const float blur : {8.0f, 16.0f}) {
            SCOPED_TRACE(testing::Message() << "emitter blur radius " << blur);
            // Small emitter against empty infinite black background (2x2 px so 8-bit quantization does not clip the r=16 tail).
            wall = makePlates({{-pixel(), pixel(), distance, 1.0f, -pixel(), pixel()}});
            const double emitted = totalLight(render(0.0f));
            ASSERT_GT(emitted, 1.5);
            const auto image = render(focus, blur);
            EXPECT_NEAR(totalLight(image) / emitted, 1.0, 0.06);

            // Center brightness must not dip into a hollow donut ring relative to outer radii.
            const float center = light(brightness(image, 0.5f));
            ASSERT_GT(center, 0.0f);
            for (int k = 1; k < static_cast<int>(blur * 0.85f); ++k) {
                const float radial = light(brightness(image, static_cast<float>(k) + 0.5f));
                EXPECT_LE(radial, center * 1.08f + 0.003f) << "hollow ring spike at pixel " << k;
            }
        }
    }

    TEST_F(CameraEffectsPassTest, HoleFillTransitionAcrossTileBoundaryIsSmooth) {
        distance = 5.0f;
        constexpr float focus = 10.0f;
        const float half_width = 18.0f * pixel();
        // A 36-px solid near bar over a sharp 0.8 / 0.05 step edge.
        wall = makePlates({{-100.0f, 0.0f, focus, 0.8f},
                           {0.0f, 100.0f, focus, 0.05f},
                           {-half_width, half_width, distance, 0.0f}});
        const auto a = render(focus, 19.8f);
        const auto b = render(focus, 20.2f);
        // Crossing tile.x = 20 (reach = 24) must not jump discretely across background mip levels.
        for (int k = -16; k <= 16; ++k) {
            const float diff = std::abs(light(brightness(a, static_cast<float>(k) + 0.5f)) -
                                        light(brightness(b, static_cast<float>(k) + 0.5f)));
            EXPECT_LE(diff, 0.03f) << "hole_fill mip pop at pixel " << k;
        }
    }

    TEST_F(CameraEffectsPassTest, NearBarOverSharpWallBesideFarSkyKeepsSharpWall) {
        distance = 5.0f;
        constexpr float focus = 10.0f;
        const float bar_half = 4.0f * pixel();
        const float wall_pixel = focus / distance * pixel();
        // Bright sharp wall covers left half up to x = +16 px; empty infinite black sky on the right
        // (within the 28.8 px far-sky blur reach of the bar).
        wall = makePlates({{-100.0f, 16.0f * wall_pixel, focus, 0.8f},
                           {-bar_half, bar_half, distance, 0.0f}});
        const auto blurred = render(focus, 12.0f);
        const float bright = light(brightness(blurred, -100.0f));
        ASSERT_GT(bright, 0.3f);
        // Behind the near bar (over the sharp wall), the hole must fill from the sharp wall,
        // NOT be blackened by renormalized distant sky bokeh from the right side.
        const float expected = static_cast<float>(1.0 - diskShare(-4.0 / 12.0) + diskShare(4.0 / 12.0));
        EXPECT_NEAR(light(brightness(blurred, 0.5f)) / bright, expected, 0.08f);
    }
} // namespace
