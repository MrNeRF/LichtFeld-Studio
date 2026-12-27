/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/tensor.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/passes/vulkan_viewport_pass.hpp"
#include "rendering/render_constants.hpp"
#include "window/vulkan_context.hpp"

#include <SDL3/SDL.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <vector>

namespace {
    using lfs::vis::VulkanContext;

    class ViewportGridTest : public ::testing::Test {
    protected:
        SDL_Window* window = nullptr;
        std::unique_ptr<VulkanContext> context;
        std::unique_ptr<lfs::vis::VulkanViewportPass> pass;

        void SetUp() override {
            if (!SDL_InitSubSystem(SDL_INIT_VIDEO))
                GTEST_SKIP() << SDL_GetError();
            window = SDL_CreateWindow("Viewport grid test", 320, 240, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN);
            if (!window)
                GTEST_SKIP() << SDL_GetError();
            context = std::make_unique<VulkanContext>();
            if (!context->init(window, 320, 240))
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

        // Draws only the XZ grid, seen from `eye` looking at `target` while orbiting `pivot`.
        // A positive `ortho_scale` (pixels per world unit) switches to an orthographic view.
        VulkanContext::WindowCapture renderWithDepth(
            const glm::vec3& eye, const glm::vec3& target, const glm::vec3& pivot,
            const lfs::vis::VulkanDepthBlitParams& depth_blit,
            const float ortho_scale = 0.0f, const float focal_mm = 35.0f) {
            VulkanContext::Frame frame{};
            const VkClearValue clear{};
            EXPECT_TRUE(context->beginFrame(clear, frame)) << context->lastError();
            const glm::ivec2 size{static_cast<int>(frame.extent.width), static_cast<int>(frame.extent.height)};
            lfs::vis::VulkanViewportGridOverlay grid{};
            grid.viewport_size = glm::vec2(size);
            grid.render_size = size;
            grid.view = lfs::rendering::makeViewMatrix(lfs::rendering::makeVisualizerLookAtRotation(eye, target), eye);
            grid.orthographic = ortho_scale > 0.0f;
            grid.projection = lfs::rendering::createProjectionMatrixFromFocal(size, focal_mm, grid.orthographic,
                                                                              grid.orthographic ? ortho_scale : 1.0f);
            grid.view_projection = grid.projection * grid.view;
            grid.view_position = eye;
            grid.pivot = pivot;
            grid.plane = 1;
            grid.opacity = 1.0f;
            lfs::vis::VulkanViewportPassParams params;
            params.frame_slot = frame.frame_slot;
            params.viewport_size = glm::vec2(size);
            params.grid_enabled = true;
            params.grid_overlays = {grid};
            params.depth_blit = depth_blit;
            pass->prepare(*context, params);
            pass->record(frame.command_buffer, frame.extent, params);
            auto capture = context->captureAndEndActiveFrameRgba();
            EXPECT_TRUE(capture.has_value()) << (capture ? "" : capture.error());
            return capture ? std::move(*capture) : VulkanContext::WindowCapture{};
        }

        VulkanContext::WindowCapture render(const glm::vec3& eye, const glm::vec3& target, const glm::vec3& pivot,
                                            const float ortho_scale = 0.0f, const float focal_mm = 35.0f) {
            return renderWithDepth(eye, target, pivot, lfs::vis::VulkanDepthBlitParams{}, ortho_scale, focal_mm);
        }
    };

    const std::uint8_t* pixel(const VulkanContext::WindowCapture& image, const int x, const int y) {
        return image.rgba.data() + (static_cast<size_t>(y) * image.width + x) * 4;
    }

    // Summed brightness in a box given in fractions of the image, skipping the centre row and column.
    long energy(const VulkanContext::WindowCapture& image, const float x0, const float y0, const float x1, const float y1) {
        long sum = 0;
        for (int y = static_cast<int>(y0 * image.height); y < static_cast<int>(y1 * image.height); ++y) {
            for (int x = static_cast<int>(x0 * image.width); x < static_cast<int>(x1 * image.width); ++x) {
                if (std::abs(x - image.width / 2) < 5 || std::abs(y - image.height / 2) < 5)
                    continue;
                const auto* p = pixel(image, x, y);
                sum += (p[0] + p[1] + p[2]) / 3;
            }
        }
        return sum;
    }

    bool isRed(const std::uint8_t* p, const int min_red) {
        return p[0] > min_red && p[0] > 2 * p[1] && p[0] > 2 * p[2];
    }

    // Median height of the red X axis over the columns it crosses; 0 when it is not drawn.
    int redAxisThickness(const VulkanContext::WindowCapture& image) {
        std::vector<int> red_per_column;
        for (int x = 0; x < image.width; ++x) {
            int red = 0;
            for (int y = 0; y < image.height; ++y)
                red += isRed(pixel(image, x, y), 60);
            if (red > 0)
                red_per_column.push_back(red);
        }
        if (red_per_column.size() <= static_cast<size_t>(image.width / 2))
            return 0;
        std::ranges::nth_element(red_per_column, red_per_column.begin() + red_per_column.size() / 2);
        return red_per_column[red_per_column.size() / 2];
    }

    // RMS distance in pixels between the red X axis and a straight line fitted through it.
    double redAxisWobble(const VulkanContext::WindowCapture& image) {
        std::vector<glm::dvec2> centres;
        for (int x = 0; x < image.width; ++x) {
            double sum = 0.0;
            int count = 0;
            for (int y = 0; y < image.height; ++y)
                if (isRed(pixel(image, x, y), 60)) {
                    sum += y;
                    ++count;
                }
            if (count > 0)
                centres.emplace_back(x, sum / count);
        }
        if (centres.size() <= static_cast<size_t>(image.width / 2))
            return 1e9;
        glm::dvec2 mean{0.0};
        for (const auto& c : centres)
            mean += c / static_cast<double>(centres.size());
        double sxx = 0.0, sxy = 0.0;
        for (const auto& c : centres) {
            sxx += (c.x - mean.x) * (c.x - mean.x);
            sxy += (c.x - mean.x) * (c.y - mean.y);
        }
        const double slope = sxy / sxx;
        double squared = 0.0;
        for (const auto& c : centres) {
            const double residual = c.y - (mean.y + slope * (c.x - mean.x));
            squared += residual * residual;
        }
        return std::sqrt(squared / static_cast<double>(centres.size()));
    }

    // Catches pixel rays rebuilt as the difference of two points near a distant camera: the float
    // difference loses the direction and the axis breaks into a staircase of offset segments.
    TEST_F(ViewportGridTest, AxisStaysStraightFarFromTheOrigin) {
        const auto image = render({30000.0f, 9000.0f, 30000.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, 0.0f, 400.0f);
        ASSERT_GT(image.width, 0);
        EXPECT_LT(redAxisWobble(image), 0.5);
    }

    TEST_F(ViewportGridTest, AxesStayThinCloseToTheOrigin) {
        const int thickness = redAxisThickness(render({0.2f, 0.15f, 0.2f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}));
        EXPECT_GT(thickness, 0);
        EXPECT_LE(thickness, 5);
    }

    TEST_F(ViewportGridTest, GridStaysVisibleFarFromTheOrigin) {
        const auto image = render({700.0f, 450.0f, 700.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f});
        ASSERT_GT(image.width, 0);
        EXPECT_GT(energy(image, 0.25f, 0.25f, 0.75f, 0.75f), 5000);
    }

    TEST_F(ViewportGridTest, GridFadesAwayFromThePivot) {
        // Looking straight down at the origin with the pivot off to +X: the two halves of the
        // view mirror each other, so only the floor around the pivot can tell them apart.
        const auto image = render({0.0f, 12.0f, 0.01f}, {0.0f, 0.0f, 0.0f}, {20.0f, 0.0f, 0.0f});
        ASSERT_GT(image.width, 0);
        const long toward_pivot = energy(image, 0.5f, 0.0f, 1.0f, 1.0f);
        const long away_from_pivot = energy(image, 0.0f, 0.0f, 0.5f, 1.0f);
        ASSERT_GT(toward_pivot, 0);
        EXPECT_LT(away_from_pivot * 2, toward_pivot);
    }

    TEST_F(ViewportGridTest, OrthographicViewsKeepTheGridAtAnyZoomAndAngle) {
        const glm::vec3 origin{0.0f, 0.0f, 0.0f};
        // Zoomed far in (3000 pixels per unit), the axes stay a few pixels wide.
        const int thickness = redAxisThickness(render({6.0f, 4.0f, 6.0f}, origin, origin, 3000.0f));
        EXPECT_GT(thickness, 0);
        EXPECT_LE(thickness, 5);
        // Zoomed far out (half a pixel per unit), the grid is still drawn.
        EXPECT_GT(energy(render({6.0f, 4.0f, 6.0f}, origin, origin, 0.5f), 0.25f, 0.25f, 0.75f, 0.75f), 5000);
        // Parallel rays have no horizon: a view 4 degrees above the plane keeps the axes at full strength.
        const auto low = render({7.05f, 0.7f, 7.05f}, origin, origin, 40.0f);
        int strongest_red = 0;
        for (int y = 0; y < low.height; ++y)
            for (int x = 0; x < low.width; ++x)
                if (const auto* p = pixel(low, x, y); isRed(p, 0))
                    strongest_red = std::max(strongest_red, static_cast<int>(p[0]));
        EXPECT_GT(strongest_red, 180);
    }

    long boxEnergy(const VulkanContext::WindowCapture& image,
                   const float x0, const float y0, const float x1, const float y1) {
        long sum = 0;
        const int ix0 = std::clamp(static_cast<int>(x0 * image.width), 0, image.width);
        const int ix1 = std::clamp(static_cast<int>(x1 * image.width), 0, image.width);
        const int iy0 = std::clamp(static_cast<int>(y0 * image.height), 0, image.height);
        const int iy1 = std::clamp(static_cast<int>(y1 * image.height), 0, image.height);
        for (int y = iy0; y < iy1; ++y) {
            for (int x = ix0; x < ix1; ++x) {
                const auto* p = pixel(image, x, y);
                sum += p[0] + p[1] + p[2];
            }
        }
        return sum;
    }

    std::shared_ptr<const lfs::core::Tensor> makeDepthTensor(
        const int width, const int height, const std::vector<float>& values) {
        auto tensor = lfs::core::Tensor::from_vector(
            values, {1, static_cast<size_t>(height), static_cast<size_t>(width)}, lfs::core::Device::CPU);
        return std::make_shared<const lfs::core::Tensor>(std::move(tensor));
    }

    std::shared_ptr<const lfs::core::Tensor> makeBlackPanelTensor() {
        auto tensor = lfs::core::Tensor::from_vector(
            {0.0f, 0.0f, 0.0f, 1.0f}, {4, 1, 1}, lfs::core::Device::CPU);
        return std::make_shared<const lfs::core::Tensor>(std::move(tensor));
    }

    TEST_F(ViewportGridTest, PerspectiveSplatDepthOccludesRearGridWithoutMeshes) {
        const glm::vec3 eye{6.0f, 4.0f, 6.0f};
        const glm::vec3 origin{0.0f, 0.0f, 0.0f};
        const auto baseline = render(eye, origin, origin);
        ASSERT_GT(baseline.width, 0);
        const long baseline_center = boxEnergy(baseline, 0.30f, 0.30f, 0.70f, 0.70f);
        ASSERT_GT(baseline_center, 5000);

        // Opaque splat surface at z = 2.0 m covering the center box (origin grid is ~9.38 m away).
        std::vector<float> near_depth(static_cast<size_t>(baseline.width) * baseline.height, 1.0e10f);
        for (int y = baseline.height / 4; y < (3 * baseline.height) / 4; ++y) {
            for (int x = baseline.width / 4; x < (3 * baseline.width) / 4; ++x) {
                near_depth[static_cast<size_t>(y) * baseline.width + x] = 2.0f;
            }
        }
        lfs::vis::VulkanDepthBlitParams near_params{};
        near_params.depth = makeDepthTensor(baseline.width, baseline.height, near_depth);
        const auto occluded = renderWithDepth(eye, origin, origin, near_params);
        EXPECT_EQ(boxEnergy(occluded, 0.30f, 0.30f, 0.70f, 0.70f), 0);
        EXPECT_GT(boxEnergy(occluded, 0.02f, 0.02f, 0.22f, 0.98f), 1000);

        // Splat surface behind the grid (z = 40.0 m) must leave foreground grid and axes visible.
        std::vector<float> far_depth(static_cast<size_t>(baseline.width) * baseline.height, 40.0f);
        lfs::vis::VulkanDepthBlitParams far_params{};
        far_params.depth = makeDepthTensor(baseline.width, baseline.height, far_depth);
        const auto foreground = renderWithDepth(eye, origin, origin, far_params);
        EXPECT_EQ(boxEnergy(foreground, 0.30f, 0.30f, 0.70f, 0.70f), baseline_center);
    }

    TEST_F(ViewportGridTest, OrthographicSignedSplatDepthOccludesRearGrid) {
        // Eye on the XZ plane looking down-forward: center intersects the grid at signed view depth = 0.0.
        const glm::vec3 eye{0.0f, 0.0f, 0.0f};
        const glm::vec3 target{0.0f, -1.0f, -1.0f};
        const glm::vec3 pivot{0.0f, 0.0f, 0.0f};
        constexpr float kOrthoScale = 30.0f;
        const auto baseline = render(eye, target, pivot, kOrthoScale);
        ASSERT_GT(baseline.width, 0);
        const long baseline_center = boxEnergy(baseline, 0.35f, 0.35f, 0.65f, 0.65f);
        ASSERT_GT(baseline_center, 5000);

        // Negative orthographic view depth (-5.0) lies in front of view_depth == 0.0 and must occlude it.
        std::vector<float> front_ortho(static_cast<size_t>(baseline.width) * baseline.height, -5.0f);
        lfs::vis::VulkanDepthBlitParams front_params{};
        front_params.depth = makeDepthTensor(baseline.width, baseline.height, front_ortho);
        front_params.orthographic = true;
        const auto occluded = renderWithDepth(eye, target, pivot, front_params, kOrthoScale);
        EXPECT_EQ(boxEnergy(occluded, 0.35f, 0.35f, 0.65f, 0.65f), 0);

        // Positive orthographic view depth (+10.0) lies behind the center grid and must keep it visible.
        std::vector<float> back_ortho(static_cast<size_t>(baseline.width) * baseline.height, 10.0f);
        lfs::vis::VulkanDepthBlitParams back_params{};
        back_params.depth = makeDepthTensor(baseline.width, baseline.height, back_ortho);
        back_params.orthographic = true;
        const auto visible = renderWithDepth(eye, target, pivot, back_params, kOrthoScale);
        EXPECT_GT(boxEnergy(visible, 0.35f, 0.35f, 0.65f, 0.65f), baseline_center / 2);
    }

    TEST_F(ViewportGridTest, HardwareNdcPointCloudDepthOccludesRearGridAndIgnoresClearAndNaN) {
        const glm::vec3 eye{6.0f, 4.0f, 6.0f};
        const glm::vec3 origin{0.0f, 0.0f, 0.0f};
        const auto baseline = render(eye, origin, origin);
        ASSERT_GT(baseline.width, 0);
        const glm::ivec2 size{baseline.width, baseline.height};
        const glm::mat4 proj = lfs::rendering::createProjectionMatrixFromFocal(size, 35.0f, false, 1.0f);

        // Compute Vulkan NDC depth for z = 2.0 m (closer than the ~9.38 m grid center).
        const glm::vec4 clip = proj * glm::vec4(0.0f, 0.0f, -2.0f, 1.0f);
        const float near_ndc = clip.z / clip.w;
        ASSERT_GT(near_ndc, 0.0f);
        ASSERT_LT(near_ndc, 1.0f);

        std::vector<float> ndc_depth(static_cast<size_t>(size.x) * size.y, 1.0f);
        for (int y = 0; y < size.y; ++y) {
            for (int x = 0; x < size.x; ++x) {
                if (x < size.x / 2) {
                    ndc_depth[static_cast<size_t>(y) * size.x + x] = near_ndc;
                } else if (y >= size.y / 2) {
                    ndc_depth[static_cast<size_t>(y) * size.x + x] = std::numeric_limits<float>::quiet_NaN();
                }
            }
        }
        const auto depth_tensor = makeDepthTensor(size.x, size.y, ndc_depth);

        for (const bool with_coeffs : {false, true}) {
            SCOPED_TRACE(with_coeffs);
            lfs::vis::VulkanDepthBlitParams params{};
            params.depth = depth_tensor;
            params.depth_is_ndc = true;
            if (with_coeffs) {
                params.ndc_to_view_coeffs = {proj[2][2], proj[3][2], proj[2][3], proj[3][3]};
            }
            const auto image = renderWithDepth(eye, origin, origin, params);
            // Left half: close NDC point-cloud surface occludes the grid completely.
            EXPECT_EQ(boxEnergy(image, 0.05f, 0.05f, 0.45f, 0.95f), 0);
            // Right-top (clear = 1.0) and right-bottom (NaN): grid stays visible.
            EXPECT_GT(boxEnergy(image, 0.55f, 0.05f, 0.95f, 0.45f), 1000);
            EXPECT_GT(boxEnergy(image, 0.55f, 0.55f, 0.95f, 0.95f), 1000);
        }
    }

    TEST_F(ViewportGridTest, SplitViewIndependentPanelsUsePerPanelDepthWithoutStaleLeak) {
        const glm::vec3 eye{6.0f, 4.0f, 6.0f};
        const glm::vec3 origin{0.0f, 0.0f, 0.0f};
        const auto black_panel = makeBlackPanelTensor();
        const auto close_depth = makeDepthTensor(160, 240, std::vector<float>(160 * 240, 1.0f));

        const auto render_dual = [&](const std::shared_ptr<const lfs::core::Tensor>& left_depth,
                                     const std::shared_ptr<const lfs::core::Tensor>& right_depth) {
            VulkanContext::Frame frame{};
            const VkClearValue clear{};
            EXPECT_TRUE(context->beginFrame(clear, frame)) << context->lastError();
            const glm::ivec2 full_size{static_cast<int>(frame.extent.width), static_cast<int>(frame.extent.height)};
            const glm::ivec2 half_size{full_size.x / 2, full_size.y};
            const glm::mat4 view =
                lfs::rendering::makeViewMatrix(lfs::rendering::makeVisualizerLookAtRotation(eye, origin), eye);
            const glm::mat4 proj = lfs::rendering::createProjectionMatrixFromFocal(half_size, 35.0f, false, 1.0f);

            auto make_grid = [&](lfs::vis::SplitViewPanelId panel, float x0) {
                lfs::vis::VulkanViewportGridOverlay grid{};
                grid.panel = panel;
                grid.viewport_pos = {x0, 0.0f};
                grid.viewport_size = glm::vec2(half_size);
                grid.render_size = half_size;
                grid.view = view;
                grid.projection = proj;
                grid.view_projection = proj * view;
                grid.view_position = eye;
                grid.pivot = origin;
                grid.plane = 1;
                grid.opacity = 1.0f;
                return grid;
            };

            lfs::vis::VulkanViewportPassParams params{};
            params.frame_slot = frame.frame_slot;
            params.viewport_size = glm::vec2(full_size);
            params.grid_enabled = true;
            params.grid_overlays = {
                make_grid(lfs::vis::SplitViewPanelId::Left, 0.0f),
                make_grid(lfs::vis::SplitViewPanelId::Right, static_cast<float>(half_size.x))};
            params.split_view.enabled = true;
            params.split_view.split_position = 0.5f;
            params.split_view.left.image = black_panel;
            params.split_view.left.start_position = 0.0f;
            params.split_view.left.end_position = 0.5f;
            params.split_view.left.normalize_x_to_panel = true;
            params.split_view.left.depth_blit.depth = left_depth;
            params.split_view.right.image = black_panel;
            params.split_view.right.start_position = 0.5f;
            params.split_view.right.end_position = 1.0f;
            params.split_view.right.normalize_x_to_panel = true;
            params.split_view.right.depth_blit.depth = right_depth;
            pass->prepare(*context, params);
            pass->record(frame.command_buffer, frame.extent, params);
            auto capture = context->captureAndEndActiveFrameRgba();
            EXPECT_TRUE(capture.has_value()) << (capture ? "" : capture.error());
            return capture ? std::move(*capture) : VulkanContext::WindowCapture{};
        };

        // Frame 1: left occluded, right has no depth -> right grid stays visible.
        const auto left_occluded = render_dual(close_depth, nullptr);
        ASSERT_GT(left_occluded.width, 0);
        EXPECT_EQ(boxEnergy(left_occluded, 0.05f, 0.15f, 0.45f, 0.85f), 0);
        EXPECT_GT(boxEnergy(left_occluded, 0.55f, 0.15f, 0.95f, 0.85f), 2000);

        // Frame 2: swap depth to right only -> left must not retain stale occlusion, right is occluded.
        const auto right_occluded = render_dual(nullptr, close_depth);
        ASSERT_GT(right_occluded.width, 0);
        EXPECT_GT(boxEnergy(right_occluded, 0.05f, 0.15f, 0.45f, 0.85f), 2000);
        EXPECT_EQ(boxEnergy(right_occluded, 0.55f, 0.15f, 0.95f, 0.85f), 0);
    }

    TEST_F(ViewportGridTest, SplitWipeDepthOcclusionHonorsFullViewportMapping) {
        const glm::vec3 eye{6.0f, 4.0f, 6.0f};
        const glm::vec3 origin{0.0f, 0.0f, 0.0f};
        const auto black_panel = makeBlackPanelTensor();

        VulkanContext::Frame frame{};
        const VkClearValue clear{};
        ASSERT_TRUE(context->beginFrame(clear, frame)) << context->lastError();
        const glm::ivec2 size{static_cast<int>(frame.extent.width), static_cast<int>(frame.extent.height)};
        const glm::mat4 view =
            lfs::rendering::makeViewMatrix(lfs::rendering::makeVisualizerLookAtRotation(eye, origin), eye);
        const glm::mat4 proj = lfs::rendering::createProjectionMatrixFromFocal(size, 35.0f, false, 1.0f);

        // Full-viewport wipe depth: opaque strip only in normalized x in [0.15, 0.35] (inside left 40% panel).
        std::vector<float> left_depth(static_cast<size_t>(size.x) * size.y, 1.0e10f);
        for (int y = 0; y < size.y; ++y) {
            for (int x = static_cast<int>(0.15f * size.x); x < static_cast<int>(0.35f * size.x); ++x) {
                left_depth[static_cast<size_t>(y) * size.x + x] = 1.0f;
            }
        }
        const auto left_tensor = makeDepthTensor(size.x, size.y, left_depth);
        const auto right_tensor = makeDepthTensor(size.x, size.y,
                                                  std::vector<float>(static_cast<size_t>(size.x) * size.y, 1.0e10f));

        lfs::vis::VulkanViewportGridOverlay grid{};
        grid.viewport_size = glm::vec2(size);
        grid.render_size = size;
        grid.view = view;
        grid.projection = proj;
        grid.view_projection = proj * view;
        grid.view_position = eye;
        grid.pivot = origin;
        grid.plane = 1;
        grid.opacity = 1.0f;

        lfs::vis::VulkanViewportPassParams params{};
        params.frame_slot = frame.frame_slot;
        params.viewport_size = glm::vec2(size);
        params.grid_enabled = true;
        params.grid_overlays = {grid};
        params.split_view.enabled = true;
        params.split_view.split_position = 0.40f;
        params.split_view.left.image = black_panel;
        params.split_view.left.start_position = 0.0f;
        params.split_view.left.end_position = 0.40f;
        params.split_view.left.normalize_x_to_panel = false;
        params.split_view.left.depth_blit.depth = left_tensor;
        params.split_view.right.image = black_panel;
        params.split_view.right.start_position = 0.40f;
        params.split_view.right.end_position = 1.0f;
        params.split_view.right.normalize_x_to_panel = false;
        params.split_view.right.depth_blit.depth = right_tensor;

        pass->prepare(*context, params);
        pass->record(frame.command_buffer, frame.extent, params);
        auto capture = context->captureAndEndActiveFrameRgba();
        ASSERT_TRUE(capture.has_value()) << (capture ? "" : capture.error());
        // Occluded strip inside left wipe panel: completely blocked.
        EXPECT_EQ(boxEnergy(*capture, 0.18f, 0.10f, 0.32f, 0.90f), 0);
        // Unoccluded left margin [0.02, 0.12] stays visible (proving depth wasn't panel-stretched).
        EXPECT_GT(boxEnergy(*capture, 0.02f, 0.10f, 0.12f, 0.90f), 500);
        // Right panel [0.45, 0.95] stays visible.
        EXPECT_GT(boxEnergy(*capture, 0.45f, 0.10f, 0.95f, 0.90f), 2000);
    }
} // namespace
