/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/executable_path.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "rendering/rasterizer/vulkan/src/gs_renderer.h"
#include "rendering/scene_renderer.hpp"
#include "rendering/vksplat_viewport_renderer.hpp"
#include "vulkan_external_tensor_test.hpp"
#include "window/vulkan_context.hpp"
#include "window/vulkan_graphics_context.hpp"
#include <SDL3/SDL.h>
#include <array>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

TEST(HiGSExactDepth, MedianSurvivesHalfPrecisionBatchBoundary) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA device unavailable";
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO))
        GTEST_SKIP() << SDL_GetError();
    struct VideoGuard {
        ~VideoGuard() { SDL_QuitSubSystem(SDL_INIT_VIDEO); }
    } video_guard;
    std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> window(
        SDL_CreateWindow("HiGS exact depth regression", 64, 64, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN),
        SDL_DestroyWindow);
    ASSERT_TRUE(window) << SDL_GetError();
    lfs::vis::VulkanGraphicsContext graphics;
    ASSERT_TRUE(graphics.initialize(window.get(), 64, 64)) << graphics.lastError();
    auto& context = graphics.vulkanContext();
    lfs::vis::RenderTargetRegistry targets;
    const auto target = targets.allocate();
    using lfs::core::Device;
    using lfs::core::Tensor;
    constexpr size_t count = 1025;
    for (const bool overlays : {false, true}) {
        SCOPED_TRACE(overlays);
        for (const glm::ivec2 size : {glm::ivec2(64, 64), glm::ivec2(65, 67)}) {
            SCOPED_TRACE(::testing::Message() << size.x << 'x' << size.y);
            lfs::rendering::ViewportRenderRequest request;
            request.deterministic_export = true;
            request.frame_view.size = size;
            request.sh_degree = 0;
            request.overlay.cursor = {.enabled = overlays, .cursor = {-1000.0f, -1000.0f}, .radius = 1.0f};
            request.require_exact_depth = true;
            const auto k = request.frame_view.getCameraIntrinsics();
            std::vector<float> means(count * 3), rotations(count * 4, 0.0f), opacity(count);
            for (size_t i = 0; i < count; ++i) {
                // Only the first and last sources cover the queried pixel. The
                // first 1024-source batch leaves exact T=.50005, rounded to .5
                // in the FP16 color partial. The next batch must set depth to 6.
                const bool filler = i > 0 && i + 1 < count;
                const float z = i == 0 ? 4.0f : filler ? 4.1f
                                                       : 6.0f;
                const float pixel_x = static_cast<float>(size.x / 2) + (filler ? 16.5f : 0.5f);
                const float pixel_y = static_cast<float>(size.y / 2) + 0.5f;
                means[i * 3] = (pixel_x - k.center_x) * z / k.focal_x;
                means[i * 3 + 1] = (k.center_y - pixel_y) * z / k.focal_y;
                means[i * 3 + 2] = -z;
                rotations[i * 4] = 1.0f;
                const float alpha = i == 0 ? 0.49995f : 0.01f;
                opacity[i] = std::log(alpha / (1.0f - alpha));
            }
            const auto external = [&](Tensor values) {
                auto allocation = lfs::test::makeVulkanExternalTensor(context, values.shape(), values.dtype(), values.numel(), "depth-fixture");
                if (!allocation)
                    throw std::runtime_error(allocation.error());
                allocation->copy_from(values);
                return std::move(*allocation);
            };
            lfs::core::SplatData model(
                0,
                external(Tensor::from_vector(means, {count, size_t{3}}, Device::CPU)),
                external(Tensor::zeros({count, size_t{1}, size_t{3}}, Device::CPU)),
                Tensor::zeros({count, size_t{0}, size_t{3}}, Device::GPU),
                external(Tensor::full({count, size_t{3}}, std::log(0.005f), Device::CPU)),
                external(Tensor::from_vector(rotations, {count, size_t{4}}, Device::CPU)),
                external(Tensor::from_vector(opacity, {count, size_t{1}}, Device::CPU)), 1.0f);
            lfs::vis::VksplatViewportRenderer renderer;
            request.require_exact_depth = false;
            for (int frame = 0; frame < 2; ++frame) {
                auto rendered = renderer.render(context, model, request, false,
                                                target, false, true);
                ASSERT_TRUE(rendered) << rendered.error();
            }
            auto approximate = renderer.sampleDepth(context, {.pixel = size / 2, .source_size = size, .target = target});
            ASSERT_TRUE(approximate) << approximate.error();
            ASSERT_TRUE(approximate->hit());
            EXPECT_NEAR(approximate->view_depth, 4.0f, 1e-4f); // Confirms the HiGS approximate path is active.
            auto uncovered = renderer.sampleDepth(context, {.pixel = size / 2, .source_size = size, .target = target, .require_exact_depth = true});
            ASSERT_TRUE(uncovered) << uncovered.error();
            EXPECT_TRUE(uncovered->pending());
            auto color = renderer.readOutputImageRgb8(context, target);
            ASSERT_TRUE(color) << color.error();
            const auto* data = (*color)->ptr<uint8_t>();
            const std::vector<uint8_t> reference(data, data + (*color)->numel());
            request.require_exact_depth = true;
            for (const bool masked : {false, true}) {
                SCOPED_TRACE(masked);
                if (masked) {
                    const size_t columns = (size.x + 3) / 4;
                    const size_t tiles = columns * ((size.y + 3) / 4);
                    request.exact_depth_sample_mask.assign((tiles + 31) / 32, 0);
                    const size_t bit = size_t((size.y / 2) / 4) * columns + (size.x / 2) / 4;
                    request.exact_depth_sample_mask[bit / 32] |= 1u << (bit % 32);
                }
                // Deterministic export skips the cold legacy warmup but still uses
                // HiGS; depth capture would bypass HiGS and hide this regression.
                for (int frame = 0; frame < 2; ++frame) {
                    auto rendered = renderer.render(context, model, request, false,
                                                    target, false, true);
                    ASSERT_TRUE(rendered) << rendered.error();
                    auto depth = renderer.sampleDepth(context, {.pixel = size / 2, .source_size = size, .target = target});
                    ASSERT_TRUE(depth) << depth.error();
                    ASSERT_TRUE(depth->hit());
                    EXPECT_NEAR(depth->view_depth, 6.0f, 1e-4f);
                    auto exact_pick = renderer.sampleDepth(context, {.pixel = size / 2, .source_size = size, .target = target, .require_exact_depth = true});
                    ASSERT_TRUE(exact_pick) << exact_pick.error();
                    EXPECT_EQ(exact_pick->pending(), masked);
                    if (!masked) {
                        ASSERT_TRUE(exact_pick->hit());
                        EXPECT_NEAR(exact_pick->view_depth, 6.0f, 1e-4f);
                    }
                    auto scaled_pick = renderer.sampleDepth(context, {.pixel = (size / 2) * 2, .source_size = size * 2, .target = target, .require_exact_depth = true});
                    ASSERT_TRUE(scaled_pick) << scaled_pick.error();
                    EXPECT_EQ(scaled_pick->pending(), masked);
                    if (!masked) {
                        ASSERT_TRUE(scaled_pick->hit());
                        EXPECT_NEAR(scaled_pick->view_depth, 6.0f, 1e-4f);
                    }
                    if (masked) {
                        auto outside = renderer.sampleDepth(context, {.pixel = {0, 0}, .source_size = size, .target = target, .require_exact_depth = true});
                        ASSERT_TRUE(outside) << outside.error();
                        EXPECT_TRUE(outside->pending());
                    }
                    auto exact_color = renderer.readOutputImageRgb8(context, target);
                    ASSERT_TRUE(exact_color) << exact_color.error();
                    const auto* pixels = (*exact_color)->ptr<uint8_t>();
                    EXPECT_EQ(std::vector<uint8_t>(pixels, pixels + (*exact_color)->numel()), reference);
                }
            }
        }
    }
}

TEST(HiGSExactDepth, SelectionMaskEligibilityReductionVolumeAndTransformBounds) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA device unavailable";
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO))
        GTEST_SKIP() << SDL_GetError();
    struct VideoGuard {
        ~VideoGuard() { SDL_QuitSubSystem(SDL_INIT_VIDEO); }
    } video_guard;
    std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> window(
        SDL_CreateWindow("selection mask shader contract", 64, 64, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN),
        SDL_DestroyWindow);
    ASSERT_TRUE(window) << SDL_GetError();
    lfs::vis::VulkanGraphicsContext graphics;
    ASSERT_TRUE(graphics.initialize(window.get(), 64, 64)) << graphics.lastError();
    auto& context = graphics.vulkanContext();

    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::Tensor;
    constexpr size_t count = 2;
    const std::vector<float> means{0.0f, 0.0f, -2.0f,
                                   0.0f, 0.0f, -5.0f};
    const std::vector<float> scales{
        std::log(0.1f), std::log(0.1f), std::log(0.1f),
        std::log(0.25f), std::log(0.25f), std::log(0.25f)};
    const std::vector<float> rotations{1.0f, 0.0f, 0.0f, 0.0f,
                                       1.0f, 0.0f, 0.0f, 0.0f};
    const auto external = [&](Tensor values) {
        auto allocation = lfs::test::makeVulkanExternalTensor(
            context, values.shape(), values.dtype(), values.numel(), "selection-mask-fixture");
        if (!allocation)
            throw std::runtime_error(allocation.error());
        allocation->copy_from(values);
        return std::move(*allocation);
    };
    lfs::core::SplatData model(
        0,
        external(Tensor::from_vector(means, {count, size_t{3}}, Device::CPU)),
        external(Tensor::zeros({count, size_t{1}, size_t{3}}, Device::CPU, DataType::Float32)),
        Tensor::zeros({count, size_t{0}, size_t{3}}, Device::GPU, DataType::Float32),
        external(Tensor::from_vector(scales, {count, size_t{3}}, Device::CPU)),
        external(Tensor::from_vector(rotations, {count, size_t{4}}, Device::CPU)),
        external(Tensor::full({count, size_t{1}}, 4.0f, Device::CPU, DataType::Float32)),
        1.0f);

    lfs::vis::VksplatViewportRenderer renderer;
    lfs::vis::VksplatViewportRenderer::SelectionMaskRequest request;
    request.frame_view.size = {64, 64};
    request.frame_view.focal_length_mm = 35.0f;
    request.shape = lfs::vis::VksplatViewportRenderer::SelectionMaskShape::Ring;
    request.ring_width = 0.08f;
    for (int padding = 0; padding <= 80; ++padding) {
        request.primitives.emplace_back(31.5f, 31.5f, static_cast<float>(padding) * 0.5f, 0.0f);
    }

    const auto run = [&] {
        auto mask = renderer.buildSelectionMask(context, model, request, false);
        EXPECT_TRUE(mask) << (mask ? "" : mask.error());
        return mask ? mask->cpu().to_vector_bool() : std::vector<bool>{};
    };

    EXPECT_EQ(run(), (std::vector<bool>{true, false}));

    auto eligibility = Tensor::from_vector(
        std::vector<bool>{false, true}, {count}, Device::GPU);
    request.eligibility_mask = &eligibility;
    EXPECT_EQ(run(), (std::vector<bool>{false, true}));

    std::uint32_t picked_id = std::numeric_limits<std::uint32_t>::max();
    request.primitives = {{31.5f, 31.5f, 16.5f, 0.0f}};
    request.picked_ring_id_out = &picked_id;
    auto exact = renderer.buildSelectionMask(context, model, request, false);
    ASSERT_TRUE(exact) << exact.error();
    EXPECT_EQ(picked_id, 1u);

    auto no_eligibility = Tensor::from_vector(
        std::vector<bool>{false, false}, {count}, Device::GPU);
    request.eligibility_mask = &no_eligibility;
    picked_id = std::numeric_limits<std::uint32_t>::max();
    exact = renderer.buildSelectionMask(context, model, request, false);
    ASSERT_TRUE(exact) << exact.error();
    EXPECT_EQ(picked_id, std::numeric_limits<std::uint32_t>::max());

    request.eligibility_mask = nullptr;
    request.picked_ring_id_out = nullptr;
    request.primitives.clear();
    for (int padding = 0; padding <= 80; ++padding) {
        request.primitives.emplace_back(31.5f, 31.5f, static_cast<float>(padding) * 0.5f, 0.0f);
    }
    request.view_volume = lfs::rendering::BoundingBox{
        .min = {-1.0f, -1.0f, -6.0f},
        .max = {1.0f, 1.0f, -4.0f},
    };
    EXPECT_EQ(run(), (std::vector<bool>{false, true}));

    request.view_volume.reset();
    request.shape = lfs::vis::VksplatViewportRenderer::SelectionMaskShape::Brush;
    request.primitives = {{31.5f, 31.5f, 4096.0f, 0.0f}};
    const std::vector<glm::mat4> model_transforms{glm::mat4(1.0f)};
    request.scene.model_transforms = &model_transforms;
    request.scene.transform_indices = std::make_shared<Tensor>(
        Tensor::from_vector(std::vector<int>{0, 1}, {count}, Device::GPU).to(DataType::Int32));
    EXPECT_EQ(run(), (std::vector<bool>{true, false}));
}
