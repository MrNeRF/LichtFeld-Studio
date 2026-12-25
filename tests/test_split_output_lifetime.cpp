/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "rendering/passes/vulkan_viewport_pass.hpp"
#include "rendering/point_cloud_vulkan_renderer.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/viewport_interop_service.hpp"
#include "rendering/vksplat_viewport_renderer.hpp"
#include "rendering/vulkan_view_render_state.hpp"
#include "screen/screen_service.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>

namespace lfs::vis {
    struct SplitOutputLifetimeTestAccess {
        static void checkRetainedPair(const bool retire_left) {
            VksplatViewportRenderer renderer;
            auto& pool = renderer.output_pool_;
            const OutputImagePool::Key key{
                .format = VK_FORMAT_R8G8B8A8_UNORM,
                .extent = {64, 64},
                .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
                .external = true};
            const auto create = [&](const std::uintptr_t id, const RenderTargetId logical) {
                VulkanContext::ExternalImage image{};
                image.image = reinterpret_cast<VkImage>(id);
                image.view = reinterpret_cast<VkImageView>(id + 100);
                const auto acquired = pool.registerCreated(key, std::move(image));
                const auto cell = renderer.ring_.acquire(logical);
                auto& slot = renderer.ring_.slotAt(logical, cell);
                slot.image = acquired.image;
                slot.color_pool_serial = acquired.acquisition_serial;
                slot.generation = renderer.ring_.bumpGeneration(logical);
                renderer.ring_.markLatest(logical, cell);
                return acquired;
            };
            const auto left = create(1, RenderTargetId{1});
            const auto right = create(2, RenderTargetId{2});
            VulkanMeshFrame frame;
            frame.split_view.enabled = true;
            frame.split_view.left.external_image_view = left.image.view;
            frame.split_view.left.external_image_generation = 1;
            frame.split_view.right.external_image_view = right.image.view;
            frame.split_view.right.external_image_generation = 1;
            frame.split_output_lifetimes = {renderer.retainOutputImage(left.image.view), renderer.retainOutputImage(right.image.view)};
            auto published = frame;

            // Measure the publication boundary with unchanged bindings. This
            // matches the no-change path used on successive viewport updates.
            std::vector<double> timings;
            for (int repetition = 0; repetition < 9; ++repetition) {
                const auto start = std::chrono::steady_clock::now();
                for (int update = 0; update < 20000; ++update) {
                    auto replacement = frame;
                    replacement.split_output_lifetimes = {renderer.retainOutputImage(left.image.view), renderer.retainOutputImage(right.image.view)};
                    published = std::move(replacement);
                }
                timings.push_back(std::chrono::duration<double, std::nano>(
                                      std::chrono::steady_clock::now() - start)
                                      .count() /
                                  20000.0);
            }
            std::sort(timings.begin(), timings.end());
            std::cout << "split publication median_ns=" << timings[timings.size() / 2] << '\n';

            // A successful panel resize releases its previous ring image. If
            // the other panel defers, the manager retains the published pair.
            // Prior GPU work is complete; this publication is a future reader.
            const auto retired = retire_left ? left : right;
            pool.release(retired.acquisition_serial, 10, 20);
            renderer.ring_.latestSlot(RenderTargetId{retire_left ? 1u : 2u}) = {};
            std::vector<VkImageView> destroyed;
            const auto destroy = [&](VulkanContext::ExternalImage& image) {
                destroyed.push_back(image.view);
                image = {};
            };
            const auto producer_done = [](const VulkanContext::ExternalImage&, std::uint64_t) { return true; };
            const auto consumer_done = [](std::uint64_t) { return true; };
            pool.drain(false, producer_done, consumer_done, destroy);
            EXPECT_EQ(pool.freeCount(), 0u) << "A published image must not be reused";
            for (std::uint64_t attempt = 0; attempt <= OutputImagePool::kIdleTrimTicks + 1; ++attempt) {
                pool.drain(false, producer_done, consumer_done, destroy);
                pool.trimAged(destroy);
            }
            const auto& cached = published;
            EXPECT_EQ(cached.split_view.left.external_image_view, left.image.view);
            EXPECT_EQ(cached.split_view.right.external_image_view, right.image.view);
            EXPECT_EQ(std::count(destroyed.begin(), destroyed.end(), retired.image.view), 0)
                << "A still-published split panel was destroyed after a partial pair render";
            EXPECT_EQ(pool.freeCount(), 0u) << "A published image must not be reused either";

            frame = {};
            pool.drain(false, producer_done, consumer_done, destroy);
            EXPECT_EQ(pool.freeCount(), 0u) << "A copied presentation still owns the image";
            published = {};
            pool.drain(false, producer_done, consumer_done, destroy);
            pool.trimIdle(destroy);
            EXPECT_EQ(std::count(destroyed.begin(), destroyed.end(), retired.image.view), 1);
            // Scripted handles never reach Vulkan teardown.
            renderer.ring_.reset();
        }

        static void checkReleasedModelLeavesNoViewportImage() {
            screen::ScreenService views;
            RenderingManager manager{views};
            const glm::ivec2 size{64, 48};
            const auto tensor = std::make_shared<lfs::core::Tensor>(
                lfs::core::Tensor::zeros({3, 48, 64}, lfs::core::Device::CPU));

            // The state a presented model frame leaves behind, in a shown and in a hidden view.
            const std::vector<ViewId> ids{manager.activeViewId(), manager.activeViewId() + 1};
            for (const auto id : ids) {
                auto& view = manager.viewState(id);
                view.vulkan_viewport_image_ = tensor;
                view.viewport_depth_image_ = tensor;
                view.cached_split_right_image_ = tensor;
                view.vulkan_viewport_image_generation_ = 7;
                view.vulkan_viewport_image_size_ = size;
                view.vulkan_viewport_image_alloc_size_ = size;
                view.vulkan_viewport_coordinate_size_ = size;
                view.viewport_artifact_service_.setLazyCapture([tensor] { return tensor; }, {}, size);
                view.dirty_mask_.store(0);
            }
            const auto lifetime = manager.view_lifetime_epoch_;

            manager.releaseSceneModelResources();

            EXPECT_GT(manager.view_lifetime_epoch_, lifetime);
            for (const auto id : ids) {
                SCOPED_TRACE(id);
                EXPECT_FALSE(manager.hasViewState(id));
                // A cached frame returns these.
                const auto& view = manager.viewState(id);
                EXPECT_EQ(view.vulkan_viewport_image_, nullptr);
                EXPECT_EQ(view.viewport_depth_image_, nullptr);
                EXPECT_EQ(view.cached_split_right_image_, nullptr);
                EXPECT_EQ(view.reference_state_, nullptr);
                EXPECT_EQ(view.vulkan_viewport_image_size_, glm::ivec2(0));
                EXPECT_EQ(view.vulkan_viewport_coordinate_size_, glm::ivec2(0));
                EXPECT_FALSE(view.viewport_artifact_service_.hasLazyCapture());
                EXPECT_EQ(view.viewport_artifact_service_.renderedSize(), glm::ivec2(0));
                EXPECT_EQ(view.dirty_mask_.load(), DirtyFlag::ALL);
            }
        }

        // Catches GT compare showing another camera's ground truth beside the selected camera's render
        // while its own image loads, which reads as a misaligned frame.
        static void checkGTStandInIsSameCamera() {
            screen::ScreenService views;
            RenderingManager manager{views};
            const auto previous = std::make_shared<lfs::core::Tensor>(
                lfs::core::Tensor::zeros({3, 4, 4}, lfs::core::Device::CPU));
            manager.gt_comparison_image_cache_.push_back({.camera_uid = 1,
                                                          .image_path = "frame_1.jpg",
                                                          .image_size = {4, 4},
                                                          .image = previous,
                                                          .last_used = std::chrono::steady_clock::now()});
            const auto other = manager.getOrQueueGTComparisonImage(
                {.camera_uid = 2, .image_path = "frame_2.jpg", .image_size = {4, 4}});
            EXPECT_EQ(other.status, RenderingManager::GTComparisonImageStatus::Loading);
            EXPECT_EQ(other.stale_image, nullptr);
            const auto resized = manager.getOrQueueGTComparisonImage(
                {.camera_uid = 1, .image_path = "frame_1.jpg", .image_size = {8, 8}});
            EXPECT_EQ(resized.stale_image, previous);
        }
    };
} // namespace lfs::vis

TEST(SplitOutputLifetimeTest, RetainsLeftImageWhenRightPanelDefers) {
    lfs::vis::SplitOutputLifetimeTestAccess::checkRetainedPair(true);
}

TEST(SplitOutputLifetimeTest, RetainsRightImageWhenLeftPanelDefers) {
    lfs::vis::SplitOutputLifetimeTestAccess::checkRetainedPair(false);
}

TEST(SplitOutputLifetimeTest, ReleasingTheModelDropsEveryReferenceToItsViewportImage) {
    lfs::vis::SplitOutputLifetimeTestAccess::checkReleasedModelLeavesNoViewportImage();
}

TEST(SplitOutputLifetimeTest, GTStandInWhileLoadingIsTheSameCamera) {
    lfs::vis::SplitOutputLifetimeTestAccess::checkGTStandInIsSameCamera();
}
