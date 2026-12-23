/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "vulkan_camera_effects_pass.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "rendering/frame_contract.hpp"
#include "rendering/render_constants.hpp"
#include "vulkan_depth_blit_pass.hpp"
#include "window/vulkan_result.hpp"

#include "viewport/camera_dof.frag.spv.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>

namespace lfs::vis {
    namespace {
        struct OpticsPush {
            glm::ivec2 origin;
            glm::ivec2 extent;
            glm::vec4 depth_uv;
            glm::vec4 optics;
            std::uint32_t flags;
            float render_scale;
            glm::vec2 chromatic;
            glm::vec4 air;
            glm::vec4 atmosphere;
            glm::vec4 camera_rotation;
            glm::vec4 atmosphere_origin;
        };
        static_assert(offsetof(OpticsPush, flags) == 48);
        static_assert(offsetof(OpticsPush, render_scale) == 52);
        static_assert(offsetof(OpticsPush, chromatic) == 56);
        static_assert(offsetof(OpticsPush, air) == 64);
        static_assert(sizeof(OpticsPush) == 128);

        constexpr VkPipelineStageFlags kSceneReadStages =
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        void transitionColor(VkCommandBuffer cmd, VkImage image, VkImageLayout old_layout,
                             VkImageLayout new_layout, VkPipelineStageFlags src_stage,
                             VkPipelineStageFlags dst_stage, VkAccessFlags src_access,
                             VkAccessFlags dst_access) {
            VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            barrier.srcAccessMask = src_access;
            barrier.dstAccessMask = dst_access;
            barrier.oldLayout = old_layout;
            barrier.newLayout = new_layout;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = image;
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        }
    } // namespace

    bool VulkanCameraEffectsPass::init(const CreatePipeline& create_pipeline) {
        const auto device = context_->device();
        const auto count = static_cast<std::uint32_t>(context_->framesInFlight());
        slots_.resize(count);

        VkSamplerCreateInfo sampler_info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sampler_info.magFilter = VK_FILTER_NEAREST;
        sampler_info.minFilter = VK_FILTER_NEAREST;
        sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (!vk_try_bool(vkCreateSampler(device, &sampler_info, nullptr, &sampler_),
                         "vkCreateSampler", "Camera effects sampler"))
            return false;

        std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
        for (std::uint32_t i = 0; i < bindings.size(); ++i)
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                           VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo descriptor_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        descriptor_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
        descriptor_info.pBindings = bindings.data();
        if (!vk_try_bool(vkCreateDescriptorSetLayout(device, &descriptor_info, nullptr, &descriptors_),
                         "vkCreateDescriptorSetLayout", "Camera effects input textures"))
            return false;

        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                        count * descriptor_info.bindingCount};
        VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_info.maxSets = count;
        pool_info.poolSizeCount = 1;
        pool_info.pPoolSizes = &size;
        if (!vk_try_bool(vkCreateDescriptorPool(device, &pool_info, nullptr, &pool_),
                         "vkCreateDescriptorPool", "Camera effects frame slots"))
            return false;

        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = pool_;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &descriptors_;
        for (auto& slot : slots_) {
            if (!vk_try_bool(vkAllocateDescriptorSets(device, &alloc, &slot.descriptors),
                             "vkAllocateDescriptorSets", "Camera effects frame slot"))
                return false;
        }
        const VkPushConstantRange push{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(OpticsPush)};
        return create_pipeline(viewport_shaders::kCameraDofFragSpv, descriptors_, push, layout_, pipeline_);
    }

    bool VulkanCameraEffectsPass::prepareColor(Slot& slot, VkExtent2D extent) {
        const auto format = context_->swapchainFormat();
        if (slot.view != VK_NULL_HANDLE && slot.format == format &&
            slot.extent.width >= extent.width && slot.extent.height >= extent.height)
            return true;
        // The viewport waits for this frame slot before recording. Other slots
        // have their own image and descriptor set.
        destroyColor(slot);
        const auto bucket = [](std::uint32_t n) { return (n + 63u) & ~63u; };
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(context_->physicalDevice(), &properties);
        const auto max_size = properties.limits.maxImageDimension2D;
        if (extent.width > max_size || extent.height > max_size)
            return false;
        slot.extent = {std::min(bucket(extent.width), max_size), std::min(bucket(extent.height), max_size)};

        VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        image.imageType = VK_IMAGE_TYPE_2D;
        image.format = format;
        image.extent = {slot.extent.width, slot.extent.height, 1};
        image.mipLevels = 1;
        image.arrayLayers = 1;
        image.samples = VK_SAMPLE_COUNT_1_BIT;
        image.tiling = VK_IMAGE_TILING_OPTIMAL;
        image.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        VmaAllocationCreateInfo alloc{};
        alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VmaAllocationInfo allocation_info{};
        if (!vk_try_bool(vmaCreateImage(context_->allocator(), &image, &alloc, &slot.color, &slot.allocation, &allocation_info),
                         "vmaCreateImage", std::format("Camera scene copy {}x{}", slot.extent.width, slot.extent.height)))
            return false;

        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = slot.color;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = image.format;
        view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (!vk_try_bool(vkCreateImageView(context_->device(), &view, nullptr, &slot.view),
                         "vkCreateImageView", "Camera scene copy")) {
            destroyColor(slot);
            return false;
        }
        slot.format = format;
        const auto label = std::format("camera.scene_copy[{}]", &slot - slots_.data());
        context_->setDebugObjectNamef(VK_OBJECT_TYPE_IMAGE, slot.color, "{}", label);
        context_->setDebugObjectNamef(VK_OBJECT_TYPE_IMAGE_VIEW, slot.view, "{}.view", label);
        vmaSetAllocationName(context_->allocator(), slot.allocation, label.c_str());
        lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
            "vulkan.camera.scene_copy", std::format("{}@{}", label, static_cast<const void*>(this)),
            static_cast<std::size_t>(allocation_info.size));
        return true;
    }

    bool VulkanCameraEffectsPass::record(VulkanContext& context, const VulkanContext::Frame& frame,
                                         VkRect2D rect, CameraDepthOfField dof,
                                         const VulkanDepthBlitParams& depth, VkImageView splat_depth,
                                         const CreatePipeline& create_pipeline) {
        if (!context.hasActiveFrame() || frame.command_buffer == VK_NULL_HANDLE ||
            frame.swapchain_image == VK_NULL_HANDLE || frame.swapchain_image_view == VK_NULL_HANDLE ||
            frame.depth_stencil_image_view == VK_NULL_HANDLE || frame.extent.width == 0 || frame.extent.height == 0 ||
            rect.extent.width == 0 || rect.extent.height == 0 ||
            rect.offset.x < 0 || rect.offset.y < 0 ||
            static_cast<std::uint64_t>(rect.offset.x) + rect.extent.width > frame.extent.width ||
            static_cast<std::uint64_t>(rect.offset.y) + rect.extent.height > frame.extent.height ||
            (!dof.needsDepth() && dof.chromatic.x == 0.0f) ||
            !std::isfinite(dof.chromatic.x) || !std::isfinite(dof.chromatic.y) ||
            !std::isfinite(dof.lens.pupil_radius) || dof.lens.pupil_radius < 0.0f ||
            !std::isfinite(dof.air.w) || dof.air.w < 0.0f)
            return false;
        if (dof.air.w > 0.0f) {
            const auto finite = [](const glm::vec4& value) {
                return !glm::any(glm::isnan(value)) && !glm::any(glm::isinf(value));
            };
            if (!finite(dof.air) || !finite(dof.atmosphere) || !finite(dof.camera_rotation) ||
                !finite(dof.atmosphere_origin) || dof.atmosphere.y == 0.0f || dof.atmosphere.z <= 0.0f)
                return false;
        }
        if (dof.needsDepth() &&
            (!(dof.focal_length_mm > 0.0f) || !std::isfinite(dof.focal_length_mm) ||
             !(dof.lens.output_scale > 0.0f) || !std::isfinite(dof.lens.output_scale)))
            return false;
        rendering::FrameView target;
        target.size = glm::ivec2(rect.extent.width, rect.extent.height);
        target.focal_length_mm = dof.focal_length_mm;
        dof.lens.intrinsics = target.getCameraIntrinsics();
        if (dof.lens.pupil_radius > 0.0f && (!(dof.lens.focus_distance > 0.0f) || !std::isfinite(dof.lens.focus_distance) ||
                                             !dof.lens.hasSquarePixels()))
            return false;
        const bool use_depth = dof.needsDepth();
        const VkImageView hardware_depth = use_depth ? context.sceneDepthSampleView(frame) : VK_NULL_HANDLE;
        if (use_depth && hardware_depth == VK_NULL_HANDLE)
            return false;
        if (!attempted_init_) {
            context_ = &context;
            attempted_init_ = true;
            if (!init(create_pipeline)) {
                shutdown();
                attempted_init_ = true;
                return false;
            }
        }
        if (pipeline_ == VK_NULL_HANDLE)
            return false;
        auto& slot = slots_.at(frame.frame_slot);
        if (!prepareColor(slot, rect.extent))
            return false;
        slot.last_use_serial = context.lastFrameSubmitSerial() + 1;

        const VkCommandBuffer cmd = frame.command_buffer;
        if (!context.finishActiveRendering(cmd))
            return false;
        const auto copy_scene = [&] {
            transitionColor(cmd, slot.color, slot.initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            slot.initialized ? kSceneReadStages : VkPipelineStageFlags(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT),
                            VK_PIPELINE_STAGE_TRANSFER_BIT, slot.initialized ? VK_ACCESS_SHADER_READ_BIT : 0,
                            VK_ACCESS_TRANSFER_WRITE_BIT);
            context.copyComposedSceneColor(frame, rect, slot.color);
            transitionColor(cmd, slot.color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, kSceneReadStages,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            slot.initialized = true;
        };
        if (use_depth)
            context.transitionSceneDepthForSampling(frame, true);

        const bool has_splat_depth = use_depth && splat_depth != VK_NULL_HANDLE && !depth.depth_is_ndc;
        const auto format = context.swapchainFormat();
        const bool srgb = format == VK_FORMAT_B8G8R8A8_SRGB || format == VK_FORMAT_R8G8B8A8_SRGB ||
                          format == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
        const std::array<VkDescriptorImageInfo, 3> images{{
            {sampler_, slot.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {sampler_, use_depth ? hardware_depth : slot.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {sampler_, has_splat_depth ? splat_depth : (use_depth ? hardware_depth : slot.view), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        }};
        std::array<VkWriteDescriptorSet, images.size()> writes{};
        for (std::uint32_t i = 0; i < writes.size(); ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = slot.descriptors;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[i].pImageInfo = &images[i];
        }
        vkUpdateDescriptorSets(context.device(), static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);

        VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        color.imageView = frame.swapchain_image_view;
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo rendering_info{VK_STRUCTURE_TYPE_RENDERING_INFO};
        rendering_info.renderArea = rect;
        rendering_info.layerCount = 1;
        rendering_info.colorAttachmentCount = 1;
        rendering_info.pColorAttachments = &color;
        const float near_plane =
            std::isfinite(dof.near_plane) && dof.near_plane > 0.0f ? dof.near_plane : rendering::DEFAULT_NEAR_PLANE;
        const float far_plane =
            std::isfinite(dof.far_plane) && dof.far_plane > near_plane ? dof.far_plane : rendering::DEFAULT_FAR_PLANE;
        const OpticsPush push{
            {rect.offset.x, rect.offset.y},
            {rect.extent.width, rect.extent.height},
            {depth.uv_scale, depth.uv_clamp_max},
            {dof.lens.pupil_radius > 0.0f ? 1.0f / dof.lens.focus_distance : 0.0f,
             dof.lens.pupil_radius > 0.0f
                 ? dof.lens.pupil_radius * dof.lens.intrinsics.focal_y / dof.lens.output_scale
                 : 0.0f,
             near_plane, far_plane},
            (has_splat_depth ? 1u : 0u) | (depth.flip_y ? 2u : 0u) | (srgb ? 4u : 0u),
            dof.lens.output_scale,
            dof.chromatic,
            dof.air,
            dof.atmosphere,
            dof.camera_rotation,
            dof.atmosphere_origin};
        const auto draw = [&](const OpticsPush& push_constants) {
            copy_scene();
            vkCmdBeginRendering(cmd, &rendering_info);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &slot.descriptors, 0, nullptr);
            vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push_constants), &push_constants);
            vkCmdDraw(cmd, 6, 1, 0, 0);
            vkCmdEndRendering(cmd);
            VkMemoryBarrier color_write{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            color_write.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            color_write.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_DEPENDENCY_BY_REGION_BIT,
                                 1, &color_write, 0, nullptr, 0, nullptr);
        };
        if (dof.air.w > 0.0f) {
            auto atmosphere = push;
            atmosphere.flags |= 16u;
            atmosphere.optics.y = dof.lens.intrinsics.focal_y;
            draw(atmosphere);
        }
        if (dof.lens.pupil_radius > 0.0f)
            draw(push);
        if (dof.chromatic.x != 0.0f) {
            auto chromatic = push;
            chromatic.flags |= 8u;
            draw(chromatic);
        }
        if (use_depth)
            context.transitionSceneDepthForSampling(frame, false);
        // Entry checks establish the restart preconditions. Only this pass
        // changes the rendering scope while recording these commands.
        if (!context.restartActiveRendering(cmd, frame)) {
            LOG_ERROR("Unable to resume Vulkan rendering after camera effects: {}", context.lastError());
            return false;
        }
        return true;
    }

    void VulkanCameraEffectsPass::releaseFrameColor(const std::size_t frame_slot) {
        if (frame_slot < slots_.size() && slots_[frame_slot].color != VK_NULL_HANDLE)
            destroyColor(slots_[frame_slot]);
    }

    void VulkanCameraEffectsPass::releaseUnused(const VulkanContext& context, const std::size_t current_slot,
                                                const bool effects_active, const bool /*dof_active*/) {
        if (effects_active)
            return;
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            auto& slot = slots_[i];
            if (slot.color != VK_NULL_HANDLE &&
                (i == current_slot || context.retiredFrameSubmitSerial() >= slot.last_use_serial))
                destroyColor(slot);
        }
    }

    void VulkanCameraEffectsPass::destroyColor(Slot& slot) {
        if (slot.view != VK_NULL_HANDLE)
            vkDestroyImageView(context_->device(), slot.view, nullptr);
        if (slot.color != VK_NULL_HANDLE) {
            if (slot.format != VK_FORMAT_UNDEFINED) {
                lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                    "vulkan.camera.scene_copy",
                    std::format("camera.scene_copy[{}]@{}", &slot - slots_.data(), static_cast<const void*>(this)), 0);
            }
            vmaDestroyImage(context_->allocator(), slot.color, slot.allocation);
        }
        const auto descriptors = slot.descriptors;
        slot = {};
        slot.descriptors = descriptors;
    }

    void VulkanCameraEffectsPass::shutdown() {
        if (!context_)
            return;
        const auto device = context_->device();
        for (auto& slot : slots_)
            destroyColor(slot);
        slots_.clear();
        if (pipeline_ != VK_NULL_HANDLE)
            vkDestroyPipeline(device, pipeline_, nullptr);
        if (layout_ != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(device, layout_, nullptr);
        if (pool_ != VK_NULL_HANDLE)
            vkDestroyDescriptorPool(device, pool_, nullptr);
        if (descriptors_ != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(device, descriptors_, nullptr);
        if (sampler_ != VK_NULL_HANDLE)
            vkDestroySampler(device, sampler_, nullptr);
        *this = {};
    }
} // namespace lfs::vis
