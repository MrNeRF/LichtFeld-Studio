/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "vulkan_camera_effects_pass.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "rendering/frame_contract.hpp"
#include "rendering/render_constants.hpp"
#include "vulkan_depth_blit_pass.hpp"
#include "window/vulkan_result.hpp"

#include "viewport/camera_dof.comp.spv.h"
#include "viewport/camera_dof.frag.spv.h"
#include "viewport/camera_dof_resolve.frag.spv.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <initializer_list>
#include <utility>

namespace lfs::vis {
    namespace {
        struct LensPush {
            glm::ivec2 origin;
            glm::ivec2 extent;
            glm::vec4 depth_uv;
            glm::vec4 optics;
            std::uint32_t flags;
            float render_scale;
            glm::vec2 chromatic;
        };
        struct OpticsPush {
            LensPush lens;
            glm::vec4 air;
            glm::vec4 atmosphere;
            glm::vec4 camera_rotation;
            glm::vec4 atmosphere_origin;
        };
        struct DofPush {
            LensPush lens;
            float radius_limit;
            std::int32_t pass_argument;
            glm::vec2 half_extent;
        };
        static_assert(offsetof(LensPush, flags) == 48);
        static_assert(offsetof(LensPush, render_scale) == 52);
        static_assert(offsetof(LensPush, chromatic) == 56);
        static_assert(offsetof(OpticsPush, air) == 64);
        static_assert(sizeof(OpticsPush) == 128);
        static_assert(offsetof(DofPush, pass_argument) == 68);
        static_assert(offsetof(DofPush, half_extent) == 72);

        // PASS in camera_dof.comp.
        enum DofPipeline : std::size_t { kDofSetup,
                                         kDofDown,
                                         kDofTiles,
                                         kDofDilate,
                                         kDofNear,
                                         kDofFar,
                                         kDofFarBin };
        constexpr VkFormat kDofFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
        constexpr VkShaderStageFlags kDofStages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        constexpr std::uint32_t kDofSampledImages = 5;
        constexpr std::uint32_t kDofStorageImages = 4;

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
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1};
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
        return create_pipeline(viewport_shaders::kCameraDofFragSpv, descriptors_, VK_NULL_HANDLE, push, layout_, pipeline_);
    }

    bool VulkanCameraEffectsPass::initDof(const CreatePipeline& create_pipeline) {
        const auto device = context_->device();
        constexpr VkFormatFeatureFlags required = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                                  VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                                                  VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(context_->physicalDevice(), kDofFormat, &properties);
        if ((properties.optimalTilingFeatures & required) != required)
            return false;

        VkSamplerCreateInfo sampler_info{};
        sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sampler_info.magFilter = VK_FILTER_LINEAR;
        sampler_info.minFilter = VK_FILTER_LINEAR;
        sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler_info.maxLod = VK_LOD_CLAMP_NONE;
        if (!vk_try_bool(vkCreateSampler(device, &sampler_info, nullptr, &dof_sampler_),
                         "vkCreateSampler", "Depth of field sampler"))
            return false;

        std::array<VkDescriptorSetLayoutBinding, kDofSampledImages + kDofStorageImages> bindings{};
        for (std::uint32_t i = 0; i < bindings.size(); ++i)
            bindings[i] = i < kDofSampledImages
                              ? VkDescriptorSetLayoutBinding{i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, kDofStages, nullptr}
                              : VkDescriptorSetLayoutBinding{i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo descriptor_info{};
        descriptor_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        descriptor_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
        descriptor_info.pBindings = bindings.data();
        if (!vk_try_bool(vkCreateDescriptorSetLayout(device, &descriptor_info, nullptr, &dof_descriptors_),
                         "vkCreateDescriptorSetLayout", "Depth of field images"))
            return false;

        // The compute passes share the layout of the resolve.
        const VkPushConstantRange push{kDofStages, 0, sizeof(OpticsPush)};
        if (!create_pipeline(viewport_shaders::kCameraDofResolveFragSpv, descriptors_, dof_descriptors_, push,
                             dof_layout_, dof_resolve_pipeline_))
            return false;

        const VkShaderModule module = createShaderModule(device, viewport_shaders::kCameraDofCompSpv, "Depth of field");
        if (module == VK_NULL_HANDLE)
            return false;
        const VkSpecializationMapEntry entry{0, 0, sizeof(std::int32_t)};
        std::array<std::int32_t, std::tuple_size_v<decltype(dof_pipelines_)>> modes{};
        std::array<VkSpecializationInfo, modes.size()> specializations{};
        std::array<VkComputePipelineCreateInfo, modes.size()> infos{};
        for (std::size_t i = 0; i < infos.size(); ++i) {
            modes[i] = static_cast<std::int32_t>(i);
            specializations[i] = {1, &entry, sizeof(modes[i]), &modes[i]};
            infos[i].sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            infos[i].stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            infos[i].stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            infos[i].stage.module = module;
            infos[i].stage.pName = "main";
            infos[i].stage.pSpecializationInfo = &specializations[i];
            infos[i].layout = dof_layout_;
        }
        const VkResult result = vkCreateComputePipelines(device, context_->pipelineCache(),
                                                         static_cast<std::uint32_t>(infos.size()), infos.data(),
                                                         nullptr, dof_pipelines_.data());
        vkDestroyShaderModule(device, module, nullptr);
        if (!vk_try_bool(result, "vkCreateComputePipelines", "Depth of field"))
            return false;

        if (context_->debugObjectNamingEnabled()) {
            begin_label_ = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(
                vkGetDeviceProcAddr(device, "vkCmdBeginDebugUtilsLabelEXT"));
            end_label_ = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(
                vkGetDeviceProcAddr(device, "vkCmdEndDebugUtilsLabelEXT"));
        }
        return true;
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

    bool VulkanCameraEffectsPass::prepareDof(Slot& slot, const VkExtent2D output, const CreatePipeline& create_pipeline) {
        if (!attempted_dof_init_) {
            attempted_dof_init_ = true;
            dof_ready_ = initDof(create_pipeline);
            if (!dof_ready_)
                LOG_ERROR("Depth of field is off: the GPU cannot filter and store RGBA16F images, or its pipelines failed");
        }
        if (!dof_ready_)
            return false;
        if (failed_dof_output_.width == output.width && failed_dof_output_.height == output.height) {
            // All slots must agree, or the blur would flicker.
            destroyDof(slot);
            return false;
        }

        auto& dof = slot.dof;
        const DofSchedule schedule(output.height);
        const VkExtent2D padded{schedule.paddedSize(output.width), schedule.paddedSize(output.height)};
        const bool reusable = dof.pool != VK_NULL_HANDLE && dof.schedule.sameLevels(schedule) &&
                              dof.padded.width >= padded.width && dof.padded.height >= padded.height;
        if (!reusable) {
            destroyDof(slot);
            dof.padded = padded;
        }
        dof.schedule = schedule;
        if (reusable || (createDofScratch(slot) && createDofPasses(slot)))
            return true;
        destroyDof(slot);
        failed_dof_output_ = output;
        LOG_ERROR("Depth of field is off: its {}x{} scratch images could not be created", output.width, output.height);
        return false;
    }

    bool VulkanCameraEffectsPass::createDofScratch(Slot& slot) {
        auto& dof = slot.dof;
        const auto label = std::format("camera.dof_scratch[{}]", &slot - slots_.data());
        const auto layers = dof.schedule.layers();
        std::size_t bytes = 0;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto& layer = layers[i];
            auto& target = dof.images[i];
            VkImageCreateInfo image{};
            image.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            image.imageType = VK_IMAGE_TYPE_2D;
            image.format = kDofFormat;
            image.extent = {dof.padded.width / layer.divisor, dof.padded.height / layer.divisor, 1};
            image.mipLevels = layer.levels;
            image.arrayLayers = 1;
            image.samples = VK_SAMPLE_COUNT_1_BIT;
            image.tiling = VK_IMAGE_TILING_OPTIMAL;
            image.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            VmaAllocationCreateInfo alloc{};
            alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            VmaAllocationInfo allocation_info{};
            if (!vk_try_bool(vmaCreateImage(context_->allocator(), &image, &alloc, &target.image, &target.allocation, &allocation_info),
                             "vmaCreateImage", std::format("Depth of field {} {}x{}", layer.name, image.extent.width, image.extent.height)))
                return false;
            bytes += static_cast<std::size_t>(allocation_info.size);
            const auto name = std::format("{}.{}", label, layer.name);
            context_->setDebugObjectName(VK_OBJECT_TYPE_IMAGE, target.image, name);
            vmaSetAllocationName(context_->allocator(), target.allocation, name.c_str());

            VkImageViewCreateInfo view{};
            view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            view.image = target.image;
            view.viewType = VK_IMAGE_VIEW_TYPE_2D;
            view.format = kDofFormat;
            for (std::uint32_t level = 0; level <= layer.levels; ++level) {
                const bool all = level == layer.levels;
                view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, all ? 0 : level, all ? layer.levels : 1, 0, 1};
                if (!vk_try_bool(vkCreateImageView(context_->device(), &view, nullptr, &target.views.emplace_back()),
                                 "vkCreateImageView", name))
                    return false;
            }
        }
        lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
            "vulkan.camera.dof_scratch", std::format("{}@{}", label, static_cast<const void*>(this)), bytes);
        return true;
    }

    bool VulkanCameraEffectsPass::createDofPasses(Slot& slot) {
        auto& dof = slot.dof;
        const auto device = context_->device();
        const auto count = dof.schedule.passes();
        const std::array<VkDescriptorPoolSize, 2> sizes{{
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, count * kDofSampledImages},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, count * kDofStorageImages},
        }};
        VkDescriptorPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pool_info.maxSets = count;
        pool_info.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
        pool_info.pPoolSizes = sizes.data();
        if (!vk_try_bool(vkCreateDescriptorPool(device, &pool_info, nullptr, &dof.pool),
                         "vkCreateDescriptorPool", "Depth of field passes"))
            return false;
        const std::vector<VkDescriptorSetLayout> set_layouts(count, dof_descriptors_);
        std::vector<VkDescriptorSet> sets(count);
        VkDescriptorSetAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorPool = dof.pool;
        alloc.descriptorSetCount = count;
        alloc.pSetLayouts = set_layouts.data();
        if (!vk_try_bool(vkAllocateDescriptorSets(device, &alloc, sets.data()),
                         "vkAllocateDescriptorSets", "Depth of field passes"))
            return false;

        // A level that an image does not have becomes its last one. The shader does not use it.
        const auto view = [&](const DofImage image, const std::size_t level = 0) {
            const auto& views = dof.images[static_cast<std::size_t>(image)].views;
            return views[std::min(level, views.size() - 2)];
        };
        const auto all_levels = [&](const DofImage image) {
            return dof.images[static_cast<std::size_t>(image)].views.back();
        };
        const auto add = [&](std::string label, const std::size_t pipeline, const std::uint32_t argument, const std::uint32_t level,
                             const std::initializer_list<std::pair<std::size_t, VkImageView>> used,
                             const bool one_group_per_texel = false) {
            const auto descriptors = sets.at(dof.passes.size());
            // Every binding must be valid, also those that this pass does not use.
            std::array<VkDescriptorImageInfo, kDofSampledImages + kDofStorageImages> images{};
            images.fill({dof_sampler_, view(DofImage::FarResult), VK_IMAGE_LAYOUT_GENERAL});
            for (const auto& [binding, image] : used)
                images[binding].imageView = image;
            std::array<VkWriteDescriptorSet, 2> writes{};
            for (auto& write : writes) {
                write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                write.dstSet = descriptors;
            }
            writes[0].descriptorCount = kDofSampledImages;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[0].pImageInfo = images.data();
            writes[1].dstBinding = kDofSampledImages;
            writes[1].descriptorCount = kDofStorageImages;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[1].pImageInfo = images.data() + kDofSampledImages;
            vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
            dof.passes.push_back({std::move(label), pipeline, static_cast<std::int32_t>(argument), level,
                                  one_group_per_texel, descriptors});
        };

        using enum DofImage;
        // The half-resolution background uses FarResult[0] until down.L0 has read it.
        // Stratified far binning writes coarse far radii into FarResult[k] (k >= 1) until down.L{k-1} copies them into Radii[k].y.
        add("dof.setup", kDofSetup, 0, 1, {{5, view(Near)}, {6, view(Far)}, {7, view(Radii)}, {8, view(FarResult)}});
        for (std::uint32_t k = 1; k < dof.schedule.layer_levels; ++k)
            add(std::format("dof.far_bin.L{}", k), kDofFarBin, k, k + 1,
                {{6, view(Far, k)}, {7, view(FarResult, k)}}, k >= 2);
        for (std::uint32_t i = 0; i < dof.schedule.background_levels; ++i)
            add(std::format("dof.down.L{}", i), kDofDown, i, i + 2,
                {{0, view(Near, i)},
                 {1, view(Far, i)},
                 {2, view(Radii, i)},
                 {3, i == 0 ? view(FarResult) : view(Background, i - 1)},
                 {4, view(FarResult, i + 1)},
                 {5, view(Near, i + 1)},
                 {6, view(Far, i + 1)},
                 {7, view(Radii, i + 1)},
                 {8, view(Background, i)}});
        add("dof.tiles", kDofTiles, 0, 4, {{2, view(Radii)}, {7, view(Tiles)}});
        add("dof.dilate.x", kDofDilate, 0, 4, {{4, view(Tiles)}, {7, view(TilesSwap)}});
        add("dof.dilate.y", kDofDilate, 1, 4, {{4, view(TilesSwap)}, {7, view(Tiles)}});
        for (std::uint32_t i = dof.schedule.near_levels; i-- > 0;)
            add(std::format("dof.near.L{}", i), kDofNear, i, i + 1,
                {{0, view(Near, i)},
                 {2, view(Radii, i)},
                 {3, view(NearResult, i + 1)},
                 {4, view(Tiles)},
                 {5, view(NearResult, i)}});
        for (std::uint32_t k = 0; k < dof.schedule.layer_levels; ++k)
            add(std::format("dof.far.L{}", k), kDofFar, k, k + 1,
                {{1, all_levels(Far)}, {2, all_levels(Radii)}, {6, view(FarResult, k)}});
        add("dof.resolve", 0, 0, 0,
            {{0, view(NearResult)},
             {1, view(Far)},
             {2, all_levels(FarResult)},
             {3, all_levels(Background)},
             {4, view(Tiles)}});
        return true;
    }

    void VulkanCameraEffectsPass::recordDof(const VkCommandBuffer cmd, Slot& slot, const VkExtent2D output,
                                            const bool rectangle,
                                            const std::function<void(VkPipeline)>& draw) const {
        auto& dof = slot.dof;
        if (!dof.cleared) {
            // Bilinear reads at the edge of the used area touch the padding with weight 0.
            // It must hold finite numbers, so later frames keep the contents.
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1};
            constexpr VkClearColorValue zero{};
            for (const auto& target : dof.images) {
                transitionColor(cmd, target.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0, VK_ACCESS_TRANSFER_WRITE_BIT);
                vkCmdClearColorImage(cmd, target.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
            }
            dof.cleared = true;
        }
        for (const auto& pass : dof.passes) {
            const bool resolve = &pass == &dof.passes.back();
            if (!resolve && rectangle &&
                (pass.pipeline == kDofFarBin || (pass.pipeline == kDofFar && pass.argument > 0)))
                continue;
            // Every pass waits for the one before it, and the first also for the clear.
            VkMemoryBarrier2 barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask = resolve ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                                    (resolve ? VK_ACCESS_2_NONE : VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            VkDependencyInfo dependency{};
            dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dependency.memoryBarrierCount = 1;
            dependency.pMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd, &dependency);
            if (begin_label_) {
                VkDebugUtilsLabelEXT label{};
                label.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
                label.pLabelName = pass.label.c_str();
                begin_label_(cmd, &label);
            }
            const std::array sets{slot.descriptors, pass.descriptors};
            vkCmdBindDescriptorSets(cmd, resolve ? VK_PIPELINE_BIND_POINT_GRAPHICS : VK_PIPELINE_BIND_POINT_COMPUTE,
                                    dof_layout_, 0, static_cast<std::uint32_t>(sets.size()), sets.data(), 0, nullptr);
            if (resolve) {
                draw(dof_resolve_pipeline_);
            } else {
                // 8x8 texels per group, or one 8x8 reduction group per texel for coarse far binning.
                const auto groups = [&](const std::uint32_t size) {
                    const std::uint32_t texel = 1u << pass.level;
                    const std::uint32_t count = (size + texel - 1) / texel;
                    return pass.one_group_per_texel ? count : (count + 7) / 8;
                };
                vkCmdPushConstants(cmd, dof_layout_, kDofStages, offsetof(DofPush, pass_argument),
                                   sizeof(pass.argument), &pass.argument);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dof_pipelines_[pass.pipeline]);
                vkCmdDispatch(cmd, groups(output.width), groups(output.height), 1);
            }
            if (end_label_)
                end_label_(cmd);
        }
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
            ((!dof.lens.orthographic && (!(dof.focal_length_mm > 0.0f) || !std::isfinite(dof.focal_length_mm))) ||
             !(dof.lens.output_scale > 0.0f) || !std::isfinite(dof.lens.output_scale)))
            return false;
        if (dof.lens.orthographic && (!std::isfinite(dof.ortho_shear.x) || !std::isfinite(dof.ortho_shear.y)))
            return false;
        const glm::vec2 target_size(rect.extent.width, rect.extent.height);
        if (dof.lens.intrinsics.focal_y == 0.0f) {
            rendering::FrameView target;
            target.size = glm::ivec2(target_size);
            target.focal_length_mm = dof.focal_length_mm;
            target.orthographic = dof.lens.orthographic;
            if (dof.lens.orthographic) {
                if (!(dof.ortho_extent_world > 0.0f) || !std::isfinite(dof.ortho_extent_world))
                    return false;
                target.ortho_scale = target_size.y / dof.ortho_extent_world;
            }
            dof.lens.intrinsics = target.getCameraIntrinsics();
        }
        if (dof.lens.pupil_radius > 0.0f &&
            ((!dof.lens.orthographic && !(dof.lens.focus_distance > 0.0f)) ||
             !std::isfinite(dof.lens.focus_distance) ||
             !dof.lens.hasSquarePixels() || dof.lens.output_scale < 1.0f))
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
        VkExtent2D output{};
        if (dof.lens.pupil_radius > 0.0f) {
            const auto scale = static_cast<std::uint32_t>(dof.lens.output_scale);
            output = {rect.extent.width / scale, rect.extent.height / scale};
            if (output.width == 0 || output.height == 0 || !prepareDof(slot, output, create_pipeline)) {
                // Live haze and aberration continue. An export must include every requested effect.
                if (context.recordingOffscreenFrame() || (dof.air.w == 0.0f && dof.chromatic.x == 0.0f))
                    return false;
                dof.lens.pupil_radius = 0.0f;
            }
        }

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
            std::isfinite(dof.near_plane) && (dof.lens.orthographic || dof.near_plane > 0.0f)
                ? dof.near_plane
                : rendering::defaultNearPlane(dof.lens.orthographic);
        const float far_plane =
            std::isfinite(dof.far_plane) && dof.far_plane > near_plane ? dof.far_plane : rendering::DEFAULT_FAR_PLANE;
        const float focus_param =
            dof.lens.orthographic
                ? (std::isfinite(dof.lens.focus_distance) ? dof.lens.focus_distance : 0.0f)
                : (dof.lens.pupil_radius > 0.0f ? 1.0f / dof.lens.focus_distance : 0.0f);
        const OpticsPush push{
            {{rect.offset.x, rect.offset.y},
             {rect.extent.width, rect.extent.height},
             {depth.uv_scale, depth.uv_clamp_max},
             {focus_param, dof.lens.pupil_radius * dof.lens.intrinsics.focal_y, near_plane, far_plane},
             (has_splat_depth ? 1u : 0u) | (depth.flip_y ? 2u : 0u) | (srgb ? 4u : 0u) |
                 (dof.lens.orthographic ? 32u : 0u),
             dof.lens.output_scale,
             dof.chromatic},
            dof.air,
            dof.atmosphere,
            dof.camera_rotation,
            dof.atmosphere_origin};
        const auto draw_quad = [&](const VkPipeline pipeline) {
            vkCmdBeginRendering(cmd, &rendering_info);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            vkCmdDraw(cmd, 6, 1, 0, 0);
            vkCmdEndRendering(cmd);
            VkMemoryBarrier color_write{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            color_write.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            color_write.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_DEPENDENCY_BY_REGION_BIT,
                                 1, &color_write, 0, nullptr, 0, nullptr);
        };
        const auto draw = [&](const OpticsPush& push_constants) {
            copy_scene();
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &slot.descriptors, 0, nullptr);
            vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push_constants), &push_constants);
            draw_quad(pipeline_);
        };
        if (dof.air.w > 0.0f) {
            auto atmosphere = push;
            atmosphere.lens.flags |= 16u;
            atmosphere.lens.optics.y = dof.lens.intrinsics.focal_y;
            atmosphere.lens.chromatic =
                dof.lens.orthographic
                    ? dof.ortho_shear
                    : glm::vec2(dof.lens.intrinsics.center_x, dof.lens.intrinsics.center_y) - 0.5f * target_size;
            draw(atmosphere);
        }
        if (dof.lens.pupil_radius > 0.0f) {
            copy_scene();
            const DofPush dof_push{push.lens, slot.dof.schedule.radius_limit, 0, dof.half_extent};
            vkCmdPushConstants(cmd, dof_layout_, kDofStages, 0, sizeof(dof_push), &dof_push);
            recordDof(cmd, slot, output, dof.half_extent.x > 0.0f, draw_quad);
        }
        if (dof.chromatic.x != 0.0f) {
            auto chromatic = push;
            chromatic.lens.flags |= 8u;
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

    void VulkanCameraEffectsPass::releaseFrame(const std::size_t frame_slot) {
        if (frame_slot >= slots_.size())
            return;
        destroyDof(slots_[frame_slot]);
        destroyColor(slots_[frame_slot]);
    }

    void VulkanCameraEffectsPass::releaseUnused(const VulkanContext& context, const std::size_t current_slot,
                                                const bool effects_active, const bool dof_active) {
        if (!dof_active)
            failed_dof_output_ = {};
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            auto& slot = slots_[i];
            const bool color_unused = !effects_active && slot.color != VK_NULL_HANDLE;
            const bool dof_unused = !dof_active && slot.dof.pool != VK_NULL_HANDLE;
            if ((!color_unused && !dof_unused) ||
                (i != current_slot && context.retiredFrameSubmitSerial() < slot.last_use_serial))
                continue;
            if (dof_unused)
                destroyDof(slot);
            if (color_unused)
                destroyColor(slot);
        }
    }

    void VulkanCameraEffectsPass::destroyDof(Slot& slot) {
        auto& dof = slot.dof;
        if (dof.images.front().image != VK_NULL_HANDLE)
            lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                "vulkan.camera.dof_scratch",
                std::format("camera.dof_scratch[{}]@{}", &slot - slots_.data(), static_cast<const void*>(this)), 0);
        if (dof.pool != VK_NULL_HANDLE)
            vkDestroyDescriptorPool(context_->device(), dof.pool, nullptr);
        for (const auto& target : dof.images) {
            for (const auto view : target.views)
                vkDestroyImageView(context_->device(), view, nullptr);
            if (target.image != VK_NULL_HANDLE)
                vmaDestroyImage(context_->allocator(), target.image, target.allocation);
        }
        dof = {};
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
        slot.color = VK_NULL_HANDLE;
        slot.view = VK_NULL_HANDLE;
        slot.allocation = VK_NULL_HANDLE;
        slot.extent = {};
        slot.format = VK_FORMAT_UNDEFINED;
        slot.initialized = false;
    }

    void VulkanCameraEffectsPass::shutdown() {
        if (!context_)
            return;
        const auto device = context_->device();
        for (auto& slot : slots_) {
            destroyDof(slot);
            destroyColor(slot);
        }
        slots_.clear();
        for (const auto pipeline : dof_pipelines_)
            vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyPipeline(device, dof_resolve_pipeline_, nullptr);
        vkDestroyPipelineLayout(device, dof_layout_, nullptr);
        vkDestroyDescriptorSetLayout(device, dof_descriptors_, nullptr);
        vkDestroySampler(device, dof_sampler_, nullptr);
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
