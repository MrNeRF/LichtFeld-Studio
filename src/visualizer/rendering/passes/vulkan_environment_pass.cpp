/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "vulkan_environment_pass.hpp"
#include "core/native_fs.hpp"

#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "internal/resource_paths.hpp"
#include "rendering/environment_image.hpp"
#include "rendering/environment_math.hpp"
#include "rendering/vulkan_wait.hpp"
#include "window/vulkan_barrier2.hpp"
#include "window/vulkan_context.hpp"
#include "window/vulkan_result.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>
#include <vk_mem_alloc.h>

#include "viewport/environment.frag.spv.h"
#include "viewport/screen_quad.vert.spv.h"

namespace lfs::vis {

    namespace {

        [[nodiscard]] const char* waitOutcomeLabel(const lfs::rendering::WaitOutcome outcome) noexcept {
            using lfs::rendering::WaitOutcome;
            switch (outcome) {
            case WaitOutcome::Ready: return "Ready";
            case WaitOutcome::Cancelled: return "Cancelled";
            case WaitOutcome::Shutdown: return "Shutdown";
            case WaitOutcome::Quarantined: return "Quarantined";
            }
            return "Unknown";
        }

        [[nodiscard]] std::string formatWaitFailure(
            const lfs::Result<lfs::rendering::WaitOutcome>& outcome) {
            if (outcome.has_value()) {
                return waitOutcomeLabel(*outcome);
            }
            return std::string(outcome.error().detail());
        }

        struct EnvPush {
            float cam_to_world[16];
            float intrinsics[4];
            float viewport_exposure[4]; // size.xy, exposure, rotation_radians
            float flags[4];             // x = is_equirectangular_view, y = is_skybox_sh, z = is_orthographic_view, w = see draw
            float rect_origin_size[4];  // framebuffer rect offset.xy, extent.xy (top-origin)
        };
        static_assert(sizeof(EnvPush) == 128);

        struct SkyboxShUbo {
            float coeffs[lfs::core::kSkyboxShMaxCoeffs][4];
            std::int32_t meta[4]; // x = degree (0..3)
        };
        static_assert(sizeof(SkyboxShUbo) == 272);

        // Pack a float into a 16-bit half-float (IEEE 754 binary16). Avoids dragging in
        // an extra header dep.
        std::uint16_t floatToHalf(float f) {
            std::uint32_t bits;
            std::memcpy(&bits, &f, 4);
            const std::uint32_t sign = (bits >> 31) & 0x1;
            std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xff) - 127 + 15;
            std::uint32_t mant = bits & 0x7fffff;
            if (exp <= 0) {
                if (exp < -10)
                    return static_cast<std::uint16_t>(sign << 15);
                mant |= 0x800000;
                const std::uint32_t shift = 14 - exp;
                return static_cast<std::uint16_t>((sign << 15) | (mant >> shift));
            }
            if (exp >= 31) {
                return static_cast<std::uint16_t>((sign << 15) | (0x1f << 10) | (mant ? 0x200 : 0));
            }
            return static_cast<std::uint16_t>((sign << 15) | (exp << 10) | (mant >> 13));
        }

    } // namespace

    struct VulkanEnvironmentPass::Impl {
        VulkanContext* context = nullptr;
        VkDevice device = VK_NULL_HANDLE;
        VmaAllocator allocator = VK_NULL_HANDLE;
        VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
        VkQueue graphics_queue = VK_NULL_HANDLE;

        VkBuffer screen_quad_buffer = VK_NULL_HANDLE;
        VkSampler sampler = VK_NULL_HANDLE;
        VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;
        VkDescriptorPool desc_pool = VK_NULL_HANDLE;
        struct FrameDescriptor {
            VkDescriptorSet set = VK_NULL_HANDLE;
            VkImageView bound_view = VK_NULL_HANDLE;
            VkBuffer skybox_ubo = VK_NULL_HANDLE;
            VmaAllocation skybox_ubo_alloc = VK_NULL_HANDLE;
            bool skybox_ready = false;
            bool skybox_uploaded = false;
            int uploaded_skybox_degree = -1;
            std::array<float, lfs::core::kSkyboxShMaxCoeffs * 3> uploaded_skybox_coeffs{};
        };
        std::vector<FrameDescriptor> frame_descriptors;
        VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkCommandPool transfer_pool = VK_NULL_HANDLE;

        VkImage dummy_image = VK_NULL_HANDLE;
        VmaAllocation dummy_image_alloc = VK_NULL_HANDLE;
        VkImageView dummy_image_view = VK_NULL_HANDLE;

        VkImage image = VK_NULL_HANDLE;
        VmaAllocation image_alloc = VK_NULL_HANDLE;
        VkImageView image_view = VK_NULL_HANDLE;
        std::string image_vram_label;
        std::filesystem::path loaded_path;
        bool load_failed_for_path = false;
        bool loaded_from_skybox = false;
        std::uint64_t uploaded_skybox_tex_revision = 0;
        std::uint64_t uploaded_skybox_tex_hash = 0;
        bool skybox_tex_ready = false;
        bool loaded_display_referred = false;

        ~Impl() { destroy(); }

        bool init(VulkanContext& ctx, VkFormat color_format, VkFormat depth_format, VkBuffer quad) {
            context = &ctx;
            device = ctx.device();
            allocator = ctx.allocator();
            pipeline_cache = ctx.pipelineCache();
            graphics_queue = ctx.graphicsQueue();
            screen_quad_buffer = quad;
            if (device == VK_NULL_HANDLE || allocator == VK_NULL_HANDLE ||
                graphics_queue == VK_NULL_HANDLE || screen_quad_buffer == VK_NULL_HANDLE) {
                return logVkFailure(std::format(
                    "Environment-pass initialization requires a live device, allocator, graphics queue, and screen quad (device={:#x}, allocator={:#x}, graphics_queue={:#x}, screen_quad_buffer={:#x}) ({}:{})",
                    vkHandleValue(device),
                    reinterpret_cast<std::uintptr_t>(allocator),
                    vkHandleValue(graphics_queue),
                    vkHandleValue(screen_quad_buffer),
                    __FILE__,
                    __LINE__));
            }

            VkCommandPoolCreateInfo pi{};
            pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            pi.queueFamilyIndex = ctx.graphicsQueueFamily();
            if (!vk_try_bool(
                    vkCreateCommandPool(device, &pi, nullptr, &transfer_pool),
                    "vkCreateCommandPool(device, &pi, nullptr, &transfer_pool)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Environment transfer command-pool creation failed (device={:#x}, queue_family={}, flags={:#x})",
                        vkHandleValue(device),
                        pi.queueFamilyIndex,
                        static_cast<std::uint32_t>(pi.flags)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_COMMAND_POOL,
                                        transfer_pool,
                                        "environment.transfer.pool");

            return createSampler() && createDummyImage() && createDescriptors() &&
                   createPipeline(color_format, depth_format);
        }

        void destroy() {
            destroyImage();
            if (dummy_image_view != VK_NULL_HANDLE) {
                vkDestroyImageView(device, dummy_image_view, nullptr);
                dummy_image_view = VK_NULL_HANDLE;
            }
            if (dummy_image != VK_NULL_HANDLE) {
                vmaDestroyImage(allocator, dummy_image, dummy_image_alloc);
                dummy_image = VK_NULL_HANDLE;
                dummy_image_alloc = VK_NULL_HANDLE;
            }
            for (auto& descriptor : frame_descriptors) {
                if (descriptor.skybox_ubo != VK_NULL_HANDLE) {
                    vmaDestroyBuffer(allocator, descriptor.skybox_ubo, descriptor.skybox_ubo_alloc);
                    descriptor.skybox_ubo = VK_NULL_HANDLE;
                    descriptor.skybox_ubo_alloc = VK_NULL_HANDLE;
                }
            }
            if (pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(device, pipeline, nullptr);
                pipeline = VK_NULL_HANDLE;
            }
            if (pipeline_layout != VK_NULL_HANDLE) {
                vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
                pipeline_layout = VK_NULL_HANDLE;
            }
            if (desc_pool != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(device, desc_pool, nullptr);
                desc_pool = VK_NULL_HANDLE;
            }
            frame_descriptors.clear();
            if (desc_layout != VK_NULL_HANDLE) {
                vkDestroyDescriptorSetLayout(device, desc_layout, nullptr);
                desc_layout = VK_NULL_HANDLE;
            }
            if (sampler != VK_NULL_HANDLE) {
                vkDestroySampler(device, sampler, nullptr);
                sampler = VK_NULL_HANDLE;
            }
            if (transfer_pool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device, transfer_pool, nullptr);
                transfer_pool = VK_NULL_HANDLE;
            }
            device = VK_NULL_HANDLE;
            allocator = VK_NULL_HANDLE;
        }

        void destroyImage() {
            if (image_view != VK_NULL_HANDLE) {
                vkDestroyImageView(device, image_view, nullptr);
                image_view = VK_NULL_HANDLE;
            }
            if (image != VK_NULL_HANDLE) {
                if (!image_vram_label.empty()) {
                    lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                        "vulkan.environment.image",
                        image_vram_label,
                        0);
                }
                vmaDestroyImage(allocator, image, image_alloc);
                image = VK_NULL_HANDLE;
                image_alloc = VK_NULL_HANDLE;
            }
            image_vram_label.clear();
            loaded_path.clear();
            for (auto& descriptor : frame_descriptors) {
                if (descriptor.bound_view != dummy_image_view) {
                    descriptor.bound_view = VK_NULL_HANDLE;
                }
            }
        }

        bool retireAndDestroyImage(const char* const reason) {
            if (image == VK_NULL_HANDLE) {
                return true;
            }
            if (context != nullptr && !context->waitForSubmittedFrames()) {
                LOG_ERROR("VulkanEnvironmentPass: could not retire frames before {}: {}",
                          reason,
                          context->lastError());
                return false;
            }
            destroyImage();
            return true;
        }

        bool createSampler() {
            VkSamplerCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            info.magFilter = VK_FILTER_LINEAR;
            info.minFilter = VK_FILTER_LINEAR;
            info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
            info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            info.maxLod = 0.0f;
            if (!vk_try_bool(
                    vkCreateSampler(device, &info, nullptr, &sampler),
                    "vkCreateSampler(device, &info, nullptr, &sampler)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Environment sampler creation failed (device={:#x}, mag_filter={}, min_filter={}, address_mode_u={}, address_mode_v={})",
                        vkHandleValue(device),
                        static_cast<int>(info.magFilter),
                        static_cast<int>(info.minFilter),
                        static_cast<int>(info.addressModeU),
                        static_cast<int>(info.addressModeV)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_SAMPLER,
                                        sampler,
                                        "environment.texture.sampler");
            return true;
        }

        bool createDummyImage() {
            VkImageCreateInfo img{};
            img.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            img.imageType = VK_IMAGE_TYPE_2D;
            img.format = VK_FORMAT_R16G16B16A16_SFLOAT;
            img.extent = {1, 1, 1};
            img.mipLevels = 1;
            img.arrayLayers = 1;
            img.samples = VK_SAMPLE_COUNT_1_BIT;
            img.tiling = VK_IMAGE_TILING_OPTIMAL;
            img.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            img.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            img.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VmaAllocationCreateInfo ai{};
            ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            if (!vk_try_bool(
                    vmaCreateImage(allocator, &img, &ai, &dummy_image, &dummy_image_alloc, nullptr),
                    "vmaCreateImage(allocator, &img, &ai, &dummy_image, &dummy_image_alloc, nullptr)",
                    "Environment dummy 1x1 image allocation failed",
                    std::source_location::current())) {
                return false;
            }
            VkCommandBuffer cb = beginCmds();
            if (cb == VK_NULL_HANDLE) {
                return false;
            }
            cmdImageBarrier2(cb, dummy_image, VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
                             VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            VkClearColorValue clear_val{};
            VkImageSubresourceRange range{};
            range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            range.levelCount = 1;
            range.layerCount = 1;
            vkCmdClearColorImage(cb, dummy_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear_val, 1, &range);
            cmdImageBarrier2(cb, dummy_image, VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
            if (!endCmds(cb)) {
                return false;
            }
            VkImageViewCreateInfo iv{};
            iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            iv.image = dummy_image;
            iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
            iv.format = VK_FORMAT_R16G16B16A16_SFLOAT;
            iv.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            iv.subresourceRange.levelCount = 1;
            iv.subresourceRange.layerCount = 1;
            const VkResult vr = vkCreateImageView(device, &iv, nullptr, &dummy_image_view);
            if (vr != VK_SUCCESS) {
                return reportVkFailure("vkCreateImageView(dummy_image)", vr, "Environment dummy view creation failed");
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_IMAGE, dummy_image, "environment.dummy.image");
            context->setDebugObjectName(VK_OBJECT_TYPE_IMAGE_VIEW, dummy_image_view, "environment.dummy.view");
            return true;
        }

        bool createDescriptors() {
            std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
            bindings[0].binding = 0;
            bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            bindings[0].descriptorCount = 1;
            bindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            bindings[1].binding = 1;
            bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            bindings[1].descriptorCount = 1;
            bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            VkDescriptorSetLayoutCreateInfo li{};
            li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            li.bindingCount = static_cast<std::uint32_t>(bindings.size());
            li.pBindings = bindings.data();
            if (!vk_try_bool(
                    vkCreateDescriptorSetLayout(device, &li, nullptr, &desc_layout),
                    "vkCreateDescriptorSetLayout(device, &li, nullptr, &desc_layout)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Environment descriptor-set layout creation failed (device={:#x}, binding_count={})",
                        vkHandleValue(device),
                        li.bindingCount),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT,
                                        desc_layout,
                                        "environment.descriptor.layout");
            const std::uint32_t frame_count = static_cast<std::uint32_t>(
                std::max<std::size_t>(1, context->framesInFlight()));
            std::array<VkDescriptorPoolSize, 2> pool_sizes{};
            pool_sizes[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            pool_sizes[0].descriptorCount = frame_count;
            pool_sizes[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            pool_sizes[1].descriptorCount = frame_count;
            VkDescriptorPoolCreateInfo pci{};
            pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pci.maxSets = frame_count;
            pci.poolSizeCount = static_cast<std::uint32_t>(pool_sizes.size());
            pci.pPoolSizes = pool_sizes.data();
            if (!vk_try_bool(
                    vkCreateDescriptorPool(device, &pci, nullptr, &desc_pool),
                    "vkCreateDescriptorPool(device, &pci, nullptr, &desc_pool)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Environment descriptor-pool creation failed (device={:#x}, frame_count={}, max_sets={})",
                        vkHandleValue(device),
                        frame_count,
                        pci.maxSets),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL,
                                        desc_pool,
                                        "environment.descriptor.pool");
            std::vector<VkDescriptorSetLayout> layouts(frame_count, desc_layout);
            std::vector<VkDescriptorSet> sets(frame_count, VK_NULL_HANDLE);
            VkDescriptorSetAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ai.descriptorPool = desc_pool;
            ai.descriptorSetCount = frame_count;
            ai.pSetLayouts = layouts.data();
            if (!vk_try_bool(
                    vkAllocateDescriptorSets(device, &ai, sets.data()),
                    "vkAllocateDescriptorSets(device, &ai, sets.data())",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Environment descriptor-set allocation failed (device={:#x}, descriptor_pool={:#x}, descriptor_layout={:#x}, requested_count={})",
                        vkHandleValue(device),
                        vkHandleValue(desc_pool),
                        vkHandleValue(desc_layout),
                        ai.descriptorSetCount),
                    std::source_location::current())) {
                return false;
            }
            frame_descriptors.resize(frame_count);
            for (std::size_t i = 0; i < sets.size(); ++i) {
                auto& fd = frame_descriptors[i];
                fd.set = sets[i];
                context->setDebugObjectNamef(VK_OBJECT_TYPE_DESCRIPTOR_SET,
                                             sets[i],
                                             "environment.descriptor[{}]",
                                             i);
                VkBufferCreateInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
                bi.size = sizeof(SkyboxShUbo);
                bi.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
                bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                VmaAllocationCreateInfo ubo_ai{};
                ubo_ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
                ubo_ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
                if (!vk_try_bool(
                        vmaCreateBuffer(allocator, &bi, &ubo_ai, &fd.skybox_ubo, &fd.skybox_ubo_alloc, nullptr),
                        "vmaCreateBuffer(skybox_ubo)",
                        "Environment skybox SH uniform-buffer allocation failed",
                        std::source_location::current())) {
                    return false;
                }
                context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                             fd.skybox_ubo,
                                             "environment.skybox_sh_ubo[{}]",
                                             i);
                VkDescriptorBufferInfo buf_info{};
                buf_info.buffer = fd.skybox_ubo;
                buf_info.offset = 0;
                buf_info.range = sizeof(SkyboxShUbo);
                VkDescriptorImageInfo img_info{};
                img_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                img_info.imageView = dummy_image_view;
                img_info.sampler = sampler;
                std::array<VkWriteDescriptorSet, 2> writes{};
                writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[0].dstSet = fd.set;
                writes[0].dstBinding = 0;
                writes[0].descriptorCount = 1;
                writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writes[0].pImageInfo = &img_info;
                writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[1].dstSet = fd.set;
                writes[1].dstBinding = 1;
                writes[1].descriptorCount = 1;
                writes[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                writes[1].pBufferInfo = &buf_info;
                vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
                fd.bound_view = dummy_image_view;
            }
            return true;
        }

        [[nodiscard]] FrameDescriptor& descriptorForFrame(const std::size_t frame_slot) {
            if (frame_slot >= frame_descriptors.size()) [[unlikely]] {
                throw std::logic_error(std::format(
                    "Environment frame slot is outside the descriptor ring (frame_slot={}, ring_size={}) ({}:{})",
                    frame_slot,
                    frame_descriptors.size(),
                    __FILE__,
                    __LINE__));
            }
            return frame_descriptors[frame_slot];
        }

        [[nodiscard]] const FrameDescriptor& descriptorForFrame(const std::size_t frame_slot) const {
            if (frame_slot >= frame_descriptors.size()) [[unlikely]] {
                throw std::logic_error(std::format(
                    "Environment frame slot is outside the descriptor ring (frame_slot={}, ring_size={}) ({}:{})",
                    frame_slot,
                    frame_descriptors.size(),
                    __FILE__,
                    __LINE__));
            }
            return frame_descriptors[frame_slot];
        }

        void rebindImageView(FrameDescriptor& descriptor, const VkImageView target_view) const {
            if (target_view == VK_NULL_HANDLE || descriptor.bound_view == target_view) {
                return;
            }
            VkDescriptorImageInfo image_info{};
            image_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            image_info.imageView = target_view;
            image_info.sampler = sampler;
            VkWriteDescriptorSet write{};
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = descriptor.set;
            write.dstBinding = 0;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            write.pImageInfo = &image_info;
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
            descriptor.bound_view = target_view;
        }

        bool uploadSkyboxShUbo(FrameDescriptor& descriptor, const lfs::core::SkyboxSHSnapshot& snap) const {
            if (descriptor.skybox_ubo == VK_NULL_HANDLE || descriptor.skybox_ubo_alloc == VK_NULL_HANDLE) {
                return false;
            }
            if (descriptor.skybox_uploaded &&
                descriptor.uploaded_skybox_degree == snap.degree &&
                descriptor.uploaded_skybox_coeffs == snap.coeffs) {
                return true;
            }
            SkyboxShUbo ubo{};
            const int deg = std::clamp(snap.degree, 0, lfs::core::kSkyboxShMaxDegree);
            const int k_count = lfs::core::skybox_sh_num_coeffs(deg);
            for (int k = 0; k < k_count; ++k) {
                ubo.coeffs[k][0] = snap.coeffs[static_cast<std::size_t>(3 * k + 0)];
                ubo.coeffs[k][1] = snap.coeffs[static_cast<std::size_t>(3 * k + 1)];
                ubo.coeffs[k][2] = snap.coeffs[static_cast<std::size_t>(3 * k + 2)];
                ubo.coeffs[k][3] = 0.0f;
            }
            ubo.meta[0] = deg;
            void* mapped = nullptr;
            const VkResult mr = vmaMapMemory(allocator, descriptor.skybox_ubo_alloc, &mapped);
            if (mr != VK_SUCCESS) {
                return reportVkFailure("vmaMapMemory(skybox_ubo)", mr, "Skybox SH uniform map failed");
            }
            std::memcpy(mapped, &ubo, sizeof(ubo));
            const VkResult fr = vmaFlushAllocation(allocator, descriptor.skybox_ubo_alloc, 0, sizeof(ubo));
            vmaUnmapMemory(allocator, descriptor.skybox_ubo_alloc);
            if (fr != VK_SUCCESS) {
                return reportVkFailure("vmaFlushAllocation(skybox_ubo)", fr, "Skybox SH uniform flush failed");
            }
            descriptor.uploaded_skybox_degree = snap.degree;
            descriptor.uploaded_skybox_coeffs = snap.coeffs;
            descriptor.skybox_uploaded = true;
            return true;
        }

        [[nodiscard]] bool hasReadySource(const FrameDescriptor& descriptor) const noexcept {
            return descriptor.skybox_ready ||
                   (descriptor.bound_view != VK_NULL_HANDLE && descriptor.bound_view != dummy_image_view);
        }

        bool createPipeline(VkFormat color_format, VkFormat depth_format) {
            using namespace viewport_shaders;
            VkShaderModule vert = createShaderModule(device, kScreenQuadVertSpv, "Environment");
            VkShaderModule frag = createShaderModule(device, kEnvironmentFragSpv, "Environment");
            if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE) {
                if (vert)
                    vkDestroyShaderModule(device, vert, nullptr);
                if (frag)
                    vkDestroyShaderModule(device, frag, nullptr);
                return false;
            }

            std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
            stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = vert;
            stages[0].pName = "main";
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = frag;
            stages[1].pName = "main";

            VkVertexInputBindingDescription binding{};
            binding.binding = 0;
            binding.stride = 4 * sizeof(float);
            binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
            std::array<VkVertexInputAttributeDescription, 2> attrs{};
            attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
            attrs[1] = {1, 0, VK_FORMAT_R32G32_SFLOAT, 2 * sizeof(float)};
            VkPipelineVertexInputStateCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
            vi.vertexBindingDescriptionCount = 1;
            vi.pVertexBindingDescriptions = &binding;
            vi.vertexAttributeDescriptionCount = 2;
            vi.pVertexAttributeDescriptions = attrs.data();

            VkPipelineInputAssemblyStateCreateInfo ia{};
            ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
            ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

            VkPipelineViewportStateCreateInfo vp{};
            vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
            vp.viewportCount = 1;
            vp.scissorCount = 1;

            VkPipelineRasterizationStateCreateInfo raster{};
            raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
            raster.polygonMode = VK_POLYGON_MODE_FILL;
            raster.cullMode = VK_CULL_MODE_NONE;
            raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            raster.lineWidth = 1.0f;

            VkPipelineMultisampleStateCreateInfo ms{};
            ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
            ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

            // Background — no depth test, write opaque color over whatever was cleared.
            VkPipelineDepthStencilStateCreateInfo depth{};
            depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
            depth.depthTestEnable = VK_FALSE;
            depth.depthWriteEnable = VK_FALSE;

            VkPipelineColorBlendAttachmentState ba{};
            ba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            ba.blendEnable = VK_FALSE;
            VkPipelineColorBlendStateCreateInfo cb{};
            cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
            cb.attachmentCount = 1;
            cb.pAttachments = &ba;

            std::array<VkDynamicState, 2> dyn{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
            VkPipelineDynamicStateCreateInfo ds{};
            ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
            ds.dynamicStateCount = static_cast<std::uint32_t>(dyn.size());
            ds.pDynamicStates = dyn.data();

            VkPushConstantRange push{};
            push.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            push.offset = 0;
            push.size = sizeof(EnvPush);

            VkPipelineLayoutCreateInfo li{};
            li.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            li.setLayoutCount = 1;
            li.pSetLayouts = &desc_layout;
            li.pushConstantRangeCount = 1;
            li.pPushConstantRanges = &push;
            const VkResult layout_result = vkCreatePipelineLayout(device, &li, nullptr, &pipeline_layout);
            if (layout_result != VK_SUCCESS) {
                vkDestroyShaderModule(device, vert, nullptr);
                vkDestroyShaderModule(device, frag, nullptr);
                return reportVkFailure(
                    "vkCreatePipelineLayout(device, &li, nullptr, &pipeline_layout)",
                    layout_result,
                    std::format("Environment pipeline-layout creation failed (device={:#x}, descriptor_layout={:#x}, set_layout_count={}, push_constant_bytes={})",
                                vkHandleValue(device),
                                vkHandleValue(desc_layout),
                                li.setLayoutCount,
                                push.size));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT,
                                        pipeline_layout,
                                        "environment.pipeline.layout");

            VkPipelineRenderingCreateInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachmentFormats = &color_format;
            ri.depthAttachmentFormat = depth_format;
            ri.stencilAttachmentFormat = depth_format;

            VkGraphicsPipelineCreateInfo pci{};
            pci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            pci.pNext = &ri;
            pci.stageCount = 2;
            pci.pStages = stages.data();
            pci.pVertexInputState = &vi;
            pci.pInputAssemblyState = &ia;
            pci.pViewportState = &vp;
            pci.pRasterizationState = &raster;
            pci.pMultisampleState = &ms;
            pci.pDepthStencilState = &depth;
            pci.pColorBlendState = &cb;
            pci.pDynamicState = &ds;
            pci.layout = pipeline_layout;

            const VkResult r = vkCreateGraphicsPipelines(device, pipeline_cache, 1, &pci, nullptr, &pipeline);
            vkDestroyShaderModule(device, vert, nullptr);
            vkDestroyShaderModule(device, frag, nullptr);
            if (r != VK_SUCCESS) {
                return reportVkFailure(
                    "vkCreateGraphicsPipelines(device, pipeline_cache, 1, &pci, nullptr, &pipeline)",
                    r,
                    std::format("Environment graphics-pipeline creation failed (device={:#x}, pipeline_cache={:#x}, pipeline_layout={:#x}, color_format={}, depth_format={})",
                                vkHandleValue(device),
                                vkHandleValue(pipeline_cache),
                                vkHandleValue(pipeline_layout),
                                static_cast<int>(color_format),
                                static_cast<int>(depth_format)));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_PIPELINE,
                                        pipeline,
                                        "environment.pipeline");
            return true;
        }

        VkCommandBuffer beginCmds() const {
            VkCommandBufferAllocateInfo a{};
            a.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            a.commandPool = transfer_pool;
            a.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            a.commandBufferCount = 1;
            VkCommandBuffer cb = VK_NULL_HANDLE;
            VkResult result = vkAllocateCommandBuffers(device, &a, &cb);
            if (result != VK_SUCCESS) {
                LOG_ERROR("Vulkan: {}",
                          formatVkCheckFailure(
                              "vkAllocateCommandBuffers(device, &a, &cb)",
                              result,
                              std::format("Environment upload command-buffer allocation failed (device={:#x}, command_pool={:#x}, requested_count={})",
                                          vkHandleValue(device),
                                          vkHandleValue(transfer_pool),
                                          a.commandBufferCount),
                              __FILE__,
                              __LINE__));
                return VK_NULL_HANDLE;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_COMMAND_BUFFER,
                                        cb,
                                        "environment.upload.command");
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            result = vkBeginCommandBuffer(cb, &bi);
            if (result != VK_SUCCESS) {
                LOG_ERROR("Vulkan: {}",
                          formatVkCheckFailure(
                              "vkBeginCommandBuffer(cb, &bi)",
                              result,
                              std::format("Environment upload command buffer did not enter recording state (command_buffer={:#x}, command_pool={:#x})",
                                          vkHandleValue(cb),
                                          vkHandleValue(transfer_pool)),
                              __FILE__,
                              __LINE__));
                vkFreeCommandBuffers(device, transfer_pool, 1, &cb);
                return VK_NULL_HANDLE;
            }
            return cb;
        }

        bool endCmds(VkCommandBuffer cb) const {
            VkResult r = vkEndCommandBuffer(cb);
            if (r != VK_SUCCESS) {
                vkFreeCommandBuffers(device, transfer_pool, 1, &cb);
                return reportVkFailure(
                    "vkEndCommandBuffer(cb)",
                    r,
                    std::format("Environment upload command buffer did not leave recording state (command_buffer={:#x}, command_pool={:#x})",
                                vkHandleValue(cb),
                                vkHandleValue(transfer_pool)));
            }
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            VkFenceCreateInfo fi{};
            fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            VkFence fence = VK_NULL_HANDLE;
            r = vkCreateFence(device, &fi, nullptr, &fence);
            if (r == VK_SUCCESS) {
                context->setDebugObjectName(VK_OBJECT_TYPE_FENCE,
                                            fence,
                                            "environment.upload.fence");
            }
            std::string failed_expression;
            std::string failed_context;
            if (r != VK_SUCCESS) {
                failed_expression = "vkCreateFence(device, &fi, nullptr, &fence)";
                failed_context = std::format(
                    "Environment upload fence creation failed (device={:#x}, command_buffer={:#x})",
                    vkHandleValue(device),
                    vkHandleValue(cb));
            } else if (graphics_queue == VK_NULL_HANDLE || cb == VK_NULL_HANDLE ||
                       fence == VK_NULL_HANDLE || si.commandBufferCount != 1 ||
                       si.pCommandBuffers == nullptr || si.pCommandBuffers[0] != cb) {
                r = VK_ERROR_INITIALIZATION_FAILED;
                failed_expression = "environment upload submit integrity check";
                failed_context = std::format(
                    "Environment upload submit requires a non-null queue, one expected command buffer, and a non-null fence (queue={:#x}, command_buffer={:#x}, fence={:#x}, command_buffer_count={}, command_buffer_array={:#x}, submitted_command_buffer={:#x})",
                    vkHandleValue(graphics_queue),
                    vkHandleValue(cb),
                    vkHandleValue(fence),
                    si.commandBufferCount,
                    reinterpret_cast<std::uintptr_t>(si.pCommandBuffers),
                    si.pCommandBuffers != nullptr ? vkHandleValue(si.pCommandBuffers[0]) : 0);
            }
            bool submitted = false;
            bool wait_ready = false;
            if (r == VK_SUCCESS) {
                r = lfs::rendering::vk_queue_submit_synced(graphics_queue, 1, &si, fence);
                if (r != VK_SUCCESS) {
                    failed_expression = "lfs::rendering::vk_queue_submit_synced(graphics_queue, 1, &si, fence)";
                    failed_context = std::format(
                        "Environment upload submission failed (queue={:#x}, command_buffer={:#x}, command_buffer_count=1, wait_semaphore_count=0, signal_semaphore_count=0, fence={:#x})",
                        vkHandleValue(graphics_queue),
                        vkHandleValue(cb),
                        vkHandleValue(fence));
                } else {
                    submitted = true;
                }
            }
            if (r == VK_SUCCESS) {
                lfs::rendering::WaitContext wait_ctx;
                wait_ctx.fingerprint = "pass.environment.upload_wait";
                auto wait_outcome = lfs::rendering::wait_fence_bounded(
                    device,
                    fence,
                    std::stop_token{},
                    lfs::rendering::VulkanWaitPolicy{},
                    wait_ctx);
                if (wait_outcome.has_value() &&
                    *wait_outcome == lfs::rendering::WaitOutcome::Ready) {
                    wait_ready = true;
                } else {
                    r = VK_TIMEOUT;
                    failed_expression =
                        "wait_fence_bounded(pass.environment.upload_wait)";
                    failed_context = std::format(
                        "Environment upload submission did not retire "
                        "(device={:#x}, fence={:#x}, command_buffer={:#x}): {}",
                        vkHandleValue(device),
                        vkHandleValue(fence),
                        vkHandleValue(cb),
                        formatWaitFailure(wait_outcome));
                }
            }
            // AMB-4: destroy fence/CB only when never submitted or wait Ready.
            if (fence != VK_NULL_HANDLE) {
                if (!submitted || wait_ready) {
                    vkDestroyFence(device, fence, nullptr);
                } else {
                    LOG_ERROR(
                        "Vulkan: retaining environment upload fence after non-Ready wait "
                        "(fence={:#x}, command_buffer={:#x})",
                        vkHandleValue(fence),
                        vkHandleValue(cb));
                }
            }
            if (!submitted || wait_ready) {
                vkFreeCommandBuffers(device, transfer_pool, 1, &cb);
            } else {
                LOG_ERROR(
                    "Vulkan: retaining environment upload command buffer after non-Ready wait "
                    "(command_buffer={:#x})",
                    vkHandleValue(cb));
            }
            if (r != VK_SUCCESS) {
                return reportVkFailure(
                    failed_expression,
                    r,
                    failed_context);
            }
            return true;
        }

        bool uploadRgba16fImage(const std::uint16_t* const rgba, const int w, const int h,
                                const std::string_view label) {
            if (!rgba || w <= 0 || h <= 0) {
                return false;
            }
            const std::size_t pixel_count = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
            VkImageCreateInfo img{};
            img.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            img.imageType = VK_IMAGE_TYPE_2D;
            img.format = VK_FORMAT_R16G16B16A16_SFLOAT;
            img.extent = {static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h), 1};
            img.mipLevels = 1;
            img.arrayLayers = 1;
            img.samples = VK_SAMPLE_COUNT_1_BIT;
            img.tiling = VK_IMAGE_TILING_OPTIMAL;
            img.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            img.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            img.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VmaAllocationCreateInfo ai{};
            ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            VmaAllocationInfo allocation_info{};
            if (!vk_try_bool(
                    vmaCreateImage(allocator, &img, &ai, &image, &image_alloc, &allocation_info),
                    "vmaCreateImage(allocator, &img, &ai, &image, &image_alloc, &allocation_info)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Environment image allocation failed (allocator={:#x}, label='{}', requested_extent={}x{}, format={}, usage={:#x})",
                        reinterpret_cast<std::uintptr_t>(allocator),
                        label,
                        w,
                        h,
                        static_cast<int>(img.format),
                        static_cast<std::uint32_t>(img.usage)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectNamef(VK_OBJECT_TYPE_IMAGE,
                                         image,
                                         "environment.image[{}x{}]",
                                         w,
                                         h);
            vmaSetAllocationName(allocator, image_alloc, "Environment image");
            image_vram_label = std::format("env:{}:{}x{}", label, w, h);
            lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                "vulkan.environment.image",
                image_vram_label,
                static_cast<std::size_t>(allocation_info.size));

            const VkDeviceSize bytes = static_cast<VkDeviceSize>(pixel_count * 4) * sizeof(std::uint16_t);
            VkBuffer staging = VK_NULL_HANDLE;
            VmaAllocation staging_alloc = VK_NULL_HANDLE;
            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.size = bytes;
            bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VmaAllocationCreateInfo sa{};
            sa.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            sa.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
            VkResult result =
                vmaCreateBuffer(allocator, &bi, &sa, &staging, &staging_alloc, nullptr);
            if (result != VK_SUCCESS) {
                destroyImage();
                return reportVkFailure(
                    "vmaCreateBuffer(allocator, &bi, &sa, &staging, &staging_alloc, nullptr)",
                    result,
                    std::format("Environment staging-buffer allocation failed (allocator={:#x}, label='{}', requested_size={}, usage={:#x})",
                                reinterpret_cast<std::uintptr_t>(allocator),
                                label,
                                bytes,
                                static_cast<std::uint32_t>(bi.usage)));
            }
            context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                         staging,
                                         "environment.upload.staging[{}]",
                                         bytes);
            void* mapped = nullptr;
            result = vmaMapMemory(allocator, staging_alloc, &mapped);
            if (result != VK_SUCCESS) {
                vmaDestroyBuffer(allocator, staging, staging_alloc);
                destroyImage();
                return reportVkFailure(
                    "vmaMapMemory(allocator, staging_alloc, &mapped)",
                    result,
                    std::format("Environment staging allocation could not be mapped (allocator={:#x}, allocation={:#x}, buffer={:#x}, requested_size={})",
                                reinterpret_cast<std::uintptr_t>(allocator),
                                reinterpret_cast<std::uintptr_t>(staging_alloc),
                                vkHandleValue(staging),
                                bytes));
            }
            std::memcpy(mapped, rgba, static_cast<std::size_t>(bytes));
            const VkResult flush_result = vmaFlushAllocation(allocator, staging_alloc, 0, bytes);
            vmaUnmapMemory(allocator, staging_alloc);
            if (flush_result != VK_SUCCESS) {
                vmaDestroyBuffer(allocator, staging, staging_alloc);
                destroyImage();
                return reportVkFailure(
                    "vmaFlushAllocation(allocator, staging_alloc, 0, bytes)",
                    flush_result,
                    std::format("Environment staging flush failed (allocator={:#x}, allocation={:#x}, buffer={:#x}, offset=0, flush_size={})",
                                reinterpret_cast<std::uintptr_t>(allocator),
                                reinterpret_cast<std::uintptr_t>(staging_alloc),
                                vkHandleValue(staging),
                                bytes));
            }

            VkCommandBuffer cb = beginCmds();
            if (cb == VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator, staging, staging_alloc);
                destroyImage();
                return false;
            }

            cmdImageBarrier2(cb, image, VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
                             VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

            VkBufferImageCopy region{};
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.layerCount = 1;
            region.imageExtent = {static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h), 1};
            vkCmdCopyBufferToImage(cb, staging, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            cmdImageBarrier2(cb, image, VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);

            const bool ok = endCmds(cb);
            vmaDestroyBuffer(allocator, staging, staging_alloc);
            if (!ok) {
                destroyImage();
                return false;
            }

            VkImageViewCreateInfo iv{};
            iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            iv.image = image;
            iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
            iv.format = VK_FORMAT_R16G16B16A16_SFLOAT;
            iv.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            iv.subresourceRange.levelCount = 1;
            iv.subresourceRange.layerCount = 1;
            const VkResult view_result = vkCreateImageView(device, &iv, nullptr, &image_view);
            if (view_result != VK_SUCCESS) {
                destroyImage();
                return reportVkFailure(
                    "vkCreateImageView(device, &iv, nullptr, &image_view)",
                    view_result,
                    std::format("Environment image-view creation failed (device={:#x}, image={:#x}, label='{}', extent={}x{}, format={}, aspect_mask={:#x})",
                                vkHandleValue(device),
                                vkHandleValue(iv.image),
                                label,
                                w,
                                h,
                                static_cast<int>(iv.format),
                                static_cast<std::uint32_t>(iv.subresourceRange.aspectMask)));
            }
            context->setDebugObjectNamef(VK_OBJECT_TYPE_IMAGE_VIEW,
                                         image_view,
                                         "environment.image[{}x{}].view",
                                         w,
                                         h);
            return true;
        }

        bool loadFromPath(const std::filesystem::path& path) {
            if (!retireAndDestroyImage("environment texture reload")) {
                return false;
            }
            if (path.empty()) {
                return false;
            }
            std::filesystem::path resolved = path;
            if (!resolved.is_absolute() && !lfs::core::native_fs::exists(resolved)) {
                try {
                    resolved = lfs::vis::getAssetPath(lfs::core::path_to_utf8(path));
                } catch (const std::exception&) {
                    resolved = lfs::core::getAssetsDir() / path;
                }
            }
            const std::string utf8 = lfs::core::path_to_utf8(resolved);
            auto [source_data, w, h, nch] = lfs::core::load_image_float(resolved);
            if (!source_data) {
                LOG_WARN("VulkanEnvironmentPass: failed to read environment map {}", utf8);
                return false;
            }
            if (w <= 0 || h <= 0 || nch <= 0) {
                lfs::core::free_image_float(source_data);
                return false;
            }

            // Repack to RGBA half-float (R16G16B16A16_SFLOAT). 3-channel float formats
            // are spotty in Vulkan, RGBA half is universally supported.
            const std::size_t pixel_count = static_cast<std::size_t>(w) * h;
            std::vector<std::uint16_t> rgba(pixel_count * 4);
            for (std::size_t i = 0; i < pixel_count; ++i) {
                const float r = nch >= 1 ? source_data[i * nch + 0] : 0.0f;
                const float g = nch >= 2 ? source_data[i * nch + 1] : r;
                const float b = nch >= 3 ? source_data[i * nch + 2] : r;
                rgba[i * 4 + 0] = floatToHalf(r);
                rgba[i * 4 + 1] = floatToHalf(g);
                rgba[i * 4 + 2] = floatToHalf(b);
                rgba[i * 4 + 3] = floatToHalf(1.0f);
            }
            lfs::core::free_image_float(source_data);

            if (!uploadRgba16fImage(rgba.data(), w, h, lfs::core::path_to_utf8(path))) {
                return false;
            }
            loaded_path = path;
            loaded_from_skybox = false;
            loaded_display_referred = lfs::rendering::isDisplayReferredEnvironmentPath(resolved);
            return true;
        }

        [[nodiscard]] static std::uint64_t skyboxResidualFingerprint(const lfs::core::SkyboxSHSnapshot& snap) noexcept {
            std::uint64_t h = 14695981039346656037ULL;
            auto mix = [&](const std::uint64_t v) {
                h ^= v;
                h *= 1099511628211ULL;
            };
            mix(static_cast<std::uint64_t>(snap.degree));
            mix(static_cast<std::uint64_t>(snap.res_width));
            mix(static_cast<std::uint64_t>(snap.res_height));
            for (const float c : snap.coeffs) {
                std::uint32_t bits = 0;
                std::memcpy(&bits, &c, sizeof(bits));
                mix(bits);
            }
            const std::size_t n = snap.res_rgb.size();
            mix(static_cast<std::uint64_t>(n));
            const std::size_t step = std::max<std::size_t>(1u, n / 256u);
            for (std::size_t i = 0; i < n; i += step) {
                std::uint32_t bits = 0;
                std::memcpy(&bits, &snap.res_rgb[i], sizeof(bits));
                mix(bits);
            }
            if (n > 0) {
                std::uint32_t bits = 0;
                std::memcpy(&bits, &snap.res_rgb[n - 1], sizeof(bits));
                mix(bits);
            }
            return h;
        }

        bool uploadSkyboxEquirectTexture(const lfs::core::SkyboxSHSnapshot& snap) {
            if (!snap.has_residual()) {
                return false;
            }
            const std::uint64_t fp = (snap.revision == 0) ? skyboxResidualFingerprint(snap) : 0;
            if (loaded_from_skybox && skybox_tex_ready && image != VK_NULL_HANDLE &&
                ((snap.revision != 0 && uploaded_skybox_tex_revision == snap.revision) ||
                 (snap.revision == 0 && uploaded_skybox_tex_revision == 0 && uploaded_skybox_tex_hash == fp))) {
                return true;
            }
            if (!retireAndDestroyImage("skybox equirect residual upload")) {
                return false;
            }
            const int kW = std::clamp(snap.res_width, 512, 2048);
            const int kH = std::clamp(snap.res_height * 2, 256, 1024);
            constexpr float kPi = 3.14159265358979323846f;
            std::vector<std::uint16_t> rgba(static_cast<std::size_t>(kW) * static_cast<std::size_t>(kH) * 4u);
            for (int y = 0; y < kH; ++y) {
                const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kH);
                const float lat = (0.5f - v) * kPi;
                const float sin_lat = std::sin(lat);
                const float cos_lat = std::cos(lat);
                for (int x = 0; x < kW; ++x) {
                    const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kW);
                    const float lon = (u - 0.5f) * (2.0f * kPi);
                    const float dx = std::sin(lon) * cos_lat;
                    const float dy = sin_lat;
                    const float dz = -std::cos(lon) * cos_lat;
                    const auto rgb = lfs::core::eval_skybox_sh_rgb(snap, dx, dy, dz);
                    const std::size_t idx = (static_cast<std::size_t>(y) * kW + static_cast<std::size_t>(x)) * 4u;
                    rgba[idx + 0] = floatToHalf(rgb[0]);
                    rgba[idx + 1] = floatToHalf(rgb[1]);
                    rgba[idx + 2] = floatToHalf(rgb[2]);
                    rgba[idx + 3] = floatToHalf(1.0f);
                }
            }
            if (!uploadRgba16fImage(rgba.data(), kW, kH, "skybox_residual_equirect")) {
                skybox_tex_ready = false;
                return false;
            }
            uploaded_skybox_tex_revision = snap.revision;
            uploaded_skybox_tex_hash = fp;
            skybox_tex_ready = true;
            return true;
        }

        void prepare(const VulkanEnvironmentParams& params, const std::size_t frame_slot) {
            auto& descriptor = descriptorForFrame(frame_slot);
            if (!params.enabled) {
                retireAndDestroyImage("environment texture release");
                load_failed_for_path = false;
                loaded_from_skybox = false;
                skybox_tex_ready = false;
                uploaded_skybox_tex_revision = 0;
                uploaded_skybox_tex_hash = 0;
                for (auto& fd : frame_descriptors) {
                    fd.skybox_ready = false;
                }
                return;
            }
            if (params.skybox_sh) {
                if (params.skybox_sh->has_residual()) {
                    const bool tex_ok = uploadSkyboxEquirectTexture(*params.skybox_sh);
                    rebindImageView(descriptor, tex_ok ? image_view : dummy_image_view);
                    descriptor.skybox_ready = uploadSkyboxShUbo(descriptor, *params.skybox_sh);
                } else {
                    if (image != VK_NULL_HANDLE) {
                        retireAndDestroyImage("switching to analytic skybox SH");
                    }
                    skybox_tex_ready = false;
                    uploaded_skybox_tex_revision = 0;
                    uploaded_skybox_tex_hash = 0;
                    rebindImageView(descriptor, dummy_image_view);
                    descriptor.skybox_ready = uploadSkyboxShUbo(descriptor, *params.skybox_sh);
                }
                loaded_path.clear();
                load_failed_for_path = false;
                loaded_from_skybox = descriptor.skybox_ready;
                return;
            }
            descriptor.skybox_ready = false;
            skybox_tex_ready = false;
            if (!params.map_path || params.map_path->empty()) {
                retireAndDestroyImage("empty environment path");
                loaded_from_skybox = false;
                return;
            }
            if (!loaded_from_skybox && *params.map_path == loaded_path && image != VK_NULL_HANDLE) {
                rebindImageView(descriptor, image_view);
                return;
            }
            // Skip retry of a path we've already failed once for, until it changes.
            if (!loaded_from_skybox && load_failed_for_path && *params.map_path == loaded_path) {
                return;
            }
            const bool ok = loadFromPath(*params.map_path);
            load_failed_for_path = !ok;
            loaded_path = *params.map_path;
            if (ok) {
                rebindImageView(descriptor, image_view);
            }
        }

        void record(VkCommandBuffer cb, VkRect2D rect, const VulkanEnvironmentParams& params,
                    const std::size_t frame_slot) {
            const auto& descriptor = descriptorForFrame(frame_slot);
            if (cb == VK_NULL_HANDLE || descriptor.set == VK_NULL_HANDLE) [[unlikely]] {
                throw std::logic_error(std::format(
                    "Environment recording requires a command buffer and per-frame descriptor set (command_buffer={:#x}, frame_slot={}, ring_size={}, descriptor_set={:#x}, bound_view={:#x}) ({}:{})",
                    vkHandleValue(cb),
                    frame_slot,
                    frame_descriptors.size(),
                    vkHandleValue(descriptor.set),
                    vkHandleValue(descriptor.bound_view),
                    __FILE__,
                    __LINE__));
            }
            const bool is_skybox = params.skybox_sh != nullptr;
            const bool source_ready =
                is_skybox ? descriptor.skybox_ready
                          : (descriptor.bound_view != VK_NULL_HANDLE && descriptor.bound_view != dummy_image_view);
            if (!params.enabled || pipeline == VK_NULL_HANDLE || !source_ready ||
                screen_quad_buffer == VK_NULL_HANDLE) {
                return;
            }
            VkViewport vp{};
            vp.x = static_cast<float>(rect.offset.x);
            vp.y = static_cast<float>(rect.offset.y);
            vp.width = static_cast<float>(rect.extent.width);
            vp.height = static_cast<float>(rect.extent.height);
            vp.minDepth = 0.0f;
            vp.maxDepth = 1.0f;
            vkCmdSetViewport(cb, 0, 1, &vp);
            vkCmdSetScissor(cb, 0, 1, &rect);

            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                    0, 1, &descriptor.set, 0, nullptr);
            VkDeviceSize offset = 0;
            vkCmdBindVertexBuffers(cb, 0, 1, &screen_quad_buffer, &offset);

            EnvPush push{};
            const glm::mat3 r = is_skybox
                                    ? computeSkyboxEffectiveRotation(
                                          params.skybox_world_to_data,
                                          params.rotation_radians,
                                          params.camera_to_world)
                                    : params.camera_to_world;
            // mat3 → mat4 with column-major glm layout (last column unused).
            const float m[16] = {
                r[0][0], r[0][1], r[0][2], 0.0f,
                r[1][0], r[1][1], r[1][2], 0.0f,
                r[2][0], r[2][1], r[2][2], 0.0f,
                0.0f, 0.0f, 0.0f, 1.0f};
            std::memcpy(push.cam_to_world, m, sizeof(push.cam_to_world));
            if (params.orthographic) {
                push.intrinsics[0] = params.ortho_shear.x;
                push.intrinsics[1] = params.ortho_shear.y;
                push.intrinsics[2] = 0.0f;
                push.intrinsics[3] = 0.0f;
            } else {
                push.intrinsics[0] = params.intrinsics.x;
                push.intrinsics[1] = params.intrinsics.y;
                push.intrinsics[2] = params.intrinsics.z;
                push.intrinsics[3] = params.intrinsics.w;
            }
            push.viewport_exposure[0] = params.viewport_size.x;
            push.viewport_exposure[1] = params.viewport_size.y;
            push.viewport_exposure[2] = params.exposure;
            push.viewport_exposure[3] = is_skybox ? 0.0f : params.rotation_radians;
            push.flags[0] = params.equirectangular_view ? 1.0f : 0.0f;
            push.flags[1] = is_skybox ? 1.0f : 0.0f;
            push.flags[2] = params.orthographic ? 1.0f : 0.0f;
            // w: skysphere = its texture is bound; environment map = 8-bit map shown as stored
            if (is_skybox) {
                push.flags[3] = (skybox_tex_ready && descriptor.bound_view == image_view && image_view != VK_NULL_HANDLE)
                                    ? 1.0f
                                    : 0.0f;
            } else {
                push.flags[3] = loaded_display_referred ? 1.0f : 0.0f;
            }
            push.rect_origin_size[0] = vp.x;
            push.rect_origin_size[1] = vp.y;
            push.rect_origin_size[2] = vp.width;
            push.rect_origin_size[3] = vp.height;
            vkCmdPushConstants(cb, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(push), &push);
            vkCmdDraw(cb, 6, 1, 0, 0);
        }
    };

    glm::mat3 computeSkyboxEffectiveRotation(
        const glm::mat3& skybox_world_to_data,
        const float rotation_radians,
        const glm::mat3& camera_to_world) noexcept {
        const float c = std::cos(rotation_radians);
        const float s = std::sin(rotation_radians);
        // Matches environment.frag rotate_y(v, angle) = (c*v.x + s*v.z, v.y, -s*v.x + c*v.z).
        const glm::mat3 rot_y(
            glm::vec3(c, 0.0f, -s),
            glm::vec3(0.0f, 1.0f, 0.0f),
            glm::vec3(s, 0.0f, c));
        return skybox_world_to_data * rot_y * camera_to_world;
    }

    VulkanEnvironmentPass::VulkanEnvironmentPass() = default;
    VulkanEnvironmentPass::~VulkanEnvironmentPass() = default;
    VulkanEnvironmentPass::VulkanEnvironmentPass(VulkanEnvironmentPass&&) noexcept = default;
    VulkanEnvironmentPass& VulkanEnvironmentPass::operator=(VulkanEnvironmentPass&&) noexcept = default;

    bool VulkanEnvironmentPass::init(VulkanContext& context, VkFormat color_format,
                                     VkFormat depth_format, VkBuffer screen_quad) {
        if (!impl_)
            impl_ = std::make_unique<Impl>();
        return impl_->init(context, color_format, depth_format, screen_quad);
    }

    void VulkanEnvironmentPass::prepare(const VulkanEnvironmentParams& params,
                                        const std::size_t frame_slot) {
        if (impl_)
            impl_->prepare(params, frame_slot);
    }

    void VulkanEnvironmentPass::record(VkCommandBuffer cb, VkRect2D rect,
                                       const VulkanEnvironmentParams& params,
                                       const std::size_t frame_slot) {
        if (impl_)
            impl_->record(cb, rect, params, frame_slot);
    }

    void VulkanEnvironmentPass::shutdown() {
        if (impl_) {
            impl_->destroy();
            impl_.reset();
        }
    }

    bool VulkanEnvironmentPass::hasTexture(const std::size_t frame_slot) const {
        return impl_ && impl_->hasReadySource(impl_->descriptorForFrame(frame_slot));
    }

} // namespace lfs::vis
