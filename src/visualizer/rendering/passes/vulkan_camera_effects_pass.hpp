/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "rendering/camera_optics.hpp"
#include "window/vulkan_context.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <glm/glm.hpp>
#include <span>
#include <vector>

namespace lfs::vis {
    struct VulkanDepthBlitParams;

    struct CameraDepthOfField {
        CameraOptics lens; // The pass derives the intrinsics from its target size.
        float focal_length_mm = 0.0f;
        float near_plane = 0.0f;
        float far_plane = 0.0f;
        glm::vec2 chromatic{0.0f};
        glm::vec4 air{0.0f};
        glm::vec4 atmosphere{0.0f};
        glm::vec4 camera_rotation{0.0f};
        glm::vec4 atmosphere_origin{0.0f};

        [[nodiscard]] bool needsDepth() const { return lens.pupil_radius > 0.0f || air.w > 0.0f; }
    };

    // Optional post-process over the composed scene. It owns only its copied
    // colour and descriptors. VulkanContext owns swapchain attachment layouts.
    class VulkanCameraEffectsPass {
    public:
        using CreatePipeline = std::function<bool(std::span<const std::uint32_t>,
                                                  VkDescriptorSetLayout, const VkPushConstantRange&,
                                                  VkPipelineLayout&, VkPipeline&)>;

        [[nodiscard]] bool record(VulkanContext&, const VulkanContext::Frame&, VkRect2D, CameraDepthOfField,
                                  const VulkanDepthBlitParams&, VkImageView splat_depth,
                                  const CreatePipeline&);
        // The acquired frame slot has finished its previous GPU submission.
        void releaseFrameColor(std::size_t frame_slot);
        // Frees what the live frame no longer needs, in every slot whose last
        // submission has finished. Never waits; a busy slot is freed on a later frame.
        void releaseUnused(const VulkanContext&, std::size_t current_slot, bool effects_active, bool dof_active);
        // The viewport owner retires its outstanding frame submissions first.
        void shutdown();

    private:
        struct Slot {
            VkImage color = VK_NULL_HANDLE;
            VkImageView view = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkExtent2D extent{};
            VkFormat format = VK_FORMAT_UNDEFINED;
            VkDescriptorSet descriptors = VK_NULL_HANDLE;
            bool initialized = false;
            std::uint64_t last_use_serial = 0;
        };

        bool init(const CreatePipeline&);
        bool prepareColor(Slot&, VkExtent2D);
        void destroyColor(Slot&);

        VulkanContext* context_ = nullptr;
        bool attempted_init_ = false;
        VkSampler sampler_ = VK_NULL_HANDLE;
        VkDescriptorSetLayout descriptors_ = VK_NULL_HANDLE;
        VkDescriptorPool pool_ = VK_NULL_HANDLE;
        VkPipelineLayout layout_ = VK_NULL_HANDLE;
        VkPipeline pipeline_ = VK_NULL_HANDLE;
        std::vector<Slot> slots_;
    };
} // namespace lfs::vis
