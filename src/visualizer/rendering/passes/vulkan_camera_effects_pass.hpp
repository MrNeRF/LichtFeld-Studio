/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "rendering/camera_optics.hpp"
#include "window/vulkan_context.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <glm/glm.hpp>
#include <span>
#include <string>
#include <vector>

namespace lfs::vis {
    struct VulkanDepthBlitParams;

    struct CameraDepthOfField {
        CameraOptics lens; // Without intrinsics, the pass derives them from its target size.
        float focal_length_mm = 0.0f;
        float ortho_extent_world = 0.0f; // Vertical world extent (scene units) when deriving orthographic intrinsics.
        glm::vec2 ortho_shear{0.0f};     // Oblique orthographic ray tilt (right, up per unit axial depth offset).
        float near_plane = 0.0f;
        float far_plane = 0.0f;
        glm::vec2 chromatic{0.0f};
        glm::vec4 air{0.0f};
        glm::vec4 atmosphere{0.0f};
        glm::vec4 camera_rotation{0.0f};
        glm::vec4 atmosphere_origin{0.0f};
        glm::vec2 half_extent{0.0f}; // Aperture cell of this render, in pupil radii. 0 = the whole pupil.

        [[nodiscard]] bool needsDepth() const { return lens.pupil_radius > 0.0f || air.w > 0.0f; }
    };

    // Optional post-process over the composed scene. It owns only its copied
    // colour, the depth of field scratch and their descriptors. VulkanContext
    // owns swapchain attachment layouts.
    class VulkanCameraEffectsPass {
    public:
        // The second descriptor set layout is optional.
        using CreatePipeline = std::function<bool(std::span<const std::uint32_t>, VkDescriptorSetLayout,
                                                  VkDescriptorSetLayout, const VkPushConstantRange&,
                                                  VkPipelineLayout&, VkPipeline&)>;

        [[nodiscard]] bool record(VulkanContext&, const VulkanContext::Frame&, VkRect2D, CameraDepthOfField,
                                  const VulkanDepthBlitParams&, VkImageView splat_depth,
                                  const CreatePipeline&);
        // The acquired frame slot has finished its previous GPU submission.
        void releaseFrame(std::size_t frame_slot);
        // Frees what the live frame no longer needs, in every slot whose last
        // submission has finished. Never waits; a busy slot is freed on a later frame.
        void releaseUnused(const VulkanContext&, std::size_t current_slot, bool effects_active, bool dof_active);
        // The viewport owner retires its outstanding frame submissions first.
        void shutdown();

    private:
        struct ScratchImage {
            VkImage image = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            std::vector<VkImageView> views; // One per level, then one of all levels.
        };
        struct DofPass {
            std::string label;
            std::size_t pipeline = 0;
            std::int32_t argument = 0;
            std::uint32_t level = 0; // Writes texels of 2^level output pixels.
            bool one_group_per_texel = false;
            VkDescriptorSet descriptors = VK_NULL_HANDLE;
        };
        // Lives from the first frame with depth of field until releaseUnused().
        struct DofScratch {
            VkExtent2D padded{};
            DofSchedule schedule{0};
            std::array<ScratchImage, static_cast<std::size_t>(DofImage::Count)> images{};
            VkDescriptorPool pool = VK_NULL_HANDLE;
            std::vector<DofPass> passes; // The resolve is last.
            bool cleared = false;
        };
        struct Slot {
            VkImage color = VK_NULL_HANDLE;
            VkImageView view = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkExtent2D extent{};
            VkFormat format = VK_FORMAT_UNDEFINED;
            VkDescriptorSet descriptors = VK_NULL_HANDLE;
            bool initialized = false;
            std::uint64_t last_use_serial = 0;
            DofScratch dof;
        };

        bool init(const CreatePipeline&);
        bool prepareColor(Slot&, VkExtent2D);
        void destroyColor(Slot&);
        bool initDof(const CreatePipeline&);
        bool prepareDof(Slot&, VkExtent2D output, const CreatePipeline&);
        bool createDofScratch(Slot&);
        bool createDofPasses(Slot&);
        void recordDof(VkCommandBuffer, Slot&, VkExtent2D output, bool rectangle,
                       const std::function<void(VkPipeline)>& draw) const;
        void destroyDof(Slot&);

        VulkanContext* context_ = nullptr;
        bool attempted_init_ = false;
        VkSampler sampler_ = VK_NULL_HANDLE;
        VkDescriptorSetLayout descriptors_ = VK_NULL_HANDLE;
        VkDescriptorPool pool_ = VK_NULL_HANDLE;
        VkPipelineLayout layout_ = VK_NULL_HANDLE;
        VkPipeline pipeline_ = VK_NULL_HANDLE;
        std::vector<Slot> slots_;

        // Created on the first use of depth of field.
        bool attempted_dof_init_ = false;
        bool dof_ready_ = false;
        VkExtent2D failed_dof_output_{}; // Not tried again until depth of field was off.
        VkSampler dof_sampler_ = VK_NULL_HANDLE;
        VkDescriptorSetLayout dof_descriptors_ = VK_NULL_HANDLE;
        VkPipelineLayout dof_layout_ = VK_NULL_HANDLE;
        std::array<VkPipeline, 7> dof_pipelines_{}; // By PASS in camera_dof.comp.
        VkPipeline dof_resolve_pipeline_ = VK_NULL_HANDLE;
        PFN_vkCmdBeginDebugUtilsLabelEXT begin_label_ = nullptr;
        PFN_vkCmdEndDebugUtilsLabelEXT end_label_ = nullptr;
    };
} // namespace lfs::vis
