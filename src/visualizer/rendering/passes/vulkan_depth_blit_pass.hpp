/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor_fwd.hpp"

#include <cstddef>
#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <vulkan/vulkan.h>

namespace lfs::vis {

    class VulkanContext;
    struct VulkanSurfaceHover {
        glm::vec2 center;
        glm::vec2 radius;
        float view_depth;
        glm::vec4 color;
    };

    struct VulkanDepthBlitParams {
        std::shared_ptr<const lfs::core::Tensor> depth; // [1, H, W] CUDA float
        bool depth_is_ndc = false;
        // Clip-z/clip-w coefficients for converting NDC depth to positive view depth.
        glm::vec4 ndc_to_view_coeffs{0.0f};
        bool flip_y = false;
        float near_plane = 0.1f;
        float far_plane = 1000.0f;
        // View depth comes from an orthographic camera: it maps linearly to NDC
        // between the planes and may be zero or negative (eye setback).
        bool orthographic = false;
        // When set, the pass binds this VkImageView (a CUDA/Vulkan interop depth view
        // published by the viewport interop path) and skips the staging upload path.
        VkImage external_image = VK_NULL_HANDLE;
        VkImageView external_image_view = VK_NULL_HANDLE;
        VkImageLayout external_image_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkFormat external_image_format = VK_FORMAT_R32_SFLOAT;
        std::uint64_t external_image_generation = 0;
        glm::ivec2 external_image_size{0, 0};
        glm::ivec2 external_image_allocation_size{0, 0};
        // Valid-region UV for padded depth images (default identity).
        glm::vec2 uv_scale{1.0f, 1.0f};
        glm::vec2 uv_clamp_max{1.0f, 1.0f};
    };

    // Writes a sampled depth value into the framebuffer's depth attachment via
    // gl_FragDepth. Lets the mesh pass that follows depth-test against splat depth.
    class VulkanDepthBlitPass {
    public:
        VulkanDepthBlitPass();
        ~VulkanDepthBlitPass();

        VulkanDepthBlitPass(const VulkanDepthBlitPass&) = delete;
        VulkanDepthBlitPass& operator=(const VulkanDepthBlitPass&) = delete;
        VulkanDepthBlitPass(VulkanDepthBlitPass&&) noexcept;
        VulkanDepthBlitPass& operator=(VulkanDepthBlitPass&&) noexcept;

        [[nodiscard]] bool init(VulkanContext& context, VkFormat color_format,
                                VkFormat depth_format, VkBuffer screen_quad_buffer);
        void prepare(const VulkanDepthBlitParams& params, std::size_t frame_slot);
        void clearFrameBinding(std::size_t frame_slot);
        void record(VkCommandBuffer cb, VkRect2D rect, const VulkanDepthBlitParams& params,
                    std::size_t frame_slot);
        void recordSurfaceHover(VkCommandBuffer cb, VkRect2D rect, const VulkanDepthBlitParams& params,
                                std::size_t frame_slot, const VulkanSurfaceHover& hover);
        void shutdown();

        [[nodiscard]] bool hasDepth(std::size_t frame_slot) const;

        // Bound after prepare(). Lets other passes sample the splat depth
        // surface without re-uploading it.
        [[nodiscard]] VkImageView depthView(std::size_t frame_slot) const;
        [[nodiscard]] std::uint64_t depthBindingRevision(std::size_t frame_slot) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace lfs::vis
