/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/skybox_sh_snapshot.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <glm/glm.hpp>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>

namespace lfs::vis {

    class VulkanContext;

    struct VulkanEnvironmentParams {
        bool enabled = false;
        // Shared with settings snapshots and captures; copying pane metadata never copies the path.
        std::shared_ptr<const std::filesystem::path> map_path;
        // Learned SH skybox coefficients (in training data world space). When set, overrides map_path.
        std::shared_ptr<const lfs::core::SkyboxSHSnapshot> skybox_sh;
        // Maps visualizer world ray directions into training data world space.
        glm::mat3 skybox_world_to_data{1.0f, 0.0f, 0.0f,
                                       0.0f, -1.0f, 0.0f,
                                       0.0f, 0.0f, -1.0f};
        glm::mat3 camera_to_world{1.0f};
        glm::vec4 intrinsics{0.0f}; // focal_x, focal_y, cx, cy
        glm::vec2 viewport_size{0.0f};
        float exposure = 0.0f;
        float rotation_radians = 0.0f;
        bool equirectangular_view = false;
        bool orthographic = false;
        glm::vec2 ortho_shear{0.0f};
    };

    // Combines visualizer camera rotation, Y-axis environment rotation, and visualizer->data world basis.
    [[nodiscard]] LFS_VIS_API glm::mat3 computeSkyboxEffectiveRotation(
        const glm::mat3& skybox_world_to_data,
        float rotation_radians,
        const glm::mat3& camera_to_world) noexcept;

    class LFS_VIS_API VulkanEnvironmentPass {
    public:
        VulkanEnvironmentPass();
        ~VulkanEnvironmentPass();
        VulkanEnvironmentPass(const VulkanEnvironmentPass&) = delete;
        VulkanEnvironmentPass& operator=(const VulkanEnvironmentPass&) = delete;
        VulkanEnvironmentPass(VulkanEnvironmentPass&&) noexcept;
        VulkanEnvironmentPass& operator=(VulkanEnvironmentPass&&) noexcept;

        [[nodiscard]] bool init(VulkanContext& context,
                                VkFormat color_format,
                                VkFormat depth_stencil_format,
                                VkBuffer screen_quad_buffer);

        // Loads / re-uploads the equirect texture if the path changed. Cheap when path
        // is unchanged.
        void prepare(const VulkanEnvironmentParams& params, std::size_t frame_slot);

        // Records a quad draw that fills the viewport rect with the
        // ACES-tonemapped equirect background. Caller is mid-render.
        void record(VkCommandBuffer command_buffer,
                    VkRect2D framebuffer_rect,
                    const VulkanEnvironmentParams& params,
                    std::size_t frame_slot);

        void shutdown();

        [[nodiscard]] bool hasTexture(std::size_t frame_slot) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace lfs::vis
