/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "rendering/rendering_types.hpp"
#include "rendering/scene_upscaler_registry.hpp"
#include "rendering/screen_overlay_renderer.hpp"
#include "vulkan_camera_effects_pass.hpp"
#include "vulkan_depth_blit_pass.hpp"
#include "vulkan_environment_pass.hpp"
#include "vulkan_mesh_pass.hpp"
#include "vulkan_split_view_pass.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>

namespace lfs::core {
    class Tensor;
}

namespace lfs::vis {
    class VulkanContext;

    struct VulkanViewportOverlayVertex {
        glm::vec2 position{0.0f};
        glm::vec4 color{1.0f};
    };

    struct VulkanViewportShapeOverlayVertex {
        glm::vec2 position{0.0f};
        glm::vec2 screen_position{0.0f};
        glm::vec2 p0{0.0f};
        glm::vec2 p1{0.0f};
        glm::vec4 color{1.0f};
        glm::vec4 params{0.0f};
        // Linear view-space depth (positive forward; signed in orthographic mode).
        float view_depth = 0.0f;
        // Explicit depth-test flag: 1.0 = depth-test against scene surface (including
        // genuine orthographic view_depth == 0.0), 0.0 = always visible (UI / gizmos).
        float depth_test = 0.0f;
    };
    static_assert(offsetof(VulkanViewportShapeOverlayVertex, depth_test) ==
                  offsetof(VulkanViewportShapeOverlayVertex, view_depth) + sizeof(float));

    struct VulkanViewportPivotOverlay {
        glm::vec2 center_ndc{0.0f};
        glm::vec2 size_ndc{0.0f};
        glm::vec3 color{0.26f, 0.59f, 0.98f};
        float opacity = 1.0f;
    };

    struct VulkanViewportTexturedOverlayVertex {
        glm::vec2 position{0.0f};
        glm::vec2 uv{0.0f};
        // Linear view-space depth (positive forward; signed in orthographic mode).
        float view_depth = 0.0f;
        // Explicit depth-test flag: 1.0 = depth-test against scene surface, 0.0 = always visible.
        float depth_test = 0.0f;
    };
    static_assert(offsetof(VulkanViewportTexturedOverlayVertex, depth_test) ==
                  offsetof(VulkanViewportTexturedOverlayVertex, view_depth) + sizeof(float));

    struct VulkanViewportTexturedOverlay {
        std::uintptr_t texture_id = 0;
        glm::vec4 tint_opacity{1.0f, 1.0f, 1.0f, 0.8f};
        glm::vec4 effects{0.0f};
        std::array<VulkanViewportTexturedOverlayVertex, 6> vertices{};
        // When mesh_vertex_count > 0, vertices are drawn from the companion
        // textured_mesh_vertices array instead of the inline 6-vertex quad.
        std::uint32_t mesh_vertex_offset = 0;
        std::uint32_t mesh_vertex_count = 0;
    };

    struct VulkanViewportGridOverlay {
        glm::vec2 viewport_pos{0.0f, 0.0f};
        glm::vec2 viewport_size{0.0f, 0.0f};
        glm::ivec2 render_size{0, 0};
        glm::mat4 view{1.0f};
        glm::mat4 projection{1.0f};
        glm::mat4 view_projection{1.0f};
        glm::vec3 view_position{0.0f, 0.0f, 0.0f};
        glm::vec3 pivot{0.0f, 0.0f, 0.0f};
        int plane = 2;
        float opacity = 1.0f;
        bool orthographic = false;
    };

    // Layout must match frustum.vert's std430 FrustumInstance.
    struct VulkanViewportFrustumInstance {
        glm::mat4 model{1.0f};
        glm::vec4 color{1.0f};
        // x: lens shape (0 = pinhole, 1 = ortho, 2 = fisheye, 3 = equirectangular)
        // y: theta_x (fisheye) or half_width
        // z: theta_y (fisheye) or half_height
        // w: radius (fisheye dome / equirectangular sphere)
        glm::vec4 lens_params{0.0f, 0.5f, 0.5f, 1.0f};
    };
    static_assert(sizeof(VulkanViewportFrustumInstance) == 96);

    // One instanced draw range for a viewport panel.
    struct VulkanViewportFrustumBatch {
        SplitViewPanelId panel = SplitViewPanelId::Left;
        glm::mat4 view{1.0f};
        glm::vec2 viewport_pos{0.0f, 0.0f};
        glm::vec2 viewport_size{0.0f, 0.0f};
        glm::vec2 render_size{0.0f, 0.0f};
        float focal_x = 0.0f;
        float focal_y = 0.0f;
        bool orthographic = false;
        bool equirectangular = false;
        std::uint32_t first_instance = 0;
        std::uint32_t instance_count = 0;
        std::uint32_t edge_count = 13;
    };

    struct VulkanViewportFrustumOverlayData {
        std::uint64_t generation = 0;
        std::vector<VulkanViewportOverlayVertex> overlay_triangles;
        std::vector<VulkanViewportShapeOverlayVertex> shape_overlay_triangles;
        std::vector<VulkanViewportTexturedOverlay> textured_overlays;
        std::vector<VulkanViewportTexturedOverlayVertex> textured_mesh_vertices;
        std::vector<VulkanViewportFrustumInstance> frustum_instances;
        std::vector<VulkanViewportFrustumBatch> frustum_batches;
    };

    struct VulkanViewportPassParams {
        std::size_t frame_slot = 0;
        glm::vec2 viewport_pos{0.0f, 0.0f};
        glm::vec2 viewport_size{0.0f, 0.0f};
        glm::vec2 framebuffer_scale{1.0f, 1.0f};
        glm::vec3 background_color{0.0f, 0.0f, 0.0f};

        std::shared_ptr<const lfs::core::Tensor> scene_image;
        glm::ivec2 scene_image_size{0, 0};
        // Bucketed VkImage extent for padded output slots (defaults to size).
        glm::ivec2 scene_image_alloc_size{0, 0};
        bool scene_image_flip_y = false;
        // Keeps the image's own aspect ratio and crops it to fill the viewport,
        // instead of stretching it. For an image not rendered for the viewport:
        // the VR mirror shows an eye, which has the headset's aspect ratio.
        bool scene_image_crop_to_fill = false;
        VkImage external_scene_image = VK_NULL_HANDLE;
        VkImageView external_scene_image_view = VK_NULL_HANDLE;
        VkImageLayout external_scene_image_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        std::uint64_t external_scene_image_generation = 0;
        std::uint64_t scene_source_generation = 0;
        SceneUpscalerBackend scene_upscaler = SceneUpscalerBackend::Native;

        bool grid_enabled = false;
        glm::mat4 grid_view{1.0f};
        glm::mat4 grid_projection{1.0f};
        glm::mat4 grid_view_projection{1.0f};
        glm::vec3 grid_view_position{0.0f, 0.0f, 0.0f};
        glm::vec3 grid_pivot{0.0f, 0.0f, 0.0f};
        int grid_plane = 2;
        float grid_opacity = 1.0f;
        bool grid_orthographic = false;
        std::vector<VulkanViewportGridOverlay> grid_overlays;

        bool vignette_enabled = false;
        float vignette_intensity = 0.0f;
        float vignette_radius = 0.75f;
        float vignette_softness = 0.5f;

        std::optional<lfs::rendering::SurfaceHoverOverlay> surface_hover;
        std::vector<VulkanViewportOverlayVertex> overlay_triangles;
        std::vector<VulkanViewportShapeOverlayVertex> shape_overlay_triangles;
        std::vector<VulkanViewportShapeOverlayVertex> ui_shape_overlay_triangles;
        // Number of trailing overlay_triangles to draw after viewport UI overlays.
        std::uint32_t post_ui_overlay_vertex_count = 0;
        std::vector<VulkanViewportPivotOverlay> pivot_overlays;
        std::vector<VulkanViewportTexturedOverlay> textured_overlays;
        std::vector<VulkanViewportTexturedOverlayVertex> textured_mesh_vertices;
        // Textured overlays drawn in the UI phase (after ui_shape_overlay): screen-space
        // text and icons that must layer above overlay fills and gizmo shapes.
        std::vector<VulkanViewportTexturedOverlay> ui_textured_overlays;
        // Immutable for the duration of prepare/record. GUI frustum caches keep
        // this shared block alive so an idle frame does not copy 1740 entries.
        std::shared_ptr<const VulkanViewportFrustumOverlayData> frustum_overlay_data;
        std::vector<VulkanViewportFrustumInstance> frustum_instances;
        std::vector<VulkanViewportFrustumBatch> frustum_batches;

        // GPU-rendered meshes drawn into the same color/depth attachments as the
        // viewport pass.
        glm::mat4 mesh_view_projection{1.0f};
        glm::vec3 mesh_camera_position{0.0f};
        glm::vec3 mesh_camera_backward{0.0f, 0.0f, 1.0f};
        bool mesh_orthographic = false;
        bool mesh_depth_view = false;
        float mesh_depth_view_min = 0.0f;
        float mesh_depth_view_max = 1.0f;
        bool mesh_depth_grayscale = false;
        std::vector<VulkanMeshDrawItem> mesh_items;
        std::vector<VulkanMeshViewportPanel> mesh_panels;
        CameraDepthOfField camera_dof;
        bool camera_effects_enabled = false;
        bool camera_dof_depth_ready = false;
        bool optical_dof_applied = false;
        bool* camera_effects_recorded = nullptr;
        const VulkanContext::Frame* camera_effects_frame = nullptr;
        [[nodiscard]] bool needsComposedSceneCapture() const {
            return optical_dof_applied || !mesh_items.empty() ||
                   (camera_effects_frame && (camera_dof.needsDepth() || camera_dof.chromatic.x != 0.0f));
        }
        // Set only for a requested scene capture. Invoked after scene geometry and
        // before world/UI overlays are recorded into the window.
        bool (*record_scene_capture)(void*, VkCommandBuffer) = nullptr;
        void* scene_capture_context = nullptr;

        // GPU-rendered equirect environment background. Replaces the old CPU
        // `renderEnvironmentBackground` per-pixel sampling loop.
        VulkanEnvironmentParams environment;

        // Splat depth blit. When set, mesh draws will depth-test against the splat
        // depth surface, so meshes occluded by splats render correctly.
        VulkanDepthBlitParams depth_blit;

        // Split-view composite. When enabled, replaces the single-tensor scene quad
        // blit with a two-panel composite (master-style divider/handle/grip in-shader).
        VulkanSplitViewParams split_view;
    };

    [[nodiscard]] inline bool meshUsesLeftDepth(const VulkanViewportPassParams& params,
                                                const bool split_active) {
        const auto& left_depth = params.split_view.left.depth_blit;
        return split_active && !params.mesh_panels.empty() &&
               (left_depth.depth || left_depth.external_image_view != VK_NULL_HANDLE);
    }

    class LFS_VIS_API VulkanViewportPass {
    public:
        VulkanViewportPass();
        ~VulkanViewportPass();

        VulkanViewportPass(const VulkanViewportPass&) = delete;
        VulkanViewportPass& operator=(const VulkanViewportPass&) = delete;

        [[nodiscard]] bool init(VulkanContext& context);
        void prepare(VulkanContext& context, const VulkanViewportPassParams& params);
        // Validation borrows the live mesh cache synchronously; only presentation
        // resources belong to the temporary pass. New uploads stay in the live cache.
        void prepareImport(VulkanContext& context, const VulkanViewportPassParams& params,
                           VulkanViewportPass* resident_mesh_resources = nullptr);
        void record(VkCommandBuffer command_buffer,
                    VkExtent2D framebuffer_extent,
                    const VulkanViewportPassParams& params);
        [[nodiscard]] SceneUpscalerSelection sceneUpscalerSelection() const;
        void discardImportMesh(uint64_t mesh_id);
        void releaseOffscreenResources(std::size_t frame_slot);
        void shutdown();

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace lfs::vis
