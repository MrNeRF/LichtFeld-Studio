/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/tensor.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <glm/glm.hpp>
#include <memory>
#include <vector>
namespace lfs::core {
    struct MeshData;
    struct CollisionVolume;
    struct SkyboxSHSnapshot;
} // namespace lfs::core
namespace lfs::vis {
    enum class SplitViewPanelId : std::uint8_t;

    struct ViewportOverlayVertex {
        glm::vec2 position{0.0f};
        glm::vec4 color{1.0f};
    };

    struct ViewportShapeOverlayVertex {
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
    static_assert(offsetof(ViewportShapeOverlayVertex, depth_test) ==
                  offsetof(ViewportShapeOverlayVertex, view_depth) + sizeof(float));

    struct ViewportPivotOverlay {
        glm::vec2 center_ndc{0.0f};
        glm::vec2 size_ndc{0.0f};
        glm::vec3 color{0.26f, 0.59f, 0.98f};
        float opacity = 1.0f;
    };

    struct ViewportTexturedOverlayVertex {
        glm::vec2 position{0.0f};
        glm::vec2 uv{0.0f};
        // Linear view-space depth (positive forward; signed in orthographic mode).
        float view_depth = 0.0f;
        // Explicit depth-test flag: 1.0 = depth-test against scene surface, 0.0 = always visible.
        float depth_test = 0.0f;
    };
    static_assert(offsetof(ViewportTexturedOverlayVertex, depth_test) ==
                  offsetof(ViewportTexturedOverlayVertex, view_depth) + sizeof(float));

    struct ViewportTexturedOverlay {
        std::shared_ptr<const lfs::core::Tensor> image;
        glm::vec4 tint_opacity{1.0f, 1.0f, 1.0f, 0.8f};
        glm::vec4 effects{0.0f};
        std::array<ViewportTexturedOverlayVertex, 6> vertices{};
        // When mesh_vertex_count > 0, vertices are drawn from the companion
        // textured_mesh_vertices array instead of the inline 6-vertex quad.
        std::uint32_t mesh_vertex_offset = 0;
        std::uint32_t mesh_vertex_count = 0;
    };

    struct ViewportGridOverlay {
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
    struct ViewportFrustumInstance {
        glm::mat4 model{1.0f};
        glm::vec4 color{1.0f};
        // x: lens shape (0 = pinhole, 1 = ortho, 2 = fisheye, 3 = equirectangular)
        // y: theta_x (fisheye) or half_width
        // z: theta_y (fisheye) or half_height
        // w: radius (fisheye dome / equirectangular sphere)
        glm::vec4 lens_params{0.0f, 0.5f, 0.5f, 1.0f};
    };
    static_assert(sizeof(ViewportFrustumInstance) == 96);

    // One instanced draw range for a viewport panel.
    struct ViewportFrustumBatch {
        SplitViewPanelId panel{}; // Left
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

    struct ViewportFrustumOverlayData {
        std::uint64_t generation = 0;
        std::vector<ViewportOverlayVertex> overlay_triangles;
        std::vector<ViewportShapeOverlayVertex> shape_overlay_triangles;
        std::vector<ViewportTexturedOverlay> textured_overlays;
        std::vector<ViewportTexturedOverlayVertex> textured_mesh_vertices;
        std::vector<ViewportFrustumInstance> frustum_instances;
        std::vector<ViewportFrustumBatch> frustum_batches;
    };

    struct ViewportMeshDrawItem {
        const lfs::core::MeshData* mesh = nullptr;
        std::shared_ptr<const lfs::core::CollisionVolume> collision{};
        float collision_opacity = 1.0f;
        glm::mat4 model{1.0f};
        glm::vec3 light_dir{0.3f, 1.0f, 0.5f};
        bool camera_relative_light = false;
        float light_intensity = 0.7f;
        float ambient = 0.4f;
        bool backface_culling = true;
        // Selection emphasis (matches master's mesh_pbr.frag).
        bool is_emphasized = false;
        bool dim_non_emphasized = false;
        // Wireframe overlay drawn after the main mesh pass.
        bool wireframe_overlay = false;
        glm::vec3 wireframe_color{0.2f, 0.2f, 0.2f};
        float wireframe_width = 1.0f;
        // Shadow map: depth-only pre-pass per mesh, then sampler2DShadow read in main shader.
        bool shadow_enabled = false;
        int shadow_map_resolution = 2048;
        // Bit i set: drawn in viewport panel i (split view sides compare different meshes).
        std::uint32_t panel_mask = ~0u;
    };

    struct ViewportMeshPanel {
        float start_position = 0.0f;
        float end_position = 1.0f;
        glm::mat4 view_projection{1.0f};
        glm::mat4 view{1.0f};
        glm::mat4 projection{1.0f};
        glm::vec3 camera_position{0.0f};
        glm::vec3 camera_backward{0.0f, 0.0f, 1.0f};
        bool equirectangular = false;
        // The projection spans the whole viewport; the panel range only clips.
        bool full_viewport_projection = false;
        // Parallel projection: every surface sees the viewer along camera_backward.
        bool orthographic = false;
    };

    struct ViewportMeshPassDesc {
        glm::mat4 view_projection{1.0f};
        glm::vec3 camera_position{0.0f};
        glm::vec3 camera_backward{0.0f, 0.0f, 1.0f};
        // Parallel projection: every surface sees the viewer along camera_backward.
        bool orthographic = false;
        bool depth_view = false;
        float depth_view_min = 0.0f;
        float depth_view_max = 1.0f;
        bool depth_grayscale = false;
        std::vector<ViewportMeshDrawItem> items;
        std::vector<ViewportMeshPanel> panels;
        std::size_t frame_slot = 0;
        std::size_t draw_group = 0;
        std::size_t draw_group_count = 1;
    };

    struct ViewportEnvironment {
        bool enabled = false;
        // Shared with settings snapshots and captures; copying pane metadata never copies the path.
        std::shared_ptr<const std::filesystem::path> map_path;
        // Learned SH skybox (in training data world space). When set, it replaces map_path.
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

} // namespace lfs::vis
