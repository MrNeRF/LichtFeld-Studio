/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/tensor.hpp"
#include "rendering/rendering.hpp"
#include "window/vulkan_context.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <glm/glm.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

namespace lfs::vis {

    // Vulkan-native point cloud rasterizer. Renders points as disk-splats via a
    // graphics pipeline with hardware depth test (equivalent to the CUDA
    // atomicMin path), then exposes the color + depth VkImages so the rendering
    // manager can route them through the same external-image plumbing as
    // VkSplat (no CUDA tensor staging on the display path).
    class LFS_VIS_API PointCloudVulkanRenderer {
    public:
        struct RenderResult {
            VkImage image = VK_NULL_HANDLE;
            VkImageView image_view = VK_NULL_HANDLE;
            VkImageLayout image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            std::uint64_t generation = 0;
            VkImage depth_image = VK_NULL_HANDLE;
            VkImageView depth_image_view = VK_NULL_HANDLE;
            VkImageLayout depth_image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            std::uint64_t depth_generation = 0;
            glm::ivec2 size{0, 0};
            bool flip_y = false;
        };

        struct CropBox {
            glm::mat4 to_local{1.0f};
            glm::vec3 min{0.0f};
            glm::vec3 max{0.0f};
            bool inverse = false;
            bool desaturate = false;
        };

        struct CropEllipsoid {
            glm::mat4 to_local{1.0f};
            glm::vec3 radii{1.0f};
            bool inverse = false;
            bool desaturate = false;
        };

        // Extruded polygon: the outline in local XY over |z| <= half_depth.
        // The vertices must outlive the render call.
        struct CropPolygon {
            glm::mat4 to_local{1.0f};
            std::span<const glm::vec2> vertices;
            float half_depth = 1.0f;
            bool inverse = false;
            bool desaturate = false;
        };

        // Camera-relative depth filter: an oriented box independent of the crop
        // volumes, so both compose. Points outside are dimmed, or dropped when
        // cull_outside is set.
        struct ViewVolume {
            glm::mat4 to_local{1.0f}; // world -> box
            glm::vec3 min{0.0f};
            glm::vec3 max{0.0f};
            bool cull_outside = false;
        };

        struct RenderRequest {
            // Positions/colors are float [N, 3] tensors. Either CUDA or CPU; we
            // copy to Vulkan device-local on first use and cache by pointer plus
            // caller-provided content revisions for in-place tensor mutations.
            const lfs::core::Tensor* positions = nullptr;
            const lfs::core::Tensor* colors = nullptr;
            std::uint64_t positions_revision = 0;
            std::uint64_t colors_revision = 0;
            const std::vector<std::pair<std::size_t, std::size_t>>* dirty_ranges = nullptr;
            bool prefer_linear_streaming = false;
            bool force_full_upload = false;

            // Optional model_transforms[K, 16] + per-point transform_indices[N];
            // empty/null disables the transform path.
            const std::vector<glm::mat4>* model_transforms = nullptr;
            const lfs::core::Tensor* transform_indices = nullptr;

            // Optional per-transform visibility (size matches model_transforms).
            const std::vector<bool>* node_visibility_mask = nullptr;

            // Optional per-point soft-delete mask. Nonzero entries are hidden.
            const lfs::core::Tensor* deleted_mask = nullptr;
            std::uint64_t deleted_mask_revision = 0;

            // Optional selection overlays. Masks are per-point UInt8/Bool tensors
            // where 0 means unselected and nonzero means selection group/preview.
            const lfs::core::Tensor* selection_mask = nullptr;
            const lfs::core::Tensor* preview_selection_mask = nullptr;
            const std::array<glm::vec4, lfs::rendering::kSelectionColorTableCount>* selection_colors = nullptr;
            bool preview_selection_additive = true;
            std::uint64_t selection_revision = 0;
            std::uint64_t preview_selection_revision = 0;

            // Optional crop. When set, points outside the active crop volume are
            // dropped (default) or rendered desaturated.
            std::optional<CropBox> crop;
            std::optional<CropEllipsoid> crop_ellipsoid;
            std::optional<CropPolygon> crop_polygon;

            // Optional depth filter, applied after the model transforms and on
            // top of any crop. Disabled when empty.
            std::optional<ViewVolume> view_volume;

            glm::mat4 view{1.0f};
            glm::mat4 view_projection{1.0f};
            glm::ivec2 size{0, 0};
            lfs::rendering::ArtifactPixelGeometry pixel_geometry;
            glm::vec3 background_color{0.0f};
            bool transparent_background = false;
            bool orthographic = false;
            bool equirectangular = false;
            float ortho_scale = 1.0f; // pixels per world unit
            float focal_y = 1.0f;
            float voxel_size = 0.01f;
            float scaling_modifier = 1.0f;
            bool depth_view = false;
            float depth_view_min = lfs::rendering::DEFAULT_DEPTH_VIEW_MIN;
            float depth_view_max = lfs::rendering::DEFAULT_DEPTH_VIEW_MAX;
            lfs::rendering::DepthVisualizationMode depth_visualization_mode =
                lfs::rendering::DepthVisualizationMode::Palette;
            // Disables screen-space LOD subsampling (keeps frustum/visibility culling).
            bool disable_lod = false;
        };

        enum class OutputSlot : std::size_t {
            Main = 0,
            SplitLeft = 1,
            SplitRight = 2,
        };

        struct DepthSampleRequest {
            glm::ivec2 pixel;
            glm::ivec2 source_size;
            OutputSlot output_slot;
            bool nonblocking;

            DepthSampleRequest(glm::ivec2 pixel_arg,
                               glm::ivec2 source_size_arg,
                               OutputSlot output_slot_arg = OutputSlot::Main,
                               bool nonblocking_arg = false)
                : pixel(pixel_arg),
                  source_size(source_size_arg),
                  output_slot(output_slot_arg),
                  nonblocking(nonblocking_arg) {}
        };

        PointCloudVulkanRenderer();
        ~PointCloudVulkanRenderer();

        PointCloudVulkanRenderer(const PointCloudVulkanRenderer&) = delete;
        PointCloudVulkanRenderer& operator=(const PointCloudVulkanRenderer&) = delete;

        [[nodiscard]] bool hasCachedGeometry() const;

        [[nodiscard]] std::expected<RenderResult, std::string> render(
            VulkanContext& context,
            const RenderRequest& request,
            OutputSlot output_slot = OutputSlot::Main);
        // Pure-Vulkan re-render using the already uploaded point buffers.
        // Never touches CUDA tensors or streams, so it stays non-blocking while
        // a worker holds CUDA driver or training locks.
        [[nodiscard]] lfs::Result<RenderResult> renderCached(
            VulkanContext& context,
            const RenderRequest& request,
            OutputSlot output_slot = OutputSlot::Main);
        // uint8_rgba copies the attachment. The default stays the float RGB readback.
        [[nodiscard]] std::expected<std::shared_ptr<lfs::core::Tensor>, std::string> readOutputImage(
            VulkanContext& context,
            OutputSlot output_slot = OutputSlot::Main,
            bool uint8_rgba = false);

        [[nodiscard]] lfs::Result<lfs::rendering::DepthSample> sampleDepthAtPixel(
            VulkanContext& context, const DepthSampleRequest& request);
        [[nodiscard]] bool takeRefinementRequest();

        void reset();

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace lfs::vis
