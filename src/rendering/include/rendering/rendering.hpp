/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "rendering/program_set_handle.hpp"

#include "core/skybox_sh_snapshot.hpp"
#include "core/tensor.hpp"
#include "frame_contract.hpp"
#include "render_constants.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <glm/glm.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace lfs::core {
    class SplatData;
    struct PointCloud;
    class Camera;
    class Tensor;
} // namespace lfs::core

namespace lfs::rendering {

    // Import Tensor into this namespace for convenience
    using lfs::core::Tensor;

    // A mesh layer rasterized ahead of the composite. Defined here rather than beside
    // its GPU producer in lfs::vis so this layer does not have to include a header from
    // the layer above it.
    struct MeshLayer {
        Tensor rgba;       // [4,H,W] float32; alpha is 1 where a mesh was drawn.
        Tensor view_depth; // [H,W] float32; positive linear view depth or +INF.
    };

    // Error handling with std::expected (C++23)
    template <typename T>
    using Result = std::expected<T, std::string>;

    // Public renderer-facing boundary.
    // Keep editor workflow semantics constrained to the explicit renderer
    // request types below and prefer frame_contract.hpp for new abstractions.

    // Public types
    struct ViewportData {
        glm::mat3 rotation;
        glm::vec3 translation;
        glm::ivec2 size;
        float focal_length_mm = DEFAULT_FOCAL_LENGTH_MM;
        bool orthographic = false;
        float ortho_scale = DEFAULT_ORTHO_SCALE;
        float near_plane = DEFAULT_NEAR_PLANE;
        float far_plane = DEFAULT_FAR_PLANE;

        [[nodiscard]] glm::mat4 getViewMatrix() const {
            return makeViewMatrix(rotation, translation);
        }

        [[nodiscard]] glm::mat4 getProjectionMatrix() const {
            return getProjectionMatrix(effectiveNearPlane(orthographic, near_plane),
                                       effectiveFarPlane(far_plane));
        }

        [[nodiscard]] glm::mat4 getProjectionMatrix(const float near_plane,
                                                    const float far_plane = DEFAULT_FAR_PLANE) const {
            const float vfov = focalLengthToVFov(focal_length_mm);
            return createProjectionMatrix(size, vfov, orthographic, ortho_scale, near_plane, far_plane);
        }
    };

    struct BoundingBox {
        glm::vec3 min;
        glm::vec3 max;
        glm::mat4 transform{1.0f};
    };

    struct Ellipsoid {
        glm::vec3 radii{1.0f, 1.0f, 1.0f};
        glm::mat4 transform{1.0f};
    };

    // Extruded polygon: outline in local XY, local z within +-half_depth.
    struct CropPolygon {
        std::vector<glm::vec2> vertices;
        float half_depth = 1.0f;
        glm::mat4 transform{1.0f}; // world -> local
    };

    struct GaussianSceneState {
        const std::vector<glm::mat4>* model_transforms = nullptr;
        std::shared_ptr<lfs::core::Tensor> transform_indices;
        std::vector<bool> node_visibility_mask;
        std::vector<int> node_active_sh_degrees = {}; // Empty uses the model-wide limit (e.g. live training).
    };

    struct GaussianScopedBoxFilter {
        BoundingBox bounds;
        bool inverse = false;
        bool desaturate = false;
        int parent_node_index = -1;
    };

    struct GaussianScopedEllipsoidFilter {
        Ellipsoid bounds;
        bool inverse = false;
        bool desaturate = false;
        int parent_node_index = -1;
    };

    struct GaussianScopedCropPolygonFilter {
        CropPolygon bounds;
        bool inverse = false;
        bool desaturate = false;
        int parent_node_index = -1;
    };

    struct GaussianFilterState {
        std::optional<GaussianScopedBoxFilter> crop_region;
        std::optional<GaussianScopedEllipsoidFilter> ellipsoid_region;
        std::vector<GaussianScopedBoxFilter> crop_regions;
        std::vector<GaussianScopedEllipsoidFilter> ellipsoid_regions;
        std::vector<GaussianScopedCropPolygonFilter> crop_polygon_regions;
        std::optional<BoundingBox> view_volume;
        bool cull_outside_view_volume = false;
    };

    struct GaussianRevealState {
        float progress = 0.0f;
        float softness = 0.1f;
        float center_x = 0.0f;
        float center_z = 0.0f;
        float radius = 1.0f;
        int effect = 2;
        float min_y = 0.0f;
        float max_y = 0.0f;
        bool operator==(const GaussianRevealState&) const = default;
    };

    // Inputs of a custom element effect draw. The renderer's published program
    // set holds the code. An element runs the global binding, then its node's,
    // then the reveal binding while a reveal is set.
    struct GaussianCustomEffectState {
        static constexpr std::uint32_t kNone = 0xffffffffu;
        using Parameters = std::array<glm::vec4, 16>; // parameter slots of one binding
        struct Binding {
            Parameters values{};
            std::uint32_t effect = 0; // the effect of the program set it runs
            bool operator==(const Binding&) const = default;
        };
        struct Object {
            std::uint32_t binding = kNone;
            std::uint32_t id = 0; // dense object id the effect sees
            bool operator==(const Object&) const = default;
        };
        float time = 0.0f;          // timeline seconds
        glm::vec3 bounds_min{0.0f}; // original visible geometry
        glm::vec3 bounds_max{0.0f};
        std::vector<Binding> bindings;
        std::shared_ptr<const std::vector<Binding>> shared_bindings;
        [[nodiscard]] std::span<const Binding> bindingData() const { return shared_bindings ? std::span<const Binding>(*shared_bindings) : std::span<const Binding>(bindings); }
        std::vector<Object> objects; // per scene node slot
        std::uint32_t global_binding = kNone;
        std::uint32_t reveal_binding = kNone;
        float reveal_progress = 1.0f;
        float reveal_softness = 0.0f;
        bool operator==(const GaussianCustomEffectState&) const = default;
    };

    struct GaussianMarkerOverlayState {
        bool show_object_outline = false;
        glm::vec3 outline_color{0.0f, 0.604f, 0.733f};
        float outline_opacity = 1.0f;
        float outline_width = 2.0f;
        float outline_threshold = 0.5f;
        bool outline_holes = true;
        bool show_rings = false;
        float ring_width = 0.002f;
        bool show_center_markers = false;
    };

    struct GaussianTransientMaskOverlayState {
        lfs::core::Tensor* mask = nullptr;
        bool additive = true;
        std::shared_ptr<lfs::core::Tensor> owned_mask{};
    };

    struct GaussianCursorOverlayState {
        bool enabled = false;
        glm::vec2 cursor{0.0f, 0.0f};
        float radius = 0.0f;
        bool saturation_preview = false;
        float saturation_amount = 0.0f;
    };

    struct GaussianEmphasisOverlayState {
        std::shared_ptr<lfs::core::Tensor> mask;
        GaussianTransientMaskOverlayState transient_mask;
        std::vector<bool> emphasized_node_mask;
        bool dim_non_emphasized = false;
        int focused_gaussian_id = -1;
    };

    inline constexpr std::size_t kSelectionGroupColorCount = 256;
    inline constexpr std::size_t kSelectionPreviewColorIndex = kSelectionGroupColorCount;
    inline constexpr std::size_t kSelectionSelectedHoverColorIndex = kSelectionGroupColorCount + 1;
    inline constexpr std::size_t kSelectionColorTableCount = kSelectionGroupColorCount + 2;

    [[nodiscard]] inline std::array<glm::vec4, kSelectionColorTableCount> defaultSelectionColorTable() {
        std::array<glm::vec4, kSelectionColorTableCount> colors{};
        colors[0] = glm::vec4(0.0f, 0.604f, 0.733f, 1.0f);
        constexpr std::array<glm::vec3, 8> palette{{
            {1.0f, 0.3f, 0.3f},
            {0.3f, 1.0f, 0.3f},
            {0.3f, 0.5f, 1.0f},
            {1.0f, 1.0f, 0.3f},
            {1.0f, 0.5f, 0.0f},
            {0.8f, 0.3f, 1.0f},
            {0.3f, 1.0f, 1.0f},
            {1.0f, 0.5f, 0.8f},
        }};
        for (std::size_t group = 1; group < kSelectionGroupColorCount; ++group) {
            colors[group] = glm::vec4(palette[(group - 1) % palette.size()], 1.0f);
        }
        colors[kSelectionPreviewColorIndex] = glm::vec4(0.0f, 0.871f, 0.298f, 1.0f);
        colors[kSelectionSelectedHoverColorIndex] = glm::vec4(1.0f, 0.08f, 0.08f, 1.0f);
        return colors;
    }

    struct GaussianOverlayState {
        GaussianMarkerOverlayState markers;
        GaussianCursorOverlayState cursor;
        GaussianEmphasisOverlayState emphasis;
        // Host-side non-empty committed selection for this frame snapshot.
        // Independent of emphasis.mask pointer validity so an empty/stale mask
        // tensor cannot keep the slow overlay raster path pinned.
        bool has_selection = false;
        std::array<glm::vec4, kSelectionColorTableCount> selection_colors = defaultSelectionColorTable();
    };

    struct GaussianLodGpuTraversalState {
        bool enabled = false;
        size_t output_capacity = 0;
        size_t node_count = 0;
        float pixel_scale_limit = 0.0f;
        float object_scale = 1.0f;
        float behind_camera_penalty = 0.2f;
        float cone_foveation = 0.4f;
        float cone_inner_degrees = 90.0f;
        float cone_outer_degrees = 120.0f;
        float outside_view_foveation = 0.05f;
        float viewport_half_tan_x = 0.0f;
        float viewport_half_tan_y = 0.0f;
        float ortho_half_width = 0.0f;
        float ortho_half_height = 0.0f;
        glm::vec3 view_origin{0.0f};
        glm::vec3 view_forward{0.0f, 0.0f, -1.0f};
        glm::mat4 object_to_view{1.0f};
        bool viewport_foveation = true;
        bool orthographic = false;
    };

    struct ViewportRenderRequest {
        FrameView frame_view;
        // Offline pixels use stable model-id depth ties and alpha blending.
        // Live views leave this false, retaining the fast HiGS path.
        bool deterministic_export = false;
        // Display color: tone IDs match none, linear, filmic, hejl, aces, aces2, neutral.
        float color_exposure = 1.0f;
        int color_tonemapping = 0;
        int splat_render_profile = 0; // 0: Studio, 1: standard portal
        GaussianTransparencyMode transparency_mode = GaussianTransparencyMode::AlphaBlend;
        int stochastic_max_frames = DEFAULT_STOCHASTIC_REFINEMENT_FRAMES;

        float scaling_modifier = 1.0f;
        bool antialiasing = false;
        bool mip_filter = false;
        int sh_degree = 3;
        GaussianRasterBackend raster_backend = GaussianRasterBackend::ThreeDgs;
        bool gut = false;
        bool equirectangular = false;
        GaussianSceneState scene;
        GaussianFilterState filters;
        std::optional<GaussianRevealState> reveal;
        std::optional<GaussianCustomEffectState> custom_effect;
        GaussianOverlayState overlay;
        bool transparent_background = false;
        bool depth_view = false;
        bool normal_view = false;
        // Occlusion consumers need per-pixel depth, not HiGS batch-leading depth.
        bool require_exact_depth = false;
        // Write negative alpha-weighted depth on semi-transparent (<50% opacity) splat
        // fringes for perspective optical effects (DOF/haze) without affecting picking/occlusion.
        bool fringe_depth_fallback = false;
        // Optional row-major bitset of 4x4 pixel regions (rounded up at edges).
        // Empty requests exact depth everywhere.
        std::vector<uint32_t> exact_depth_sample_mask{};
        float depth_view_min = DEFAULT_DEPTH_VIEW_MIN;
        float depth_view_max = DEFAULT_DEPTH_VIEW_MAX;
        DepthVisualizationMode depth_visualization_mode = DepthVisualizationMode::Palette;

        // LOD index indirection (optional)
        const uint32_t* lod_indices = nullptr;
        const uint32_t* lod_logical_indices = nullptr;
        const uint32_t* lod_levels = nullptr;
        const float* lod_weights = nullptr;
        size_t lod_count = 0;
        uint64_t lod_selection_hash = 0;
        uint64_t lod_generation = 0;
        const uint32_t* lod_touched_chunks = nullptr;
        size_t lod_touched_chunk_count = 0;
        GaussianLodGpuTraversalState lod_gpu_traversal = {};
        bool lod_debug_mode = false;
    };

    struct PointCloudSceneState {
        const std::vector<glm::mat4>* model_transforms = nullptr;
        std::shared_ptr<lfs::core::Tensor> transform_indices;
        std::vector<bool> node_visibility_mask;
        const std::vector<std::pair<size_t, size_t>>* dirty_ranges = nullptr;
        std::uint64_t data_revision = 0;
        std::uint64_t positions_revision = 0;
        bool prefer_linear_streaming = false;
        bool force_full_upload = false;
    };

    struct PointCloudFilterState {
        std::optional<BoundingBox> crop_box;
        std::optional<Ellipsoid> crop_ellipsoid;
        std::optional<CropPolygon> crop_polygon;
        bool crop_inverse = false;
        bool crop_desaturate = false;
        // Camera-relative depth filter, independent of the crop volumes so both compose.
        // transform maps world to the box, as in GaussianFilterState. Points outside are
        // dimmed, or dropped when cull_outside_view_volume is set.
        std::optional<BoundingBox> view_volume;
        bool cull_outside_view_volume = false;
    };

    struct PointCloudRenderState {
        float scaling_modifier = 1.0f;
        float voxel_size = 0.01f;
        bool equirectangular = false;
    };

    struct PointCloudOverlayState {
        std::shared_ptr<lfs::core::Tensor> selection_mask;
        GaussianTransientMaskOverlayState transient_mask;
        std::array<glm::vec4, kSelectionColorTableCount> selection_colors = defaultSelectionColorTable();
    };

    struct PointCloudRenderRequest {
        FrameView frame_view;
        PointCloudRenderState render;
        PointCloudSceneState scene;
        PointCloudFilterState filters;
        PointCloudOverlayState overlay;
        bool transparent_background = false;
    };

    struct FramePanelMetadata {
        std::shared_ptr<lfs::core::Tensor> depth;
        float start_position = 0.0f;
        float end_position = 1.0f;
        ArtifactPixelGeometry pixel_geometry;
        float near_plane = DEFAULT_NEAR_PLANE;
        float far_plane = DEFAULT_FAR_PLANE;
        bool orthographic = false;
        bool depth_is_ndc = false;
        bool exact_depth = false;

        [[nodiscard]] bool valid() const {
            return end_position > start_position;
        }
    };

    struct FrameMetadata {
        std::array<FramePanelMetadata, 2> depth_panels{};
        size_t depth_panel_count = 0;
        bool valid = false;
        // Depth conversion parameters (needed for proper depth buffer writing)
        bool depth_is_ndc = false; // True if depth is already normalized device depth (0-1).
        // Presentation orientation for the screen quad.
        bool flip_y = false;
        float near_plane = DEFAULT_NEAR_PLANE;
        float far_plane = DEFAULT_FAR_PLANE;
        bool orthographic = false;

        [[nodiscard]] const std::shared_ptr<lfs::core::Tensor>& primaryDepth() const {
            return depth_panels[0].depth;
        }
    };

    struct PointCloudImageResult {
        std::shared_ptr<lfs::core::Tensor> image;
        FrameMetadata metadata;
    };

    // Split view support
    enum class PanelContentType {
        Model3D,     // Regular 3D model rendering
        Image2D,     // GT image display
        CachedRender // Previously rendered frame
    };

    struct SplitViewGaussianPanelRenderState {
        FrameView frame_view;
        float scaling_modifier = 1.0f;
        bool antialiasing = false;
        bool mip_filter = false;
        int sh_degree = 3;
        GaussianRasterBackend raster_backend = GaussianRasterBackend::ThreeDgs;
        bool gut = false;
        bool equirectangular = false;
        GaussianSceneState scene;
        GaussianFilterState filters;
        GaussianOverlayState overlay;
    };

    struct SplitViewPointCloudPanelRenderState {
        FrameView frame_view;
        PointCloudRenderState render;
        PointCloudSceneState scene;
        PointCloudFilterState filters;
        PointCloudOverlayState overlay;
    };

    struct SplitViewPanelContent {
        PanelContentType type = PanelContentType::Model3D;
        const lfs::core::SplatData* model = nullptr;
        const lfs::core::PointCloud* point_cloud = nullptr;
        glm::mat4 model_transform{1.0f};
        std::optional<SplitViewGaussianPanelRenderState> gaussian_render;
        std::optional<SplitViewPointCloudPanelRenderState> point_cloud_render;
        uint64_t image_handle = 0;
    };

    struct SplitViewPanelPresentation {
        float start_position = 0.0f;
        float end_position = 1.0f;
        glm::vec2 texcoord_scale{1.0f, 1.0f};
        std::optional<bool> flip_y;
        bool normalize_x_to_panel = false;
    };

    struct SplitViewPanel {
        SplitViewPanelContent content;
        SplitViewPanelPresentation presentation;
    };

    struct SplitViewCompositeState {
        glm::ivec2 output_size{0, 0};
        glm::vec3 background_color{0.0f, 0.0f, 0.0f};
    };

    struct SplitViewPresentationState {
        glm::vec4 divider_color{0.29f, 0.33f, 0.42f, 1.0f};
        bool letterbox = false;
        glm::ivec2 content_size{0, 0};
    };

    // Render modes
    enum class RenderMode {
        RGB = 0,
        D = 1,
        ED = 2,
        RGB_D = 3,
        RGB_ED = 4
    };

    struct MeshRenderOptions {
        bool wireframe_overlay = false;
        glm::vec3 wireframe_color{0.2f};
        float wireframe_width = 1.0f;
        glm::vec3 light_dir{0.3f, 1.0f, 0.5f};
        float light_intensity = 0.7f;
        float ambient = 0.4f;
        bool backface_culling = true;
        bool shadow_enabled = false;
        int shadow_map_resolution = 2048;
        bool is_emphasized = false;
        bool dim_non_emphasized = false;
        glm::vec3 background_color{0.0f};
        bool transparent_background = false;
    };

    struct EnvironmentRenderOptions {
        bool enabled = false;
        std::filesystem::path map_path;
        std::shared_ptr<const lfs::core::SkyboxSHSnapshot> skybox_sh;
        glm::mat3 skybox_world_to_data{1.0f, 0.0f, 0.0f,
                                       0.0f, -1.0f, 0.0f,
                                       0.0f, 0.0f, -1.0f};
        float exposure = 0.0f;
        float rotation_degrees = 0.0f;
        bool equirectangular = false;
    };

    struct VideoCompositeFrameRequest {
        ViewportData viewport;
        FrameView frame_view;
        glm::vec3 background_color{0.0f};
        EnvironmentRenderOptions environment;
        const MeshLayer* prerendered_meshes = nullptr;
    };

    struct CameraFrustumPickRequest {
        glm::vec2 mouse_pos{0.0f, 0.0f};
        glm::vec2 viewport_pos{0.0f, 0.0f};
        glm::vec2 viewport_size{0.0f, 0.0f};
        ViewportData viewport;
        float scale = 0.1f;
        glm::mat4 scene_transform{1.0f};
        std::span<const glm::mat4> scene_transforms;
    };

    // Main rendering engine
    class RenderingEngine {
    public:
        static std::unique_ptr<RenderingEngine> create();

        virtual ~RenderingEngine() = default;

        // Lifecycle
        virtual Result<void> initialize() = 0;
        virtual void shutdown() = 0;
        virtual bool isInitialized() const = 0;

        virtual Result<GpuFrame> renderPointCloudGpuFrame(
            const lfs::core::SplatData& splat_data,
            const PointCloudRenderRequest& request) = 0;

        virtual Result<PointCloudImageResult> renderPointCloudImage(
            const lfs::core::SplatData& splat_data,
            const PointCloudRenderRequest& request) = 0;

        virtual Result<PointCloudImageResult> renderPointCloudImage(
            const lfs::core::PointCloud& point_cloud,
            const PointCloudRenderRequest& request) = 0;

        virtual Result<GpuFrame> renderPointCloudGpuFrame(
            const lfs::core::PointCloud& point_cloud,
            const PointCloudRenderRequest& request) = 0;

        virtual Result<GpuFrame> materializeGpuFrame(
            const std::shared_ptr<lfs::core::Tensor>& image,
            const FrameMetadata& metadata,
            const glm::ivec2& viewport_size) = 0;

        virtual Result<std::shared_ptr<lfs::core::Tensor>> readbackGpuFrameColor(
            const GpuFrame& frame) = 0;

        virtual Result<lfs::core::Tensor> renderVideoCompositeFrame(
            const std::optional<GpuFrame>& primary_frame,
            const VideoCompositeFrameRequest& request) = 0;

        // Camera frustum picking
        virtual Result<int> pickCameraFrustum(
            const std::vector<std::shared_ptr<const lfs::core::Camera>>& cameras,
            const CameraFrustumPickRequest& request) = 0;

        virtual class ScreenOverlayRenderer* getScreenOverlayRenderer() = 0;
    };

} // namespace lfs::rendering
