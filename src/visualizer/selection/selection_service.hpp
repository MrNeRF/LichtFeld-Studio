/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "geometry/euclidean_transform.hpp"
#include "operation/undo_entry.hpp"
#include "rendering/rendering_types.hpp"
#include <array>
#include <bit>
#include <cstdint>
#include <cuda_runtime.h>
#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace lfs::rendering {
    struct ViewportData;
}

class Viewport;

namespace lfs::vis {

    class SceneManager;
    class RenderingManager;

    // Screen distance from the first vertex within which a click closes a polygon.
    inline constexpr float POLYGON_CLOSE_DISTANCE_PX = 12.0f;
    // Screen hit radii for the vertices and edges of a closed polygon being edited.
    inline constexpr float POLYGON_VERTEX_HIT_RADIUS_PX = 8.0f;
    inline constexpr float POLYGON_EDGE_HIT_RADIUS_PX = 10.0f;

    enum class SelectionMode {
        Replace,
        Add,
        Remove,
        Intersect
    };

    enum class SelectionShape : uint8_t {
        Brush,
        Rectangle,
        Polygon,
        Lasso,
        Rings,
        Box,
        Sphere
    };

    struct SelectionResult {
        bool success = false;
        size_t affected_count = 0;
        std::string error;
    };

    struct SelectionFilterState {
        bool crop_filter = false;
        bool depth_filter = false;
        bool restrict_to_selected_nodes = true;
        bool displayed_rows_only = true;
        bool match_isolation = true;
        // Camera frame for a depth range that follows the camera. The selection service
        // sets it for a command that selects through a dataset camera, so the range is
        // measured from that camera and not from the viewer. Empty: the frame stored in
        // the render settings. A finite depth box always keeps its stored frame.
        std::optional<lfs::geometry::EuclideanTransform> depth_filter_camera = std::nullopt;
    };

    struct SelectionCommitOptions {
        const core::Tensor* base_selection = nullptr;
        bool push_undo = true;
    };

    class LFS_VIS_API SelectionService {
    public:
        struct ViewportInfo {
            float x = 0.0f;
            float y = 0.0f;
            float width = 0.0f;
            float height = 0.0f;
            int render_width = 0;
            int render_height = 0;

            [[nodiscard]] bool valid() const {
                return width > 0.0f && height > 0.0f && render_width > 0 && render_height > 0;
            }
        };

        SelectionService(SceneManager* scene_manager, RenderingManager* rendering_manager);
        ~SelectionService();

        // World point under a viewer pixel: the depth-buffer hit, else the point at
        // the camera's pivot distance. Shared by the selection and crop polygons.
        [[nodiscard]] static std::optional<glm::vec3> resolveViewerWorldPoint(
            const RenderingManager& rendering_manager,
            const Viewport& viewport,
            SplitViewPanelId panel,
            const ViewportInfo& info,
            glm::vec2 screen_point);

        SelectionService(const SelectionService&) = delete;
        SelectionService& operator=(const SelectionService&) = delete;

        // Viewer commands use logical pixels relative to the focused split panel.
        // Dataset-camera commands retain coordinates in the camera image resolution.
        [[nodiscard]] SelectionResult selectBrush(float x, float y, float radius, SelectionMode mode,
                                                  int camera_index = 0);
        [[nodiscard]] SelectionResult selectRect(float x0, float y0, float x1, float y1, SelectionMode mode,
                                                 int camera_index = 0);
        [[nodiscard]] SelectionResult selectPolygon(const std::vector<glm::vec2>& vertices, SelectionMode mode,
                                                    int camera_index = 0);
        [[nodiscard]] SelectionResult selectLasso(const std::vector<glm::vec2>& vertices, SelectionMode mode,
                                                  int camera_index = 0);
        [[nodiscard]] SelectionResult selectRing(float x, float y, SelectionMode mode, int camera_index = 0);
        [[nodiscard]] SelectionResult selectByColorAt(float x, float y, SelectionMode mode,
                                                      SelectionFilterState filters = {},
                                                      int camera_index = -1);
        [[nodiscard]] SelectionResult selectBoxVolume(SelectionMode mode,
                                                      SelectionCommitOptions options = {});
        [[nodiscard]] SelectionResult selectSphereVolume(SelectionMode mode,
                                                         SelectionCommitOptions options = {});
        [[nodiscard]] SelectionResult selectAllFiltered();
        [[nodiscard]] SelectionResult invertFiltered();

        [[nodiscard]] SelectionResult applyMask(const std::vector<uint8_t>& mask, SelectionMode mode);
        [[nodiscard]] SelectionResult applyMask(const core::Tensor& mask, SelectionMode mode);
        [[nodiscard]] SelectionResult previewMask(const core::Tensor& mask, SelectionMode mode);
        void restrictToEffectiveNodeScope(core::Tensor& selection) const;

        void beginStroke();
        [[nodiscard]] core::Tensor* getStrokeSelection();
        void applyCropFilterToStroke();
        [[nodiscard]] SelectionResult finalizeStroke(SelectionMode mode, const std::vector<bool>& node_mask = {});
        void cancelStroke();

        [[nodiscard]] bool isStrokeActive() const { return stroke_active_; }
        [[nodiscard]] size_t getTotalGaussianCount() const;
        [[nodiscard]] bool hasScreenPositions() const;
        [[nodiscard]] std::shared_ptr<core::Tensor> getScreenPositions() const;

        bool beginInteractiveSelection(SelectionShape shape, SelectionMode mode, glm::vec2 start_pos,
                                       float brush_radius, SelectionFilterState filters = {});
        void updateInteractiveSelection(glm::vec2 cursor_pos);
        bool appendInteractivePolygonVertex(glm::vec2 point);
        bool insertInteractivePolygonVertex(glm::vec2 point);
        bool beginInteractivePolygonVertexDrag(glm::vec2 point);
        bool removeInteractivePolygonVertex(glm::vec2 point);
        void endInteractivePolygonVertexDrag();
        bool undoInteractivePolygonVertex();
        [[nodiscard]] SelectionResult finishInteractiveSelection();
        void cancelInteractiveSelection();
        void onPlaybackFrameChanged();
        void refreshInteractivePreview();
        [[nodiscard]] bool isInteractiveSelectionActive() const { return interactive_selection_.active; }
        [[nodiscard]] SelectionShape getInteractiveSelectionShape() const { return interactive_selection_.shape; }
        [[nodiscard]] bool isInteractiveSelectionClosed() const { return interactive_selection_.polygon_closed; }
        [[nodiscard]] bool isInteractivePolygonVertexDragActive() const {
            return interactive_selection_.dragged_polygon_vertex >= 0;
        }
        void updatePassiveRingHoverPreview(glm::vec2 cursor_pos, SelectionMode mode,
                                           SelectionFilterState filters = {});
        void updatePassiveBrushHoverPreview(glm::vec2 cursor_pos, float brush_radius,
                                            SelectionMode mode);
        void suppressPassiveHoverPreview();
        void setInteractiveSelectionMode(SelectionMode mode) { interactive_selection_.mode = mode; }
        void setTestingScreenPositions(std::shared_ptr<core::Tensor> screen_positions);
        void setTestingScreenPositionsForCamera(int camera_index, std::shared_ptr<core::Tensor> screen_positions);
        void setTestingViewport(ViewportInfo viewport);
        void setTestingHoveredGaussianId(std::optional<int> hovered_gaussian_id);
        [[nodiscard]] const core::Tensor* interactivePreviewSelectionForTesting() const;
        [[nodiscard]] size_t interactiveRingSampleCountForTesting() const;
        // Applies completed GPU count readbacks without waiting. The scene
        // manager calls this once per render-state build; selection commands
        // also poll before starting a new commit.
        void pollPendingSelectionCounts() const;
        // MCP and history boundaries use this synchronous variant. The
        // histogram is only 257 integers; the interactive path remains on the
        // non-blocking poll above.
        void completePendingSelectionCounts() const;

    private:
        struct PendingSelectionCounts {
            PendingSelectionCounts();
            ~PendingSelectionCounts();
            PendingSelectionCounts(PendingSelectionCounts&&) noexcept;
            PendingSelectionCounts& operator=(PendingSelectionCounts&&) noexcept;

            std::shared_ptr<core::Tensor> mask;
            std::unique_ptr<op::SceneSnapshot> undo_entry;
            core::Tensor scratch;
            int* host_counts = nullptr;
            cudaEvent_t ready_event = nullptr;
            bool pending = false;
            bool apply_to_scene = true;
            uint64_t sequence = 0;
            core::Scene::SelectionStateMetadata after_metadata;
        };

        bool queueSelectionCounts(const std::shared_ptr<core::Tensor>& mask,
                                  std::unique_ptr<op::SceneSnapshot>& undo_entry,
                                  const core::Scene::SelectionStateMetadata& after_metadata) const;
        void completePendingSelectionCount(PendingSelectionCounts& pending, bool wait) const;
        bool pollPendingPassiveRingCount() const;

        struct ViewerViewportContext {
            SplitViewPanelId panel = SplitViewPanelId::Left;
            ViewportInfo info;
            const Viewport* viewport = nullptr;
            rendering::FrameView frame_view;
            std::optional<core::NodeId> content_node_id;
            bool equirectangular = false;

            [[nodiscard]] bool valid() const {
                return viewport != nullptr && info.valid() &&
                       frame_view.size.x > 0 && frame_view.size.y > 0;
            }
        };

        struct InteractiveSelectionState {
            struct RingQueryContext {
                rendering::FrameView frame;
                std::optional<SplitViewPanelId> panel;
                bool equirectangular = false;
                std::size_t key = 0;
            };
            struct RingStrokeSample {
                glm::vec2 render_position{0.0f};
                float padding = 0.0f;
                std::uint32_t context_index = 0;

                [[nodiscard]] static std::uint32_t canonicalFloatBits(const float value) noexcept {
                    return std::bit_cast<std::uint32_t>(value == 0.0f ? 0.0f : value);
                }

                [[nodiscard]] friend bool operator==(const RingStrokeSample& a,
                                                     const RingStrokeSample& b) noexcept {
                    return a.context_index == b.context_index &&
                           canonicalFloatBits(a.render_position.x) == canonicalFloatBits(b.render_position.x) &&
                           canonicalFloatBits(a.render_position.y) == canonicalFloatBits(b.render_position.y) &&
                           canonicalFloatBits(a.padding) == canonicalFloatBits(b.padding);
                }
            };
            struct RingStrokeSampleHash {
                [[nodiscard]] std::size_t operator()(const RingStrokeSample& sample) const noexcept {
                    const auto mix = [](std::size_t& seed, const std::uint32_t value) noexcept {
                        seed ^= std::hash<std::uint32_t>{}(value) + 0x9e3779b9u +
                                (seed << 6u) + (seed >> 2u);
                    };
                    std::size_t seed = std::hash<std::uint32_t>{}(sample.context_index);
                    mix(seed, RingStrokeSample::canonicalFloatBits(sample.render_position.x));
                    mix(seed, RingStrokeSample::canonicalFloatBits(sample.render_position.y));
                    mix(seed, RingStrokeSample::canonicalFloatBits(sample.padding));
                    return seed;
                }
            };

            bool active = false;
            SelectionShape shape = SelectionShape::Brush;
            SelectionMode mode = SelectionMode::Replace;
            SelectionFilterState filters{};
            float brush_radius = 20.0f;
            glm::vec2 start_pos{0.0f};
            glm::vec2 cursor_pos{0.0f};
            std::optional<ViewerViewportContext> viewport_context;
            std::vector<glm::vec2> points;
            std::vector<glm::vec3> polygon_world_points;
            std::optional<glm::vec3> volume_center_world;
            bool polygon_closed = false;
            int dragged_polygon_vertex = -1;
            bool preview_dirty = false;
            std::optional<std::size_t> preview_view_key;
            core::Tensor working_selection;
            core::Tensor live_delta_selection;
            // Every distinct query sample is retained. Filters or model revisions replay
            // these immutable projection contexts instead of replaying previously picked ids.
            std::vector<RingQueryContext> ring_query_contexts;
            std::vector<RingStrokeSample> ring_samples;
            std::unordered_set<RingStrokeSample, RingStrokeSampleHash> ring_sample_keys;
            std::size_t ring_processed_sample_count = 0;
            bool ring_filters_stale = false;
            // The stroke holds at least one ring the filters accept.
            bool ring_has_hit = false;
            // The resolved filters the accumulated stroke was built with, and the live
            // state of the depth filter they were resolved from.
            std::optional<std::size_t> filter_key;
            bool live_depth_filter_enabled = false;
            std::vector<bool> live_preview_node_mask;
            size_t preview_brush_point_count = 0;
            uint64_t generation = 0;
        };
        struct InteractiveVolumeGeometry {
            glm::vec3 center_world{0.0f};
            float radius = 0.0f;
            glm::mat4 visualizer_transform{1.0f};
            glm::vec3 box_min{0.0f};
            glm::vec3 box_max{0.0f};
            glm::vec3 ellipsoid_radii{0.0f};
        };
        struct ScreenPositionCacheKey {
            bool valid = false;
            std::size_t signature = 0;

            [[nodiscard]] friend bool operator==(const ScreenPositionCacheKey& a,
                                                 const ScreenPositionCacheKey& b) = default;
        };

        [[nodiscard]] SelectionResult commitSelection(const core::Tensor& selection, SelectionMode mode,
                                                      const std::vector<bool>& node_mask,
                                                      const SelectionFilterState& filters,
                                                      const char* undo_name,
                                                      SelectionCommitOptions options = {},
                                                      bool filters_preapplied = false,
                                                      std::optional<SplitViewPanelId> panel = std::nullopt);
        [[nodiscard]] static core::Tensor& resetBoolScratchBuffer(core::Tensor& buffer, size_t size);
        [[nodiscard]] std::optional<ViewerViewportContext> resolveCommandViewerContext(int camera_index) const;
        [[nodiscard]] std::optional<ViewerViewportContext> resolveViewerViewportContext(
            std::optional<glm::vec2> screen_point = std::nullopt,
            std::optional<SplitViewPanelId> panel_override = std::nullopt) const;
        [[nodiscard]] std::optional<ViewportInfo> resolveViewportInfo() const;
        [[nodiscard]] std::shared_ptr<core::Tensor> getScreenPositionsForContext(
            const ViewerViewportContext& context) const;
        [[nodiscard]] std::shared_ptr<core::Tensor> resolveCommandScreenPositions(int camera_index) const;
        [[nodiscard]] std::optional<rendering::FrameView> resolveCommandFrameView(int camera_index) const;
        [[nodiscard]] std::shared_ptr<core::Tensor> renderScreenPositionsForCamera(int camera_index) const;
        [[nodiscard]] std::shared_ptr<core::Tensor> renderScreenPositionsForCurrentViewport() const;
        [[nodiscard]] std::optional<int> resolveCommandHoveredGaussianId(float x, float y, int camera_index,
                                                                         const SelectionFilterState& filters);
        [[nodiscard]] std::optional<int> renderHoveredGaussianIdForViewerContext(
            const ViewerViewportContext& context,
            glm::vec2 cursor_pos,
            const SelectionFilterState& filters) const;
        [[nodiscard]] std::optional<int> renderHoveredGaussianId(
            const rendering::FrameView& frame_view,
            bool equirectangular,
            glm::vec2 cursor_pos,
            const SelectionFilterState& filters) const;
        [[nodiscard]] std::optional<int> pickHoveredGaussianIdFromScreenPositions(
            const core::Tensor& screen_positions,
            glm::vec2 cursor_pos,
            const SelectionFilterState& filters,
            std::optional<SplitViewPanelId> panel = std::nullopt) const;
        [[nodiscard]] std::optional<int> renderHoveredGaussianIdForCamera(float x, float y, int camera_index,
                                                                          const SelectionFilterState& filters);
        [[nodiscard]] std::optional<int> renderHoveredGaussianIdForCurrentViewport(float x, float y,
                                                                                   const SelectionFilterState& filters);
        [[nodiscard]] bool buildSelectionMaskForInteractiveSession(core::Tensor& selection_out,
                                                                   bool include_polygon_cursor = false,
                                                                   int* picked_ring_id_out = nullptr);
        [[nodiscard]] bool buildInteractiveBrushPreviewIncremental();
        [[nodiscard]] bool buildBrushSelection(const std::vector<glm::vec2>& points, float radius,
                                               core::Tensor& selection_out, const ViewerViewportContext* context = nullptr) const;
        [[nodiscard]] bool buildRectangleSelection(glm::vec2 start, glm::vec2 end,
                                                   core::Tensor& selection_out, const ViewerViewportContext* context = nullptr) const;
        [[nodiscard]] bool buildPolygonSelection(const std::vector<glm::vec2>& points,
                                                 core::Tensor& selection_out, const ViewerViewportContext* context = nullptr) const;
        [[nodiscard]] bool buildWorldPolygonSelection(const std::vector<glm::vec3>& world_points,
                                                      core::Tensor& selection_out) const;
        // Exact nearest-ring pick. Every active restriction decides eligibility
        // before the reduction.
        [[nodiscard]] std::optional<bool> buildRingSelectionForContext(const ViewerViewportContext& context,
                                                                       glm::vec2 cursor_pos,
                                                                       const SelectionFilterState& filters,
                                                                       core::Tensor& selection_out,
                                                                       int* picked_ring_id_out = nullptr) const;
        [[nodiscard]] bool buildRingSelection(glm::vec2 cursor_pos, core::Tensor& selection_out,
                                              bool try_exact_ring_pick = true,
                                              bool require_exact_ring_hit = true,
                                              int* picked_ring_id_out = nullptr) const;
        void rememberInteractiveRingSample(glm::vec2 cursor_pos);
        [[nodiscard]] bool evaluateInteractiveRingSamples(std::size_t first_sample,
                                                          std::size_t end_sample,
                                                          core::Tensor& selection_out,
                                                          bool replace_output,
                                                          int* last_picked_ring_id_out);
        [[nodiscard]] bool replayInteractiveRingSamples(core::Tensor& selection_out);
        [[nodiscard]] std::optional<InteractiveVolumeGeometry> buildInteractiveVolumeGeometry() const;
        [[nodiscard]] bool buildVolumeSelection(const InteractiveVolumeGeometry& geometry,
                                                core::Tensor& selection_out) const;
        void publishInteractiveVolumeGeometry(const InteractiveVolumeGeometry& geometry) const;
        [[nodiscard]] std::vector<glm::vec2> getPolygonPreviewPoints() const;
        [[nodiscard]] std::optional<glm::vec2> resolveInteractivePolygonDisplayPoint(size_t index) const;
        [[nodiscard]] int findInteractivePolygonVertexAt(glm::vec2 screen_point) const;
        [[nodiscard]] int findInteractivePolygonEdgeAt(glm::vec2 screen_point) const;
        [[nodiscard]] std::optional<glm::vec3> resolveInteractivePolygonWorldPoint(glm::vec2 screen_point) const;
        [[nodiscard]] std::optional<glm::vec2> projectInteractivePolygonWorldPoint(glm::vec3 world_point) const;
        [[nodiscard]] bool shouldClosePolygonPreview() const;
        // False when an active filter could not be evaluated. The selection may then
        // still hold rows the filter would have removed and must not be committed.
        [[nodiscard]] bool applyFilters(core::Tensor& selection, const SelectionFilterState& filters,
                                        const std::vector<bool>& node_mask,
                                        std::optional<SplitViewPanelId> panel = std::nullopt) const;
        // Returns std::nullopt when eligibility evaluation failed (fail closed),
        // nullptr when no non-depth eligibility mask is required, or the cached mask.
        [[nodiscard]] std::optional<const core::Tensor*> ringEligibilityMask(
            const SelectionFilterState& filters,
            const std::vector<bool>& node_mask,
            std::size_t expected_size,
            std::optional<SplitViewPanelId> panel = std::nullopt) const;
        void applyCropFilter(core::Tensor& selection,
                             const core::Tensor* crop_box_transform = nullptr,
                             const core::Tensor* crop_box_min = nullptr,
                             const core::Tensor* crop_box_max = nullptr,
                             const core::Tensor* ellipsoid_transform = nullptr,
                             const core::Tensor* ellipsoid_radii = nullptr,
                             bool use_scene_filters = true,
                             std::optional<SplitViewPanelId> panel = std::nullopt) const;
        [[nodiscard]] bool applyDepthFilter(core::Tensor& selection, const SelectionFilterState& filters,
                                            std::optional<SplitViewPanelId> panel = std::nullopt) const;
        // Follows depth-filter changes made while a stroke is drawn. True when the
        // resolved filters differ from the ones the accumulated stroke was built with.
        void syncInteractiveFilterState();
        void clearInteractivePreviewState();
        bool allowPassiveHoverPreview(glm::vec2 cursor_pos);
        [[nodiscard]] const std::vector<bool>& effectiveNodeMask(bool restrict_to_selected_nodes) const;
        [[nodiscard]] std::vector<bool> effectiveNodeMaskForPanel(
            bool restrict_to_selected_nodes,
            std::optional<SplitViewPanelId> panel) const;
        [[nodiscard]] SelectionFilterState defaultFilterState() const;
        // Filters of a selection command. A command that selects through a dataset camera
        // measures a camera-following depth range from that camera.
        [[nodiscard]] SelectionFilterState commandFilterState(int camera_index) const;

        SceneManager* scene_manager_;
        RenderingManager* rendering_manager_;

        bool stroke_active_ = false;
        mutable bool effective_node_mask_cache_valid_ = false;
        mutable uint64_t effective_node_mask_render_generation_ = 0;
        mutable uint32_t effective_node_mask_selection_generation_ = 0;
        mutable const core::SplatData* effective_node_mask_model_ = nullptr;
        mutable bool effective_node_mask_restrict_to_selected_ = false;
        mutable std::vector<bool> effective_node_mask_cache_;
        std::optional<glm::vec2> last_passive_hover_position_;
        bool passive_hover_suppressed_ = false;
        core::Tensor stroke_selection_;
        std::shared_ptr<core::Tensor> selection_before_stroke_;
        mutable core::Tensor command_selection_buffer_;
        struct RingEligibilityCache {
            std::uint64_t model_revision = 0;
            std::size_t filter_key = 0;
            std::size_t count = 0;
            const core::SplatData* model = nullptr;
            core::Tensor mask;
        };
        mutable RingEligibilityCache ring_eligibility_cache_;
        core::Tensor locked_groups_device_mask_;
        std::array<uint32_t, 8> locked_groups_host_mask_{};
        bool locked_groups_host_mask_valid_ = false;
        mutable std::array<PendingSelectionCounts, 2> pending_selection_counts_{};
        mutable PendingSelectionCounts pending_passive_ring_count_{};
        mutable uint64_t selection_count_sequence_ = 0;
        std::array<std::shared_ptr<core::Tensor>, 4> selection_output_buffers_;
        size_t selection_output_buffer_index_ = 0;
        uint64_t interactive_selection_generation_ = 0;
        std::shared_ptr<core::Tensor> testing_screen_positions_;
        std::unordered_map<int, std::shared_ptr<core::Tensor>> testing_camera_screen_positions_;
        std::optional<ViewportInfo> testing_viewport_;
        std::optional<int> testing_hovered_gaussian_id_;
        [[nodiscard]] std::size_t interactivePreviewViewKey(const ViewerViewportContext& context) const;
        mutable bool passive_ring_preview_key_valid_ = false;
        mutable std::size_t passive_ring_preview_key_ = 0;
        mutable bool passive_ring_has_hit_ = false;
        mutable std::array<std::shared_ptr<core::Tensor>, 2> viewport_screen_positions_;
        mutable std::array<ScreenPositionCacheKey, 2> viewport_screen_position_keys_{};
        mutable std::vector<float> polygon_vertex_host_buffer_;
        mutable core::Tensor polygon_vertex_device_buffer_;

        InteractiveSelectionState interactive_selection_;
    };

} // namespace lfs::vis
