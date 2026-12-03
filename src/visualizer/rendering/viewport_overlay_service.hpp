/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "render_pass.hpp"
#include <utility>
#include <vector>

namespace lfs::vis {

    class ViewportOverlayService {
    public:
        void setCursorPreview(bool active, float x, float y, float radius, bool add_mode,
                              lfs::core::Tensor* selection_tensor,
                              bool saturation_mode, float saturation_amount,
                              std::optional<SplitViewPanelId> panel,
                              int focused_gaussian_id,
                              bool highlight_splats) {
            cursor_preview_.active = active;
            cursor_preview_.x = x;
            cursor_preview_.y = y;
            cursor_preview_.radius = radius;
            cursor_preview_.add_mode = add_mode;
            cursor_preview_.selection_tensor = selection_tensor;
            cursor_preview_.saturation_mode = saturation_mode;
            cursor_preview_.saturation_amount = saturation_amount;
            cursor_preview_.panel = panel;
            cursor_preview_.focused_gaussian_id = focused_gaussian_id;
            cursor_preview_.highlight_splats = highlight_splats;
        }

        void clearCursorPreview() {
            cursor_preview_.active = false;
            cursor_preview_.x = 0.0f;
            cursor_preview_.y = 0.0f;
            cursor_preview_.radius = 0.0f;
            cursor_preview_.selection_tensor = nullptr;
            cursor_preview_.preview_selection = nullptr;
            cursor_preview_.saturation_mode = false;
            cursor_preview_.saturation_amount = 0.0f;
            cursor_preview_.panel.reset();
            cursor_preview_.focused_gaussian_id = -1;
            hovered_gaussian_id_ = -1;
        }

        [[nodiscard]] bool isCursorPreviewActive() const { return cursor_preview_.active; }

        void setPreviewSelection(lfs::core::Tensor* preview, bool add_mode) {
            cursor_preview_.preview_selection = preview;
            cursor_preview_.add_mode = add_mode;
        }

        void clearPreviewSelection() {
            cursor_preview_.preview_selection = nullptr;
        }

        void clearSelectionPreviews() {
            clearPreviewSelection();
            clearCursorPreview();
            clearRect();
            clearPolygon();
            clearLasso();
        }

        void setSelectionPreviewMode(SelectionPreviewMode mode) {
            cursor_preview_.selection_mode = mode;
        }

        [[nodiscard]] SelectionPreviewMode selectionPreviewMode() const {
            return cursor_preview_.selection_mode;
        }

        [[nodiscard]] const CursorPreviewState& cursorPreview() const { return cursor_preview_; }

        void setRect(float x0, float y0, float x1, float y1, bool add_mode,
                     std::optional<SplitViewPanelId> panel, bool track_cursor) {
            rect_.active = true;
            rect_.x0 = x0;
            rect_.y0 = y0;
            rect_.x1 = x1;
            rect_.y1 = y1;
            rect_.add_mode = add_mode;
            rect_.panel = panel;
            rect_.track_cursor = track_cursor;
        }

        void clearRect() {
            rect_.active = false;
            rect_.panel.reset();
            rect_.track_cursor = false;
        }
        [[nodiscard]] bool isRectPreviewActive() const { return rect_.active; }
        [[nodiscard]] float rectX0() const { return rect_.x0; }
        [[nodiscard]] float rectY0() const { return rect_.y0; }
        [[nodiscard]] float rectX1() const { return rect_.x1; }
        [[nodiscard]] float rectY1() const { return rect_.y1; }
        [[nodiscard]] bool rectAddMode() const { return rect_.add_mode; }
        [[nodiscard]] std::optional<SplitViewPanelId> rectPanel() const { return rect_.panel; }
        [[nodiscard]] bool rectTracksCursor() const { return rect_.track_cursor; }

        void setPolygon(const std::vector<std::pair<float, float>>& points, bool closed, bool add_mode,
                        std::optional<SplitViewPanelId> panel) {
            polygon_.active = true;
            polygon_.points = points;
            polygon_.world_points.clear();
            polygon_.closed = closed;
            polygon_.add_mode = add_mode;
            polygon_.world_space = false;
            polygon_.panel = panel;
        }

        void setPolygonWorldSpace(const std::vector<glm::vec3>& world_points, bool closed, bool add_mode,
                                  std::optional<SplitViewPanelId> panel) {
            polygon_.active = true;
            polygon_.points.clear();
            polygon_.world_points = world_points;
            polygon_.closed = closed;
            polygon_.add_mode = add_mode;
            polygon_.world_space = true;
            polygon_.panel = panel;
        }

        void clearPolygon() {
            polygon_.active = false;
            polygon_.points.clear();
            polygon_.world_points.clear();
            polygon_.closed = false;
            polygon_.world_space = false;
            polygon_.panel.reset();
        }

        [[nodiscard]] bool isPolygonPreviewActive() const { return polygon_.active; }
        [[nodiscard]] const std::vector<std::pair<float, float>>& polygonPoints() const { return polygon_.points; }
        [[nodiscard]] const std::vector<glm::vec3>& polygonWorldPoints() const { return polygon_.world_points; }
        [[nodiscard]] bool polygonClosed() const { return polygon_.closed; }
        [[nodiscard]] bool polygonAddMode() const { return polygon_.add_mode; }
        [[nodiscard]] bool polygonWorldSpace() const { return polygon_.world_space; }
        [[nodiscard]] std::optional<SplitViewPanelId> polygonPanel() const { return polygon_.panel; }

        void setLasso(const std::vector<std::pair<float, float>>& points, bool add_mode,
                      std::optional<SplitViewPanelId> panel, bool track_cursor) {
            lasso_.active = true;
            lasso_.points = points;
            lasso_.add_mode = add_mode;
            lasso_.panel = panel;
            lasso_.track_cursor = track_cursor;
        }

        void clearLasso() {
            lasso_.active = false;
            lasso_.points.clear();
            lasso_.panel.reset();
            lasso_.track_cursor = false;
        }

        [[nodiscard]] bool isLassoPreviewActive() const { return lasso_.active; }
        [[nodiscard]] const std::vector<std::pair<float, float>>& lassoPoints() const { return lasso_.points; }
        [[nodiscard]] bool lassoAddMode() const { return lasso_.add_mode; }
        [[nodiscard]] std::optional<SplitViewPanelId> lassoPanel() const { return lasso_.panel; }
        [[nodiscard]] bool lassoTracksCursor() const { return lasso_.track_cursor; }

        [[nodiscard]] int hoveredGaussianId() const { return hovered_gaussian_id_; }
        void setHoveredGaussianId(int hovered_gaussian_id) { hovered_gaussian_id_ = hovered_gaussian_id; }

        void setCropbox(bool active, const glm::vec3& min, const glm::vec3& max,
                        const glm::mat4& world_transform, bool affects_render = true,
                        int parent_node_index = -1, core::NodeId node_id = core::NULL_NODE) {
            cropbox_active_ = active;
            cropbox_node_id_ = node_id;
            cropbox_affects_render_ = affects_render;
            cropbox_parent_node_index_ = parent_node_index;
            if (active) {
                cropbox_min_ = min;
                cropbox_max_ = max;
                cropbox_transform_ = world_transform;
            }
        }

        void setEllipsoid(bool active, const glm::vec3& radii, const glm::mat4& world_transform,
                          bool affects_render = true, int parent_node_index = -1,
                          core::NodeId node_id = core::NULL_NODE) {
            ellipsoid_active_ = active;
            ellipsoid_node_id_ = node_id;
            ellipsoid_affects_render_ = affects_render;
            ellipsoid_parent_node_index_ = parent_node_index;
            if (active) {
                ellipsoid_radii_ = radii;
                ellipsoid_transform_ = world_transform;
            }
        }

        void setCropPolygon(bool active, const std::vector<glm::vec2>& vertices, const float half_depth,
                            const glm::mat4& world_transform, bool affects_render = true,
                            int parent_node_index = -1, core::NodeId node_id = core::NULL_NODE) {
            crop_polygon_active_ = active;
            crop_polygon_node_id_ = node_id;
            crop_polygon_affects_render_ = affects_render;
            crop_polygon_parent_node_index_ = parent_node_index;
            if (active) {
                crop_polygon_vertices_ = vertices;
                crop_polygon_half_depth_ = half_depth;
                crop_polygon_transform_ = world_transform;
            }
        }

        void setCropPolygonActive(bool active) {
            crop_polygon_active_ = active;
            if (!active) {
                crop_polygon_affects_render_ = true;
                crop_polygon_parent_node_index_ = -1;
                crop_polygon_node_id_ = core::NULL_NODE;
            }
        }

        void setCropPolygonDraft(std::vector<glm::vec3> points, std::optional<glm::vec3> cursor) {
            crop_polygon_draft_ = std::move(points);
            crop_polygon_draft_cursor_ = cursor;
        }

        void setCropboxActive(bool active) {
            cropbox_active_ = active;
            if (!active) {
                cropbox_affects_render_ = true;
                cropbox_parent_node_index_ = -1;
                cropbox_node_id_ = core::NULL_NODE;
            }
        }
        void setEllipsoidActive(bool active) {
            ellipsoid_active_ = active;
            if (!active) {
                ellipsoid_affects_render_ = true;
                ellipsoid_parent_node_index_ = -1;
                ellipsoid_node_id_ = core::NULL_NODE;
            }
        }
        [[nodiscard]] GizmoState makeFrameGizmoState() const {
            return GizmoState{
                .cropbox_active = cropbox_active_,
                .cropbox_min = cropbox_min_,
                .cropbox_max = cropbox_max_,
                .cropbox_transform = cropbox_transform_,
                .cropbox_affects_render = cropbox_affects_render_,
                .cropbox_parent_node_index = cropbox_parent_node_index_,
                .cropbox_node_id = cropbox_node_id_,
                .ellipsoid_active = ellipsoid_active_,
                .ellipsoid_radii = ellipsoid_radii_,
                .ellipsoid_transform = ellipsoid_transform_,
                .ellipsoid_affects_render = ellipsoid_affects_render_,
                .ellipsoid_parent_node_index = ellipsoid_parent_node_index_,
                .ellipsoid_node_id = ellipsoid_node_id_,
                .crop_polygon_active = crop_polygon_active_,
                .crop_polygon_vertices = crop_polygon_active_ ? crop_polygon_vertices_ : std::vector<glm::vec2>{},
                .crop_polygon_half_depth = crop_polygon_half_depth_,
                .crop_polygon_transform = crop_polygon_transform_,
                .crop_polygon_affects_render = crop_polygon_affects_render_,
                .crop_polygon_parent_node_index = crop_polygon_parent_node_index_,
                .crop_polygon_node_id = crop_polygon_node_id_,
                .crop_polygon_draft = crop_polygon_draft_,
                .crop_polygon_draft_cursor = crop_polygon_draft_cursor_,
            };
        }

    private:
        struct RectPreviewState {
            bool active = false;
            float x0 = 0.0f;
            float y0 = 0.0f;
            float x1 = 0.0f;
            float y1 = 0.0f;
            bool add_mode = true;
            std::optional<SplitViewPanelId> panel;
            bool track_cursor = false;
        };

        struct PolygonPreviewState {
            bool active = false;
            std::vector<std::pair<float, float>> points;
            std::vector<glm::vec3> world_points;
            bool closed = false;
            bool add_mode = true;
            bool world_space = false;
            std::optional<SplitViewPanelId> panel;
        };

        struct LassoPreviewState {
            bool active = false;
            std::vector<std::pair<float, float>> points;
            bool add_mode = true;
            std::optional<SplitViewPanelId> panel;
            bool track_cursor = false;
        };

        CursorPreviewState cursor_preview_;
        RectPreviewState rect_;
        PolygonPreviewState polygon_;
        LassoPreviewState lasso_;
        int hovered_gaussian_id_ = -1;

        bool cropbox_active_ = false;
        bool ellipsoid_active_ = false;
        bool cropbox_affects_render_ = true;
        int cropbox_parent_node_index_ = -1;
        core::NodeId cropbox_node_id_ = core::NULL_NODE;
        bool ellipsoid_affects_render_ = true;
        int ellipsoid_parent_node_index_ = -1;
        core::NodeId ellipsoid_node_id_ = core::NULL_NODE;
        glm::vec3 cropbox_min_{0.0f};
        glm::vec3 cropbox_max_{0.0f};
        glm::mat4 cropbox_transform_{1.0f};
        glm::vec3 ellipsoid_radii_{1.0f};
        glm::mat4 ellipsoid_transform_{1.0f};
        bool crop_polygon_active_ = false;
        bool crop_polygon_affects_render_ = true;
        int crop_polygon_parent_node_index_ = -1;
        core::NodeId crop_polygon_node_id_ = core::NULL_NODE;
        std::vector<glm::vec2> crop_polygon_vertices_;
        float crop_polygon_half_depth_ = 1.0f;
        glm::mat4 crop_polygon_transform_{1.0f};
        std::vector<glm::vec3> crop_polygon_draft_;
        std::optional<glm::vec3> crop_polygon_draft_cursor_;
    };

} // namespace lfs::vis
