/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "py_selection.hpp"
#include "core/cuda/selection_ops.hpp"
#include "core/tensor.hpp"
#include "geometry/euclidean_transform.hpp"
#include "py_tensor.hpp"
#include "python/python_runtime.hpp"
#include "rendering/selection_ops.hpp"
#include "visualizer/gui/gui_manager.hpp"
#include "visualizer/internal/viewport.hpp"
#include "visualizer/ipc/view_context.hpp"
#include "visualizer/operation/undo_entry.hpp"
#include "visualizer/operation/undo_history.hpp"
#include "visualizer/rendering/rendering_manager.hpp"
#include "visualizer/scene/scene_manager.hpp"
#include "visualizer/selection/selection_service.hpp"
#include "visualizer/tools/selection_tool.hpp"
#include "visualizer_impl.hpp"

#include <algorithm>
#include <cmath>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace lfs::python {

    namespace {
        bool has_non_identity_transform(const std::vector<glm::mat4>& transforms) {
            for (const auto& transform : transforms) {
                for (int column = 0; column < 4; ++column) {
                    for (int row = 0; row < 4; ++row) {
                        const float expected = column == row ? 1.0f : 0.0f;
                        if (transform[column][row] != expected)
                            return true;
                    }
                }
            }
            return false;
        }

        struct SelectionTransformContext {
            std::shared_ptr<core::Tensor> indices;
            std::vector<glm::mat4> transforms;

            [[nodiscard]] const core::Tensor* indices_ptr() const {
                return indices ? indices.get() : nullptr;
            }

            [[nodiscard]] const std::vector<glm::mat4>* transforms_ptr() const {
                return indices ? &transforms : nullptr;
            }
        };

        SelectionTransformContext selection_transform_context(core::Scene& scene, const size_t model_size) {
            SelectionTransformContext context;
            context.transforms = scene.getVisibleNodeTransforms();
            if (!has_non_identity_transform(context.transforms))
                return context;

            // Keep the original local-space path available while scene caches
            // are rebuilding or the combined model is changing size.
            auto indices = scene.getTransformIndices();
            if (indices && indices->is_valid() && indices->numel() == model_size) {
                context.indices = std::move(indices);
            }
            return context;
        }

        vis::RenderingManager* get_rm() { return get_rendering_manager(); }

        vis::SceneManager* get_sm() { return get_scene_manager(); }

        vis::SelectionService* get_ss() { return get_selection_service(); }

        auto* get_selection_tool() {
            auto* const gm = get_gui_manager();
            auto* const viewer = gm ? gm->getViewer() : nullptr;
            return viewer ? viewer->getSelectionTool() : nullptr;
        }

        template <typename Mutator>
        void apply_selection_state_with_undo(vis::SceneManager& scene_manager,
                                             const std::string& undo_label,
                                             Mutator&& mutator) {
            auto snapshot = std::make_unique<vis::op::SceneSnapshot>(scene_manager, undo_label);
            snapshot->captureSelection();
            mutator(scene_manager.getScene());
            snapshot->captureAfter();
            vis::op::pushSceneSnapshotIfChanged(std::move(snapshot));
        }

        // Depth filter of a session without an active selection tool. Uses the owner
        // panel's actual camera/layout and the same centralized volume derivation as SelectionTool.
        void configure_depth_filter(vis::RenderSettings& settings, const bool enabled,
                                    const float depth_near, const float depth_far,
                                    const std::optional<float> frustum_half_width,
                                    const vis::SplitViewPanelId filter_panel = vis::SplitViewPanelId::Left) {
            float aspect = 1.0f;
            float panel_width_fraction = 1.0f;
            glm::vec2 panel_size{0.0f, 0.0f};
            bool orthographic = settings.orthographic;
            bool equirectangular = settings.equirectangular;
            float effective_ortho_scale = settings.ortho_scale;
            float home_distance = vis::kDefaultDepthFilterHomeDistance;
            std::optional<glm::mat3> owner_rotation;
            std::optional<glm::vec3> owner_translation;

            if (const auto* const rm = get_rm()) {
                if (auto* const gm = get_gui_manager(); gm && gm->getViewer()) {
                    const auto vp_pos = gm->getViewportPos();
                    const auto vp_size = gm->getViewportSize();
                    panel_size = {vp_size.x, vp_size.y};
                    const auto& primary_viewport = gm->getViewer()->getViewport();
                    effective_ortho_scale = primary_viewport.effectiveOrthoScale(settings.ortho_scale);
                    home_distance = glm::length(primary_viewport.camera.home_pivot - primary_viewport.camera.home_t);
                    std::tie(aspect, panel_width_fraction) = rm->resolveDepthFilterBoxLayout(
                        primary_viewport, {vp_pos.x, vp_pos.y}, {vp_size.x, vp_size.y}, filter_panel);
                    if (const auto panel_info = rm->resolveViewerPanel(
                            primary_viewport, {vp_pos.x, vp_pos.y}, {vp_size.x, vp_size.y},
                            std::nullopt, filter_panel)) {
                        panel_size = {panel_info->width, panel_info->height};
                        equirectangular = panel_info->equirectangular;
                        if (panel_info->viewport) {
                            effective_ortho_scale = panel_info->viewport->effectiveOrthoScale(settings.ortho_scale);
                            home_distance = glm::length(
                                panel_info->viewport->camera.home_pivot - panel_info->viewport->camera.home_t);
                        }
                        if (const auto& frame = panel_info->sampling_frame; frame) {
                            orthographic = frame->orthographic;
                            owner_rotation = frame->rotation;
                            owner_translation = frame->translation;
                        } else if (panel_info->viewport) {
                            owner_rotation = panel_info->viewport->getRotationMatrix();
                            owner_translation = panel_info->viewport->getTranslation();
                        }
                    }
                }
            }
            if (!owner_rotation) {
                const auto panel_view = vis::get_view_info_for_panel(filter_panel);
                const auto view_info = panel_view ? panel_view : vis::get_current_view_info();
                if (view_info) {
                    if (vis::splitViewUsesIndependentPanels(settings.split_view_mode)) {
                        const float split_pos = std::clamp(settings.split_position, 0.0f, 1.0f);
                        panel_width_fraction =
                            filter_panel == vis::SplitViewPanelId::Right ? (1.0f - split_pos) : split_pos;
                    }
                    if (view_info->height > 0 && view_info->width > 0) {
                        panel_size = {static_cast<float>(view_info->width),
                                      static_cast<float>(view_info->height)};
                        const float full_width =
                            panel_width_fraction > 1e-4f
                                ? static_cast<float>(view_info->width) / panel_width_fraction
                                : static_cast<float>(view_info->width);
                        aspect = std::max(full_width / static_cast<float>(view_info->height), 0.1f);
                    }
                    glm::mat3 rotation(1.0f);
                    for (int row = 0; row < 3; ++row) {
                        for (int col = 0; col < 3; ++col) {
                            rotation[col][row] = view_info->rotation[row * 3 + col];
                        }
                    }
                    owner_rotation = rotation;
                    owner_translation = glm::vec3(view_info->translation[0],
                                                  view_info->translation[1],
                                                  view_info->translation[2]);
                }
            }

            const auto volume = frustum_half_width.has_value()
                                    ? vis::makeDepthFilterVolume(depth_near, depth_far, orthographic,
                                                                 *frustum_half_width, aspect, panel_width_fraction)
                                    : vis::makeAutoDepthFilterVolume(depth_near, depth_far, orthographic,
                                                                     equirectangular, panel_size, aspect,
                                                                     effective_ortho_scale, home_distance);

            settings.depth_filter_enabled = enabled;
            settings.depth_filter_panel = filter_panel;
            settings.depth_filter_min = volume.box_min;
            settings.depth_filter_max = volume.box_max;

            if (!enabled) {
                return;
            }

            if (owner_rotation && owner_translation) {
                settings.depth_filter_transform = lfs::geometry::EuclideanTransform(
                    glm::quat_cast(*owner_rotation), *owner_translation);
            }
        }

        // Actual positive finite half-width of a depth box (including macro
        // automatic boxes narrower than 0.05), or 0 for a full-viewport slab.
        float actual_finite_depth_filter_half_width(const vis::RenderSettings& settings) {
            if (vis::depthFilterSpansViewport(settings.depth_filter_min, settings.depth_filter_max)) {
                return 0.0f;
            }
            const float half_width = settings.depth_filter_max.x;
            return (std::isfinite(half_width) && half_width > 0.0f) ? half_width : 0.0f;
        }

        // Half width of a finite depth box, 0 for a range across the whole viewport.
        float depth_filter_half_width(const vis::RenderSettings& settings) {
            return vis::depthFilterSpansViewport(settings.depth_filter_min, settings.depth_filter_max)
                       ? 0.0f
                       : vis::sanitizeDepthFilterHalfWidth(settings.depth_filter_max.x);
        }

        void apply_python_depth_filter_panel_range(const bool enabled,
                                                   const float depth_near,
                                                   const float depth_far) {
            auto* const tool = get_selection_tool();
            if (tool) {
                tool->setDepthFilterPanelRange(enabled, depth_near, depth_far);
            }
            if (!tool || !tool->isEnabled()) {
                if (auto* const rm = get_rm()) {
                    auto settings = rm->getSettings();
                    const std::optional<float> width =
                        tool ? (tool->usesAutoDepthBox()
                                    ? std::nullopt
                                    : std::optional<float>(tool->getDepthFrustumHalfWidth()))
                             : (vis::depthFilterSpansViewport(settings.depth_filter_min, settings.depth_filter_max)
                                    ? std::nullopt
                                    : std::optional<float>(depth_filter_half_width(settings)));
                    configure_depth_filter(
                        settings, enabled, depth_near, depth_far, width,
                        tool ? tool->getFilterPanel() : settings.depth_filter_panel);
                    rm->updateSettings(settings);
                    rm->markDirty(vis::DirtyFlag::SELECTION, vis::FrameReason::Selection);
                }
            }
            lfs::python::markProjectSessionChapterCommitted("VIEW");
        }

        void apply_python_depth_filter(const bool enabled, const float depth_near,
                                       const float depth_far, const float frustum_half_width) {
            auto* const tool = get_selection_tool();
            if (tool) {
                tool->setDepthFilterRange(enabled, depth_near, depth_far, frustum_half_width);
            }
            // When the selection tool is inactive, setDepthFilterRange stores the tool
            // preference without pushing RenderSettings. Sync RenderSettings here so
            // Python getters and selection commands observe the active filter state.
            if (!tool || !tool->isEnabled()) {
                if (auto* const rm = get_rm()) {
                    auto settings = rm->getSettings();
                    configure_depth_filter(
                        settings, enabled, depth_near, depth_far, std::optional<float>(frustum_half_width),
                        tool ? tool->getFilterPanel() : settings.depth_filter_panel);
                    rm->updateSettings(settings);
                    rm->markDirty(vis::DirtyFlag::SELECTION, vis::FrameReason::Selection);
                }
            }
            lfs::python::markProjectSessionChapterCommitted("VIEW");
        }

        std::tuple<bool, float, float, float> read_python_depth_filter_range() {
            const auto* const tool = get_selection_tool();
            if (tool && tool->isEnabled()) {
                float half_width = tool->getDepthFrustumHalfWidth();
                if (tool->usesAutoDepthBox()) {
                    if (auto* const rm = get_rm()) {
                        half_width = actual_finite_depth_filter_half_width(rm->getSettings());
                    }
                }
                return {tool->isDepthFilterEnabled(),
                        tool->getDepthNear(),
                        tool->getDepthFar(),
                        half_width};
            }
            if (auto* const rm = get_rm()) {
                const auto settings = rm->getSettings();
                const auto range = vis::depthFilterRangeOfBox(settings.depth_filter_min, settings.depth_filter_max);
                return {settings.depth_filter_enabled,
                        range.depth_near,
                        range.depth_far,
                        actual_finite_depth_filter_half_width(settings)};
            }
            if (tool) {
                return {tool->isDepthFilterEnabled(),
                        tool->getDepthNear(),
                        tool->getDepthFar(),
                        tool->getDepthFrustumHalfWidth()};
            }
            return {false, 0.0f, vis::kDefaultDepthFilterFar, 0.0f};
        }
    } // namespace

    void register_selection(nb::module_& m) {
        auto sel = m.def_submodule("selection", "Selection primitives for operators");

        // Selection mode enum
        nb::enum_<vis::SelectionMode>(sel, "SelectionMode")
            .value("Replace", vis::SelectionMode::Replace)
            .value("Add", vis::SelectionMode::Add)
            .value("Remove", vis::SelectionMode::Remove)
            .value("Intersect", vis::SelectionMode::Intersect);

        // ─────────────────────────────────────────────────────────────────────
        // STROKE MANAGEMENT
        // ─────────────────────────────────────────────────────────────────────

        sel.def(
            "begin_stroke", []() {
                if (auto* ss = get_ss()) {
                    ss->beginStroke();
                }
            },
            "Begin a new selection stroke (saves undo state)");

        sel.def(
            "get_stroke_selection", []() -> std::optional<PyTensor> {
                auto* ss = get_ss();
                if (!ss)
                    return std::nullopt;
                auto* tensor = ss->getStrokeSelection();
                if (!tensor || !tensor->is_valid())
                    return std::nullopt;
                return PyTensor(*tensor, false);
            },
            "Get the current stroke selection tensor [N] uint8");

        sel.def(
            "commit_stroke", [](vis::SelectionMode mode) -> bool {
                auto* ss = get_ss();
                if (!ss)
                    return false;
                auto result = ss->finalizeStroke(mode);
                return result.success;
            },
            nb::arg("mode"), "Commit stroke to selection with given mode (Replace/Add/Remove)");

        sel.def(
            "cancel_stroke", []() {
                if (auto* ss = get_ss()) {
                    ss->cancelStroke();
                }
            },
            "Cancel current stroke (discard changes)");

        sel.def(
            "is_stroke_active", []() -> bool {
                auto* ss = get_ss();
                return ss && ss->isStrokeActive();
            },
            "Check if a stroke is currently active");

        // ─────────────────────────────────────────────────────────────────────
        // GPU SELECTION KERNELS
        // ─────────────────────────────────────────────────────────────────────

        sel.def(
            "ring_select", [](int index, bool add) {
                auto* ss = get_ss();
                if (!ss || index < 0)
                    return;
                auto* stroke = ss->getStrokeSelection();
                if (!stroke || !stroke->is_valid())
                    return;
                if (static_cast<size_t>(index) >= stroke->numel())
                    return;
                rendering::set_selection_element(stroke->ptr<bool>(), index, add);
            },
            nb::arg("index"), nb::arg("add") = true, "Select/deselect a single gaussian by index (for ring selection mode).");

        // ─────────────────────────────────────────────────────────────────────
        // PREVIEW & VISUAL STATE
        // ─────────────────────────────────────────────────────────────────────

        sel.def(
            "set_preview", [](bool add_mode) {
                auto* rm = get_rm();
                auto* ss = get_ss();
                if (!rm || !ss)
                    return;
                auto* stroke = ss->getStrokeSelection();
                rm->setPreviewSelection(stroke, add_mode);
            },
            nb::arg("add_mode") = true, "Set current stroke as preview selection (green = add, red = remove)");

        sel.def(
            "clear_preview", []() {
                if (auto* rm = get_rm()) {
                    rm->clearPreviewSelection();
                }
            },
            "Clear preview selection overlay");

        sel.def(
            "draw_brush_circle", [](float x, float y, float radius, bool add_mode) {
                auto* rm = get_rm();
                auto* ss = get_ss();
                if (!rm)
                    return;
                core::Tensor* stroke = ss ? ss->getStrokeSelection() : nullptr;
                rm->setCursorPreviewState(true, x, y, radius, add_mode, stroke);
            },
            nb::arg("x"), nb::arg("y"), nb::arg("radius"), nb::arg("add_mode") = true, "Draw brush circle overlay at (x, y)");

        sel.def(
            "clear_brush_state", []() {
                if (auto* rm = get_rm()) {
                    rm->clearCursorPreviewState();
                }
            },
            "Clear brush circle overlay");

        // Rectangle preview
        sel.def(
            "draw_rect_preview", [](float x0, float y0, float x1, float y1, bool add_mode) {
                if (auto* rm = get_rm()) {
                    rm->setRectPreview(x0, y0, x1, y1, add_mode);
                }
            },
            nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"), nb::arg("add_mode") = true, "Draw rectangle selection preview");

        sel.def(
            "clear_rect_preview", []() {
                if (auto* rm = get_rm()) {
                    rm->clearRectPreview();
                }
            },
            "Clear rectangle selection preview");

        // Polygon preview
        sel.def(
            "draw_polygon_preview", [](const std::vector<std::pair<float, float>>& points, bool closed, bool add_mode) {
                if (auto* rm = get_rm()) {
                    rm->setPolygonPreview(points, closed, add_mode);
                }
            },
            nb::arg("points"), nb::arg("closed") = false, nb::arg("add_mode") = true, "Draw polygon selection preview (render-space 2D points)");

        sel.def(
            "clear_polygon_preview", []() {
                if (auto* rm = get_rm()) {
                    rm->clearPolygonPreview();
                }
            },
            "Clear polygon selection preview");

        // Lasso preview
        sel.def(
            "draw_lasso_preview", [](const std::vector<std::pair<float, float>>& points, bool add_mode) {
                if (auto* rm = get_rm()) {
                    rm->setLassoPreview(points, add_mode);
                }
            },
            nb::arg("points"), nb::arg("add_mode") = true, "Draw lasso selection preview");

        sel.def(
            "clear_lasso_preview", []() {
                if (auto* rm = get_rm()) {
                    rm->clearLassoPreview();
                }
            },
            "Clear lasso selection preview");

        // ─────────────────────────────────────────────────────────────────────
        // SCREEN POSITIONS
        // ─────────────────────────────────────────────────────────────────────

        sel.def(
            "has_screen_positions", []() -> bool {
                auto* ss = get_ss();
                return ss && ss->hasScreenPositions();
            },
            "Check if screen positions are available");

        sel.def(
            "get_screen_positions", []() -> std::optional<PyTensor> {
                auto* ss = get_ss();
                if (!ss)
                    return std::nullopt;
                auto positions = ss->getScreenPositions();
                if (!positions || !positions->is_valid())
                    return std::nullopt;
                return PyTensor(*positions, false);
            },
            "Get screen positions tensor [N, 2]");

        // ─────────────────────────────────────────────────────────────────────
        // DEPTH FILTER
        // ─────────────────────────────────────────────────────────────────────

        sel.def(
            "set_depth_filter", [](bool enabled, float depth_far, float frustum_half_width, float depth_near) {
                apply_python_depth_filter(enabled, depth_near, depth_far, frustum_half_width);
            },
            nb::arg("enabled"), nb::arg("depth_far") = 100.0f, nb::arg("frustum_half_width") = 0.0f, nb::arg("depth_near") = 0.0f, "Set the selection depth filter: a depth range along the view axis, across the whole viewport. "
                                                                                                                                   "A positive frustum_half_width limits it to a box of that half width instead.");

        sel.def(
            "set_depth_filter_range", [](bool enabled, float depth_near, float depth_far, float frustum_half_width) {
                apply_python_depth_filter(enabled, depth_near, depth_far, frustum_half_width);
            },
            nb::arg("enabled"), nb::arg("depth_near") = 0.0f, nb::arg("depth_far") = 100.0f, nb::arg("frustum_half_width") = 0.0f, "Set the selection depth filter range (near, far) along the view axis, across the whole viewport. "
                                                                                                                                   "An orthographic view accepts a negative near. A positive frustum_half_width limits the filter "
                                                                                                                                   "to a box of that half width instead.");

        sel.def(
            "set_depth_filter_panel_range", [](bool enabled, float depth_near, float depth_far) {
                apply_python_depth_filter_panel_range(enabled, depth_near, depth_far);
            },
            nb::arg("enabled"), nb::arg("depth_near") = 0.0f, nb::arg("depth_far") = 6.0f, "Update selection depth filter enabled/near/far from the GUI, keeping explicit positive box widths and recovering automatic finite sizing from a 0.0f slab.");

        sel.def(
            "get_depth_filter", []() -> std::tuple<bool, float, float> {
                const auto [enabled, depth_near, depth_far, half_width] = read_python_depth_filter_range();
                (void)depth_near;
                return {enabled, depth_far, half_width};
            },
            "Get depth filter state: (enabled, depth_far, frustum_half_width). "
            "frustum_half_width is 0 for a range across the whole viewport.");

        sel.def(
            "get_depth_filter_range", []() -> std::tuple<bool, float, float, float> {
                return read_python_depth_filter_range();
            },
            "Get selection depth filter state: (enabled, depth_near, depth_far, frustum_half_width). "
            "frustum_half_width is 0 for a range across the whole viewport.");

        sel.def(
            "set_depth_filter_enabled", [](bool enabled) {
                if (auto* const tool = get_selection_tool()) {
                    const bool was_tool_enabled = tool->isDepthFilterEnabled();
                    const auto* const rm = get_rm();
                    const bool was_render_enabled = rm && rm->getSettings().depth_filter_enabled;
                    if (enabled && was_render_enabled && (!tool->isEnabled() || was_tool_enabled)) {
                        return;
                    }
                    if (enabled && !was_tool_enabled) {
                        tool->toggleDepthFilter();
                    } else {
                        tool->setDepthFilterEnabled(enabled);
                    }
                    if (!tool->isEnabled() || was_render_enabled != enabled) {
                        tool->syncDepthFilterToRenderSettings();
                    }
                    lfs::python::markProjectSessionChapterCommitted("VIEW");
                    return;
                }
                const auto [was_enabled, depth_near, depth_far, half_width] = read_python_depth_filter_range();
                (void)was_enabled;
                apply_python_depth_filter(enabled, depth_near, depth_far, half_width);
            },
            nb::arg("enabled"), "Enable or disable the selection depth filter, initializing a sane scene-aware range on first enable.");

        sel.def(
            "get_depth_filter_reference_distance", []() -> float {
                if (const auto* const tool = get_selection_tool()) {
                    return tool->getDepthFilterReferenceDistance();
                }
                if (auto* const gm = get_gui_manager(); gm && gm->getViewer()) {
                    const auto& vp = gm->getViewer()->getViewport();
                    float ref_dist = glm::length(vp.camera.home_pivot - vp.camera.home_t);
                    if (!std::isfinite(ref_dist) || ref_dist <= 1.0e-4f) {
                        ref_dist = glm::length(vp.camera.pivot - vp.camera.t);
                    }
                    if (std::isfinite(ref_dist) && ref_dist > 1.0e-4f) {
                        return std::clamp(ref_dist, 0.02f, 500.0f);
                    }
                }
                return vis::kDefaultDepthFilterHomeDistance;
            },
            "Return the owner viewport's stable scene-scale reference distance for depth filter sliders.");

        sel.def(
            "is_depth_filter_orthographic", []() -> bool {
                if (const auto* const tool = get_selection_tool()) {
                    return tool->isDepthFilterOrthographic();
                }
                const auto* const rm = get_rm();
                if (!rm) {
                    return false;
                }
                const auto settings = rm->getSettings();
                if (auto* const gm = get_gui_manager(); gm && gm->getViewer()) {
                    const auto vp_pos = gm->getViewportPos();
                    const auto vp_size = gm->getViewportSize();
                    if (const auto panel_info = rm->resolveViewerPanel(
                            gm->getViewer()->getViewport(),
                            {vp_pos.x, vp_pos.y}, {vp_size.x, vp_size.y},
                            std::nullopt, settings.depth_filter_panel);
                        panel_info && panel_info->sampling_frame) {
                        return panel_info->sampling_frame->orthographic;
                    }
                }
                return settings.orthographic && !settings.equirectangular;
            },
            "Return whether the selection depth filter's owner panel uses orthographic projection.");

        // ─────────────────────────────────────────────────────────────────────
        // CROP FILTER
        // ─────────────────────────────────────────────────────────────────────

        sel.def(
            "set_crop_filter", [](bool enabled) {
                auto* rm = get_rm();
                if (!rm)
                    return;
                auto settings = rm->getSettings();
                settings.crop_filter_for_selection = enabled;
                rm->updateSettings(settings);
                lfs::python::markProjectSessionChapterCommitted("VIEW");
            },
            nb::arg("enabled"), "Enable/disable crop volume filtering for selection");

        sel.def(
            "apply_crop_filter", []() {
                auto* ss = get_ss();
                if (!ss)
                    return;
                ss->applyCropFilterToStroke();
            },
            "Apply the crop volume filter to the current stroke selection");

        // ─────────────────────────────────────────────────────────────────────
        // VIEWPORT & COORDINATES
        // ─────────────────────────────────────────────────────────────────────

        sel.def(
            "get_viewport_bounds", []() -> std::tuple<float, float, float, float> {
                float x, y, w, h;
                get_viewport_bounds(x, y, w, h);
                return {x, y, w, h};
            },
            "Get viewport bounds (x, y, width, height)");

        sel.def(
            "get_render_scale", []() -> float {
                auto* rm = get_rm();
                return rm ? rm->getSettings().render_scale : 1.0f;
            },
            "Get current render scale factor");

        sel.def(
            "screen_to_render", [](float screen_x, float screen_y) -> std::pair<float, float> {
                auto* rm = get_rm();
                const float scale = rm ? rm->getSettings().render_scale : 1.0f;
                float vx, vy, vw, vh;
                get_viewport_bounds(vx, vy, vw, vh);
                const float local_x = screen_x - vx;
                const float local_y = screen_y - vy;
                return {local_x * scale, local_y * scale};
            },
            nb::arg("screen_x"), nb::arg("screen_y"), "Convert screen coordinates to render coordinates");

        sel.def(
            "get_hovered_gaussian_id", []() -> int {
                auto* rm = get_rm();
                return rm ? rm->getHoveredGaussianId() : -1;
            },
            "Get ID of gaussian under cursor (-1 if none)");

        // PickResult struct
        struct PyPickResult {
            int index;
            float depth;
            std::tuple<float, float, float> world_position;
        };

        nb::class_<PyPickResult>(sel, "PickResult")
            .def_ro("index", &PyPickResult::index, "Gaussian index at current cursor position (-1 if unavailable)")
            .def_ro("depth", &PyPickResult::depth, "Camera-space depth")
            .def_ro("world_position", &PyPickResult::world_position, "Hit point in world coordinates");

        sel.def(
            "pick_at_screen", [](float screen_x, float screen_y) -> std::optional<PyPickResult> {
                auto* rm = get_rm();
                auto* const gm = get_gui_manager();
                auto* const viewer = gm ? gm->getViewer() : nullptr;
                if (!rm || !viewer)
                    return std::nullopt;

                // The split panel under the point has its own camera and, in an
                // orthographic view, its own zoom.
                const auto viewport_pos = gm->getViewportPos();
                const auto viewport_size = gm->getViewportSize();
                const auto panel = rm->resolveViewerPanel(
                    viewer->getViewport(),
                    {viewport_pos.x, viewport_pos.y},
                    {viewport_size.x, viewport_size.y},
                    glm::vec2(screen_x, screen_y));
                if (!panel || !panel->valid())
                    return std::nullopt;
                if (!panel->sampling_frame)
                    return std::nullopt;

                // Depth is published per panel at the render size.
                const float render_x = (screen_x - panel->x) * static_cast<float>(panel->render_width) / panel->width;
                const float render_y = (screen_y - panel->y) * static_cast<float>(panel->render_height) / panel->height;
                // The sample carries its own validity: an orthographic hit at or behind
                // the eye plane has a zero or negative depth and is still a surface.
                const auto depth = rm->sampleDepthAt(
                    {static_cast<int>(render_x), static_cast<int>(render_y)},
                    {panel->render_width, panel->render_height},
                    panel->panel);
                if (!depth.hit())
                    return std::nullopt;

                const glm::vec3 world_pos = panel->sampling_frame->unprojectRasterPixel(
                    {static_cast<float>(static_cast<int>(render_x)),
                     static_cast<float>(static_cast<int>(render_y))},
                    depth.view_depth);
                if (!Viewport::isValidWorldPosition(world_pos))
                    return std::nullopt;

                const int gaussian_id = rm->getHoveredGaussianId();

                return PyPickResult{
                    gaussian_id,
                    depth.view_depth,
                    {world_pos.x, world_pos.y, world_pos.z}};
            },
            nb::arg("screen_x"), nb::arg("screen_y"), "Pick at screen coordinates. Returns PickResult with depth and world_position at the given coords. "
                                                      "Depth is measured along the view axis; in an orthographic view it can be zero or negative. "
                                                      "The index field reflects the gaussian under the current cursor, not the queried coordinates.");

        // ─────────────────────────────────────────────────────────────────────
        // SELECTION GROUPS
        // ─────────────────────────────────────────────────────────────────────

        sel.def(
            "get_active_group", []() -> int {
                auto* sm = get_sm();
                if (!sm)
                    return 0;
                return static_cast<int>(sm->getScene().getActiveSelectionGroup());
            },
            "Get the active selection group ID");

        sel.def(
            "set_active_group", [](int group_id) {
                auto* sm = get_sm();
                if (!sm)
                    return;
                apply_selection_state_with_undo(
                    *sm, "selection_group.set_active",
                    [group_id](core::Scene& scene) { scene.setActiveSelectionGroup(static_cast<uint8_t>(group_id)); });
            },
            nb::arg("group_id"), "Set the active selection group ID");

        sel.def(
            "is_group_locked", [](int group_id) -> bool {
                auto* sm = get_sm();
                if (!sm)
                    return false;
                return sm->getScene().isSelectionGroupLocked(static_cast<uint8_t>(group_id));
            },
            nb::arg("group_id"), "Check if a selection group is locked");

        // ─────────────────────────────────────────────────────────────────────
        // SPATIAL SELECTION OPERATIONS (GPU)
        // ─────────────────────────────────────────────────────────────────────

        sel.def(
            "grow", [](float radius, int iterations) {
                auto* sm = get_sm();
                if (!sm)
                    return;
                auto& scene = sm->getScene();
                auto mask = scene.getSelectionMask();
                if (!mask || !scene.hasSelection())
                    return;
                auto* model = scene.getCombinedModel();
                if (!model)
                    return;
                const auto transform_context = selection_transform_context(scene, model->means().size(0));
                const auto group_id = scene.getActiveSelectionGroup();
                auto current = *mask;
                for (int i = 0; i < iterations; ++i)
                    current = core::cuda::selection_grow(
                        current, model->means(), radius, group_id,
                        transform_context.indices_ptr(), transform_context.transforms_ptr());
                if (auto* selection_service = get_ss())
                    selection_service->restrictToEffectiveNodeScope(current);
                apply_selection_state_with_undo(
                    *sm, "selection.grow",
                    [updated = std::move(current)](core::Scene& target_scene) mutable {
                        target_scene.setSelectionMask(std::make_shared<core::Tensor>(std::move(updated)));
                    });
                if (auto* rm = get_rm())
                    rm->markDirty(vis::DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
            },
            nb::arg("radius"), nb::arg("iterations") = 1, "Grow selection by radius (scene units). Uses spatial hashing, O(N).");

        sel.def(
            "shrink", [](float radius, int iterations) {
                auto* sm = get_sm();
                if (!sm)
                    return;
                auto& scene = sm->getScene();
                auto mask = scene.getSelectionMask();
                if (!mask || !scene.hasSelection())
                    return;
                auto* model = scene.getCombinedModel();
                if (!model)
                    return;
                const auto transform_context = selection_transform_context(scene, model->means().size(0));
                auto current = *mask;
                for (int i = 0; i < iterations; ++i)
                    current = core::cuda::selection_shrink(
                        current, model->means(), radius,
                        transform_context.indices_ptr(), transform_context.transforms_ptr());
                apply_selection_state_with_undo(
                    *sm, "selection.shrink",
                    [updated = std::move(current)](core::Scene& target_scene) mutable {
                        target_scene.setSelectionMask(std::make_shared<core::Tensor>(std::move(updated)));
                    });
                if (auto* rm = get_rm())
                    rm->markDirty(vis::DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
            },
            nb::arg("radius"), nb::arg("iterations") = 1, "Shrink selection by radius (scene units). Uses spatial hashing, O(N).");

        sel.def(
            "by_opacity", [](float min_opacity, float max_opacity) {
                auto* sm = get_sm();
                if (!sm)
                    return;
                auto& scene = sm->getScene();
                auto* model = scene.getCombinedModel();
                if (!model)
                    return;
                const auto group_id = scene.getActiveSelectionGroup();
                auto mask = core::cuda::select_by_opacity(model->opacity_raw(), min_opacity, max_opacity, group_id);
                apply_selection_state_with_undo(
                    *sm, "selection.by_opacity",
                    [updated = std::move(mask)](core::Scene& target_scene) mutable {
                        target_scene.setSelectionMask(std::make_shared<core::Tensor>(std::move(updated)));
                    });
                if (auto* rm = get_rm())
                    rm->markDirty(vis::DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
            },
            nb::arg("min_opacity") = 0.0f, nb::arg("max_opacity") = 1.0f, "Select gaussians by activated opacity range [min, max].");

        sel.def(
            "by_scale", [](float max_scale) {
                auto* sm = get_sm();
                if (!sm)
                    return;
                auto& scene = sm->getScene();
                auto* model = scene.getCombinedModel();
                if (!model)
                    return;
                const auto group_id = scene.getActiveSelectionGroup();
                auto mask = core::cuda::select_by_scale(model->scaling_raw(), max_scale, group_id);
                apply_selection_state_with_undo(
                    *sm, "selection.by_scale",
                    [updated = std::move(mask)](core::Scene& target_scene) mutable {
                        target_scene.setSelectionMask(std::make_shared<core::Tensor>(std::move(updated)));
                    });
                if (auto* rm = get_rm())
                    rm->markDirty(vis::DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
            },
            nb::arg("max_scale"), "Select gaussians with max activated scale <= threshold.");

        sel.def(
            "by_color", [](int gaussian_index, float threshold) {
                auto* sm = get_sm();
                if (!sm)
                    return;
                auto& scene = sm->getScene();
                auto* model = scene.getCombinedModel();
                if (!model)
                    return;
                const auto& sh0 = model->sh0();
                if (!sh0.is_valid() || gaussian_index < 0 ||
                    static_cast<size_t>(gaussian_index) >= sh0.size(0))
                    return;

                // Read the reference gaussian's SH0 coefficients from GPU
                const auto sh0_row = sh0.slice(0, static_cast<size_t>(gaussian_index),
                                               static_cast<size_t>(gaussian_index) + 1)
                                         .cpu()
                                         .contiguous();
                const float* sh0_data = sh0_row.ptr<float>();
                if (!sh0_data)
                    return;

                // Decode SH DC to RGB: color = clamp(0.5 + sh_val * SH_C0, 0, 1)
                constexpr float SH_C0 = 0.28209479177387814f;
                const float ref_r = std::clamp(0.5f + sh0_data[0] * SH_C0, 0.0f, 1.0f);
                const float ref_g = std::clamp(0.5f + sh0_data[1] * SH_C0, 0.0f, 1.0f);
                const float ref_b = std::clamp(0.5f + sh0_data[2] * SH_C0, 0.0f, 1.0f);

                const auto group_id = scene.getActiveSelectionGroup();
                auto mask = core::cuda::select_by_color(sh0, ref_r, ref_g, ref_b,
                                                        std::clamp(threshold, 0.0f, 1.0f), group_id);
                apply_selection_state_with_undo(
                    *sm, "selection.by_color",
                    [updated = std::move(mask)](core::Scene& target_scene) mutable {
                        target_scene.setSelectionMask(std::make_shared<core::Tensor>(std::move(updated)));
                    });
                if (auto* rm = get_rm())
                    rm->markDirty(vis::DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
            },
            nb::arg("gaussian_index"), nb::arg("threshold") = 0.2f, "Select gaussians by color similarity to a reference gaussian.\n"
                                                                    "Picks the SH DC color of the gaussian at the given index and selects all\n"
                                                                    "gaussians whose per-channel color difference is within the threshold (0-1).");
    }

} // namespace lfs::python
