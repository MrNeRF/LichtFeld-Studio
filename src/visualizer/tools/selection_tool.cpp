/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "tools/selection_tool.hpp"
#include "geometry/euclidean_transform.hpp"
#include "gui/gui_focus_state.hpp"
#include "gui/gui_manager.hpp"
#include "input/sdl_coordinate_utils.hpp"
#include "operator/operator_registry.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/rendering.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/screen_overlay_renderer.hpp"
#include "scene/scene_manager.hpp"
#include "selection/selection_service.hpp"
#include "theme/theme.hpp"
#include <SDL3/SDL.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <glm/gtc/quaternion.hpp>

namespace lfs::vis::tools {

    namespace {

        [[nodiscard]] lfs::rendering::OverlayColor toOverlay(const auto& c) {
            return {c.x, c.y, c.z, c.w};
        }

        [[nodiscard]] lfs::rendering::OverlayColor toOverlay(const auto& c, float alpha) {
            return {c.x, c.y, c.z, alpha};
        }

        [[nodiscard]] lfs::rendering::ScreenOverlayRenderer* getOverlayRenderer(const ToolContext& ctx) {
            auto* const rm = ctx.getRenderingManager();
            return rm ? rm->getScreenOverlayRenderer() : nullptr;
        }

        // The camera the 3D view is drawn with. A GT comparison shows the dataset camera,
        // not the viewport's.
        struct FilterCamera {
            glm::mat3 rotation{1.0f};
            glm::vec3 translation{0.0f};
            bool orthographic = false;
            // Set when the view shows another camera than the viewport's.
            std::optional<lfs::rendering::FrameView> custom_frame;
        };

        [[nodiscard]] FilterCamera filterCamera(const ToolContext& ctx, const RenderSettings& settings) {
            const auto& camera = ctx.getViewport().camera;
            FilterCamera result{.rotation = camera.R, .translation = camera.t, .orthographic = settings.orthographic};
            const auto* const rm = ctx.getRenderingManager();
            if (!rm)
                return result;
            const auto& bounds = ctx.getViewportBounds();
            const auto panel = rm->resolveViewerPanel(rm->activeViewId(), ctx.getViewport(),
                                                      {bounds.x, bounds.y}, {bounds.width, bounds.height});
            if (!panel || !panel->sampling_frame)
                return result;
            const auto& frame = *panel->sampling_frame;
            result.rotation = frame.rotation;
            result.translation = frame.translation;
            result.orthographic = frame.orthographic;
            if (frame.intrinsics_override.has_value() || glm::length(frame.translation - camera.t) > 1.0e-4f)
                result.custom_frame = frame;
            return result;
        }

        // KEEP IN SYNC: the legacy width<->scale converters in py_selection.cpp
        // (convert_legacy_half_width_to_scale / convert_scale_to_legacy_half_width)
        // invert this mapping via the vertical fov.
        [[nodiscard]] glm::vec2 depthWindowFarPlaneHalfExtents(
            const Viewport& viewport,
            const RenderSettings& settings,
            const float far_depth,
            const float window_scale_x,
            const float window_scale_y) {
            const glm::ivec2 size = glm::max(viewport.windowSize, glm::ivec2(1));
            const float half_w_pixels = 0.5f * window_scale_x * static_cast<float>(size.x);
            const float half_h_pixels = 0.5f * window_scale_y * static_cast<float>(size.y);
            if (settings.orthographic) {
                const float pixels_per_world = viewport.effectiveOrthoScale(settings.ortho_scale);
                return {half_w_pixels / pixels_per_world, half_h_pixels / pixels_per_world};
            }

            const auto [pixel_focal_x, pixel_focal_y] =
                lfs::rendering::computePixelFocalLengths(size, settings.focal_length_mm);
            return {
                half_w_pixels * far_depth / pixel_focal_x,
                half_h_pixels * far_depth / pixel_focal_y,
            };
        }

        [[nodiscard]] bool pointInViewportBounds(const ViewportBounds& bounds, const glm::vec2 point) {
            return point.x >= bounds.x &&
                   point.y >= bounds.y &&
                   point.x < bounds.x + bounds.width &&
                   point.y < bounds.y + bounds.height;
        }

        [[nodiscard]] lfs::vis::SelectionMode selectionModeFromModifiers(const SDL_Keymod kmods) {
            if (kmods & SDL_KMOD_SHIFT) {
                return lfs::vis::SelectionMode::Add;
            }
            if (kmods & SDL_KMOD_CTRL) {
                return lfs::vis::SelectionMode::Remove;
            }
            if (kmods & SDL_KMOD_ALT) {
                return lfs::vis::SelectionMode::Intersect;
            }
            return lfs::vis::SelectionMode::Replace;
        }

        [[nodiscard]] const char* selectionModeSuffixFromModifiers(const SDL_Keymod kmods) {
            switch (selectionModeFromModifiers(kmods)) {
            case lfs::vis::SelectionMode::Add: return " +";
            case lfs::vis::SelectionMode::Remove: return " -";
            case lfs::vis::SelectionMode::Intersect: return " &";
            case lfs::vis::SelectionMode::Replace: return "";
            }
            return "";
        }

    } // namespace

    std::optional<DepthFilterRange> depthFilterRangeOfBox(const glm::vec3& box_min, const glm::vec3& box_max) {
        const ViewSettings defaults;
        if (box_min == defaults.depth_filter_min && box_max == defaults.depth_filter_max)
            return std::nullopt;
        return DepthFilterRange{.depth_near = -box_max.z, .depth_far = -box_min.z};
    }

    SelectionTool::SelectionTool() = default;

    bool SelectionTool::initialize(const ToolContext& ctx) {
        tool_context_ = &ctx;
        return true;
    }

    void SelectionTool::shutdown() {
        tool_context_ = nullptr;
    }

    void SelectionTool::update(const ToolContext& ctx) {
        if (auto* rm = ctx.getRenderingManager(); rm && depth_projection_view_ != rm->activeViewId())
            syncViewSettings();
        if (!isEnabled()) {
            return;
        }

        float mx, my;
        const SDL_MouseButtonFlags mouse_buttons = input::mouseStateInPixels(ctx.getWindow(), &mx, &my);
        last_mouse_pos_ = glm::vec2(mx, my);

        if (auto* const sm = ctx.getSceneManager()) {
            if (auto* const service = sm->getSelectionService()) {
                auto* const rm = ctx.getRenderingManager();
                if (const auto* input = InputController::instance();
                    rm && input && input->isCameraNavigating() &&
                    !service->isInteractiveSelectionActive()) {
                    rm->clearCursorPreviewState();
                    rm->clearPreviewSelection();
                    return;
                }
                const bool passive_hover =
                    mouse_buttons == 0 &&
                    !gui::guiFocusState().want_capture_mouse &&
                    pointInViewportBounds(ctx.getViewportBounds(), last_mouse_pos_);
                if (rm && rm->getSelectionPreviewMode() == lfs::vis::SelectionPreviewMode::Centers &&
                    !service->isInteractiveSelectionActive()) {
                    if (passive_hover) {
                        const SDL_Keymod kmods = SDL_GetModState();
                        service->updatePassiveBrushHoverPreview(
                            last_mouse_pos_, brush_radius_, selectionModeFromModifiers(kmods));
                    } else if (rm->isCursorPreviewActive()) {
                        rm->clearCursorPreviewState();
                    }
                    return;
                }
                const bool passive_ring_mode =
                    rm &&
                    rm->getSelectionPreviewMode() == lfs::vis::SelectionPreviewMode::Rings &&
                    !service->isInteractiveSelectionActive();
                if (passive_ring_mode) {
                    const bool update_hover =
                        mouse_buttons == 0 &&
                        !gui::guiFocusState().want_capture_mouse &&
                        pointInViewportBounds(ctx.getViewportBounds(), last_mouse_pos_);
                    if (update_hover) {
                        const SDL_Keymod kmods = SDL_GetModState();
                        const auto mode = selectionModeFromModifiers(kmods);
                        SelectionFilterState filters{};
                        filters.crop_filter = crop_filter_enabled_;
                        filters.depth_filter = depth_filter_enabled_;
                        filters.restrict_to_selected_nodes =
                            restrict_to_selected_nodes_;
                        service->updatePassiveRingHoverPreview(last_mouse_pos_, mode, filters);
                    } else {
                        if (rm->isCursorPreviewActive()) {
                            rm->clearCursorPreviewState();
                        }
                    }
                    return;
                }
                service->refreshInteractivePreview();
            }
        }
    }

    void SelectionTool::onEnabledChanged(const bool enabled) {
        if (!tool_context_) {
            return;
        }

        auto* const sm = tool_context_->getSceneManager();
        if (sm) {
            if (auto* const service = sm->getSelectionService()) {
                service->cancelInteractiveSelection();
            }
        }

        if (preserve_restored_render_state_) {
            preserve_restored_render_state_ = false;
            return;
        }
        if (enabled) {
            refreshDepthNearFarFromProjection(*tool_context_);
            applySelectionFilterSettings(*tool_context_);
        } else {
            clearSelectionRenderState(*tool_context_);
        }
    }

    void SelectionTool::setDepthFilterEnabled(const bool enabled) {
        preserve_restored_render_state_ = false;
        if (depth_filter_enabled_ == enabled) {
            return;
        }

        depth_filter_enabled_ = enabled;
        if (!tool_context_) {
            return;
        }
        refreshDepthNearFarFromProjection(*tool_context_);
        if (enabled && !depth_range_configured_) {
            depth_near_ = 0.0f;
            depth_far_ = defaultDepthFilterFar(computeInitialFocusDistance());
        }
        if (isEnabled()) {
            applySelectionFilterSettings(*tool_context_);
        }
    }

    float SelectionTool::computeInitialFocusDistance() const {
        if (!tool_context_) {
            return kDefaultHomeDistance;
        }
        const auto& camera = tool_context_->getViewport().camera;
        if (const auto* const rm = tool_context_->getRenderingManager()) {
            if (const auto shown = filterCamera(*tool_context_, rm->getSettings()); shown.custom_frame) {
                const glm::vec3 forward = lfs::rendering::cameraForward(shown.rotation);
                const float home_depth = glm::dot(camera.home_pivot - shown.translation, forward);
                if (std::isfinite(home_depth) && home_depth > 1.0e-4f) {
                    return home_depth;
                }
                const float pivot_depth = glm::dot(camera.pivot - shown.translation, forward);
                if (std::isfinite(pivot_depth) && pivot_depth > 1.0e-4f) {
                    return pivot_depth;
                }
                const float distance = glm::length(camera.home_pivot - shown.translation);
                if (std::isfinite(distance) && distance > 1.0e-4f) {
                    return distance;
                }
                return getDepthFilterReferenceDistance();
            }
        }
        const float focus_distance = glm::length(camera.pivot - camera.t);
        return std::isfinite(focus_distance) && focus_distance > 1.0e-4f ? focus_distance
                                                                         : getDepthFilterReferenceDistance();
    }

    float SelectionTool::getDepthFilterReferenceDistance() const {
        if (!tool_context_) {
            return kDefaultHomeDistance;
        }
        const auto& camera = tool_context_->getViewport().camera;
        float distance = glm::length(camera.home_pivot - camera.home_t);
        if (!std::isfinite(distance) || distance <= 1.0e-4f) {
            distance = glm::length(camera.pivot - camera.t);
        }
        if (!std::isfinite(distance) || distance <= 1.0e-4f) {
            return kDefaultHomeDistance;
        }
        return std::clamp(distance, 0.02f, 500.0f);
    }

    bool SelectionTool::isDepthFilterOrthographic() const {
        const auto* const rm = tool_context_ ? tool_context_->getRenderingManager() : nullptr;
        return rm && filterCamera(*tool_context_, rm->getSettings()).orthographic;
    }

    void SelectionTool::resetDepthFilterForNewScene() {
        preserve_restored_render_state_ = false;
        depth_filter_enabled_ = false;
        depth_range_configured_ = false;
        depth_near_ = 0.0f;
        depth_far_ = kDefaultDepthFilterFar;
        auto* const rm = tool_context_ ? tool_context_->getRenderingManager() : nullptr;
        if (!rm) {
            return;
        }
        const auto previous = rm->getSettings();
        auto settings = previous;
        const ViewSettings defaults;
        settings.depth_filter_enabled = false;
        settings.depth_filter_transform = defaults.depth_filter_transform;
        settings.depth_filter_min = defaults.depth_filter_min;
        settings.depth_filter_max = defaults.depth_filter_max;
        if (settings.view() != previous.view()) {
            rm->updateSettings(settings);
            rm->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        }
    }

    void SelectionTool::storeDepthFilterRange(const float depth_near, const float depth_far, const bool signed_near) {
        const auto range = clampDepthFilterRange(depth_near, depth_far, signed_near);
        depth_near_ = range.depth_near;
        depth_far_ = range.depth_far;
        depth_range_configured_ = true;
    }

    void SelectionTool::readDepthFilterRange(const RenderSettings& settings) {
        if (const auto range = depthFilterRangeOfBox(settings.depth_filter_min, settings.depth_filter_max)) {
            storeDepthFilterRange(range->depth_near, range->depth_far, settings.orthographic);
            return;
        }
        depth_near_ = 0.0f;
        depth_far_ = kDefaultDepthFilterFar;
        depth_range_configured_ = false;
    }

    void SelectionTool::setDepthFilterRange(const bool enabled,
                                            const float depth_near,
                                            const float depth_far,
                                            const std::optional<float> informational_half_width) {
        preserve_restored_render_state_ = false;
        // Perspective depth starts at the eye. An orthographic view also shows what lies
        // behind the camera position, so its range is signed.
        storeDepthFilterRange(depth_near, depth_far, isDepthFilterOrthographic());

        depth_filter_enabled_ = enabled;
        if (!tool_context_ || !isEnabled()) {
            return;
        }

        applySelectionFilterSettings(*tool_context_, informational_half_width);
    }

    // Project restore runs before the saved projection is live, so the range keeps its sign
    // here. applySelectionFilterSettings() still starts a perspective range at the eye.
    void SelectionTool::restoreDepthFilterRange(const float depth_near, const float depth_far, const bool configured) {
        storeDepthFilterRange(depth_near, depth_far, true);
        depth_range_configured_ = configured;
    }

    void SelectionTool::restoreDepthFilterBox(const glm::vec3& box_min, const glm::vec3& box_max) {
        auto range = depthFilterRangeOfBox(box_min, box_max);
        if (!range)
            return;
        // Boxes saved before the filter frame looked down -Z hold the range on +Z.
        if (box_min.z >= 0.0f && box_max.z > 0.0f)
            range = DepthFilterRange{.depth_near = box_min.z, .depth_far = box_max.z};
        storeDepthFilterRange(range->depth_near, range->depth_far, true);
    }

    void SelectionTool::adjustDepthFar(const float scale) {
        preserve_restored_render_state_ = false;
        if (tool_context_) {
            refreshDepthNearFarFromProjection(*tool_context_);
        }
        // Invertible signed zoom step so opposite Alt+scroll notches return to the exact
        // starting depth across positive, zero, and negative orthographic depths.
        const float near_limit = isDepthFilterOrthographic() ? depth_near_ : std::max(depth_near_, 0.0f);
        depth_far_ = std::clamp(stepSignedDepth(depth_far_, scale), near_limit + DEPTH_MIN, DEPTH_MAX);
        depth_range_configured_ = true;
        if (tool_context_ && isEnabled() && depth_filter_enabled_) {
            applySelectionFilterSettings(*tool_context_);
        }
    }

    void SelectionTool::adjustWindowScale(const float factor) {
        // Isotropic by contract: both axes scale by ONE common factor, bounded so
        // that neither axis leaves [0.05, 1.0]. Clamping the axes separately let a
        // window that hit a limit on one axis keep changing on the other and
        // silently change shape.
        if (tool_context_) {
            refreshDepthNearFarFromProjection(*tool_context_);
            if (auto* const rm = tool_context_->getRenderingManager()) {
                auto settings = rm->getSettings();
                // Same bound formula as selection_controls._scale_factor_bounds,
                // applied here to the current scales rather than its drawn-reference
                // scales. Inputs are already sanitized to [0.05, 1.0].
                const float sx = settings.depth_filter_scale_x;
                const float sy = settings.depth_filter_scale_y;
                const float f_min = std::max(0.05f / sx, 0.05f / sy);
                const float f_max = std::min(1.0f / sx, 1.0f / sy);
                const float f = std::clamp(factor, f_min, std::max(f_min, f_max));
                settings.depth_filter_scale_x = std::clamp(sx * f, 0.05f, 1.0f);
                settings.depth_filter_scale_y = std::clamp(sy * f, 0.05f, 1.0f);
                rm->updateSettings(settings);
            }
        }
        if (tool_context_ && isEnabled() && depth_filter_enabled_) {
            applySelectionFilterSettings(*tool_context_);
        }
    }

    void SelectionTool::syncViewSettings() {
        if (!tool_context_)
            return;
        if (auto* rm = tool_context_->getRenderingManager()) {
            const auto settings = rm->getSettings();
            depth_projection_view_ = rm->activeViewId();
            depth_filter_enabled_ = settings.depth_filter_enabled;
            readDepthFilterRange(settings);
            depth_projection_generation_ = rm->depthWindowProjectionGeneration();
        }
    }

    void SelectionTool::syncDepthFilterToCamera(const ViewId view, const Viewport& viewport) {
        if (!tool_context_ || !isEnabled())
            return;
        auto* const rm = tool_context_->getRenderingManager();
        if (!rm)
            return;
        const auto settings = rm->settingsForView(view);
        if (!settings.depth_filter_enabled)
            return;
        const auto stored = depthFilterRangeOfBox(settings.depth_filter_min, settings.depth_filter_max);
        const auto range = clampDepthFilterRange(stored ? stored->depth_near : 0.0f,
                                                 stored ? stored->depth_far : kDefaultDepthFilterFar,
                                                 settings.orthographic);
        const auto half_extents = depthWindowFarPlaneHalfExtents(viewport, settings, range.depth_far,
                                                                 settings.depth_filter_scale_x, settings.depth_filter_scale_y);
        rm->editViewSettings(view, [&](ViewSettings& target) {
            target.depth_filter_transform = lfs::geometry::EuclideanTransform(glm::quat_cast(viewport.camera.R), viewport.camera.t);
            target.depth_filter_min = glm::vec3(-half_extents.x, -half_extents.y, -range.depth_far);
            target.depth_filter_max = glm::vec3(half_extents.x, half_extents.y, -range.depth_near);
        });
    }

    void SelectionTool::syncFiltersBeforeRender() {
        if (tool_context_ && isEnabled() && (depth_filter_enabled_ || crop_filter_enabled_) &&
            depth_window_drag_count_ == 0) {
            refreshDepthNearFarFromProjection(*tool_context_);
            applySelectionFilterSettings(*tool_context_);
        }
    }

    void SelectionTool::syncDepthFilterToRenderSettings(const bool update_transform) {
        auto* const rm = tool_context_ ? tool_context_->getRenderingManager() : nullptr;
        if (!rm) {
            return;
        }
        const auto previous = rm->getSettings();
        auto settings = previous;
        settings.depth_filter_enabled = depth_filter_enabled_;
        if (depth_filter_enabled_) {
            writeDepthFilterBox(settings);
            if (!update_transform)
                settings.depth_filter_transform = previous.depth_filter_transform;
        }
        if (settings.view() != previous.view()) {
            rm->updateSettings(settings);
            noteOwnDepthWrite(*rm);
            rm->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        }
    }

    // The tool's own box also raises the projection generation. Without this it would read
    // the box back as an edit from outside: a default range would count as set by the user,
    // and a range restored since then would be lost.
    void SelectionTool::noteOwnDepthWrite(const RenderingManager& rm) {
        depth_projection_generation_ = rm.depthWindowProjectionGeneration();
    }

    void SelectionTool::writeDepthFilterBox(RenderSettings& settings,
                                            const std::optional<float> informational_half_width) const {
        const auto& viewport = tool_context_->getViewport();
        const auto camera = filterCamera(*tool_context_, settings);
        const auto range = clampDepthFilterRange(depth_near_, depth_far_, camera.orthographic);
        glm::vec2 half_extents =
            depthWindowFarPlaneHalfExtents(viewport, settings, range.depth_far, settings.depth_filter_scale_x,
                                           settings.depth_filter_scale_y);
        if (informational_half_width && *informational_half_width > 0.0f) {
            const float half_width = std::max(*informational_half_width, 0.05f);
            const glm::ivec2 size = glm::max(viewport.windowSize, glm::ivec2(1));
            const float aspect = std::max(
                static_cast<float>(size.x) / static_cast<float>(size.y), 0.1f);
            half_extents = {half_width, std::max(half_width / aspect, 0.05f)};
        }
        settings.depth_filter_transform =
            lfs::geometry::EuclideanTransform(glm::quat_cast(camera.rotation), camera.translation);
        settings.depth_filter_min = glm::vec3(-half_extents.x, -half_extents.y, -range.depth_far);
        settings.depth_filter_max = glm::vec3(half_extents.x, half_extents.y, -range.depth_near);
    }

    void SelectionTool::setDepthWindowDragInProgress(const bool in_progress) {
        const int previous = depth_window_drag_count_;
        depth_window_drag_count_ = std::max(0, previous + (in_progress ? 1 : -1));
        if (previous > 0 && depth_window_drag_count_ == 0 &&
            tool_context_ && isEnabled() && depth_filter_enabled_) {
            refreshDepthNearFarFromProjection(*tool_context_);
            applySelectionFilterSettings(*tool_context_);
        }
    }

    void SelectionTool::setCropFilterEnabled(const bool enabled) {
        preserve_restored_render_state_ = false;
        crop_filter_enabled_ = enabled;
        if (!tool_context_ || !isEnabled()) {
            return;
        }
        refreshDepthNearFarFromProjection(*tool_context_);
        applySelectionFilterSettings(*tool_context_);
    }

    void SelectionTool::refreshDepthNearFarFromProjection(const ToolContext& ctx) {
        // Separate generation-read/stamp locks can miss an intervening projection
        // write for one frame; the next reapply refreshes it.
        auto* const rm = ctx.getRenderingManager();
        if (!rm) {
            return;
        }

        const auto generation = rm->depthWindowProjectionGeneration();
        if (generation == depth_projection_generation_) {
            return;
        }
        depth_projection_generation_ = generation;

        const auto settings = rm->getSettings();
        readDepthFilterRange(settings);
    }

    void SelectionTool::applySelectionFilterSettings(
        const ToolContext& ctx,
        const std::optional<float> informational_half_width) {
        auto* const rm = ctx.getRenderingManager();
        if (!rm) {
            return;
        }

        const auto previous = rm->getSettings();
        auto settings = previous;
        settings.crop_filter_for_selection = crop_filter_enabled_;
        if (crop_filter_enabled_) {
            settings.show_crop_box = true;
            settings.show_ellipsoid = true;
        }
        settings.depth_filter_enabled = depth_filter_enabled_;
        // Window scale/offset live on RenderSettings. Read them from settings and
        // do not stamp tool members — crop-filter toggles and enable/disable
        // reach this path and would otherwise revert Python/slider/MCP writes.
        if (depth_filter_enabled_) {
            writeDepthFilterBox(settings, informational_half_width);
        }
        if (settings.scene() != previous.scene() || settings.view() != previous.view()) {
            rm->updateSettings(settings);
            noteOwnDepthWrite(*rm);
        }
    }

    void SelectionTool::clearSelectionRenderState(const ToolContext& ctx) const {
        auto* const rm = ctx.getRenderingManager();
        if (!rm) {
            return;
        }

        auto settings = rm->getSettings();
        settings.crop_filter_for_selection = false;
        settings.depth_filter_enabled = false;
        rm->updateSettings(settings);
        rm->clearSelectionPreviews();
        rm->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
    }

    void SelectionTool::cancelSelectionGesture() {
        if (!tool_context_) {
            return;
        }
        const bool had_stroke = op::operators().isModal(op::BuiltinOp::SelectionStroke);
        if (had_stroke)
            op::operators().cancelModalOperator();
        if (auto* const sm = tool_context_->getSceneManager()) {
            if (auto* const service = sm->getSelectionService();
                service && (!had_stroke || service->isInteractiveSelectionActive())) {
                service->cancelInteractiveSelection();
            }
        }
    }

    void SelectionTool::renderUI([[maybe_unused]] const lfs::vis::gui::UIContext& ui_ctx,
                                 [[maybe_unused]] bool* p_open) {
        if (!isEnabled() || !tool_context_ || gui::guiFocusState().want_capture_mouse) {
            return;
        }

        auto* const overlay = getOverlayRenderer(*tool_context_);
        if (!overlay || !overlay->isFrameActive())
            return;

        auto selection_mode = lfs::vis::SelectionPreviewMode::Centers;
        if (const auto* const rm = tool_context_->getRenderingManager()) {
            selection_mode = rm->getSelectionPreviewMode();
        }

        const auto& viewport_bounds = tool_context_->getViewportBounds();
        const lfs::rendering::ScreenOverlayRenderer::ScopedClipRect clip(
            *overlay,
            {viewport_bounds.x, viewport_bounds.y},
            {viewport_bounds.x + viewport_bounds.width, viewport_bounds.y + viewport_bounds.height});

        float mouse_x = 0.0f;
        float mouse_y = 0.0f;
        input::mouseStateInPixels(tool_context_->getWindow(), &mouse_x, &mouse_y);
        const glm::vec2 mp{mouse_x, mouse_y};
        const auto& t = theme();

        // Cursor outlines are drawn by GuiManager in a late-stage Vulkan overlay pass so
        // their sample-to-present path stays as short as possible.

        const SDL_Keymod kmods = SDL_GetModState();
        const char* op_suffix = selectionModeSuffixFromModifiers(kmods);

        const char* mode_name = nullptr;
        float text_offset = 15.0f;
        if (selection_mode == lfs::vis::SelectionPreviewMode::Centers) {
            mode_name = "SEL";
            text_offset = brush_radius_ + 10.0f;
        } else {
            switch (selection_mode) {
            case lfs::vis::SelectionPreviewMode::Rings: mode_name = "RING"; break;
            case lfs::vis::SelectionPreviewMode::Rectangle: mode_name = "RECT"; break;
            case lfs::vis::SelectionPreviewMode::Polygon: mode_name = "POLY"; break;
            case lfs::vis::SelectionPreviewMode::Lasso: mode_name = "LASSO"; break;
            case lfs::vis::SelectionPreviewMode::Box: mode_name = "BOX"; break;
            case lfs::vis::SelectionPreviewMode::Sphere: mode_name = "SPHERE"; break;
            case lfs::vis::SelectionPreviewMode::Color: mode_name = "COLOR"; break;
            default: break;
            }
        }

        // Under GT comparison the depth-window chord has no meaning, so the label
        // is never suppressed there.
        const auto* const label_rm = tool_context_ ? tool_context_->getRenderingManager() : nullptr;
        const bool label_gt_active = label_rm && label_rm->isGTComparisonActive();
        const bool hardware_ring_active =
            tool_context_->getGuiManager() &&
            tool_context_->getGuiManager()->isHardwareSelectionRingActive();
        if (mode_name &&
            !hardware_ring_active &&
            !((kmods & SDL_KMOD_SHIFT) && (kmods & SDL_KMOD_ALT) && depth_filter_enabled_ &&
              !label_gt_active)) {
            char label_buf[32];
            std::snprintf(label_buf, sizeof(label_buf), "%s%s", mode_name, op_suffix);
            const float label_size = t.fonts.large_size;
            const glm::vec2 text_pos{mp.x + text_offset, mp.y - label_size * 0.5f};
            constexpr lfs::rendering::OverlayColor kShadow{0.0f, 0.0f, 0.0f, 180.0f / 255.0f};
            overlay->addTextWithShadow(text_pos, label_buf, toOverlay(t.overlay.text), kShadow, label_size);
        }
    }

} // namespace lfs::vis::tools
