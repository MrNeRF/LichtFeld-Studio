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
#include <cmath>
#include <cstdio>
#include <glm/gtc/quaternion.hpp>

namespace lfs::vis::tools {

    namespace {
        // The tool re-derives its filters from the camera every frame. Only a
        // changed filter may request a redraw, or the viewport never idles.
        bool sameSelectionFilter(const RenderSettings& a, const RenderSettings& b) {
            return a.crop_filter_for_selection == b.crop_filter_for_selection &&
                   a.show_crop_box == b.show_crop_box && a.show_ellipsoid == b.show_ellipsoid &&
                   a.depth_filter_enabled == b.depth_filter_enabled &&
                   a.depth_filter_panel == b.depth_filter_panel &&
                   a.depth_filter_transform.getRotation() == b.depth_filter_transform.getRotation() &&
                   a.depth_filter_transform.getTranslation() == b.depth_filter_transform.getTranslation() &&
                   a.depth_filter_min == b.depth_filter_min && a.depth_filter_max == b.depth_filter_max;
        }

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

        [[nodiscard]] std::optional<RenderingManager::ViewerPanelInfo> selectionFilterPanel(
            const ToolContext& ctx, const SplitViewPanelId panel) {
            const auto* const rm = ctx.getRenderingManager();
            if (!rm) {
                return std::nullopt;
            }
            const auto& bounds = ctx.getViewportBounds();
            return rm->resolveViewerPanel(ctx.getViewport(),
                                          {bounds.x, bounds.y},
                                          {bounds.width, bounds.height},
                                          std::nullopt, panel);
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

    SelectionTool::SelectionTool() = default;

    bool SelectionTool::initialize(const ToolContext& ctx) {
        tool_context_ = &ctx;
        return true;
    }

    void SelectionTool::shutdown() {
        tool_context_ = nullptr;
    }

    void SelectionTool::update(const ToolContext& ctx) {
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
            const auto* const rm = tool_context_->getRenderingManager();
            const bool needs_auto_box_upgrade =
                enabled && depth_filter_enabled_ && usesAutoDepthBox() && rm &&
                depthFilterSpansViewport(rm->getSettings().depth_filter_min, rm->getSettings().depth_filter_max);
            if (!needs_auto_box_upgrade) {
                return;
            }
        }
        if (enabled) {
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

        switchDepthFilter(enabled);
        if (enabled && !depth_range_configured_ && tool_context_) {
            const auto owner = selectionFilterPanel(*tool_context_, filter_panel_);
            const float focus_distance = computeInitialFocusDistance(owner);
            depth_near_ = 0.0f;
            depth_far_ = defaultDepthFilterFar(focus_distance);
        }
        if (!tool_context_ || !isEnabled()) {
            return;
        }

        applySelectionFilterSettings(*tool_context_);
    }

    float SelectionTool::computeInitialFocusDistance(
        const std::optional<RenderingManager::ViewerPanelInfo>& owner) const {
        if (!tool_context_) {
            return kDefaultDepthFilterHomeDistance;
        }
        const Viewport* const owner_vp = (owner && owner->viewport) ? owner->viewport : &tool_context_->getViewport();
        if (owner && owner->sampling_frame) {
            const auto& frame = *owner->sampling_frame;
            const bool custom_sampling_camera =
                frame.intrinsics_override.has_value() ||
                glm::length(frame.translation - owner_vp->camera.t) > 1.0e-4f;
            if (custom_sampling_camera) {
                const glm::vec3 forward = lfs::rendering::cameraForward(frame.rotation);
                const float home_depth = glm::dot(owner_vp->camera.home_pivot - frame.translation, forward);
                if (std::isfinite(home_depth) && home_depth > 1.0e-4f) {
                    return home_depth;
                }
                const float pivot_depth = glm::dot(owner_vp->camera.pivot - frame.translation, forward);
                if (std::isfinite(pivot_depth) && pivot_depth > 1.0e-4f) {
                    return pivot_depth;
                }
                const float dist = glm::length(owner_vp->camera.home_pivot - frame.translation);
                if (std::isfinite(dist) && dist > 1.0e-4f) {
                    return dist;
                }
                return getDepthFilterReferenceDistance();
            }
        }
        float focus_distance = glm::length(owner_vp->camera.pivot - owner_vp->camera.t);
        if (!std::isfinite(focus_distance) || focus_distance <= 1.0e-4f) {
            focus_distance = getDepthFilterReferenceDistance();
        }
        return focus_distance;
    }

    float SelectionTool::getDepthFilterReferenceDistance() const {
        if (!tool_context_) {
            return kDefaultDepthFilterHomeDistance;
        }
        const auto owner = selectionFilterPanel(*tool_context_, filter_panel_);
        const Viewport* const owner_vp = (owner && owner->viewport) ? owner->viewport : &tool_context_->getViewport();
        float ref_dist = glm::length(owner_vp->camera.home_pivot - owner_vp->camera.home_t);
        if (!std::isfinite(ref_dist) || ref_dist <= 1.0e-4f) {
            ref_dist = glm::length(owner_vp->camera.pivot - owner_vp->camera.t);
        }
        if (!std::isfinite(ref_dist) || ref_dist <= 1.0e-4f) {
            return kDefaultDepthFilterHomeDistance;
        }
        return std::clamp(ref_dist, 0.02f, 500.0f);
    }

    void SelectionTool::resetDepthFilterForNewScene() {
        preserve_restored_render_state_ = false;
        depth_filter_enabled_ = false;
        depth_box_half_width_.reset();
        depth_range_configured_ = false;
        depth_near_ = 0.0f;
        depth_far_ = kDefaultDepthFilterFar;
        filter_panel_ = SplitViewPanelId::Left;
        if (!tool_context_) {
            return;
        }
        if (auto* const rm = tool_context_->getRenderingManager()) {
            const auto current = rm->getSettings();
            auto settings = current;
            const RenderSettings defaults{};
            settings.depth_filter_enabled = false;
            settings.depth_filter_panel = defaults.depth_filter_panel;
            settings.depth_filter_transform = defaults.depth_filter_transform;
            settings.depth_filter_min = defaults.depth_filter_min;
            settings.depth_filter_max = defaults.depth_filter_max;
            if (!sameSelectionFilter(current, settings)) {
                rm->updateSettings(settings);
                rm->markDirty(DirtyFlag::SELECTION, FrameReason::Selection);
            }
        }
    }

    void SelectionTool::syncDepthFilterToRenderSettings(const bool update_transform) const {
        if (!tool_context_) {
            return;
        }
        auto* const rm = tool_context_->getRenderingManager();
        if (!rm) {
            return;
        }
        const auto current = rm->getSettings();
        auto settings = current;
        settings.depth_filter_enabled = depth_filter_enabled_;
        settings.depth_filter_panel = filter_panel_;
        if (depth_filter_enabled_) {
            const auto owner = selectionFilterPanel(*tool_context_, filter_panel_);
            const auto* const frame = owner && owner->sampling_frame ? &*owner->sampling_frame : nullptr;
            const auto& camera = tool_context_->getViewport().camera;
            const auto volume = depthFilterVolume(*tool_context_, current, owner,
                                                  frame ? frame->orthographic : current.orthographic);
            if (update_transform) {
                settings.depth_filter_transform = lfs::geometry::EuclideanTransform(
                    glm::quat_cast(frame ? frame->rotation : camera.R), frame ? frame->translation : camera.t);
            }
            settings.depth_filter_min = volume.box_min;
            settings.depth_filter_max = volume.box_max;
        }
        if (sameSelectionFilter(current, settings)) {
            return;
        }
        rm->updateSettings(settings);
        rm->markDirty(DirtyFlag::SELECTION, FrameReason::Selection);
    }

    void SelectionTool::switchDepthFilter(const bool enabled) {
        const auto* const rm = tool_context_ ? tool_context_->getRenderingManager() : nullptr;
        if (enabled && !depth_filter_enabled_ && rm && rm->isIndependentSplitViewActive()) {
            filter_panel_ = rm->getFocusedSplitPanel();
        }
        depth_filter_enabled_ = enabled;
    }

    void SelectionTool::recoverAutoDepthBoxIfUnbounded() {
        if (depth_box_half_width_.has_value() && *depth_box_half_width_ <= 0.0f) {
            depth_box_half_width_.reset();
        }
    }

    bool SelectionTool::orthographicView() const {
        if (tool_context_) {
            if (const auto owner = selectionFilterPanel(*tool_context_, filter_panel_);
                owner && owner->sampling_frame) {
                return owner->sampling_frame->orthographic;
            }
        }
        const auto* const rm = tool_context_ ? tool_context_->getRenderingManager() : nullptr;
        return rm && rm->getSettings().orthographic;
    }

    void SelectionTool::storeDepthFilterRange(const float depth_near, const float depth_far,
                                              const std::optional<float> frustum_half_width,
                                              const bool signed_near) {
        const auto range = clampDepthFilterRange(depth_near, depth_far, signed_near);
        depth_near_ = range.depth_near;
        depth_far_ = range.depth_far;
        depth_range_configured_ = true;
        if (frustum_half_width.has_value()) {
            depth_box_half_width_ = sanitizeDepthFilterHalfWidth(*frustum_half_width);
        } else {
            depth_box_half_width_.reset();
        }
    }

    void SelectionTool::setDepthFilterPanelRange(const bool enabled,
                                                 const float depth_near,
                                                 const float depth_far) {
        preserve_restored_render_state_ = false;
        const std::optional<float> panel_width =
            (depth_box_half_width_.has_value() && *depth_box_half_width_ > 0.0f)
                ? depth_box_half_width_
                : std::nullopt;
        storeDepthFilterRange(depth_near, depth_far, panel_width, orthographicView());
        switchDepthFilter(enabled);
        if (!tool_context_ || !isEnabled()) {
            return;
        }
        applySelectionFilterSettings(*tool_context_);
    }

    void SelectionTool::toggleDepthFilter() {
        if (!depth_filter_enabled_) {
            recoverAutoDepthBoxIfUnbounded();
        }
        setDepthFilterEnabled(!depth_filter_enabled_);
    }

    void SelectionTool::setDepthFilterRange(const bool enabled,
                                            const float depth_near,
                                            const float depth_far,
                                            const float frustum_half_width) {
        preserve_restored_render_state_ = false;
        // Perspective depth starts at the eye. An orthographic view also shows what lies
        // behind the camera position, so its range is signed.
        storeDepthFilterRange(depth_near, depth_far, frustum_half_width, orthographicView());

        switchDepthFilter(enabled);
        if (!tool_context_ || !isEnabled()) {
            return;
        }

        applySelectionFilterSettings(*tool_context_);
    }

    // Project restore runs before the saved projection is live, so the range keeps its sign
    // here. depthFilterVolume() still starts a perspective range at the eye.
    void SelectionTool::restoreDepthFilterRange(const float depth_near, const float depth_far,
                                                const float frustum_half_width, const bool auto_box,
                                                const bool configured) {
        const std::optional<float> width =
            auto_box ? std::nullopt : std::optional<float>(sanitizeDepthFilterHalfWidth(frustum_half_width));
        storeDepthFilterRange(depth_near, depth_far, width, true);
        depth_range_configured_ = configured;
    }

    void SelectionTool::restoreDepthFilterBox(const glm::vec3& box_min, const glm::vec3& box_max) {
        // The filter frame looks down -Z. Boxes from before that convention held the range on +Z.
        const bool legacy_positive_z = box_min.z >= 0.0f && box_max.z > 0.0f;
        const float near_depth = legacy_positive_z ? box_min.z : -box_max.z;
        const float far_depth = legacy_positive_z ? box_max.z : -box_min.z;
        storeDepthFilterRange(near_depth, far_depth, std::nullopt, true);
    }

    void SelectionTool::adjustDepthFar(const float scale) {
        preserve_restored_render_state_ = false;
        recoverAutoDepthBoxIfUnbounded();
        // Invertible signed zoom step so opposite Alt+scroll notches return to the exact
        // starting depth across positive, zero, and negative orthographic depths.
        const float near_limit = orthographicView() ? depth_near_ : std::max(depth_near_, 0.0f);
        const float stepped = stepSignedDepth(depth_far_, scale);
        depth_far_ = std::clamp(stepped, near_limit + DEPTH_MIN, DEPTH_MAX);
        depth_range_configured_ = true;
        if (tool_context_ && isEnabled() && depth_filter_enabled_) {
            applySelectionFilterSettings(*tool_context_);
        }
    }

    void SelectionTool::syncDepthFilterToCamera(const Viewport& viewport) {
        if (!tool_context_ || !isEnabled() || !depth_filter_enabled_) {
            return;
        }
        const auto owner = selectionFilterPanel(*tool_context_, filter_panel_);
        if (&viewport != (owner ? owner->viewport : &tool_context_->getViewport())) {
            return;
        }
        applySelectionFilterSettings(*tool_context_, owner);
    }

    void SelectionTool::syncFiltersBeforeRender() {
        if (tool_context_ && isEnabled() && (depth_filter_enabled_ || crop_filter_enabled_)) {
            applySelectionFilterSettings(*tool_context_);
        }
    }

    void SelectionTool::setFilterPanel(const SplitViewPanelId panel) {
        if (filter_panel_ == panel) {
            return;
        }
        filter_panel_ = panel;
        if (tool_context_ && isEnabled() && depth_filter_enabled_) {
            applySelectionFilterSettings(*tool_context_);
        }
    }

    void SelectionTool::setCropFilterEnabled(const bool enabled) {
        preserve_restored_render_state_ = false;
        crop_filter_enabled_ = enabled;
        if (!tool_context_ || !isEnabled()) {
            return;
        }
        applySelectionFilterSettings(*tool_context_);
    }

    DepthFilterVolume SelectionTool::depthFilterVolume(
        const ToolContext& ctx,
        const RenderSettings& settings,
        const std::optional<RenderingManager::ViewerPanelInfo>& owner,
        const bool orthographic) const {
        const auto& bounds = ctx.getViewportBounds();
        const float full_aspect = (bounds.height > 0.0f) ? std::max(bounds.width / bounds.height, 0.1f) : 1.0f;
        if (depth_box_half_width_.has_value()) {
            const float panel_width_fraction =
                (owner && bounds.width > 0.0f) ? std::clamp(owner->width / bounds.width, 0.0f, 1.0f) : 1.0f;
            return makeDepthFilterVolume(depth_near_, depth_far_, orthographic,
                                         *depth_box_half_width_, full_aspect, panel_width_fraction);
        }
        glm::vec2 panel_size{bounds.width, bounds.height};
        bool equirectangular = settings.equirectangular;
        const Viewport* owner_vp = &ctx.getViewport();
        if (owner) {
            panel_size = {owner->width, owner->height};
            equirectangular = owner->equirectangular;
            if (owner->viewport) {
                owner_vp = owner->viewport;
            }
        }
        const float effective_ortho_scale = owner_vp->effectiveOrthoScale(settings.ortho_scale);
        const float home_distance = glm::length(owner_vp->camera.home_pivot - owner_vp->camera.home_t);
        return makeAutoDepthFilterVolume(depth_near_, depth_far_, orthographic, equirectangular,
                                         panel_size, full_aspect, effective_ortho_scale, home_distance);
    }

    void SelectionTool::applySelectionFilterSettings(const ToolContext& ctx) const {
        const auto owner = depth_filter_enabled_ ? selectionFilterPanel(ctx, filter_panel_) : std::nullopt;
        applySelectionFilterSettings(ctx, owner);
    }

    void SelectionTool::applySelectionFilterSettings(
        const ToolContext& ctx,
        const std::optional<RenderingManager::ViewerPanelInfo>& owner) const {
        auto* const rm = ctx.getRenderingManager();
        if (!rm) {
            return;
        }

        const auto current = rm->getSettings();
        auto settings = current;
        settings.crop_filter_for_selection = crop_filter_enabled_;
        if (crop_filter_enabled_) {
            settings.show_crop_box = true;
            settings.show_ellipsoid = true;
        }
        settings.depth_filter_enabled = depth_filter_enabled_;
        settings.depth_filter_panel = filter_panel_;
        if (depth_filter_enabled_) {
            // The frame on screen: a GT comparison shows the dataset camera, not the viewport's.
            const auto* const frame = owner && owner->sampling_frame ? &*owner->sampling_frame : nullptr;
            const auto& camera = ctx.getViewport().camera;
            const auto volume = depthFilterVolume(ctx, current, owner,
                                                  frame ? frame->orthographic : current.orthographic);
            settings.depth_filter_transform = lfs::geometry::EuclideanTransform(
                glm::quat_cast(frame ? frame->rotation : camera.R), frame ? frame->translation : camera.t);
            settings.depth_filter_min = volume.box_min;
            settings.depth_filter_max = volume.box_max;
        }
        if (sameSelectionFilter(current, settings)) {
            return;
        }
        rm->updateSettings(settings);
        rm->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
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

        const bool hardware_ring_active =
            tool_context_->getGuiManager() &&
            tool_context_->getGuiManager()->isHardwareSelectionRingActive();
        if (mode_name && !hardware_ring_active) {
            char label_buf[32];
            std::snprintf(label_buf, sizeof(label_buf), "%s%s", mode_name, op_suffix);
            const float label_size = t.fonts.large_size;
            const glm::vec2 text_pos{mp.x + text_offset, mp.y - label_size * 0.5f};
            constexpr lfs::rendering::OverlayColor kShadow{0.0f, 0.0f, 0.0f, 180.0f / 255.0f};
            overlay->addTextWithShadow(text_pos, label_buf, toOverlay(t.overlay.text), kShadow, label_size);
        }
    }

} // namespace lfs::vis::tools
