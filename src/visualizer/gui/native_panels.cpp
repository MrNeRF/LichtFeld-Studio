/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/native_panels.hpp"
#include "gui/gizmo_manager.hpp"
#include "gui/gui_manager.hpp"
#include "gui/line_renderer.hpp"
#include "gui/panel_layout.hpp"
#include "gui/panel_registry.hpp"
#include "gui/rml_status_bar.hpp"
#include "gui/sequencer_ui_manager.hpp"
#include "internal/viewport.hpp"
#include "python/python_runtime.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/rendering.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/screen_overlay_renderer.hpp"
#include "theme/theme.hpp"
#include "visualizer_impl.hpp"

#include <algorithm>
#include <glm/gtc/type_ptr.hpp>

namespace lfs::vis::gui::native_panels {

    SelectionOverlayPanel::SelectionOverlayPanel(GuiManager* gui)
        : gui_(gui) {}

    void SelectionOverlayPanel::draw(const PanelDrawContext& ctx) {
        if (ctx.ui)
            gui_->renderSelectionOverlays(*ctx.ui);
    }

    ViewportDecorationsPanel::ViewportDecorationsPanel(GuiManager* gui)
        : gui_(gui) {}

    void ViewportDecorationsPanel::draw(const PanelDrawContext& ctx) {
        gui_->renderViewportDecorations();
        (void)ctx;
    }

    SequencerPanel::SequencerPanel(SequencerUIManager* seq, const PanelLayoutManager* layout)
        : seq_(seq),
          layout_(layout) {}

    void SequencerPanel::draw(const PanelDrawContext& ctx) {
        (void)ctx;
    }

    PanelDirectRenderResult SequencerPanel::renderDirect(
        const PanelDirectRenderRequest& request,
        const PanelDrawContext& ctx) {
        is_floating_ = request.space == PanelSpace::Floating;
        if (request.mode == PanelDirectRenderMode::Measure)
            return {.handled = true, .height = direct_draw_height_};

        input_ = request.input;
        forced_height_ = request.forced_height;

        bool handled = true;
        switch (request.mode) {
        case PanelDirectRenderMode::Measure:
            break;
        case PanelDirectRenderMode::Draw:
            drawDirect(request.x, request.y, request.width, request.height, ctx);
            break;
        case PanelDirectRenderMode::Cached:
            handled = false;
            break;
        case PanelDirectRenderMode::Preload:
            preloadDirect(request.width, request.height, ctx,
                          request.clip_y_min, request.clip_y_max, request.input);
            break;
        }

        input_ = nullptr;
        forced_height_ = 0.0f;
        return {.handled = handled, .height = direct_draw_height_};
    }

    void SequencerPanel::preloadDirect(const float w, const float h,
                                       const PanelDrawContext& ctx,
                                       const float clip_y_min,
                                       const float clip_y_max,
                                       const PanelInputState* input) {
        (void)w;
        (void)ctx;
        (void)clip_y_min;
        (void)clip_y_max;
        input_ = input;

        if (seq_)
            seq_->setFloating(is_floating_);

        if (is_floating_) {
            const float preferred_h = seq_ ? seq_->preferredFloatingHeight() : 0.0f;
            direct_draw_height_ = forced_height_ > 0.0f
                                      ? forced_height_
                                      : std::min(h, std::max(0.0f, preferred_h));
        } else {
            direct_draw_height_ = h;
        }
    }

    void SequencerPanel::drawDirect(const float x, const float y,
                                    const float w, const float h,
                                    const PanelDrawContext& ctx) {
        if (seq_)
            seq_->setFloating(is_floating_);

        if (is_floating_) {
            direct_draw_height_ = seq_ ? std::max(0.0f, seq_->preferredFloatingHeight()) : h;
        } else {
            direct_draw_height_ = h;
        }

        if (seq_ && ctx.ui && ctx.viewport && input_ && h > 0.0f)
            seq_->render(*ctx.ui, *ctx.viewport, x, y, w, h, *input_);
    }

    bool SequencerPanel::poll(const PanelDrawContext& ctx) {
        // The sequencer is a camera/animation timeline, not a scene-editing
        // tool, so it must not share the editing gizmos' isToolsDisabled() gate
        // (true for TRAINING/PAUSED/FINISHED). The gizmos are disabled across all
        // of those because the trainer owns the model tensors, but the sequencer
        // has no such dependency. Disable it only while training is actively
        // running; once training is paused/finished it should be usable without
        // having to switch to Edit mode (which tears the trainer down).
        const bool training_active = ctx.ui && ctx.ui->editor && ctx.ui->editor->isTraining();
        const bool is_enabled = !ctx.ui_hidden && ctx.ui && ctx.ui->editor &&
                                !training_active && layout_->isShowSequencer();
        if (!is_enabled && seq_)
            seq_->setSequencerEnabled(false);
        return is_enabled;
    }

    NodeTransformGizmoPanel::NodeTransformGizmoPanel(GizmoManager* gizmo)
        : gizmo_(gizmo) {}

    void NodeTransformGizmoPanel::draw(const PanelDrawContext& ctx) {
        if (ctx.ui && ctx.viewport)
            gizmo_->renderNodeTransformGizmo(*ctx.ui, *ctx.viewport);
    }

    CropBoxGizmoPanel::CropBoxGizmoPanel(GizmoManager* gizmo)
        : gizmo_(gizmo) {}

    void CropBoxGizmoPanel::draw(const PanelDrawContext& ctx) {
        if (ctx.ui && ctx.viewport)
            gizmo_->renderCropBoxGizmo(*ctx.ui, *ctx.viewport);
    }

    EllipsoidGizmoPanel::EllipsoidGizmoPanel(GizmoManager* gizmo)
        : gizmo_(gizmo) {}

    void EllipsoidGizmoPanel::draw(const PanelDrawContext& ctx) {
        if (ctx.ui && ctx.viewport)
            gizmo_->renderEllipsoidGizmo(*ctx.ui, *ctx.viewport);
    }

    ViewportGizmoPanel::ViewportGizmoPanel(GizmoManager* gizmo)
        : gizmo_(gizmo) {}

    void ViewportGizmoPanel::draw(const PanelDrawContext& ctx) {
        if (ctx.viewport)
            gizmo_->renderViewportGizmo(*ctx.viewport);
    }

    bool ViewportGizmoPanel::poll(const PanelDrawContext& ctx) {
        return ctx.viewport &&
               ctx.viewport->size.x > 0 && ctx.viewport->size.y > 0;
    }

    PieMenuPanel::PieMenuPanel(GizmoManager* gizmo)
        : gizmo_(gizmo) {}

    void PieMenuPanel::draw(const PanelDrawContext&) {
        gizmo_->renderPieMenu();
    }

    bool PieMenuPanel::poll(const PanelDrawContext&) {
        return gizmo_->isPieMenuOpen();
    }

    PythonOverlayPanel::PythonOverlayPanel(GuiManager* gui)
        : gui_(gui) {}

    bool PythonOverlayPanel::poll(const PanelDrawContext& ctx) {
        if (gui_ && gui_->isStartupVisible()) {
            return false;
        }
        return ctx.viewport && ctx.viewport->size.x > 0 && ctx.viewport->size.y > 0 &&
               python::has_viewport_draw_handlers();
    }

    void PythonOverlayPanel::draw(const PanelDrawContext& ctx) {
        if (!ctx.ui || !ctx.ui->viewer || !ctx.viewport)
            return;

        const auto& vp = ctx.ui->viewer->getViewport();
        const auto view = vp.getViewMatrix();
        auto* rm = ctx.ui->viewer->getRenderingManager();
        // Handlers place annotations with this matrix, so it is the projection the viewport
        // is drawn with: its lens or its orthographic zoom, and its depth interval.
        float focal_mm = lfs::rendering::DEFAULT_FOCAL_LENGTH_MM;
        bool orthographic = false;
        float ortho_scale = lfs::rendering::DEFAULT_ORTHO_SCALE;
        float far_plane = lfs::rendering::DEFAULT_FAR_PLANE;
        if (rm) {
            const auto settings = rm->getSettings();
            focal_mm = settings.focal_length_mm;
            orthographic = settings.orthographic && !settings.equirectangular;
            ortho_scale = vp.effectiveOrthoScale(settings.ortho_scale);
            if (settings.depth_clip_enabled)
                far_plane = lfs::rendering::effectiveFarPlane(settings.depth_clip_far);
        }
        const auto proj = vp.getProjectionMatrix(focal_mm, orthographic, ortho_scale,
                                                 lfs::rendering::defaultNearPlane(orthographic), far_plane);
        const float vp_pos[] = {ctx.viewport->pos.x, ctx.viewport->pos.y};
        const float vp_size[] = {ctx.viewport->size.x, ctx.viewport->size.y};
        const float cam_pos[] = {vp.camera.t.x, vp.camera.t.y, vp.camera.t.z};
        const glm::vec3 forward = lfs::rendering::cameraForward(vp.camera.R);
        const float cam_fwd[] = {forward.x, forward.y, forward.z};

        lfs::rendering::ScreenOverlayRenderer* overlay = nullptr;
        if (rm) {
            overlay = rm->getScreenOverlayRenderer();
        }

        NativeOverlayDrawList draw_list;
        python::invoke_viewport_overlay(glm::value_ptr(view), glm::value_ptr(proj),
                                        vp_pos, vp_size, cam_pos, cam_fwd,
                                        overlay,
                                        &draw_list);
    }

} // namespace lfs::vis::gui::native_panels
