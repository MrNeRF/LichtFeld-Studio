/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/rml_viewport_overlay.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/logger.hpp"
#include "gui/gui_focus_state.hpp"
#include "gui/panel_layout.hpp"
#include "gui/rmlui/rml_document_utils.hpp"
#include "gui/rmlui/rml_input_utils.hpp"
#include "gui/rmlui/rml_theme.hpp"
#include "gui/rmlui/rml_tooltip.hpp"
#include "gui/rmlui/rmlui_manager.hpp"
#include "gui/rmlui/rmlui_system_interface.hpp"
#include "gui/rmlui/rmlui_vk_backend.hpp"
#include "gui/rmlui/sdl_rml_key_mapping.hpp"
#include "gui/sequencer_ui_manager.hpp"
#include "gui/viewport_gizmo_geometry.hpp"
#include "input/input_controller.hpp"
#include "internal/resource_paths.hpp"
#include "preferences.hpp"
#include "python/python_runtime.hpp"
#include "python/ui_hooks.hpp"
#include "theme/theme.hpp"

#include <RmlUi/Core.h>
#include <RmlUi/Core/Element.h>
#include <RmlUi/Core/Elements/ElementFormControlInput.h>
#include <RmlUi/Core/Input.h>
#include <RmlUi/Core/StringUtilities.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <cmath>
#include <format>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

namespace lfs::vis::gui {
    namespace {
        // Below this the empty-scene hint no longer fits beside the tool rail.
        constexpr float kCrampedViewportWidthDp = 360.0f;
        constexpr float kCrampedViewportHeightDp = 240.0f;
        // Nine 30dp selection tools with their frame and the padding of the bar.
        constexpr float kSelectionToolRowWidthDp = 286.0f;

        // Compares pixels, not text: RmlUi prints a stored "42.0px" as "42px".
        bool movePx(Rml::Element& element, const char* const property, const float px) {
            const auto* const current = element.GetLocalProperty(property);
            if (current && current->unit == Rml::Unit::PX && std::abs(current->Get<float>() - px) <= 0.5f)
                return false;
            element.SetProperty(property, std::format("{:.1f}px", px));
            return true;
        }

        // GetLocalProperty also finds values from the style sheet, which cannot be removed.
        bool clearInline(Rml::Element& element, const Rml::PropertyId property) {
            if (!element.GetLocalStyleProperties().contains(property))
                return false;
            element.RemoveProperty(property);
            return true;
        }

        [[nodiscard]] bool isInteractiveViewportOverlayElement(const Rml::Element* const element) {
            if (!element)
                return false;
            for (auto* node = element; node; node = node->GetParentNode()) {
                if (node->GetId() == "project-drop-overlay" || node->GetId() == "empty-state-hint" ||
                    node->GetId() == "gamepad-navigation-indicator")
                    return false;
            }
            return element->GetTagName() != "body" &&
                   element->GetTagName() != "#root" &&
                   element->GetId() != "overlay-body" &&
                   element->GetId() != "dm-root" &&
                   element->GetId() != "viewport-content" &&
                   !element->IsClassSet("viewport-split-divider") &&
                   !element->IsClassSet("comparison-name");
        }

        [[nodiscard]] bool isViewportOverlayHoverRoot(const Rml::Element* const element) {
            if (!isInteractiveViewportOverlayElement(element))
                return false;

            const auto tag = element->GetTagName();
            return tag == "button" || tag == "input" || tag == "textarea" || tag == "select" ||
                   element->IsClassSet("icon-btn") ||
                   element->IsClassSet("toolbar-group-container") ||
                   element->IsClassSet("toolbar-drag-handle") ||
                   element->IsClassSet("viewport-transform-option") ||
                   element->IsClassSet("viewport-transform-action") ||
                   element->IsClassSet("viewport-transfer-queue") ||
                   element->IsClassSet("vram-hud-tree-row") ||
                   element->IsClassSet("vram-hud-expand-toggle") ||
                   element->IsClassSet("vram-hud-tab") ||
                   element->IsClassSet("vram-hud-filter-clear") ||
                   element->IsClassSet("vram-hud-resize");
        }

        [[nodiscard]] const Rml::Element* viewportOverlayHoverRoot(
            const Rml::Element* const element) {
            // Walk parents with an explicit null stop (matches isElementOrDescendantOf).
            for (auto* node = element; node; node = node->GetParentNode()) {
                if (!isInteractiveViewportOverlayElement(node))
                    break;
                if (isViewportOverlayHoverRoot(node))
                    return node;
            }
            return isInteractiveViewportOverlayElement(element) ? element : nullptr;
        }

        [[nodiscard]] bool isElementOrDescendantOf(const Rml::Element* element,
                                                   const Rml::Element* ancestor) {
            for (auto* node = element; node; node = node->GetParentNode()) {
                if (node == ancestor)
                    return true;
            }
            return false;
        }

        // Keep guiFocusState in sync with the overlay's live RmlUi focus so
        // InputController shortcut dispatch sees text editing on the next key.
        bool publishOverlayTextFocus(Rml::Element* focused) {
            if (!rml_input::wantsTextInput(focused))
                return false;
            auto& focus = guiFocusState();
            focus.want_capture_keyboard = true;
            focus.want_text_input = true;
            return true;
        }

    } // namespace

    RmlViewportOverlay::RmlViewportOverlay()
        : vram_hud_(std::make_unique<VramHudOverlay>()) {
        toolbar_drag_listener_.owner = this;
    }

    RmlViewportOverlay::~RmlViewportOverlay() = default;

    void RmlViewportOverlay::markRenderNeeded(const RenderReason reason) {
        render_needed_ = true;
        render_reason_bits_ |= static_cast<std::uint32_t>(reason);
    }

    std::string RmlViewportOverlay::renderReasonSources() const {
        if (render_reason_bits_ == 0)
            return "none";

        std::string sources;
        const auto append = [&](const RenderReason reason, const char* name) {
            if ((render_reason_bits_ & static_cast<std::uint32_t>(reason)) == 0)
                return;
            if (!sources.empty())
                sources.push_back('|');
            sources.append(name);
        };
        append(RenderReason::Initial, "initial");
        append(RenderReason::Reload, "reload");
        append(RenderReason::DocumentSync, "document_sync");
        append(RenderReason::DocumentHook, "document_hook");
        append(RenderReason::ViewportResize, "viewport_resize");
        append(RenderReason::ToolbarLayout, "toolbar_layout");
        append(RenderReason::SplitDivider, "split_divider");
        append(RenderReason::GTMetrics, "gt_metrics");
        append(RenderReason::VramHud, "vram_hud");
        append(RenderReason::DataModelBinding, "data_model_binding");
        append(RenderReason::PointerHover, "pointer_hover");
        append(RenderReason::PointerButton, "pointer_button");
        append(RenderReason::PointerWheel, "pointer_wheel");
        append(RenderReason::PointerDrag, "pointer_drag");
        append(RenderReason::Keyboard, "keyboard");
        append(RenderReason::LodStats, "lod_stats");
        append(RenderReason::ProjectDrag, "project_drag");
        append(RenderReason::ThemePresentation, "theme_presentation");
        return sources.empty() ? "unknown" : sources;
    }

    void RmlViewportOverlay::init(RmlUIManager* mgr) {
        assert(mgr);
        rml_manager_ = mgr;

        rml_context_ = rml_manager_->createContext("viewport_overlay", 800, 600);
        if (!rml_context_) {
            LOG_ERROR("RmlViewportOverlay: failed to create RML context");
            return;
        }

        try {
            const auto rml_path = lfs::vis::getAssetPath("rmlui/viewport_overlay.rml");
            document_ = rml_documents::loadDocument(rml_context_, rml_path);
            if (!document_) {
                LOG_ERROR("RmlViewportOverlay: failed to load viewport_overlay.rml");
                return;
            }
            document_->AddEventListener(Rml::EventId::Click, &side_dock_listener_);
            document_->AddEventListener(Rml::EventId::Keydown, &side_dock_listener_);
            cacheBodyTemplate();
            document_->Show();
            bindReactiveStore();
            refreshGTMetricsOverlayFromStore();
            applyLodStatsOverlay();
            applyProjectDragOverlay();
            applySideDocks();
            attachToolbarDragListeners();
            updateSourceTransport();
            if (vram_hud_)
                vram_hud_->onDocumentLoaded(document_);
        } catch (const std::exception& e) {
            LOG_ERROR("RmlViewportOverlay: resource not found: {}", e.what());
            return;
        }

        markRenderNeeded(RenderReason::Initial);
        updateTheme();
    }

    void RmlViewportOverlay::shutdown() {
        lfs::python::notify_viewport_overlay_document_unloaded();
        if (doc_registered_)
            lfs::python::unregister_rml_document("viewport_overlay");
        doc_registered_ = false;
        gt_metrics_config_subscription_.reset();
        camera_metrics_subscription_.reset();
        document_sync_subscriptions_.clear();
        resetToolbarDragListeners();

        if (vram_hud_)
            vram_hud_->onDocumentDestroyed();
        if (rml_manager_)
            rml_manager_->releaseCachedVulkanContext(direct_cache_);
        if (rml_context_ && rml_manager_)
            rml_manager_->destroyContext("viewport_overlay");
        rml_context_ = nullptr;
        document_ = nullptr;
        body_el_ = nullptr;
        body_template_rml_.clear();
        hovered_interactive_ = false;
        last_hover_element_ = nullptr;
        mouse_pos_valid_ = false;
    }

    void RmlViewportOverlay::reloadResources() {
        if (!rml_context_)
            return;

        lfs::python::notify_viewport_overlay_document_unloaded();
        if (doc_registered_)
            lfs::python::unregister_rml_document("viewport_overlay");
        doc_registered_ = false;

        if (rml_manager_)
            rml_manager_->releaseCachedVulkanContext(direct_cache_);

        if (vram_hud_)
            vram_hud_->onDocumentDestroyed();

        if (document_) {
            resetToolbarDragListeners();
            rml_context_->UnloadDocument(document_);
            rml_context_->Update();
        }

        document_ = nullptr;
        body_el_ = nullptr;
        base_rcss_.clear();
        has_theme_signature_ = false;
        wants_input_ = false;
        markRenderNeeded(RenderReason::Reload);
        document_sync_dirty_ = true;
        data_model_binding_dirty_ = true;
        toolbar_roots_dirty_ = true;
        animation_active_ = true;
        hovered_interactive_ = false;
        last_hover_element_ = nullptr;
        mouse_pos_valid_ = false;
        last_render_w_ = 0;
        last_render_h_ = 0;
        last_document_hook_run_ = {};

        try {
            const auto rml_path = lfs::vis::getAssetPath("rmlui/viewport_overlay.rml");
            document_ = rml_documents::loadDocument(rml_context_, rml_path);
            if (!document_) {
                LOG_ERROR("RmlViewportOverlay: failed to reload viewport_overlay.rml");
                return;
            }
            document_->AddEventListener(Rml::EventId::Click, &side_dock_listener_);
            document_->AddEventListener(Rml::EventId::Keydown, &side_dock_listener_);
            cacheBodyTemplate();
            document_->Show();
            applyGTMetricsOverlay();
            applySplitDividerOverlay();
            applyLodStatsOverlay();
            applyProjectDragOverlay();
            applySideDocks();
            attachToolbarDragListeners();
            updateSourceTransport();
            if (vram_hud_)
                vram_hud_->onDocumentLoaded(document_);
            updateToolbarRoots();
        } catch (const std::exception& e) {
            LOG_ERROR("RmlViewportOverlay: resource not found during reload: {}", e.what());
            return;
        }

        updateTheme();
    }

    void RmlViewportOverlay::cacheBodyTemplate() {
        body_template_rml_.clear();
        body_el_ = nullptr;
        if (!document_)
            return;

        if (auto* const body = document_->GetElementById("overlay-body")) {
            body_el_ = body;
            body_template_rml_ = body->GetInnerRML();
        }
    }

    bool RmlViewportOverlay::updateTheme() {
        if (!document_)
            return false;

        const std::size_t theme_signature = rml_theme::currentThemeSignature();
        if (has_theme_signature_ && theme_signature == last_theme_signature_)
            return false;
        last_theme_signature_ = theme_signature;
        has_theme_signature_ = true;
        viewport_chrome_style_ = loadViewportChromeStylePreference();

        if (base_rcss_.empty())
            base_rcss_ = rml_theme::loadBaseRCSS("rmlui/viewport_overlay.rcss");

        rml_theme::applyTheme(document_, base_rcss_, rml_theme::loadBaseRCSS("rmlui/viewport_overlay.theme.rcss"));
        return true;
    }

    // Python document hooks are allowed to mutate the Rml document, so a due
    // hook must break the cached-render path even if all native overlay state is
    // unchanged. Plugins that register passive hooks therefore opt into this
    // polling cadence; hooks that dirty every poll intentionally repaint.
    bool RmlViewportOverlay::shouldRunDocumentHooks(const bool force, const bool prepend) const {
        if (!lfs::python::has_python_hooks("viewport_overlay", "document", prepend))
            return false;
        if (force || last_document_hook_run_ == std::chrono::steady_clock::time_point{})
            return true;
        return (std::chrono::steady_clock::now() - last_document_hook_run_) >=
               kDocumentHookPollInterval;
    }

    bool RmlViewportOverlay::shouldRunAnyDocumentHooks(const bool force) const {
        return shouldRunDocumentHooks(force, true) || shouldRunDocumentHooks(force, false);
    }

    void RmlViewportOverlay::markDocumentSyncDirty() {
        document_sync_dirty_ = true;
    }

    bool RmlViewportOverlay::syncBuiltinDocument(const bool force) {
        const bool requested = std::exchange(document_sync_requested_, false);
        if (!document_ || (!force && !document_sync_dirty_ && !requested))
            return false;

        LOG_TIMER_THRESHOLD("gui_render.rml_viewport_overlay.render.builtin_document_sync", 0.25);
        const bool language_changed = dock_label_language_generation_ != lfs::vis::app_store().language_generation.get();
        if (language_changed)
            applySideDocks();
        const bool dirty = lfs::python::sync_viewport_overlay_document(document_) || language_changed;
        document_sync_dirty_ = false;
        if (dirty) {
            toolbar_rail_layout_dirty_ = true;
            markRenderNeeded(RenderReason::DocumentSync);
        }
        return dirty;
    }

    void RmlViewportOverlay::setViewportBounds(glm::vec2 pos, glm::vec2 size,
                                               glm::vec2 screen_origin) {
        const bool context_size_changed =
            static_cast<int>(vp_size_.x) != static_cast<int>(size.x) ||
            static_cast<int>(vp_size_.y) != static_cast<int>(size.y);
        if (vp_pos_ != pos || screen_origin_ != screen_origin)
            mouse_pos_valid_ = false;
        if (vp_pos_ != pos || screen_origin_ != screen_origin || vp_size_ != size)
            last_hover_element_ = nullptr;
        if (context_size_changed)
            markRenderNeeded(RenderReason::ViewportResize);
        if (context_size_changed)
            toolbar_roots_dirty_ = true;
        if (context_size_changed)
            toolbar_rail_layout_dirty_ = true;
        vp_pos_ = pos;
        vp_size_ = size;
        screen_origin_ = screen_origin;
        if (vram_hud_)
            vram_hud_->setViewportGeometry(
                viewport_content_offset_, 0.0f,
                vp_size_.x - viewport_content_offset_, vp_size_.y);
        if (context_size_changed && project_drag_overlay_.visible)
            applyProjectDragOverlay();
    }

    void RmlViewportOverlay::setViewportContentOffset(const float x) {
        if (std::abs(viewport_content_offset_ - x) > 0.5f) {
            viewport_content_offset_ = x;
            viewport_content_offset_dirty_ = true;
            toolbar_roots_dirty_ = true;
            markRenderNeeded(RenderReason::ViewportResize);
        }
        if (vram_hud_)
            vram_hud_->setViewportGeometry(
                viewport_content_offset_, 0.0f,
                vp_size_.x - viewport_content_offset_, vp_size_.y);
    }

    void RmlViewportOverlay::setSourceTransport(SequencerUIManager& manager,
                                                std::optional<PlySourceTransport> state) {
        source_transport_manager_ = &manager;
        if (source_transport_ == state)
            return;
        if (document_ && source_transport_ &&
            (!state || source_transport_->uuid != state->uuid)) {
            syncing_source_transport_ = true;
            for (const char* id : {"ply-source-frame-number", "ply-source-fps"}) {
                if (auto* field = document_->GetElementById(id); field && field->IsPseudoClassSet("focus"))
                    field->Blur();
            }
            syncing_source_transport_ = false;
        }
        source_transport_ = std::move(state);
        updateSourceTransport();
        markRenderNeeded(RenderReason::DocumentSync);
    }

    void RmlViewportOverlay::SourceTransportListener::ProcessEvent(Rml::Event& event) {
        auto* el = event.GetCurrentElement();
        if (!owner || !el || !owner->source_transport_manager_)
            return;
        const auto& id = el->GetId();
        if (!owner->source_transport_ || owner->syncing_source_transport_)
            return;
        const auto& source = *owner->source_transport_;
        if (source.frame_count == 0)
            return;
        PlySourceTransportCommand command;
        if (id == "ply-source-play")
            command.toggle = true;
        else if (id == "ply-source-reverse")
            command.reverse = !source.reverse;
        else if (id == "ply-source-first")
            command.frame = 0;
        else if (id == "ply-source-previous")
            command.frame = source.requested_frame > 0 ? source.requested_frame - 1 : 0;
        else if (id == "ply-source-next")
            command.frame = std::min(source.requested_frame + 1, source.frame_count - 1);
        else if (id == "ply-source-last")
            command.frame = source.frame_count - 1;
        else if (id == "ply-source-repeat")
            command.loop = source.loop == LoopMode::ONCE   ? LoopMode::LOOP
                           : source.loop == LoopMode::LOOP ? LoopMode::PING_PONG
                                                           : LoopMode::ONCE;
        else if (auto* input = dynamic_cast<Rml::ElementFormControlInput*>(el)) {
            const bool scrub = id == "ply-source-frame";
            if (!scrub && event.GetId() == Rml::EventId::Change &&
                !event.GetParameter<bool>("linebreak", false))
                return;
            const auto value = input->GetValue();
            if (id == "ply-source-fps") {
                const auto fps = parsePlySequenceFps(value);
                if (fps && *fps != source.fps)
                    command.fps = *fps;
            } else if (scrub) {
                const float frame = std::round(event.GetParameter<float>("value", -1.0f));
                if (std::isfinite(frame) && frame >= 0.0f && static_cast<double>(frame) < static_cast<double>(source.frame_count))
                    command.frame = static_cast<size_t>(frame);
            } else {
                size_t frame = 0;
                const auto end = value.data() + value.size();
                const auto converted = std::from_chars(value.data(), end, frame);
                if (converted.ec == std::errc{} && converted.ptr == end && frame > 0 &&
                    frame <= source.frame_count && frame - 1 != source.requested_frame)
                    command.frame = frame - 1;
            }
            if (!scrub) {
                owner->syncing_source_transport_ = true;
                if (id == "ply-source-fps")
                    input->SetValue(std::format("{:g}", command.fps.value_or(source.fps)));
                else
                    input->SetValue(std::format("{}", command.frame.value_or(source.requested_frame) + 1));
                if (event.GetId() == Rml::EventId::Change)
                    input->Blur();
                owner->syncing_source_transport_ = false;
            }
        }
        if (command.toggle || command.frame || command.fps || command.loop || command.reverse) {
            if (auto state = owner->source_transport_manager_->applyPlySourceTransport(source.uuid, command)) {
                owner->setSourceTransport(*owner->source_transport_manager_, std::move(state));
            } else if (id == "ply-source-frame-number" || id == "ply-source-fps") {
                auto* input = static_cast<Rml::ElementFormControlInput*>(el);
                owner->syncing_source_transport_ = true;
                input->SetValue(id == "ply-source-fps" ? std::format("{:g}", source.fps)
                                                       : std::format("{}", source.requested_frame + 1));
                owner->syncing_source_transport_ = false;
            }
        }
        event.StopPropagation();
    }

    void RmlViewportOverlay::updateSourceTransport() {
        if (!document_)
            return;
        auto* group = document_->GetElementById("ply-source-transport");
        if (!group)
            return;
        if (!group->HasAttribute("data-transport-ready")) {
            group->SetAttribute("data-transport-ready", true);
            source_transport_listener_.owner = this;
            for (const char* id : {"ply-source-first", "ply-source-previous", "ply-source-reverse", "ply-source-play",
                                   "ply-source-next", "ply-source-last", "ply-source-repeat"}) {
                if (auto* button = document_->GetElementById(id))
                    button->AddEventListener(Rml::EventId::Click, &source_transport_listener_);
            }
            if (auto* frame = document_->GetElementById("ply-source-frame"))
                frame->AddEventListener(Rml::EventId::Change, &source_transport_listener_);
            for (const char* id : {"ply-source-frame-number", "ply-source-fps"}) {
                if (auto* field = document_->GetElementById(id)) {
                    field->AddEventListener(Rml::EventId::Change, &source_transport_listener_);
                    field->AddEventListener(Rml::EventId::Blur, &source_transport_listener_);
                }
            }
        }
        group->SetClass("hidden", !source_transport_);
        if (!source_transport_)
            return;

        const auto& state = *source_transport_;
        auto* play = document_->GetElementById("ply-source-play");
        auto* icon = document_->GetElementById("ply-source-play-icon");
        auto* reverse = document_->GetElementById("ply-source-reverse");
        auto* repeat = document_->GetElementById("ply-source-repeat");
        auto* range = static_cast<Rml::ElementFormControlInput*>(document_->GetElementById("ply-source-frame"));
        if (!play || !icon || !reverse || !repeat || !range)
            return;
        const auto set_attribute = [](Rml::Element& element, const char* name, const char* value) {
            if (element.GetAttribute<Rml::String>(name, "") != value)
                element.SetAttribute(name, value);
        };
        set_attribute(*play, "data-tooltip", state.playing ? "tooltip.seq_pause" : "tooltip.seq_play");
        set_attribute(*icon, "src", state.playing ? "../icon/sequencer/pause.png" : "../icon/sequencer/play.png");
        reverse->SetClass("active", state.reverse);
        set_attribute(*reverse, "aria-pressed", state.reverse ? "true" : "false");
        repeat->SetClass("active", state.loop != LoopMode::ONCE);
        repeat->SetClass("ping-pong", state.loop == LoopMode::PING_PONG);
        set_attribute(*repeat, "aria-pressed", state.loop != LoopMode::ONCE ? "true" : "false");
        const auto* loop_tooltip = state.loop == LoopMode::ONCE   ? "sequencer.source_once"
                                   : state.loop == LoopMode::LOOP ? "sequencer.source_loop"
                                                                  : "sequencer.source_pingpong";
        set_attribute(*repeat, "data-tooltip", loop_tooltip);
        syncing_source_transport_ = true;
        const auto max_frame = std::format("{}", state.frame_count > 1 ? state.frame_count - 1 : 1);
        if (range->GetAttribute<Rml::String>("max", "") != max_frame)
            range->SetAttribute("max", max_frame);
        if (range->IsDisabled() != (state.frame_count < 2))
            range->SetDisabled(state.frame_count < 2);
        const auto frame_value = std::format("{}", state.requested_frame);
        if (range->GetValue() != frame_value)
            range->SetValue(frame_value);
        auto update_field = [&](const char* id, const std::string& value) {
            auto* field = static_cast<Rml::ElementFormControlInput*>(document_->GetElementById(id));
            if (field && !field->IsPseudoClassSet("focus") && field->GetValue() != value)
                field->SetValue(value);
        };
        update_field("ply-source-frame-number", std::format("{}", state.requested_frame + 1));
        update_field("ply-source-fps", std::format("{:g}", state.fps));
        syncing_source_transport_ = false;
        auto* total = document_->GetElementById("ply-source-frame-total");
        const auto count = std::format("/ {}", state.frame_count);
        if (total && total->GetInnerRML() != count)
            total->SetInnerRML(count);
    }

    void RmlViewportOverlay::SideDockListener::ProcessEvent(Rml::Event& event) {
        auto* target = event.GetTargetElement();
        while (target && target->GetId() != "left-side-dock-toggle" && target->GetId() != "right-side-dock-toggle" &&
               target->GetId() != "bottom-dock-toggle" && target->GetId() != "bottom-dock-corner-left" &&
               target->GetId() != "bottom-dock-corner-right")
            target = target->GetParentNode();
        if (!target)
            return;
        if (event.GetId() == Rml::EventId::Keydown) {
            const auto key = event.GetParameter<int>("key_identifier", 0);
            if (!target->IsPseudoClassSet("focus-visible") ||
                (key != Rml::Input::KI_RETURN && key != Rml::Input::KI_SPACE))
                return;
        }
        const auto& id = target->GetId();
        if (id == "bottom-dock-corner-left" || id == "bottom-dock-corner-right") {
            lfs::core::events::ui::ToggleBottomDockCorner{
                .side = id == "bottom-dock-corner-left" ? lfs::core::SideDock::Left : lfs::core::SideDock::Right}
                .emit();
            event.StopPropagation();
            return;
        }
        const auto side = target->GetId() == "bottom-dock-toggle"       ? lfs::core::SideDock::Bottom
                          : target->GetId() == "right-side-dock-toggle" ? lfs::core::SideDock::Right
                                                                        : lfs::core::SideDock::Left;
        lfs::core::events::ui::ToggleSideDock{.side = side}.emit();
        event.StopPropagation();
    }

    void RmlViewportOverlay::setSideDocks(const bool left_visible, const bool left_collapsed,
                                          const bool right_visible, const bool right_collapsed,
                                          const bool bottom_visible, const bool bottom_collapsed) {
        if (left_dock_available_ == left_visible && left_dock_collapsed_ == left_collapsed &&
            right_dock_available_ == right_visible && right_dock_collapsed_ == right_collapsed &&
            bottom_dock_available_ == bottom_visible && bottom_dock_collapsed_ == bottom_collapsed)
            return;
        left_dock_available_ = left_visible;
        left_dock_collapsed_ = left_collapsed;
        right_dock_available_ = right_visible;
        right_dock_collapsed_ = right_collapsed;
        bottom_dock_available_ = bottom_visible;
        bottom_dock_collapsed_ = bottom_collapsed;
        applySideDocks();
        markRenderNeeded(RenderReason::ToolbarLayout);
    }

    void RmlViewportOverlay::setDockCorners(const bool left_available, const bool left_extended,
                                            const bool right_available, const bool right_extended) {
        if (left_corner_available_ == left_available && left_corner_extended_ == left_extended &&
            right_corner_available_ == right_available && right_corner_extended_ == right_extended)
            return;
        left_corner_available_ = left_available;
        left_corner_extended_ = left_extended;
        right_corner_available_ = right_available;
        right_corner_extended_ = right_extended;
        applySideDocks();
        markRenderNeeded(RenderReason::ToolbarLayout);
    }

    void RmlViewportOverlay::applySideDocks() {
        if (!document_)
            return;
        dock_label_language_generation_ = lfs::vis::app_store().language_generation.get();
        const auto apply = [&](const char* id, const bool available, const bool collapsed) {
            if (auto* element = document_->GetElementById(id)) {
                element->SetClass("hidden", !available);
                element->SetClass("collapsed", collapsed);
                element->SetAttribute("aria-expanded", collapsed ? "false" : "true");
            }
        };
        apply("left-side-dock-toggle", left_dock_available_, left_dock_collapsed_);
        apply("right-side-dock-toggle", right_dock_available_, right_dock_collapsed_);
        apply("bottom-dock-toggle", bottom_dock_available_, bottom_dock_collapsed_);
        const auto apply_corner = [&](const char* id, const bool available, const bool extended,
                                      const char* extend_key, const char* restore_key) {
            if (auto* element = document_->GetElementById(id)) {
                const auto* key = extended ? restore_key : extend_key;
                element->SetClass("hidden", !available);
                element->SetClass("corner-extended", extended);
                element->SetAttribute("data-tooltip", key);
                element->SetAttribute("aria-label", std::string(LOC(key)));
            }
        };
        if (auto* content = document_->GetElementById("viewport-content")) {
            content->SetClass("has-left-dock-corner", left_corner_available_);
            content->SetClass("has-right-dock-corner", right_corner_available_);
        }
        apply_corner("bottom-dock-corner-left", left_corner_available_, left_corner_extended_,
                     "ui.bottom_dock_extend_left", "ui.bottom_dock_restore_left");
        apply_corner("bottom-dock-corner-right", right_corner_available_, right_corner_extended_,
                     "ui.bottom_dock_extend_right", "ui.bottom_dock_restore_right");
    }

    void RmlViewportOverlay::setToolbarPanels(const float primary_x,
                                              const float primary_width,
                                              const float inset,
                                              const bool show_secondary,
                                              const float secondary_x,
                                              const float secondary_width) {
        const bool changed =
            std::abs(toolbar_inset_ - inset) > 0.5f ||
            std::abs(primary_toolbar_x_ - primary_x) > 0.5f ||
            std::abs(primary_toolbar_width_ - primary_width) > 0.5f ||
            show_secondary_toolbar_ != show_secondary ||
            std::abs(secondary_toolbar_x_ - secondary_x) > 0.5f ||
            std::abs(secondary_toolbar_width_ - secondary_width) > 0.5f;
        if (!changed) {
            return;
        }

        toolbar_inset_ = inset;
        primary_toolbar_x_ = primary_x;
        primary_toolbar_width_ = primary_width;
        show_secondary_toolbar_ = show_secondary;
        secondary_toolbar_x_ = secondary_x;
        secondary_toolbar_width_ = secondary_width;
        markRenderNeeded(RenderReason::ToolbarLayout);
        toolbar_roots_dirty_ = true;
        toolbar_rail_layout_dirty_ = true;
        updateToolbarRoots();
    }

    void RmlViewportOverlay::setSplitDividerOverlay(SplitDividerOverlayState state) {
        const bool changed =
            split_divider_overlay_.left_name != state.left_name ||
            split_divider_overlay_.right_name != state.right_name ||
            split_divider_overlay_.left_name_right != state.left_name_right ||
            split_divider_overlay_.right_name_right != state.right_name_right ||
            split_divider_overlay_.name_bottom != state.name_bottom ||
            split_divider_overlay_.name_max_width != state.name_max_width ||
            split_divider_overlay_.visible != state.visible ||
            std::abs(split_divider_overlay_.x - state.x) > 0.5f ||
            std::abs(split_divider_overlay_.y - state.y) > 0.5f ||
            std::abs(split_divider_overlay_.width - state.width) > 0.5f ||
            std::abs(split_divider_overlay_.height - state.height) > 0.5f;
        if (!changed) {
            return;
        }

        split_divider_overlay_ = state;
        if (!split_divider_overlay_.visible) {
            split_divider_toolbar_clearance_ = 0.0f;
        }
        applySplitDividerOverlay();
        markRenderNeeded(RenderReason::SplitDivider);
    }

    void RmlViewportOverlay::setGTMetricsOverlay(GTMetricsOverlayState state) {
        const bool changed =
            gt_metrics_overlay_.visible != state.visible ||
            std::abs(gt_metrics_overlay_.x - state.x) > 0.5f ||
            std::abs(gt_metrics_overlay_.y - state.y) > 0.5f ||
            gt_metrics_overlay_.psnr_text != state.psnr_text ||
            gt_metrics_overlay_.show_ssim != state.show_ssim ||
            gt_metrics_overlay_.ssim_text != state.ssim_text ||
            gt_metrics_overlay_.metrics_status != state.metrics_status;
        if (!changed) {
            return;
        }

        gt_metrics_overlay_ = std::move(state);
        applyGTMetricsOverlay();
        markRenderNeeded(RenderReason::GTMetrics);
    }

    void RmlViewportOverlay::setLodStatsOverlay(LodStatsOverlayState state) {
        const bool changed =
            lod_stats_overlay_.visible != state.visible ||
            std::abs(lod_stats_overlay_.x - state.x) > 0.5f ||
            std::abs(lod_stats_overlay_.y - state.y) > 0.5f ||
            lod_stats_overlay_.status_text != state.status_text ||
            lod_stats_overlay_.selected_text != state.selected_text ||
            lod_stats_overlay_.budget_text != state.budget_text ||
            lod_stats_overlay_.model_text != state.model_text ||
            lod_stats_overlay_.tree_text != state.tree_text ||
            lod_stats_overlay_.traversal_text != state.traversal_text ||
            lod_stats_overlay_.stop_text != state.stop_text ||
            lod_stats_overlay_.chunks_text != state.chunks_text ||
            lod_stats_overlay_.cache_text != state.cache_text ||
            lod_stats_overlay_.selector_text != state.selector_text ||
            lod_stats_overlay_.pixel_text != state.pixel_text ||
            lod_stats_overlay_.render_text != state.render_text ||
            lod_stats_overlay_.foveation_text != state.foveation_text ||
            lod_stats_overlay_.hash_text != state.hash_text;
        if (!changed) {
            return;
        }

        lod_stats_overlay_ = std::move(state);
        applyLodStatsOverlay();
        markRenderNeeded(RenderReason::LodStats);
    }

    void RmlViewportOverlay::setVramHudOverlay(VramHudOverlayState state) {
        if (!vram_hud_)
            return;
        const bool was_visible = vram_hud_->isVisible();
        const bool changed = vram_hud_->setState(std::move(state));
        if (changed && (was_visible || vram_hud_->isVisible()))
            markRenderNeeded(RenderReason::VramHud);
    }

    void RmlViewportOverlay::bindReactiveStore() {
        auto& store = lfs::vis::app_store();
        gt_metrics_config_ = store.gt_metrics_overlay_config.get();
        camera_metrics_ = store.camera_metrics.get();

        gt_metrics_config_subscription_ = store.gt_metrics_overlay_config.subscribe(
            [this](const lfs::vis::AppStore::GTMetricsOverlayConfig& config) {
                gt_metrics_config_ = config;
                refreshGTMetricsOverlayFromStore();
            });
        camera_metrics_subscription_ = store.camera_metrics.subscribe(
            [this](const std::optional<lfs::vis::AppStore::CameraMetrics>& metrics) {
                camera_metrics_ = metrics;
                refreshGTMetricsOverlayFromStore();
            });
        auto mark_document_dirty = [this](const auto&) {
            markDocumentSyncDirty();
        };
        document_sync_subscriptions_.push_back(store.training_state.subscribe(mark_document_dirty));
        document_sync_subscriptions_.push_back(store.scene_generation.subscribe(mark_document_dirty));
        document_sync_subscriptions_.push_back(store.selection_generation.subscribe(mark_document_dirty));
        document_sync_subscriptions_.push_back(store.active_tool.subscribe(mark_document_dirty));
        document_sync_subscriptions_.push_back(store.align_state_generation.subscribe(mark_document_dirty));
        document_sync_subscriptions_.push_back(store.scale_distance_state_generation.subscribe(mark_document_dirty));
        document_sync_subscriptions_.push_back(store.active_submode.subscribe(mark_document_dirty));
        document_sync_subscriptions_.push_back(store.transform_space.subscribe(mark_document_dirty));
        document_sync_subscriptions_.push_back(store.pivot_mode.subscribe(mark_document_dirty));
        document_sync_subscriptions_.push_back(store.multi_transform_mode.subscribe(mark_document_dirty));
        document_sync_subscriptions_.push_back(
            store.render_settings_generation.subscribe(mark_document_dirty));
        document_sync_subscriptions_.push_back(
            store.viewport_toolbar_generation.subscribe([this](const auto&) {
                toolbar_position_preference_dirty_ = true;
                toolbar_roots_dirty_ = true;
                markDocumentSyncDirty();
                markRenderNeeded(RenderReason::ToolbarLayout);
            }));
        document_sync_subscriptions_.push_back(
            store.language_generation.subscribe(mark_document_dirty));
        document_sync_subscriptions_.push_back(
            store.import_overlay_state.subscribe(mark_document_dirty));
        document_sync_subscriptions_.push_back(store.video_export_overlay_state.subscribe(mark_document_dirty));
        document_sync_subscriptions_.push_back(store.gallery_state.subscribe(mark_document_dirty));
    }

    void RmlViewportOverlay::refreshGTMetricsOverlayFromStore() {
        GTMetricsOverlayState state;
        state.visible = gt_metrics_config_.visible;
        state.x = gt_metrics_config_.x;
        state.y = gt_metrics_config_.y;
        state.show_ssim = gt_metrics_config_.show_ssim;
        state.psnr_text = "--";
        state.ssim_text = "--";
        state.metrics_status = gt_metrics_config_.metrics_status;

        if (state.visible && camera_metrics_ &&
            camera_metrics_->camera_id == gt_metrics_config_.current_camera_id) {
            state.metrics_status = camera_metrics_->status;
            if (state.metrics_status == lfs::vis::AppStore::CameraMetricsStatus::Available) {
                state.psnr_text = std::format("{:.2f}", camera_metrics_->psnr);
                if (state.show_ssim && camera_metrics_->ssim.has_value())
                    state.ssim_text = std::format("{:.4f}", *camera_metrics_->ssim);
            }
        }

        setGTMetricsOverlay(std::move(state));
    }

    bool RmlViewportOverlay::updateToolbarRoots() {
        if (!document_) {
            return false;
        }

        if (toolbar_position_preference_dirty_) {
            viewport_toolbar_position_ = loadViewportToolbarPositionPreference();
            viewport_toolbar_free_y_ = loadViewportToolbarFreeYPreference();
            toolbar_position_preference_dirty_ = false;
            if (viewport_toolbar_position_ != "free") {
                toolbar_drag_active_ = false;
                toolbar_drag_moved_ = false;
            }
        }

        if (!show_secondary_toolbar_) {
            split_top_bar_clearance_ = 0.0f;
        }
        const float top_clearance = show_secondary_toolbar_ ? split_top_bar_clearance_ : 0.0f;
        const bool changed =
            toolbar_roots_dirty_ ||
            std::abs(applied_primary_toolbar_x_ - primary_toolbar_x_) > 0.5f ||
            std::abs(applied_primary_toolbar_width_ - primary_toolbar_width_) > 0.5f ||
            applied_show_secondary_toolbar_ != show_secondary_toolbar_ ||
            std::abs(applied_secondary_toolbar_x_ - secondary_toolbar_x_) > 0.5f ||
            std::abs(applied_secondary_toolbar_width_ - secondary_toolbar_width_) > 0.5f ||
            std::abs(applied_toolbar_top_clearance_ - top_clearance) > 0.5f;
        if (!changed)
            return false;

        if (auto* const content = document_->GetElementById("viewport-content"))
            content->SetClass("split-view", show_secondary_toolbar_);

        const auto apply_root = [&](const char* element_id,
                                    const float x,
                                    const float width,
                                    const bool visible) {
            if (auto* const element = document_->GetElementById(element_id)) {
                element->SetProperty("left", std::format("{:.1f}px", x - viewport_content_offset_));
                element->SetProperty("top", std::format("{:.1f}px", top_clearance));
                element->SetProperty("width", std::format("{:.1f}px", std::max(width, 0.0f)));
                element->SetClass("hidden", !visible);
            }
        };

        apply_root("primary-toolbar-root", primary_toolbar_x_, primary_toolbar_width_, primary_toolbar_width_ > 0.0f);
        apply_root("secondary-toolbar-root",
                   secondary_toolbar_x_,
                   secondary_toolbar_width_,
                   show_secondary_toolbar_ && secondary_toolbar_width_ > 0.0f);
        const auto apply_left_toolbar_offset = [&](const char* element_id, const float x) {
            if (auto* const element = document_->GetElementById(element_id)) {
                element->SetProperty("left", std::format("{:.1f}px", x));
            }
        };
        apply_left_toolbar_offset("primary-utility-toolbar", toolbar_inset_);
        apply_left_toolbar_offset("secondary-utility-toolbar", toolbar_inset_);
        attachToolbarDragListeners();
        updateSourceTransport();
        applyToolbarPosition();
        applied_primary_toolbar_x_ = primary_toolbar_x_;
        applied_primary_toolbar_width_ = primary_toolbar_width_;
        applied_show_secondary_toolbar_ = show_secondary_toolbar_;
        applied_secondary_toolbar_x_ = secondary_toolbar_x_;
        applied_secondary_toolbar_width_ = secondary_toolbar_width_;
        applied_toolbar_top_clearance_ = top_clearance;
        toolbar_roots_dirty_ = false;
        toolbar_rail_layout_dirty_ = true;
        return true;
    }

    bool RmlViewportOverlay::updateToolbarRailLayout() {
        if (!document_ || !rml_context_ || !toolbar_rail_layout_dirty_)
            return false;

        const float top_clearance = show_secondary_toolbar_ ? split_top_bar_clearance_ : 0.0f;
        const float available_height = std::max(0.0f, vp_size_.y - top_clearance - 2.0f * toolbar_inset_);
        auto* const primary_toolbar = document_->GetElementById("primary-utility-toolbar");
        auto* const secondary_toolbar = document_->GetElementById("secondary-utility-toolbar");
        auto* const primary_tools = document_->GetElementById("primary-rail-tools");
        auto* const primary_panels = document_->GetElementById("primary-rail-panels");
        auto* const secondary_tools = document_->GetElementById("secondary-rail-tools");
        auto* const secondary_panels = document_->GetElementById("secondary-rail-panels");

        auto* toolbar = primary_toolbar;
        auto* tools = primary_tools;
        auto* panels = primary_panels;
        if (primary_toolbar_width_ <= 0.0f && show_secondary_toolbar_ && secondary_toolbar) {
            toolbar = secondary_toolbar;
            tools = secondary_tools;
            panels = secondary_panels;
        }
        if (!toolbar || !tools || !panels)
            return false;

        const bool tools_empty = tools->GetNumChildren() == 0;
        const bool panels_empty = panels->GetNumChildren() == 0;
        const bool both_groups_non_empty = !tools_empty && !panels_empty;
        bool changed = false;

        const auto set_class_on_roots = [&](const char* class_name, const bool enabled) {
            bool class_changed = false;
            const auto set_class = [&](Rml::Element* element) {
                if (!element || element->IsClassSet(class_name) == enabled)
                    return;
                element->SetClass(class_name, enabled);
                changed = true;
                class_changed = true;
            };
            set_class(primary_toolbar);
            set_class(secondary_toolbar);
            return class_changed;
        };

        bool classes_changed = false;
        classes_changed |= set_class_on_roots("rail-tools-empty", tools_empty);
        classes_changed |= set_class_on_roots("rail-panels-empty", panels_empty);
        classes_changed |= set_class_on_roots("rail-two-column", false);
        classes_changed |= set_class_on_roots("rail-compact", false);
        if (classes_changed)
            rml_context_->Update();

        const auto natural_height = [&]() {
            return toolbar->GetBox().GetSize(Rml::BoxArea::Border).y;
        };
        if (natural_height() > available_height + 0.5f) {
            if (both_groups_non_empty) {
                if (set_class_on_roots("rail-two-column", true))
                    rml_context_->Update();
                if (natural_height() > available_height + 0.5f) {
                    if (set_class_on_roots("rail-compact", true))
                        rml_context_->Update();
                }
            } else {
                if (set_class_on_roots("rail-compact", true))
                    rml_context_->Update();
            }
        }

        toolbar_rail_layout_dirty_ = false;
        return changed;
    }

    // Stacks the selection bar below the compare bar when both show, and its depth fields one
    // above the other when the bar is too narrow for them side by side.
    bool RmlViewportOverlay::updateSelectionPanelLayout(const bool bars_moved) {
        if (bars_moved)
            rml_context_->Update();
        auto* const block = document_->GetElementById("selection-block");
        if (!block || block->IsClassSet("hidden"))
            return false;

        const float dpi = std::max(rml_context_->GetDensityIndependentPixelRatio(), 0.01f);
        const float available = block->GetBox().GetSize(Rml::BoxArea::Content).x + 0.5f;
        bool changed = false;
        const auto set_class = [&](const char* const name, const bool enabled) {
            if (block->IsClassSet(name) != enabled) {
                block->SetClass(name, enabled);
                changed = true;
            }
        };
        set_class("compact", available < kSelectionToolRowWidthDp * dpi);
        if (changed)
            rml_context_->Update();

        // The labels are translated, so the row is as wide as its fields say.
        auto* const panel = block->QuerySelector(".viewport-selection-panel");
        auto* const fields = block->QuerySelector(".viewport-selection-depth-fields");
        if (panel && fields && fields->IsVisible(true)) {
            const auto& box = panel->GetBox();
            const float gap = fields->GetComputedValues().column_gap().value;
            float row = box.GetSize(Rml::BoxArea::Border).x - box.GetSize(Rml::BoxArea::Content).x - gap;
            for (int i = 0; i < fields->GetNumChildren(); ++i)
                row += fields->GetChild(i)->GetBox().GetSize(Rml::BoxArea::Border).x + gap;
            set_class("narrow", row > available);
        }

        auto* const compare = document_->GetElementById("gt-compare-mode-block");
        if (compare && !compare->IsClassSet("hidden") && compare->IsVisible(true)) {
            const float top = compare->GetOffsetTop() + compare->GetBox().GetSize(Rml::BoxArea::Border).y + 5.0f * dpi;
            changed |= movePx(*block, "top", top);
        } else {
            changed |= clearInline(*block, Rml::PropertyId::Top);
        }
        if (changed)
            rml_context_->Update();
        return changed;
    }

    bool RmlViewportOverlay::updateViewportOverlayPanelLayout() {
        if (!document_ || !rml_context_)
            return false;

        auto* const content = document_->GetElementById("viewport-content");
        if (!content)
            return false;

        const float dpi = std::max(rml_context_->GetDensityIndependentPixelRatio(), 0.01f);
        const bool split_view = show_secondary_toolbar_ || content->IsClassSet("split-view");
        bool changed = false;

        if (split_view) {
            // In independent split view, shared tool overlays span the full top
            // strip symmetrically (RCSS left: 12dp; right: 12dp), and both
            // panes' navigation controls and vertical rails shift cleanly below
            // the measured top-strip height.
            for (const char* const id : {"transform-block",
                                         "selection-block",
                                         "depth-view-block",
                                         "gt-compare-mode-block",
                                         "viewport-export-block"}) {
                auto* const overlay = document_->GetElementById(id);
                if (!overlay)
                    continue;
                changed |= clearInline(*overlay, Rml::PropertyId::Left);
            }
            changed |= updateSelectionPanelLayout(changed);

            const float content_top = content->GetAbsoluteOffset(Rml::BoxArea::Border).y;
            float max_bottom = content_top;
            bool has_visible_top_bar = false;
            for (const char* const id : {"transform-block",
                                         "selection-block",
                                         "depth-view-block",
                                         "gt-compare-mode-block",
                                         "viewport-export-block"}) {
                auto* const overlay = document_->GetElementById(id);
                if (!overlay || overlay->IsClassSet("hidden") || !overlay->IsVisible(true))
                    continue;
                bool measured_child = false;
                for (int i = 0; i < overlay->GetNumChildren(); ++i) {
                    auto* const child = overlay->GetChild(i);
                    if (!child || child->IsClassSet("hidden") || !child->IsVisible(true))
                        continue;
                    const auto offset = child->GetAbsoluteOffset(Rml::BoxArea::Border);
                    const auto size = child->GetBox().GetSize(Rml::BoxArea::Border);
                    if (size.y > 0.5f) {
                        max_bottom = std::max(max_bottom, offset.y + size.y);
                        has_visible_top_bar = true;
                        measured_child = true;
                    }
                }
                if (!measured_child) {
                    const auto offset = overlay->GetAbsoluteOffset(Rml::BoxArea::Border);
                    const auto size = overlay->GetBox().GetSize(Rml::BoxArea::Border);
                    if (size.y > 0.5f) {
                        max_bottom = std::max(max_bottom, offset.y + size.y);
                        has_visible_top_bar = true;
                    }
                }
            }
            const float new_clearance =
                has_visible_top_bar ? std::max(0.0f, max_bottom - content_top + 8.0f * dpi) : 0.0f;
            if (std::abs(new_clearance - split_top_bar_clearance_) > 0.5f) {
                split_top_bar_clearance_ = new_clearance;
                toolbar_roots_dirty_ = true;
                toolbar_rail_layout_dirty_ = true;
                updateToolbarRoots();
                updateViewportContentClasses(dpi);
                applySplitDividerOverlay();
                changed = true;
            }
            return changed;
        }

        if (split_top_bar_clearance_ > 0.0f) {
            split_top_bar_clearance_ = 0.0f;
            toolbar_roots_dirty_ = true;
            toolbar_rail_layout_dirty_ = true;
            updateToolbarRoots();
            updateViewportContentClasses(dpi);
            applySplitDividerOverlay();
            // The rail may take fewer columns now, and the bars start beside it.
            rml_context_->Update();
            updateToolbarRailLayout();
            changed = true;
        }

        const float content_left = content->GetAbsoluteOffset(Rml::BoxArea::Border).x;
        float toolbar_right = -1.0f;
        if (auto* const toolbar = document_->GetElementById("primary-utility-toolbar");
            toolbar && toolbar->GetParentNode() && !toolbar->GetParentNode()->IsClassSet("hidden")) {
            const auto offset = toolbar->GetAbsoluteOffset(Rml::BoxArea::Border);
            const auto size = toolbar->GetBox().GetSize(Rml::BoxArea::Border);
            toolbar_right = offset.x + size.x;
        }

        const float panel_left = toolbar_right < 0.0f
                                     ? -1.0f
                                     : toolbar_right - content_left + 8.0f * dpi;
        for (const char* const id : {"transform-block",
                                     "selection-block",
                                     "depth-view-block",
                                     "gt-compare-mode-block",
                                     "viewport-export-block"}) {
            auto* const overlay = document_->GetElementById(id);
            if (!overlay)
                continue;

            if (panel_left < 0.0f) {
                const auto* const current = overlay->GetProperty("left");
                if (!current || current->ToString() != "12dp") {
                    overlay->SetProperty("left", "12dp");
                    changed = true;
                }
            } else {
                changed |= movePx(*overlay, "left", panel_left);
            }
        }
        changed |= updateSelectionPanelLayout(changed);
        return changed;
    }

    float RmlViewportOverlay::toolbarFreeGap(const float toolbar_height) const {
        const float top_clearance = show_secondary_toolbar_ ? split_top_bar_clearance_ : 0.0f;
        const float nav_height = std::max(0.0f, vp_size_.y - top_clearance);
        return std::min(toolbar_inset_,
                        std::max(0.0f, (nav_height - std::max(toolbar_height, 0.0f)) * 0.5f));
    }

    float RmlViewportOverlay::toolbarFreeTravel(const float toolbar_height) const {
        const float top_clearance = show_secondary_toolbar_ ? split_top_bar_clearance_ : 0.0f;
        const float nav_height = std::max(0.0f, vp_size_.y - top_clearance);
        const float gap = toolbarFreeGap(toolbar_height);
        return std::max(0.0f, nav_height - 2.0f * gap - std::max(toolbar_height, 0.0f));
    }

    float RmlViewportOverlay::toolbarFreeTop(const float toolbar_height) const {
        return toolbarFreeGap(toolbar_height) +
               std::clamp(viewport_toolbar_free_y_, 0.0f, 1.0f) *
                   toolbarFreeTravel(toolbar_height);
    }

    bool RmlViewportOverlay::applyToolbarPosition() {
        if (!document_)
            return false;

        const bool mode_changed =
            applied_viewport_toolbar_position_ != viewport_toolbar_position_;
        const bool drag_state_changed =
            applied_toolbar_drag_active_ != toolbar_drag_active_;
        bool changed = mode_changed || drag_state_changed;

        if (mode_changed || drag_state_changed) {
            const auto apply_root_classes = [&](const char* element_id) {
                if (auto* const root = document_->GetElementById(element_id)) {
                    root->SetClass("toolbar-position-top", viewport_toolbar_position_ == "top");
                    root->SetClass("toolbar-position-centered", viewport_toolbar_position_ == "centered");
                    root->SetClass("toolbar-position-free", viewport_toolbar_position_ == "free");
                    root->SetClass("toolbar-dragging", toolbar_drag_active_);
                }
            };
            apply_root_classes("primary-toolbar-root");
            apply_root_classes("secondary-toolbar-root");
        }

        float fallback_height = 0.0f;
        if (auto* const primary = document_->GetElementById("primary-utility-toolbar"))
            fallback_height = primary->GetBox().GetSize(Rml::BoxArea::Border).y;

        const auto apply_toolbar = [&](const char* element_id, float& applied_top) {
            auto* const toolbar = document_->GetElementById(element_id);
            if (!toolbar)
                return;

            if (viewport_toolbar_position_ == "centered") {
                if (mode_changed)
                    toolbar->RemoveProperty("margin-top");
                applied_top = std::numeric_limits<float>::quiet_NaN();
                return;
            }

            float height = toolbar->GetBox().GetSize(Rml::BoxArea::Border).y;
            if (height <= 0.0f)
                height = fallback_height;
            const float top = viewport_toolbar_position_ == "free" ? toolbarFreeTop(height) : toolbar_inset_;
            if (!std::isfinite(applied_top) || std::abs(applied_top - top) > 0.25f) {
                toolbar->SetProperty("margin-top", std::format("{:.1f}px", top));
                applied_top = top;
                changed = true;
            }
        };
        apply_toolbar("primary-utility-toolbar", applied_primary_toolbar_top_);
        apply_toolbar("secondary-utility-toolbar", applied_secondary_toolbar_top_);

        applied_viewport_toolbar_position_ = viewport_toolbar_position_;
        applied_toolbar_drag_active_ = toolbar_drag_active_;
        return changed;
    }

    void RmlViewportOverlay::attachToolbarDragListeners() {
        if (!document_)
            return;

        const auto attach = [&](const char* element_id, Rml::Element*& cached) {
            auto* const handle = document_->GetElementById(element_id);
            if (!handle || handle == cached)
                return;
            handle->AddEventListener(Rml::EventId::Dragstart, &toolbar_drag_listener_);
            handle->AddEventListener(Rml::EventId::Drag, &toolbar_drag_listener_);
            handle->AddEventListener(Rml::EventId::Dragend, &toolbar_drag_listener_);
            cached = handle;
        };
        attach("primary-utility-toolbar-handle", primary_toolbar_drag_handle_);
        attach("secondary-utility-toolbar-handle", secondary_toolbar_drag_handle_);
    }

    void RmlViewportOverlay::resetToolbarDragListeners() {
        if (toolbar_drag_moved_ && viewport_toolbar_position_ == "free")
            saveViewportToolbarFreeYPreference(viewport_toolbar_free_y_);
        primary_toolbar_drag_handle_ = nullptr;
        secondary_toolbar_drag_handle_ = nullptr;
        toolbar_drag_active_ = false;
        applied_toolbar_drag_active_ = false;
        toolbar_drag_moved_ = false;
        applied_viewport_toolbar_position_.clear();
        applied_primary_toolbar_top_ = std::numeric_limits<float>::quiet_NaN();
        applied_secondary_toolbar_top_ = std::numeric_limits<float>::quiet_NaN();
    }

    void RmlViewportOverlay::ToolbarDragListener::ProcessEvent(Rml::Event& event) {
        if (owner)
            owner->onToolbarDrag(event);
    }

    void RmlViewportOverlay::onToolbarDrag(Rml::Event& event) {
        if (viewport_toolbar_position_ != "free")
            return;

        const auto type = event.GetId();
        const float mouse_y = event.GetParameter("mouse_y", 0.0f);
        if (type == Rml::EventId::Dragstart) {
            auto* const handle = event.GetCurrentElement();
            auto* const toolbar = handle ? handle->GetParentNode() : nullptr;
            if (!toolbar ||
                (toolbar->GetId() != "primary-utility-toolbar" &&
                 toolbar->GetId() != "secondary-utility-toolbar")) {
                return;
            }
            toolbar_drag_active_ = true;
            toolbar_drag_moved_ = false;
            const float root_top = toolbar->GetParentNode()
                                       ? toolbar->GetParentNode()->GetAbsoluteOffset(Rml::BoxArea::Border).y
                                       : 0.0f;
            toolbar_drag_start_top_ = toolbar->GetAbsoluteOffset(Rml::BoxArea::Border).y - root_top;
            toolbar_drag_start_mouse_y_ = mouse_y;
            applyToolbarPosition();
            markRenderNeeded(RenderReason::PointerDrag);
            event.StopPropagation();
        } else if (type == Rml::EventId::Drag && toolbar_drag_active_) {
            auto* const handle = event.GetCurrentElement();
            auto* const toolbar = handle ? handle->GetParentNode() : nullptr;
            if (!toolbar)
                return;
            const float height = toolbar->GetBox().GetSize(Rml::BoxArea::Border).y;
            const float travel = toolbarFreeTravel(height);
            const float desired_top = toolbar_drag_start_top_ +
                                      (mouse_y - toolbar_drag_start_mouse_y_);
            const float next_y = travel > 0.0f
                                     ? std::clamp(
                                           (desired_top - toolbarFreeGap(height)) / travel,
                                           0.0f,
                                           1.0f)
                                     : 0.5f;
            if (std::abs(next_y - viewport_toolbar_free_y_) > 0.0001f) {
                viewport_toolbar_free_y_ = next_y;
                toolbar_drag_moved_ = true;
                applyToolbarPosition();
                markRenderNeeded(RenderReason::PointerDrag);
            }
            event.StopPropagation();
        } else if (type == Rml::EventId::Dragend && toolbar_drag_active_) {
            toolbar_drag_active_ = false;
            applyToolbarPosition();
            if (toolbar_drag_moved_)
                saveViewportToolbarFreeYPreference(viewport_toolbar_free_y_);
            toolbar_drag_moved_ = false;
            markRenderNeeded(RenderReason::PointerDrag);
            event.StopPropagation();
        }
    }

    void RmlViewportOverlay::updateViewportContentOffset() {
        if (!document_ || !viewport_content_offset_dirty_)
            return;
        if (auto* const element = document_->GetElementById("viewport-content")) {
            element->SetProperty("left", std::format("{:.1f}px", viewport_content_offset_));
        }
        if (auto* const border = document_->GetElementById("left-frame-border"))
            border->SetProperty("left", std::format("{:.1f}px", viewport_content_offset_));
        applySplitDividerOverlay();
        applyProjectDragOverlay();
        viewport_content_offset_dirty_ = false;
    }

    void RmlViewportOverlay::updateViewportContentClasses(const float dp_ratio) {
        auto* const content = document_ ? document_->GetElementById("viewport-content") : nullptr;
        if (!content)
            return;
        const float width_dp = (vp_size_.x - viewport_content_offset_) / dp_ratio;
        const float height_dp = vp_size_.y / dp_ratio;
        content->SetClass("viewport-cramped",
                          width_dp < kCrampedViewportWidthDp || height_dp < kCrampedViewportHeightDp);
        const float top_clearance = show_secondary_toolbar_ ? split_top_bar_clearance_ : 0.0f;
        const float gizmo_avail_height = std::max(0.0f, vp_size_.y - top_clearance);
        const auto update_gizmo = [&](const char* id, const float width) {
            if (auto* root = document_->GetElementById(id)) {
                root->SetClass("gizmo-cramped", !viewportGizmoFits(width, gizmo_avail_height, dp_ratio));
                root->SetClass("speed-cramped", gizmo_avail_height < 190.0f * dp_ratio);
            }
        };
        update_gizmo("primary-toolbar-root", primary_toolbar_width_);
        update_gizmo("secondary-toolbar-root", secondary_toolbar_width_);
    }

    void RmlViewportOverlay::applySplitDividerOverlay() {
        if (!document_) {
            return;
        }

        if (auto* const overlay = document_->GetElementById("split-divider-overlay")) {
            const float effective_clearance = effectiveSplitDividerClearance();
            overlay->SetClass("hidden", !split_divider_overlay_.visible);
            overlay->SetProperty("left", std::format("{:.1f}px", split_divider_overlay_.x - viewport_content_offset_));
            overlay->SetProperty("top", std::format("{:.1f}px", split_divider_overlay_.y + effective_clearance));
            overlay->SetProperty("width", std::format("{:.1f}px", std::max(split_divider_overlay_.width, 0.0f)));
            overlay->SetProperty("height", std::format("{:.1f}px",
                                                       std::max(split_divider_overlay_.height - effective_clearance, 0.0f)));
            markRenderNeeded(RenderReason::SplitDivider);
        }
        const auto apply_name = [&](const char* id, const std::string& name, float right) {
            if (auto* element = document_->GetElementById(id)) {
                element->SetClass("hidden", name.empty());
                element->SetInnerRML(Rml::StringUtilities::EncodeRml(name));
                element->SetProperty("right", std::format("{:.1f}px", vp_size_.x - right));
                element->SetProperty("bottom", std::format("{:.1f}px", vp_size_.y - split_divider_overlay_.name_bottom));
                element->SetProperty("max-width", std::format("{:.1f}px", split_divider_overlay_.name_max_width));
            }
        };
        apply_name("comparison-name-left", split_divider_overlay_.left_name, split_divider_overlay_.left_name_right);
        apply_name("comparison-name-right", split_divider_overlay_.right_name, split_divider_overlay_.right_name_right);
    }

    bool RmlViewportOverlay::updateSplitDividerToolbarClearance() {
        if (!document_ || !split_divider_overlay_.visible)
            return false;
        auto* divider = document_->GetElementById("split-divider-overlay");
        if (!divider)
            return false;

        const auto divider_offset = divider->GetAbsoluteOffset(Rml::BoxArea::Border);
        const float top = divider_offset.y - effectiveSplitDividerClearance();
        const float dpi = rml_context_ ? std::max(rml_context_->GetDensityIndependentPixelRatio(), 0.01f) : 1.0f;
        float clearance = 0.0f;
        const auto accumulate_overlap = [&](Rml::Element* const element, const float pad) {
            if (!element || element->IsClassSet("hidden") || !element->IsVisible(true))
                return;
            const auto offset = element->GetAbsoluteOffset(Rml::BoxArea::Border);
            const auto size = element->GetBox().GetSize(Rml::BoxArea::Border);
            if (size.y <= 0.5f)
                return;
            if (offset.x < divider_offset.x + split_divider_overlay_.width &&
                offset.x + size.x > divider_offset.x) {
                clearance = std::max(clearance, offset.y + size.y - top + pad);
            }
        };
        for (const auto* id : {"primary-align-toolbar", "primary-scale-distance-toolbar",
                               "secondary-align-toolbar", "secondary-scale-distance-toolbar"}) {
            accumulate_overlap(document_->GetElementById(id), 0.0f);
        }
        // In GT Comparison and Node Comparison modes, shared top overlays (such
        // as #gt-compare-mode-block) can straddle the split divider even when
        // independent dual split mode is inactive.
        for (const auto* id : {"gt-compare-mode-block", "depth-view-block",
                               "selection-block", "transform-block", "viewport-export-block"}) {
            auto* const overlay = document_->GetElementById(id);
            if (!overlay || overlay->IsClassSet("hidden") || !overlay->IsVisible(true))
                continue;
            bool checked_child = false;
            for (int i = 0; i < overlay->GetNumChildren(); ++i) {
                auto* const child = overlay->GetChild(i);
                if (!child || child->IsClassSet("hidden") || !child->IsVisible(true))
                    continue;
                accumulate_overlap(child, 5.0f * dpi);
                checked_child = true;
            }
            if (!checked_child) {
                accumulate_overlap(overlay, 5.0f * dpi);
            }
        }

        if (std::abs(clearance - split_divider_toolbar_clearance_) < 0.5f)
            return false;
        split_divider_toolbar_clearance_ = clearance;
        applySplitDividerOverlay();
        return true;
    }

    void RmlViewportOverlay::applyGTMetricsOverlay() {
        if (!document_) {
            return;
        }

        const auto metric_text = [](const std::string& text) -> Rml::String {
            return text.empty() ? Rml::String("--") : Rml::String(text);
        };
        bool touched = false;
        if (auto* const overlay = document_->GetElementById("gt-metrics-overlay")) {
            overlay->SetClass("hidden", !gt_metrics_overlay_.visible);
            overlay->SetProperty("left", std::format("{:.1f}px", gt_metrics_overlay_.x));
            overlay->SetProperty("top", std::format("{:.1f}px", gt_metrics_overlay_.y));
            touched = true;
        }
        if (auto* const psnr = document_->GetElementById("gt-metrics-psnr")) {
            psnr->SetInnerRML(metric_text(gt_metrics_overlay_.psnr_text));
            touched = true;
        }
        if (auto* const ssim_row = document_->GetElementById("gt-metrics-ssim-row")) {
            ssim_row->SetClass("hidden", !gt_metrics_overlay_.show_ssim);
            touched = true;
        }
        if (auto* const ssim = document_->GetElementById("gt-metrics-ssim")) {
            ssim->SetInnerRML(metric_text(gt_metrics_overlay_.ssim_text));
            touched = true;
        }
        if (auto* const reason = document_->GetElementById("gt-metrics-training-required")) {
            reason->SetClass("hidden", gt_metrics_overlay_.metrics_status !=
                                           lfs::vis::AppStore::CameraMetricsStatus::NeedsInitializedTrainingSession);
            touched = true;
        }
        if (auto* const reason = document_->GetElementById("gt-metrics-calculation-failed")) {
            reason->SetClass("hidden", gt_metrics_overlay_.metrics_status !=
                                           lfs::vis::AppStore::CameraMetricsStatus::CalculationFailed);
            touched = true;
        }

        if (touched)
            markRenderNeeded(RenderReason::GTMetrics);
    }

    void RmlViewportOverlay::applyLodStatsOverlay() {
        if (!document_) {
            return;
        }

        const auto value_text = [](const std::string& text) -> Rml::String {
            return text.empty() ? Rml::String("--") : Rml::String(text);
        };
        bool touched = false;
        if (auto* const overlay = document_->GetElementById("lod-stats-overlay")) {
            overlay->SetClass("hidden", !lod_stats_overlay_.visible);
            overlay->SetProperty("left", std::format("{:.1f}px", lod_stats_overlay_.x));
            overlay->SetProperty("top", std::format("{:.1f}px", lod_stats_overlay_.y));
            touched = true;
        }
        const auto set_text = [&](const char* id, const std::string& text) {
            if (auto* const element = document_->GetElementById(id)) {
                element->SetInnerRML(value_text(text));
                touched = true;
            }
        };
        set_text("lod-stats-status", lod_stats_overlay_.status_text);
        set_text("lod-stats-selected", lod_stats_overlay_.selected_text);
        set_text("lod-stats-budget", lod_stats_overlay_.budget_text);
        set_text("lod-stats-model", lod_stats_overlay_.model_text);
        set_text("lod-stats-tree", lod_stats_overlay_.tree_text);
        set_text("lod-stats-traversal", lod_stats_overlay_.traversal_text);
        set_text("lod-stats-stop", lod_stats_overlay_.stop_text);
        set_text("lod-stats-chunks", lod_stats_overlay_.chunks_text);
        set_text("lod-stats-cache", lod_stats_overlay_.cache_text);
        set_text("lod-stats-selector", lod_stats_overlay_.selector_text);
        set_text("lod-stats-pixel", lod_stats_overlay_.pixel_text);
        set_text("lod-stats-render", lod_stats_overlay_.render_text);
        set_text("lod-stats-foveation", lod_stats_overlay_.foveation_text);
        set_text("lod-stats-hash", lod_stats_overlay_.hash_text);

        if (touched)
            markRenderNeeded(RenderReason::LodStats);
    }

    void RmlViewportOverlay::setProjectDragOverlay(ProjectDragOverlayState state) {
        if (project_drag_overlay_.visible == state.visible &&
            project_drag_overlay_.gallery_scene == state.gallery_scene &&
            project_drag_overlay_.label == state.label) {
            return;
        }
        project_drag_overlay_ = std::move(state);
        applyProjectDragOverlay();
        markRenderNeeded(RenderReason::ProjectDrag);
    }

    void RmlViewportOverlay::applyProjectDragOverlay() {
        if (!document_)
            return;

        if (auto* const overlay = document_->GetElementById("project-drop-overlay")) {
            overlay->SetClass("hidden", !project_drag_overlay_.visible);
        }
        if (auto* const title = document_->GetElementById("project-drop-title"))
            title->SetClass("hidden", project_drag_overlay_.gallery_scene);
        if (auto* const title = document_->GetElementById("gallery-drop-title"))
            title->SetClass("hidden", !project_drag_overlay_.gallery_scene);
        if (auto* const label = document_->GetElementById("project-drop-label")) {
            label->SetInnerRML(
                Rml::StringUtilities::EncodeRml(project_drag_overlay_.label));
        }
    }

    void RmlViewportOverlay::processInput(const PanelInputState& input, std::function<bool(float, float)> pointer_blocker) {
        if (rml_manager_ && rml_context_ && rml_manager_->routeInput(rml_context_, input, [this](const PanelInputState& event) { processInput(event); }, false, std::move(pointer_blocker)))
            return;
        wants_input_ = false;
        cursor_request_ = {};
        if (!rml_context_ || !document_)
            return;
        // The pointer rests on the dragged field; its tooltip would cover the panel.
        const auto* const input_controller = InputController::instance();
        const bool value_drag = input_controller && input_controller->isValueDragActive();
        if (vp_size_.x <= 0 || vp_size_.y <= 0)
            return;
        if (rml_manager_) {
            rml_manager_->trackContextFrame(rml_context_,
                                            static_cast<int>(vp_pos_.x - screen_origin_.x),
                                            static_cast<int>(vp_pos_.y - screen_origin_.y));
        }
        const bool external_mouse_capture = guiFocusState().want_capture_mouse;

        const float mx = input.mouse_x - vp_pos_.x;
        const float my = input.mouse_y - vp_pos_.y;
        const int mods = sdlModsToRml(input.key_ctrl, input.key_shift,
                                      input.key_alt, input.key_super);
        const int rml_mx = static_cast<int>(mx);
        const int rml_my = static_cast<int>(my);

        const bool was_inside = mouse_pos_valid_ &&
                                last_mouse_x_ >= 0 && last_mouse_x_ < static_cast<int>(vp_size_.x) &&
                                last_mouse_y_ >= 0 && last_mouse_y_ < static_cast<int>(vp_size_.y);
        const bool is_inside = rml_mx >= 0 && rml_mx < static_cast<int>(vp_size_.x) &&
                               rml_my >= 0 && rml_my < static_cast<int>(vp_size_.y);
        const bool mouse_moved =
            !mouse_pos_valid_ || rml_mx != last_mouse_x_ || rml_my != last_mouse_y_;
        const bool mouse_clicked =
            input.mouse_clicked[0] || input.mouse_clicked[1] || input.mouse_clicked[2];
        const bool pointer_event =
            input.mouse_clicked[0] || input.mouse_released[0] ||
            input.mouse_clicked[1] || input.mouse_released[1] ||
            input.mouse_clicked[2] || input.mouse_released[2] ||
            input.mouse_wheel != 0.0f;
        const bool any_mouse_down =
            input.mouse_down[0] || input.mouse_down[1] || input.mouse_down[2];
        const bool keyboard_event =
            !input.keys_pressed.empty() || !input.input_events.empty();
        bool vram_drag_capture = vram_hud_ && vram_hud_->isCapturingPointer();
        bool toolbar_drag_capture = toolbar_drag_active_;
        const bool pointer_drag =
            any_mouse_down &&
            (overlay_owns_pointer_drag_ || vram_drag_capture || toolbar_drag_capture);
        auto* const focused_before = rml_context_->GetFocusElement();
        const bool focused_text_target = rml_input::wantsTextInput(focused_before);
        if (mouse_pos_valid_ && !mouse_moved && !pointer_event && !pointer_drag &&
            !keyboard_event && !vram_drag_capture && !toolbar_drag_capture) {
            wants_input_ = hovered_interactive_ || focused_text_target;
            auto* const hover = hovered_interactive_ ? rml_context_->GetHoverElement() : nullptr;
            const auto* const hover_root = viewportOverlayHoverRoot(hover);
            if (hovered_interactive_) {
                guiFocusState().want_capture_mouse = true;
                if (hover) {
                    cursor_request_ = rmlCursorRequestForName(hover->GetProperty<Rml::String>("cursor"));
                    if (value_drag)
                        tooltip_.setHover({}, nullptr);
                    else
                        tooltip_.setHover(resolveRmlTooltip(hover), hover_root ? hover_root : hover);
                }
            } else {
                tooltip_.setHover({}, nullptr);
            }
            publishOverlayTextFocus(focused_before);
            return;
        }
        auto* const point_element = is_inside
                                        ? rml_context_->GetElementAtPoint(Rml::Vector2f(
                                              static_cast<float>(rml_mx),
                                              static_cast<float>(rml_my)))
                                        : nullptr;
        const bool point_interactive = viewportOverlayHoverRoot(point_element) != nullptr;
        bool has_interactive_button_down = false;
        const bool has_interactive_button_event = std::any_of(
            input.mouse_button_events.begin(), input.mouse_button_events.end(), [&](const auto& event) {
                if (event.button >= 3)
                    return false;
                const float event_x = event.x - vp_pos_.x;
                const float event_y = event.y - vp_pos_.y;
                if (event_x < 0.0f || event_y < 0.0f ||
                    event_x >= vp_size_.x || event_y >= vp_size_.y)
                    return false;
                const bool interactive = viewportOverlayHoverRoot(rml_context_->GetElementAtPoint(
                                             Rml::Vector2f(event_x, event_y))) != nullptr;
                if (interactive && event.down)
                    has_interactive_button_down = true;
                return interactive;
            });
        if (has_interactive_button_down || (mouse_clicked && point_interactive))
            overlay_owns_pointer_drag_ = true;
        const bool overlay_drag_capture = overlay_owns_pointer_drag_;
        const bool effective_pointer_drag =
            any_mouse_down &&
            (overlay_drag_capture || vram_drag_capture || toolbar_drag_capture);
        const bool hover_target_changed = point_element != last_hover_element_;
        if (focused_text_target &&
            mouse_clicked &&
            is_inside &&
            !isElementOrDescendantOf(point_element, focused_before)) {
            focused_before->Blur();
            markRenderNeeded(RenderReason::Keyboard);
        }
        if (external_mouse_capture && !point_interactive && !hovered_interactive_ &&
            !overlay_drag_capture && !vram_drag_capture && !toolbar_drag_capture &&
            !has_interactive_button_event) {
            tooltip_.setHover({}, nullptr);
            return;
        }
        const bool should_process_mouse_move =
            (mouse_moved || pointer_event) &&
            (was_inside || is_inside || overlay_drag_capture || vram_drag_capture || toolbar_drag_capture) &&
            (pointer_event || effective_pointer_drag || hover_target_changed ||
             hovered_interactive_ || was_inside != is_inside || overlay_drag_capture ||
             vram_drag_capture || toolbar_drag_capture) &&
            (is_inside || hovered_interactive_ || was_inside != is_inside ||
             overlay_drag_capture || vram_drag_capture || toolbar_drag_capture);
        if (should_process_mouse_move) {
            mouse_pos_valid_ = true;
            last_mouse_x_ = rml_mx;
            last_mouse_y_ = rml_my;
            auto* const prev_hover = rml_context_->GetHoverElement();
            const auto* const prev_hover_root = viewportOverlayHoverRoot(prev_hover);
            rml_context_->ProcessMouseMove(rml_mx, rml_my, mods);
            auto* const next_hover = rml_context_->GetHoverElement();
            const auto* const next_hover_root = viewportOverlayHoverRoot(next_hover);
            if (pointer_event || effective_pointer_drag || vram_drag_capture || toolbar_drag_capture ||
                was_inside != is_inside || next_hover_root != prev_hover_root) {
                if (input.mouse_wheel != 0.0f && (point_interactive || hovered_interactive_ || effective_pointer_drag))
                    markRenderNeeded(RenderReason::PointerWheel);
                if (has_interactive_button_event ||
                    ((point_interactive || hovered_interactive_ || effective_pointer_drag) &&
                     (input.mouse_clicked[0] || input.mouse_released[0] ||
                      input.mouse_clicked[1] || input.mouse_released[1] ||
                      input.mouse_clicked[2] || input.mouse_released[2])))
                    markRenderNeeded(RenderReason::PointerButton);
                if (effective_pointer_drag || vram_drag_capture || toolbar_drag_capture)
                    markRenderNeeded(RenderReason::PointerDrag);
                if (was_inside != is_inside || next_hover_root != prev_hover_root)
                    markRenderNeeded(RenderReason::PointerHover);
            }
        } else if (mouse_moved &&
                   (was_inside || is_inside || vram_drag_capture || toolbar_drag_capture)) {
            mouse_pos_valid_ = true;
            last_mouse_x_ = rml_mx;
            last_mouse_y_ = rml_my;
        }
        last_hover_element_ = point_element;

        auto* const hover = should_process_mouse_move ? rml_context_->GetHoverElement()
                                                      : point_element;
        const auto* const hover_root = viewportOverlayHoverRoot(hover);
        const bool over_interactive = is_inside && hover_root != nullptr;
        hovered_interactive_ = over_interactive;
        if (over_interactive && hover)
            cursor_request_ = rmlCursorRequestForName(hover->GetProperty<Rml::String>("cursor"));

        bool replayed_button_events = false;
        for (const auto& event : input.mouse_button_events) {
            if (event.button >= 3)
                continue;
            const float event_x = event.x - vp_pos_.x;
            const float event_y = event.y - vp_pos_.y;
            const bool event_inside = event_x >= 0.0f && event_x < vp_size_.x &&
                                      event_y >= 0.0f && event_y < vp_size_.y;
            const auto* const event_element = event_inside
                                                  ? rml_context_->GetElementAtPoint(
                                                        Rml::Vector2f(event_x, event_y))
                                                  : nullptr;
            if (event.down && event.button == 0 && event_inside &&
                !rml_input::isSelectRelatedElement(event_element)) {
                if (rml_input::hideOpenSelectBoxes(*rml_context_))
                    markRenderNeeded(RenderReason::PointerButton);
            }
            if (!overlay_drag_capture && !vram_drag_capture && !toolbar_drag_capture &&
                viewportOverlayHoverRoot(event_element) == nullptr)
                continue;
            rml_context_->ProcessMouseMove(static_cast<int>(event_x),
                                           static_cast<int>(event_y), mods);
            markRenderNeeded(RenderReason::PointerButton);
            if (event.down)
                rml_context_->ProcessMouseButtonDown(event.button, mods);
            else
                rml_context_->ProcessMouseButtonUp(event.button, mods);
            replayed_button_events = true;
        }

        if (!replayed_button_events && input.mouse_clicked[0] && is_inside &&
            !rml_input::isSelectRelatedElement(point_element)) {
            if (rml_input::hideOpenSelectBoxes(*rml_context_))
                markRenderNeeded(RenderReason::PointerButton);
        }

        if (over_interactive || overlay_drag_capture || vram_drag_capture || toolbar_drag_capture ||
            replayed_button_events) {
            wants_input_ = true;
            guiFocusState().want_capture_mouse = true;

            if (!replayed_button_events &&
                (over_interactive || overlay_drag_capture || vram_drag_capture || toolbar_drag_capture)) {
                if (input.mouse_clicked[0]) {
                    markRenderNeeded(RenderReason::PointerButton);
                    rml_context_->ProcessMouseButtonDown(0, mods);
                }
                if (input.mouse_released[0]) {
                    markRenderNeeded(RenderReason::PointerButton);
                    rml_context_->ProcessMouseButtonUp(0, mods);
                }
                if (input.mouse_clicked[1]) {
                    markRenderNeeded(RenderReason::PointerButton);
                    rml_context_->ProcessMouseButtonDown(1, mods);
                }
                if (input.mouse_released[1]) {
                    markRenderNeeded(RenderReason::PointerButton);
                    rml_context_->ProcessMouseButtonUp(1, mods);
                }
            }
            if (input.mouse_wheel != 0.0f) {
                markRenderNeeded(RenderReason::PointerWheel);
                rml_context_->ProcessMouseWheel(
                    Rml::Vector2f(-input.mouse_wheel_x, -input.mouse_wheel), mods);
            }

            if (value_drag)
                tooltip_.setHover({}, nullptr);
            else if (hover)
                tooltip_.setHover(resolveRmlTooltip(hover), hover_root ? hover_root : hover);
        } else {
            tooltip_.setHover({}, nullptr);
        }
        if (!any_mouse_down)
            overlay_owns_pointer_drag_ = false;

        // Focused scrub fields and selects need keys too, including when the
        // pointer leaves the overlay. Only text controls request text input.
        if (auto* focused = rml_context_->GetFocusElement()) {
            if (publishOverlayTextFocus(focused) ||
                (keyboard_event && rml_input::hasFocusedKeyboardTarget(focused))) {
                wants_input_ = true;
                auto* const handler = rml_manager_ ? rml_manager_->getTextInputHandler() : nullptr;
                for (const auto& event : input.input_events) {
                    const bool composing = handler && handler->isComposing();
                    if (event.kind == FrameInputEventKind::KeyDown &&
                        event.scancode == SDL_SCANCODE_ESCAPE &&
                        rml_input::shouldCancelOnEscape(rml_context_->GetFocusElement(), composing)) {
                        if (rml_input::cancelFocusedElement(*rml_context_))
                            markRenderNeeded(RenderReason::Keyboard);
                    } else if (rml_input::processKeyboardEvent(*rml_context_, event, handler)) {
                        markRenderNeeded(RenderReason::Keyboard);
                    }
                }
            }
        }
    }

    bool RmlViewportOverlay::blocksPointer(const double screen_x, const double screen_y) const {
        if (!rml_context_ || !document_ || vp_size_.x <= 0 || vp_size_.y <= 0) {
            return false;
        }

        const float local_x = static_cast<float>(screen_x) - vp_pos_.x;
        const float local_y = static_cast<float>(screen_y) - vp_pos_.y;
        if (local_x < 0.0f || local_x >= vp_size_.x || local_y < 0.0f || local_y >= vp_size_.y) {
            return false;
        }

        auto* const hover = rml_context_->GetElementAtPoint(Rml::Vector2f(local_x, local_y));
        return isInteractiveViewportOverlayElement(hover);
    }

    void RmlViewportOverlay::ensureBodyDataModelBound(Rml::Element* body) {
        if (!body)
            return;

        const auto data_model = body->GetAttribute<Rml::String>("data-model", "");
        if (data_model.empty() || body->GetDataModel())
            return;

        auto* existing = document_->GetElementById("dm-root");
        if (existing) {
            if (existing->GetDataModel())
                return;

            // Wrapper exists but binding is stale (data model was rebuilt).
            // Restore the original unbound body markup instead of recycling
            // the live subtree, which may already contain expanded data-for views.
            if (!body_template_rml_.empty()) {
                resetToolbarDragListeners();
                body->SetInnerRML(Rml::String(body_template_rml_));
                toolbar_roots_dirty_ = true;
            } else {
                LOG_WARN("RmlViewportOverlay: missing body template for stale data-model rebind");
                body->RemoveChild(existing);
            }
            markRenderNeeded(RenderReason::DataModelBinding);
        }

        // RmlUI does not rebind data-model when the attribute is set after
        // document load. Reattaching the subtree through a wrapper element
        // forces the binding pass.
        auto wrapper_ptr = document_->CreateElement("div");
        wrapper_ptr->SetId("dm-root");
        wrapper_ptr->SetAttribute("data-model", data_model);
        wrapper_ptr->SetProperty("position", "relative");
        wrapper_ptr->SetProperty("width", "100%");
        wrapper_ptr->SetProperty("height", "100%");
        auto* wrapper = body->AppendChild(std::move(wrapper_ptr));
        if (!wrapper) {
            LOG_ERROR("RmlViewportOverlay: AppendChild failed for data-model wrapper");
            return;
        }
        markRenderNeeded(RenderReason::DataModelBinding);

        std::vector<Rml::Element*> children_to_move;
        children_to_move.reserve(body->GetNumChildren());
        for (int i = 0; i < body->GetNumChildren(); ++i) {
            auto* child = body->GetChild(i);
            if (child != wrapper)
                children_to_move.push_back(child);
        }
        for (auto* child : children_to_move)
            wrapper->AppendChild(body->RemoveChild(child));

        viewport_content_offset_dirty_ = true;
        toolbar_roots_dirty_ = true;
        updateViewportContentOffset();
        applyGTMetricsOverlay();
        applySplitDividerOverlay();
        applyLodStatsOverlay();
        applyProjectDragOverlay();
        applySideDocks();
        attachToolbarDragListeners();
        updateSourceTransport();
        if (vram_hud_)
            vram_hud_->onDocumentLoaded(document_);
    }

    bool RmlViewportOverlay::applyFrameTooltip() {
        if (!document_)
            return false;
        if (!body_el_)
            body_el_ = document_->GetElementById("overlay-body");
        return tooltip_.apply(body_el_,
                              last_mouse_x_, last_mouse_y_,
                              static_cast<int>(vp_size_.x),
                              static_cast<int>(vp_size_.y));
    }

    void RmlViewportOverlay::queueCachedVulkanContext(const bool refresh_cache) {
        if (!rml_manager_ || !rml_manager_->getVulkanRenderInterface())
            return;
        const float x = vp_pos_.x - screen_origin_.x;
        const float y = vp_pos_.y - screen_origin_.y;
        const int w = static_cast<int>(vp_size_.x);
        const int h = static_cast<int>(vp_size_.y);
        rml_manager_->queueCachedVulkanContext({
            .context = rml_context_,
            .cache = &direct_cache_,
            .cache_width = w,
            .cache_height = h,
            .offset_x = x,
            .offset_y = y,
            .draw_width = vp_size_.x,
            .draw_height = vp_size_.y,
            .refresh = refresh_cache,
            .foreground = false,
            .clip_enabled = true,
            .clip = {
                .x1 = x,
                .y1 = y,
                .x2 = x + vp_size_.x,
                .y2 = y + vp_size_.y,
            },
        });
    }

    void RmlViewportOverlay::renderFrostedGlass() {
        if (viewport_chrome_style_ != "frosted" || !document_ || !rml_manager_)
            return;
        auto* const renderer = rml_manager_->getVulkanRenderInterface();
        if (!renderer)
            return;

        std::vector<RenderInterface_VK::FrostedGlassRegion> regions;
        const auto is_visible = [](Rml::Element* element) {
            for (auto* node = element; node; node = node->GetParentNode()) {
                if (node->GetDisplay() == Rml::Style::Display::None)
                    return false;
            }
            return element != nullptr;
        };
        const float framebuffer_x = vp_pos_.x - screen_origin_.x;
        const float framebuffer_y = vp_pos_.y - screen_origin_.y;
        const auto append_region = [&](Rml::Element* element, const float radius) {
            if (!is_visible(element))
                return;
            const auto offset = element->GetAbsoluteOffset(Rml::BoxArea::Border);
            const auto size = element->GetBox().GetSize(Rml::BoxArea::Border);
            if (size.x <= 0.0f || size.y <= 0.0f)
                return;
            regions.push_back({
                .x = framebuffer_x + offset.x,
                .y = framebuffer_y + offset.y,
                .width = size.x,
                .height = size.y,
                .radius = radius,
            });
        };

        constexpr std::array<std::string_view, 8> toolbar_ids = {
            "primary-utility-toolbar",
            "secondary-utility-toolbar",
            "primary-transform-toolbar",
            "primary-mirror-toolbar",
            "primary-crop-toolbar",
            "secondary-transform-toolbar",
            "secondary-mirror-toolbar",
            "secondary-crop-toolbar",
        };
        for (const std::string_view id : toolbar_ids)
            append_region(document_->GetElementById(std::string(id)), 9.0f);

        Rml::ElementList gizmo_containers;
        document_->GetElementsByClassName(gizmo_containers, "viewport-gizmo-controls");
        for (Rml::Element* container : gizmo_containers) {
            if (!is_visible(container))
                continue;
            Rml::ElementList buttons;
            container->GetElementsByClassName(buttons, "icon-btn");
            for (Rml::Element* button : buttons)
                append_region(button, 5.0f);
        }

        Rml::ElementList panels;
        document_->GetElementsByClassName(panels, "viewport-transform-panel");
        for (Rml::Element* panel : panels)
            append_region(panel, 8.0f);

        if (regions.empty())
            return;

        const bool rendered = renderer->RenderFrostedGlass({regions.data(), regions.size()});
        if (!rml_theme::setFrostedGlassAvailable(rendered))
            return;

        if (rendered) {
            LOG_INFO("Frosted viewport chrome is available; restoring frosted theme tokens");
        } else {
            LOG_WARN("Frosted viewport chrome is unavailable; using translucent theme tokens");
        }
        markRenderNeeded(RenderReason::ThemePresentation);
    }

    void RmlViewportOverlay::syncGamepadIndicator() {
        const auto* controller = InputController::instance();
        const bool enabled = controller && controller->gamepadNavigationSettings().enabled;
        if (!enabled && !gamepad_indicator_visible_)
            return;
        auto* element = document_ ? document_->GetElementById("gamepad-navigation-indicator") : nullptr;
        if (!element)
            return;
        gamepad_indicator_visible_ = enabled;
        if (element->IsClassSet("hidden") == enabled) {
            element->SetClass("hidden", !enabled);
            markRenderNeeded(RenderReason::DocumentHook);
        }
        if (!enabled)
            return;
        const std::string_view status = controller->gamepadNavigationStatus();
        const bool ready = status == "ready" || status == "moving";
        const auto set_class = [&](Rml::Element* target, const char* name, bool value) {
            if (target && target->IsClassSet(name) != value) {
                target->SetClass(name, value);
                markRenderNeeded(RenderReason::DocumentHook);
            }
        };
        const auto set_text = [&](const char* id, const std::string& text) {
            if (auto* target = document_->GetElementById(id)) {
                const auto encoded = Rml::StringUtilities::EncodeRml(text);
                if (target->GetInnerRML() != encoded) {
                    target->SetInnerRML(encoded);
                    markRenderNeeded(RenderReason::DocumentHook);
                }
            }
        };
        set_text("gamepad-indicator-label", LOC("preferences.input_gamepad"));
        set_class(element, "is-ready", ready);
        set_class(element, "needs-action", !ready && status != "suspended");
        const auto mode_key = controller->cameraNavigationMode() == InputController::CameraNavigationMode::Walk
                                  ? std::string("collision.walk")
                                  : std::string("preferences.navigation_") + InputController::cameraNavigationModeName(controller->cameraNavigationMode());
        set_text("gamepad-indicator-mode", LOC(mode_key));
        const bool split = split_divider_overlay_.visible;
        set_class(document_->GetElementById("gamepad-indicator-panel"), "hidden", !split);
        if (split)
            set_text("gamepad-indicator-panel", controller->gamepadNavigationPanel() == SplitViewPanelId::Right
                                                    ? LOC("gamepad.indicator.right")
                                                    : LOC("gamepad.indicator.left"));
        set_class(document_->GetElementById("gamepad-indicator-status"), "hidden", ready);
        if (!ready) {
            const auto key = "gamepad.indicator." + std::string(status);
            set_text("gamepad-indicator-status", LOC(key));
        }
    }

    void RmlViewportOverlay::renderCached() {
        if (!rml_context_ || !document_)
            return;
        if (vp_size_.x <= 0 || vp_size_.y <= 0)
            return;

        syncGamepadIndicator();

        const int w = static_cast<int>(vp_size_.x);
        const int h = static_cast<int>(vp_size_.y);
        const bool theme_current =
            has_theme_signature_ && rml_theme::currentThemeSignature() == last_theme_signature_;
        const bool document_hooks_due = shouldRunAnyDocumentHooks(false);
        const bool builtin_document_sync_due = document_sync_dirty_ || document_sync_requested_ ||
                                               lfs::python::has_pending_rml_document_updates(document_);
        bool tooltip_changed = false;
        if (tooltip_.hasActiveState()) {
            LOG_TIMER_THRESHOLD("gui_render.rml_viewport_overlay.render.tooltip", 0.25);
            tooltip_changed = applyFrameTooltip();
        }
        if (rml_manager_) {
            rml_manager_->setContextNeedsPassiveMouseMoveFrames(rml_context_, tooltip_.hasActiveState());
            rml_manager_->setContextTooltipRevealDeadline(rml_context_, tooltip_.revealDeadline());
        }
        const bool can_update_tooltip_only =
            rml_manager_ && tooltip_changed && theme_current && !document_hooks_due &&
            !builtin_document_sync_due && !render_needed_ && !animation_active_ &&
            !data_model_binding_dirty_ && !toolbar_roots_dirty_ &&
            w == last_render_w_ && h == last_render_h_;
        if (can_update_tooltip_only) {
            rml_manager_->trackContextFrame(rml_context_,
                                            static_cast<int>(vp_pos_.x - screen_origin_.x),
                                            static_cast<int>(vp_pos_.y - screen_origin_.y));
            rml_context_->SetDimensions(Rml::Vector2i(w, h));
            rml_context_->Update();
            queueCachedVulkanContext(true);
            const double next_delay = rml_context_->GetNextUpdateDelay();
            next_update_delay_ = next_delay;
            animation_active_ = (next_delay == 0.0);
            return;
        }
        const bool can_reuse = theme_current && !render_needed_ && !animation_active_ &&
                               !document_hooks_due && !builtin_document_sync_due &&
                               !data_model_binding_dirty_ && !toolbar_roots_dirty_ &&
                               !tooltip_changed && w == last_render_w_ && h == last_render_h_;
        if (!can_reuse) {
            render();
            return;
        }

        queueCachedVulkanContext(direct_cache_.texture == 0 ||
                                 direct_cache_.width != w ||
                                 direct_cache_.height != h);
    }

    void RmlViewportOverlay::render() {
        if (!rml_context_ || !document_)
            return;
        if (vp_size_.x <= 0 || vp_size_.y <= 0)
            return;

        syncGamepadIndicator();

        if (!doc_registered_) {
            lfs::python::register_rml_document("viewport_overlay", document_);
            doc_registered_ = true;
        }

        if (!rml_manager_ || !rml_manager_->getVulkanRenderInterface())
            return;

        const bool theme_changed = updateTheme();
        const float toolbar_dpi = std::max(rml_context_->GetDensityIndependentPixelRatio(), 0.01f);
        const bool dpi_changed = std::abs(last_toolbar_dpi_ - toolbar_dpi) > 0.001f;
        if (theme_changed || dpi_changed)
            toolbar_rail_layout_dirty_ = true;
        const int w = static_cast<int>(vp_size_.x);
        const int h = static_cast<int>(vp_size_.y);
        const bool size_changed = (w != last_render_w_ || h != last_render_h_);
        const bool toolbar_changed = updateToolbarRoots();
        updateViewportContentOffset();
        updateViewportContentClasses(toolbar_dpi);
        const bool python_document_dirty = lfs::python::consume_pending_rml_document_updates(document_);
        const bool document_force = theme_changed || size_changed || toolbar_changed;
        bool document_dirty = syncBuiltinDocument(document_force);
        document_dirty |= python_document_dirty;
        const bool run_prepend_document_hooks = shouldRunDocumentHooks(document_force, true);
        const bool run_append_document_hooks = shouldRunDocumentHooks(document_force, false);
        if (run_prepend_document_hooks || run_append_document_hooks) {
            LOG_TIMER_THRESHOLD("gui_render.rml_viewport_overlay.render.document_hooks", 0.25);
            bool hook_dirty = false;
            if (run_prepend_document_hooks)
                hook_dirty |= lfs::python::invoke_python_document_hooks(
                    "viewport_overlay", "document", document_, true);
            if (run_append_document_hooks)
                hook_dirty |= lfs::python::invoke_python_document_hooks(
                    "viewport_overlay", "document", document_, false);
            if (hook_dirty)
                markRenderNeeded(RenderReason::DocumentHook);
            document_dirty |= hook_dirty;
            last_document_hook_run_ = std::chrono::steady_clock::now();
        }

        if (!body_el_)
            body_el_ = document_->GetElementById("overlay-body");
        const bool had_data_model_binding_dirty = data_model_binding_dirty_;
        if (had_data_model_binding_dirty) {
            LOG_TIMER_THRESHOLD("gui_render.rml_viewport_overlay.render.bind_data_model", 0.25);
            markRenderNeeded(RenderReason::DataModelBinding);
            ensureBodyDataModelBound(body_el_);
            data_model_binding_dirty_ = false;
            document_dirty |= syncBuiltinDocument(true);
        }
        bool tooltip_changed = false;
        if (tooltip_.hasActiveState()) {
            LOG_TIMER_THRESHOLD("gui_render.rml_viewport_overlay.render.tooltip", 0.25);
            tooltip_changed = applyFrameTooltip();
        }
        if (rml_manager_) {
            rml_manager_->setContextNeedsPassiveMouseMoveFrames(rml_context_, tooltip_.hasActiveState());
            rml_manager_->setContextTooltipRevealDeadline(rml_context_, tooltip_.revealDeadline());
        }

        const bool needs_render = render_needed_ || animation_active_ || document_dirty ||
                                  theme_changed || size_changed || dpi_changed || toolbar_changed ||
                                  tooltip_changed || had_data_model_binding_dirty;
        if (!needs_render) {
            queueCachedVulkanContext(direct_cache_.texture == 0 ||
                                     direct_cache_.width != w ||
                                     direct_cache_.height != h);
            return;
        }

        LOG_PERF("gui_render.rml_viewport_overlay.render_reasons render_needed={} sources={} animation={} document_dirty={} theme={} size={} toolbar={} tooltip={} data_model={}",
                 render_needed_,
                 renderReasonSources(),
                 animation_active_,
                 document_dirty,
                 theme_changed,
                 size_changed,
                 toolbar_changed,
                 tooltip_changed,
                 had_data_model_binding_dirty);
        {
            LOG_TIMER("gui_render.rml_viewport_overlay.render.update");
            {
                LOG_TIMER_THRESHOLD("gui_render.rml_viewport_overlay.render.update.track_context", 0.25);
                rml_manager_->trackContextFrame(rml_context_,
                                                static_cast<int>(vp_pos_.x - screen_origin_.x),
                                                static_cast<int>(vp_pos_.y - screen_origin_.y));
            }
            if (size_changed) {
                LOG_TIMER_THRESHOLD("gui_render.rml_viewport_overlay.render.update.set_dimensions", 0.25);
                rml_context_->SetDimensions(Rml::Vector2i(w, h));
            }
            {
                LOG_TIMER_THRESHOLD("gui_render.rml_viewport_overlay.render.update.context_update", 0.25);
                rml_context_->Update();
            }
            if (vram_hud_ && vram_hud_->initializeGeometryAfterLayout())
                rml_context_->Update();
            updateToolbarRailLayout();
            if (viewport_toolbar_position_ == "free" && applyToolbarPosition()) {
                LOG_TIMER_THRESHOLD("gui_render.rml_viewport_overlay.render.update.toolbar_position", 0.25);
                rml_context_->Update();
            }
            if (updateViewportOverlayPanelLayout()) {
                rml_context_->Update();
                if (updateToolbarRailLayout()) {
                    rml_context_->Update();
                }
                if (viewport_toolbar_position_ == "free" && applyToolbarPosition()) {
                    rml_context_->Update();
                }
            }
            if (auto* bar = document_->GetElementById("primary-align-toolbar")) {
                auto* row = bar->GetParentNode();
                const float dpi = rml_context_->GetDensityIndependentPixelRatio();
                const bool model_alignment = row->IsClassSet("model-align-active") && bar->IsVisible(true);
                float bar_width = 0.0f;
                bool bar_size_changed = false;
                if (model_alignment) {
                    const auto& box = bar->GetBox();
                    bar_width = box.GetSize(Rml::BoxArea::Border).x - box.GetSize(Rml::BoxArea::Content).x;
                    for (int i = 0; i < bar->GetNumChildren(); ++i) {
                        auto* child = bar->GetChild(i);
                        if (child->IsVisible(true))
                            bar_width += child->GetBox().GetSize(Rml::BoxArea::Margin).x;
                    }
                    if (std::abs(box.GetSize(Rml::BoxArea::Border).x - bar_width) > 0.5f) {
                        bar->SetProperty("width", std::format("{:.1f}px", bar_width));
                        bar_size_changed = true;
                    }
                } else {
                    bar->RemoveProperty("width");
                }
                auto* primary_controls = document_->GetElementById("primary-viewport-gizmo-controls");
                const float left = row->GetParentNode()->GetAbsoluteOffset(Rml::BoxArea::Border).x;
                const float margin = 8.0f * dpi;
                float lane_width = primary_toolbar_width_;
                if (primary_controls && primary_controls->IsVisible(true))
                    lane_width = primary_controls->GetAbsoluteOffset(Rml::BoxArea::Border).x - left;
                const bool wide = bar_width + 2.0f * margin > lane_width;
                if (model_alignment) {
                    float top = 5.0f * dpi;
                    float width = lane_width;
                    if (wide) {
                        width = show_secondary_toolbar_
                                    ? secondary_toolbar_x_ + secondary_toolbar_width_ - primary_toolbar_x_
                                    : primary_toolbar_width_;
                        for (const auto* id : {"primary-viewport-gizmo-controls", "secondary-viewport-gizmo-controls"}) {
                            if (auto* controls = document_->GetElementById(id); controls && controls->IsVisible(true)) {
                                top = std::max(top, controls->GetAbsoluteOffset(Rml::BoxArea::Border).y -
                                                        row->GetParentNode()->GetAbsoluteOffset(Rml::BoxArea::Border).y +
                                                        controls->GetBox().GetSize(Rml::BoxArea::Border).y + 5.0f * dpi);
                            }
                        }
                    }
                    const float current_top = row->GetAbsoluteOffset(Rml::BoxArea::Border).y -
                                              row->GetParentNode()->GetAbsoluteOffset(Rml::BoxArea::Border).y;
                    if (bar_size_changed || !row->IsClassSet("alignment-positioned") ||
                        std::abs(row->GetBox().GetSize(Rml::BoxArea::Border).x - width) > 0.5f ||
                        std::abs(current_top - top) > 0.5f) {
                        row->SetClass("alignment-positioned", true);
                        row->SetProperty("width", std::format("{:.1f}px", width));
                        row->SetProperty("top", std::format("{:.1f}px", top));
                        rml_context_->Update();
                    }
                } else if (row->IsClassSet("alignment-positioned")) {
                    row->SetClass("alignment-positioned", false);
                    row->RemoveProperty("width");
                    row->RemoveProperty("top");
                    rml_context_->Update();
                }
            }
            if (updateSplitDividerToolbarClearance())
                rml_context_->Update();
        }

        queueCachedVulkanContext(true);
        {
            LOG_TIMER_THRESHOLD("gui_render.rml_viewport_overlay.render.update.next_delay", 0.25);
            const double next_delay = rml_context_->GetNextUpdateDelay();
            next_update_delay_ = next_delay;
            animation_active_ = (next_delay == 0.0);
        }
        render_needed_ = false;
        render_reason_bits_ = 0;
        last_render_w_ = w;
        last_render_h_ = h;
        last_toolbar_dpi_ = toolbar_dpi;
    }

    std::optional<double> RmlViewportOverlay::nextScheduledUpdateDelay() const {
        std::optional<double> delay;
        if (std::isfinite(next_update_delay_) && next_update_delay_ > 0.0)
            delay = next_update_delay_;

        // Passive document hooks poll toolbar state even when Rml itself has
        // no animation deadline. Keep that poll alive while the frame loop idles.
        if (document_ && vp_size_.x > 0 && vp_size_.y > 0 &&
            (lfs::python::has_python_hooks("viewport_overlay", "document", true) ||
             lfs::python::has_python_hooks("viewport_overlay", "document", false))) {
            const auto elapsed = std::chrono::steady_clock::now() - last_document_hook_run_;
            const double hook_delay = std::max(
                0.001, std::chrono::duration<double>(kDocumentHookPollInterval - elapsed).count());
            delay = delay ? std::min(*delay, hook_delay) : hook_delay;
        }
        return delay;
    }

} // namespace lfs::vis::gui
