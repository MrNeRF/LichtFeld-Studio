/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/rml_modal_overlay.hpp"
#include "core/logger.hpp"
#include "gui/gui_focus_state.hpp"
#include "gui/panel_layout.hpp"
#include "gui/rmlui/rml_document_utils.hpp"
#include "gui/rmlui/rml_input_utils.hpp"
#include "gui/rmlui/rml_text_input_handler.hpp"
#include "gui/rmlui/rml_theme.hpp"
#include "gui/rmlui/rmlui_manager.hpp"
#include "internal/resource_paths.hpp"
#include "python/python_runtime.hpp"
#include "python/ui_hooks.hpp"
#include "theme/theme.hpp"

#include "gui/rmlui/sdl_rml_key_mapping.hpp"

#include <RmlUi/Core.h>
#include <RmlUi/Core/Element.h>
#include <RmlUi/Core/Elements/ElementFormControl.h>
#include <RmlUi/Core/Input.h>
#include <SDL3/SDL_init.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <format>
#include <limits>
#include <string_view>

namespace lfs::vis::gui {

    namespace {
        bool ieq_ascii(const char a, const char b) {
            const auto lower = [](char c) {
                return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
            };
            return lower(a) == lower(b);
        }

        bool is_br_tag(const std::string_view tag) {
            std::size_t i = 1;
            while (i < tag.size() && (tag[i] == ' ' || tag[i] == '\t' || tag[i] == '\n'))
                ++i;
            if (i + 1 >= tag.size() || !ieq_ascii(tag[i], 'b') || !ieq_ascii(tag[i + 1], 'r'))
                return false;
            i += 2;
            while (i < tag.size() && (tag[i] == ' ' || tag[i] == '\t' || tag[i] == '/' ||
                                      tag[i] == '\n'))
                ++i;
            return i == tag.size();
        }

        std::string strip_rml_tags(const std::string_view rml) {
            std::string text;
            text.reserve(rml.size());
            for (std::size_t i = 0; i < rml.size();) {
                if (rml[i] == '<') {
                    const auto close = rml.find('>', i + 1);
                    if (close == std::string_view::npos)
                        break;
                    if (is_br_tag(rml.substr(i, close - i)))
                        text.push_back('\n');
                    i = close + 1;
                    continue;
                }
                if (rml[i] == '&') {
                    const auto rest = rml.substr(i);
                    if (rest.starts_with("&lt;")) {
                        text.push_back('<');
                        i += 4;
                        continue;
                    }
                    if (rest.starts_with("&gt;")) {
                        text.push_back('>');
                        i += 4;
                        continue;
                    }
                    if (rest.starts_with("&amp;")) {
                        text.push_back('&');
                        i += 5;
                        continue;
                    }
                    if (rest.starts_with("&quot;")) {
                        text.push_back('"');
                        i += 6;
                        continue;
                    }
                    if (rest.starts_with("&nbsp;")) {
                        text.push_back(' ');
                        i += 6;
                        continue;
                    }
                }
                text.push_back(rml[i]);
                ++i;
            }
            return text;
        }

        ModalSnapshot snapshot_from_request(const lfs::core::ModalRequest& req) {
            ModalSnapshot snap;
            snap.title = req.title;
            snap.body_text = strip_rml_tags(req.body_rml);
            snap.has_input = req.has_input;
            snap.button_labels.reserve(req.buttons.size());
            snap.button_enabled.reserve(req.buttons.size());
            for (const auto& btn : req.buttons) {
                snap.button_labels.push_back(btn.label);
                snap.button_enabled.push_back(!btn.disabled);
            }
            return snap;
        }

        bool button_is_enabled(const std::vector<lfs::core::ModalButtonSpec>& buttons, const std::string& label) {
            for (const auto& btn : buttons) {
                if (btn.label == label)
                    return !btn.disabled;
            }
            return false;
        }
    } // namespace

    RmlModalOverlay::RmlModalOverlay(RmlUIManager* rml_manager)
        : rml_manager_(rml_manager) {
        assert(rml_manager_);
        listener_.overlay = this;
    }

    RmlModalOverlay::~RmlModalOverlay() {
        lfs::python::unregister_rml_document("modal_overlay");
        if (Rml::GetSystemInterface())
            text_input_revert_.clear();
        if (rml_manager_ && rml_manager_->isInitialized())
            rml_manager_->releaseCachedVulkanContext(direct_cache_);
        if (rml_context_ && rml_manager_ && rml_manager_->isInitialized())
            rml_manager_->destroyContext("modal_overlay");
    }

    void RmlModalOverlay::enqueue(lfs::core::ModalRequest request) {
        {
            std::lock_guard lock(queue_mutex_);
            queue_.push_back(std::move(request));
        }
        if (SDL_IsMainThread())
            activatePending();
        lfs::python::request_redraw();
    }

    void RmlModalOverlay::activatePending() {
        if (active_ || !rml_manager_->isInitialized())
            return;
        {
            std::lock_guard lock(queue_mutex_);
            if (queue_.empty())
                return;
        }
        initContext();
        if (elements_cached_)
            showNext();
    }

    bool RmlModalOverlay::isOpen() const {
        return active_.has_value();
    }

    std::optional<ModalSnapshot> RmlModalOverlay::current() const {
        if (active_)
            return snapshot_from_request(*active_);
        std::lock_guard lock(queue_mutex_);
        if (queue_.empty())
            return std::nullopt;
        return snapshot_from_request(queue_.front());
    }

    std::size_t RmlModalOverlay::pending_count() const {
        std::lock_guard lock(queue_mutex_);
        const auto queued = queue_.size();
        if (!active_ && queued > 0)
            return queued - 1;
        return queued;
    }

    bool RmlModalOverlay::hasPendingRequest() const {
        std::lock_guard lock(queue_mutex_);
        return !queue_.empty();
    }

    bool RmlModalOverlay::hasPendingRenderWork() const {
        return active_.has_value() || hasPendingRequest();
    }

    bool RmlModalOverlay::needsAnimationFrame() const {
        // A queued request is rendered after the current modal is dismissed.
        // While a modal is already visible, the queue must not be treated as
        // an animation source: doing so spins the frame loop for a static
        // modal until the user makes that choice.
        const auto delay = secondsUntilNextUpdate();
        return (!active_.has_value() && hasPendingRequest()) || (delay && *delay <= 0.0);
    }

    std::optional<double> RmlModalOverlay::secondsUntilNextUpdate() const {
        if (!pending_actions_.empty())
            return 0.0;
        if (!active_)
            return std::nullopt;
        auto deadline = next_update_at_;
        if (const auto tooltip_deadline = tooltip_.revealDeadline(); tooltip_deadline && (!deadline || *tooltip_deadline < *deadline))
            deadline = tooltip_deadline;
        return deadline ? std::optional(std::max(0.0, std::chrono::duration<double>(*deadline - std::chrono::steady_clock::now()).count())) : std::nullopt;
    }

    std::string RmlModalOverlay::animationDemandDescription() const {
        if (!needsAnimationFrame())
            return {};

        const double next_update_delay = rml_context_
                                             ? rml_context_->GetNextUpdateDelay()
                                             : std::numeric_limits<double>::infinity();
        return std::format(
            "modal_overlay(pending_request=true,active={},render_needed={},rml_delay={})",
            active_.has_value(), render_needed_, next_update_delay);
    }

    void RmlModalOverlay::initContext() {
        if (rml_context_)
            return;

        rml_context_ = rml_manager_->createContext("modal_overlay", 800, 600);
        if (!rml_context_) {
            LOG_ERROR("RmlModalOverlay: failed to create context");
            return;
        }

        try {
            const auto rml_path = lfs::vis::getAssetPath("rmlui/modal_overlay.rml");
            document_ = rml_documents::loadDocument(rml_context_, rml_path);
            if (!document_) {
                LOG_ERROR("RmlModalOverlay: failed to load modal_overlay.rml");
                return;
            }
            document_->Show();
            lfs::python::register_rml_document("modal_overlay", document_);
            cacheElements();
        } catch (const std::exception& e) {
            LOG_ERROR("RmlModalOverlay: resource not found: {}", e.what());
        }
    }

    void RmlModalOverlay::reloadResources() {
        if (!rml_context_ || active_.has_value())
            return;

        text_input_revert_.clear();
        if (document_) {
            lfs::python::unregister_rml_document("modal_overlay");
            rml_context_->UnloadDocument(document_);
            rml_context_->Update();
        }

        document_ = nullptr;
        el_backdrop_ = nullptr;
        el_dialog_ = nullptr;
        el_title_ = nullptr;
        el_form_ = nullptr;
        el_content_ = nullptr;
        el_input_row_ = nullptr;
        el_input_ = nullptr;
        el_button_row_ = nullptr;
        elements_cached_ = false;
        base_rcss_.clear();
        has_theme_signature_ = false;
        width_ = 0;
        height_ = 0;
        if (rml_manager_)
            rml_manager_->releaseCachedVulkanContext(direct_cache_);
        render_needed_ = true;
        dialog_position_valid_ = false;
        last_mouse_valid_ = false;

        try {
            const auto rml_path = lfs::vis::getAssetPath("rmlui/modal_overlay.rml");
            document_ = rml_documents::loadDocument(rml_context_, rml_path);
            if (!document_) {
                LOG_ERROR("RmlModalOverlay: failed to reload modal_overlay.rml");
                return;
            }
            document_->Show();
            lfs::python::register_rml_document("modal_overlay", document_);
            cacheElements();
        } catch (const std::exception& e) {
            LOG_ERROR("RmlModalOverlay: resource not found during reload: {}", e.what());
            return;
        }

        syncTheme();
    }

    void RmlModalOverlay::preload() {
        initContext();
        syncTheme();
    }

    void RmlModalOverlay::cacheElements() {
        assert(document_);
        el_backdrop_ = document_->GetElementById("modal-backdrop");
        el_dialog_ = document_->GetElementById("modal-dialog");
        el_title_ = document_->GetElementById("modal-title");
        el_form_ = document_->GetElementById("modal-form");
        el_content_ = document_->GetElementById("modal-content");
        el_input_row_ = document_->GetElementById("modal-input-row");
        el_input_ = document_->GetElementById("modal-input");
        el_button_row_ = document_->GetElementById("modal-button-row");

        elements_cached_ = el_backdrop_ && el_dialog_ && el_title_ && el_form_ && el_content_ &&
                           el_input_row_ && el_input_ && el_button_row_;

        if (!elements_cached_) {
            LOG_ERROR("RmlModalOverlay: missing DOM elements");
            return;
        }

        el_backdrop_->AddEventListener(Rml::EventId::Click, &listener_);
        el_form_->AddEventListener(Rml::EventId::Submit, &listener_);
        el_form_->AddEventListener(Rml::EventId::Change, &listener_);
        el_form_->AddEventListener(Rml::EventId::Click, &listener_);
        el_button_row_->AddEventListener(Rml::EventId::Click, &listener_);
    }

    bool RmlModalOverlay::syncTheme() {
        if (!document_)
            return false;

        const std::size_t theme_signature = rml_theme::currentThemeSignature();
        if (has_theme_signature_ && theme_signature == last_theme_signature_)
            return false;
        last_theme_signature_ = theme_signature;
        has_theme_signature_ = true;

        if (base_rcss_.empty())
            base_rcss_ = rml_theme::loadBaseRCSS("rmlui/modal_overlay.rcss");

        rml_theme::applyTheme(document_, base_rcss_, rml_theme::loadBaseRCSS("rmlui/modal_overlay.theme.rcss"));
        return true;
    }

    void RmlModalOverlay::showNext() {
        assert(elements_cached_);
        assert(!active_.has_value());

        lfs::core::ModalRequest req;
        {
            std::lock_guard lock(queue_mutex_);
            if (queue_.empty())
                return;
            req = std::move(queue_.front());
            queue_.pop_front();
        }

        text_input_revert_.clear();

        el_title_->SetInnerRML(req.title);
        el_content_->SetInnerRML(req.body_rml);

        if (req.has_input) {
            el_input_row_->SetClass("visible", true);
            el_input_->SetAttribute("value", req.input_default);
        } else {
            el_input_row_->SetClass("visible", false);
        }

        updateButtons(req.buttons);

        el_dialog_->SetClass("form-modal", !req.key.empty());
        el_dialog_->SetClass("style-info", req.style == lfs::core::ModalStyle::Info);
        el_dialog_->SetClass("style-warning", req.style == lfs::core::ModalStyle::Warning);
        el_dialog_->SetClass("style-error", req.style == lfs::core::ModalStyle::Error);

        el_dialog_->SetProperty("width", std::format("{}dp", req.width_dp));

        el_backdrop_->SetProperty("display", "block");
        el_dialog_->SetProperty("display", "block");

        active_ = std::move(req);
        rml_context_->Update();
        rml_manager_->activateInput(rml_context_, [this](const PanelInputState& event) { processInput(event); }, true, {}, true);
        bindTextInputRevert();
        if (active_->has_input)
            el_input_->Focus();
        rml_manager_->syncTextInput();
        render_needed_ = true;
        dialog_position_valid_ = false;
        last_mouse_valid_ = false;
    }

    void RmlModalOverlay::updateButtons(const std::vector<lfs::core::ModalButtonSpec>& buttons) {
        std::string btn_html;
        btn_html.reserve(512);
        for (size_t i = 0; i < buttons.size(); ++i) {
            const auto& btn = buttons[i];
            const std::string cls = "btn btn--" + btn.style;
            btn_html += std::format(
                R"(<button type="button" class="{}" id="modal-btn-{}"{}>{}</button>)",
                cls, i, btn.disabled ? " disabled=\"disabled\"" : "", btn.label);
        }
        el_button_row_->SetInnerRML(btn_html);
    }

    RmlModalOverlay::DispatchScope::DispatchScope(RmlModalOverlay& overlay, const bool flush)
        : overlay(overlay), flush(flush) {
        ++overlay.dispatch_depth_;
    }

    RmlModalOverlay::DispatchScope::~DispatchScope() {
        if (--overlay.dispatch_depth_ == 0 && flush)
            overlay.flushPendingActions();
    }

    void RmlModalOverlay::flushPendingActions() {
        if (dispatch_depth_ != 0 || flushing_actions_)
            return;
        flushing_actions_ = true;
        while (!pending_actions_.empty()) {
            auto action = std::move(pending_actions_.front());
            pending_actions_.pop_front();
            switch (action.kind) {
            case PendingAction::Kind::Update:
                applyFormUpdate(action.body_rml, action.buttons);
                break;
            case PendingAction::Kind::Dismiss:
                dismiss(action.button_label);
                break;
            case PendingAction::Kind::Cancel:
                cancel();
                break;
            }
        }
        flushing_actions_ = false;
    }

    bool RmlModalOverlay::updateForm(const std::string& key,
                                     const std::optional<std::string>& body_rml,
                                     const std::vector<lfs::core::ModalButtonSpec>& buttons) {
        if (key.empty())
            return false;
        if (!active_ || active_->key != key) {
            std::lock_guard lock(queue_mutex_);
            for (auto& req : queue_) {
                if (req.key != key)
                    continue;
                if (body_rml)
                    req.body_rml = *body_rml;
                req.buttons = buttons;
                return true;
            }
            return false;
        }
        if (close_pending_)
            return false;
        if (dispatch_depth_ != 0 || !pending_actions_.empty()) {
            pending_actions_.push_back({PendingAction::Kind::Update, body_rml, buttons, {}});
            flushPendingActions();
        } else {
            applyFormUpdate(body_rml, buttons);
        }
        return true;
    }

    void RmlModalOverlay::applyFormUpdate(const std::optional<std::string>& body_rml,
                                          const std::vector<lfs::core::ModalButtonSpec>& buttons) {
        const DispatchScope dispatch(*this);
        if (body_rml) {
            resetTooltip();
            last_mouse_valid_ = false;
            text_input_revert_.clear();
            active_->body_rml = *body_rml;
            el_content_->SetInnerRML(*body_rml);
            bindTextInputRevert();
        }
        const bool buttons_changed = !std::equal(active_->buttons.begin(), active_->buttons.end(), buttons.begin(), buttons.end(),
                                                 [](const auto& a, const auto& b) { return a.label == b.label && a.style == b.style && a.disabled == b.disabled; });
        if (buttons_changed) {
            active_->buttons = buttons;
            updateButtons(buttons);
        }
        lfs::python::request_redraw();
        render_needed_ = true;
        dialog_position_valid_ = false;
    }

    bool RmlModalOverlay::setFormValues(const std::string& key, const std::unordered_map<std::string, std::string>& values) {
        if (key.empty() || !active_ || active_->key != key || !el_content_)
            return false;
        struct RestoreFlag {
            bool& flag;
            bool previous;
            ~RestoreFlag() { flag = previous; }
        } restore{setting_form_values_, std::exchange(setting_form_values_, true)};
        Rml::ElementList controls;
        el_content_->QuerySelectorAll(controls, "input, select, textarea, [data-form-value], [data-form-visible]");
        std::vector<Rml::ObserverPtr<Rml::Element>> live_controls;
        live_controls.reserve(controls.size());
        for (auto* element : controls)
            live_controls.push_back(element->GetObserverPtr());
        for (const auto& live : live_controls) {
            if (!live)
                continue;
            auto* element = live.get();
            auto* control = dynamic_cast<Rml::ElementFormControl*>(element);
            if (!control) {
                const auto visibility = element->GetAttribute<Rml::String>("data-form-visible", "");
                if (!visibility.empty()) {
                    if (const auto it = values.find(visibility); it != values.end())
                        element->SetProperty("display", it->second.empty() ? "none" : "block");
                } else {
                    const auto name = element->GetAttribute<Rml::String>("data-form-value", "");
                    if (const auto it = values.find(name); it != values.end())
                        element->SetInnerRML(Rml::StringUtilities::EncodeRml(it->second));
                }
                continue;
            }
            const auto type = element->GetAttribute<Rml::String>("type", "");
            const auto name = type == "radio" ? control->GetName()
                                              : (!element->GetId().empty() ? element->GetId() : control->GetName());
            if (const auto it = values.find(name); it != values.end()) {
                if (type == "radio") {
                    if (control->GetValue() == it->second)
                        element->SetAttribute("checked", "checked");
                    else
                        element->RemoveAttribute("checked");
                } else if (type == "checkbox") {
                    if (it->second.empty())
                        element->RemoveAttribute("checked");
                    else
                        element->SetAttribute("checked", "checked");
                } else if (control->GetValue() != it->second) {
                    control->SetValue(it->second);
                }
            }
        }
        render_needed_ = true;
        return true;
    }

    lfs::core::ModalResult RmlModalOverlay::collectFormValues() const {
        lfs::core::ModalResult result;

        if (active_ && active_->has_input) {
            result.input_value = el_input_->GetAttribute<Rml::String>("value", "");
        }

        // Use each native control's value: select boxes and checked radio
        // groups do not store their current value like a text input does.
        Rml::ElementList controls;
        el_content_->QuerySelectorAll(controls, "input, select, textarea");
        for (auto* element : controls) {
            auto* control = dynamic_cast<Rml::ElementFormControl*>(element);
            if (!control || control->IsDisabled())
                continue;
            const auto type = element->GetAttribute<Rml::String>("type", "");
            const auto key = type == "radio" ? control->GetName()
                                             : (!element->GetId().empty() ? element->GetId() : control->GetName());
            if (key.empty())
                continue;
            if (type == "radio" && !control->IsSubmitted())
                continue;
            result.form_values[key] = type == "checkbox" && !control->IsSubmitted() ? "" : control->GetValue();
        }

        return result;
    }

    bool RmlModalOverlay::dismiss(const std::string& button_label) {
        if (active_) {
            const bool defer = dispatch_depth_ != 0 || (!flushing_actions_ && !pending_actions_.empty());
            if (defer && close_pending_)
                return false;
            const auto& buttons = defer && !pending_actions_.empty()
                                      ? pending_actions_.back().buttons
                                      : active_->buttons;
            if (!button_is_enabled(buttons, button_label))
                return false;
            if (defer) {
                pending_actions_.push_back({PendingAction::Kind::Dismiss, {}, {}, button_label});
                close_pending_ = true;
                flushPendingActions();
                return true;
            }

            const DispatchScope dispatch(*this);
            text_input_revert_.clear();
            if (el_backdrop_)
                el_backdrop_->SetProperty("display", "none");
            if (el_dialog_)
                el_dialog_->SetProperty("display", "none");

            auto result = collectFormValues();
            result.button_label = button_label;

            auto on_result = std::move(active_->on_result);
            resetTooltip();
            active_.reset();
            close_pending_ = false;
            lfs::python::request_redraw();
            rml_manager_->deactivateInput(rml_context_);
            render_needed_ = true;
            dialog_position_valid_ = false;
            last_mouse_valid_ = false;

            if (on_result)
                on_result(result);
            activatePending();
            return true;
        }

        lfs::core::ModalRequest req;
        {
            std::lock_guard lock(queue_mutex_);
            if (queue_.empty() || !button_is_enabled(queue_.front().buttons, button_label))
                return false;
            req = std::move(queue_.front());
            queue_.pop_front();
        }

        lfs::core::ModalResult result;
        result.button_label = button_label;
        if (req.has_input)
            result.input_value = req.input_default;
        if (req.on_result)
            req.on_result(result);
        return true;
    }

    bool RmlModalOverlay::dismissFirstEnabledButton() {
        if (!active_)
            return false;

        if (!active_->submit_button_label.empty())
            return dismiss(active_->submit_button_label);

        const auto& buttons = !pending_actions_.empty() && !close_pending_
                                  ? pending_actions_.back().buttons
                                  : active_->buttons;
        for (const auto& button : buttons) {
            if (!button.disabled) {
                return dismiss(button.label);
            }
        }
        return false;
    }

    void RmlModalOverlay::cancel() {
        const bool defer = dispatch_depth_ != 0 || (!flushing_actions_ && !pending_actions_.empty());
        if (!active_ || (defer && close_pending_))
            return;
        if (defer) {
            pending_actions_.push_back({PendingAction::Kind::Cancel, {}, {}, {}});
            close_pending_ = true;
            flushPendingActions();
            return;
        }

        const DispatchScope dispatch(*this);
        text_input_revert_.clear();
        el_backdrop_->SetProperty("display", "none");
        el_dialog_->SetProperty("display", "none");

        auto on_cancel = std::move(active_->on_cancel);
        resetTooltip();
        active_.reset();
        close_pending_ = false;
        lfs::python::request_redraw();
        rml_manager_->deactivateInput(rml_context_);
        render_needed_ = true;
        dialog_position_valid_ = false;
        last_mouse_valid_ = false;

        if (on_cancel)
            on_cancel();
        activatePending();
    }

    void RmlModalOverlay::resetTooltip() {
        tooltip_.setHover({}, nullptr);
        render_needed_ |= tooltip_.apply(document_ ? document_->GetElementById("body") : nullptr,
                                         last_mouse_x_, last_mouse_y_, width_, height_);
        tooltip_suppressed_target_ = nullptr;
    }

    void RmlModalOverlay::bindTextInputRevert() {
        text_input_revert_.bind(el_input_);
        rml_input::forEachTextEditableElement(el_content_, [this](Rml::Element& element) {
            text_input_revert_.bind(&element, [this](Rml::Element& field) {
                // Escape restores the control without a native Change event.
                // Keep a keyed form's draft and validation in sync as well.
                if (active_ && active_->on_change) {
                    auto callback = active_->on_change;
                    auto result = collectFormValues();
                    result.changed_field = field.GetAttribute<Rml::String>("name", "");
                    callback(result);
                }
            });
        });
    }

    void RmlModalOverlay::processInput(const PanelInputState& input) {
        if (!active_ || !rml_context_ || !elements_cached_)
            return;
        if (rml_manager_)
            rml_manager_->trackContextFrame(rml_context_, 0, 0);

        if (rml_manager_ && rml_context_ && rml_manager_->routeInput(rml_context_, input, [this](const PanelInputState& event) { processInput(event); }, true))
            return;
        const DispatchScope dispatch(*this);
        auto& focus = guiFocusState();
        focus.want_capture_mouse = true;
        focus.want_capture_keyboard = true;
        bool has_text_focus = rml_input::isTextEditableElement(rml_context_->GetFocusElement());
        if (has_text_focus)
            focus.want_text_input = true;

        const int mods = sdlModsToRml(input.key_ctrl, input.key_shift,
                                      input.key_alt, input.key_super);

        const float mx = input.mouse_x - input.screen_x;
        const float my = input.mouse_y - input.screen_y;
        const int rml_mx = static_cast<int>(mx);
        const int rml_my = static_cast<int>(my);
        if (!last_mouse_valid_ || rml_mx != last_mouse_x_ || rml_my != last_mouse_y_) {
            rml_context_->ProcessMouseMove(rml_mx, rml_my, mods);
            last_mouse_valid_ = true;
            last_mouse_x_ = rml_mx;
            last_mouse_y_ = rml_my;
            render_needed_ = true;
        }

        if (input.mouse_clicked[0]) {
            render_needed_ = true;
            rml_context_->ProcessMouseButtonDown(0, mods);
        }
        if (input.mouse_released[0]) {
            render_needed_ = true;
            rml_context_->ProcessMouseButtonUp(0, mods);
        }

        if (input.mouse_wheel != 0.0f || input.mouse_wheel_x != 0.0f) {
            rml_context_->ProcessMouseWheel(Rml::Vector2f(-input.mouse_wheel_x, -input.mouse_wheel), mods);
            render_needed_ = true;
        }
        auto* hover = rml_context_->GetHoverElement();
        const bool interacting = input.mouse_down[0] ||
                                 input.mouse_clicked[0] || input.mouse_released[0] ||
                                 !input.input_events.empty();
        auto* tooltip_target = hover;
        while (tooltip_target && tooltip_target->GetAttribute<Rml::String>("data-tooltip", "").empty() &&
               tooltip_target->GetAttribute<Rml::String>("title", "").empty())
            tooltip_target = tooltip_target->GetParentNode();
        if (interacting) {
            resetTooltip();
            tooltip_suppressed_target_ = tooltip_target;
        } else {
            if (tooltip_target != tooltip_suppressed_target_)
                tooltip_suppressed_target_ = nullptr;
            if (tooltip_target && tooltip_target == tooltip_suppressed_target_)
                tooltip_.setHover({}, nullptr);
            else
                tooltip_.setHover(resolveRmlTooltip(hover), tooltip_target);
        }

        auto* const text_input_handler =
            rml_manager_ ? rml_manager_->getTextInputHandler() : nullptr;
        for (const auto& event : input.input_events) {
            if (rml_input::isRepeatedDialogAction(event, rml_context_->GetFocusElement()))
                continue;
            const bool composing = text_input_handler && text_input_handler->isComposing();
            const bool down = event.kind == FrameInputEventKind::KeyDown;
            if (down && event.scancode == SDL_SCANCODE_ESCAPE &&
                rml_input::shouldCancelOnEscape(rml_context_->GetFocusElement(), composing)) {
                if (rml_input::cancelFocusedElement(*rml_context_)) {
                    render_needed_ = true;
                    return;
                }
            }
            render_needed_ |= rml_input::processKeyboardEvent(*rml_context_, event, text_input_handler);
            // Stop processing input once a close has been requested.
            if (!active_ || close_pending_)
                return;
            if (!composing && down && !active_->has_input && !rml_input::hasFocusedKeyboardTarget(rml_context_->GetFocusElement()) &&
                (event.scancode == SDL_SCANCODE_RETURN || event.scancode == SDL_SCANCODE_KP_ENTER)) {
                if (dismissFirstEnabledButton())
                    return;
            }
            if (!composing && down && event.scancode == SDL_SCANCODE_ESCAPE) {
                render_needed_ = true;
                cancel();
                return;
            }
        }
    }

    void RmlModalOverlay::render(int screen_w, int screen_h) {
        flushPendingActions();
        bool has_pending;
        {
            std::lock_guard lock(queue_mutex_);
            has_pending = !queue_.empty();
        }

        if (!active_ && !has_pending)
            return;

        if (!rml_context_) {
            initContext();
            if (!rml_context_)
                return;
        }

        if (!active_ && has_pending && elements_cached_) {
            LOG_TIMER("gui_render.menu_context_modal_render.modal_overlay.show_next");
            showNext();
        }

        if (!active_)
            return;

        if (!rml_manager_ || !rml_manager_->getVulkanRenderInterface())
            return;

        rml_manager_->trackContextFrame(rml_context_, 0, 0);
        bool theme_changed = false;
        {
            LOG_TIMER("gui_render.menu_context_modal_render.modal_overlay.sync_theme");
            theme_changed = syncTheme();
        }

        const int w = screen_w;
        const int h = screen_h;

        if (w <= 0 || h <= 0)
            return;

        const auto scheduled_delay = secondsUntilNextUpdate();
        bool needs_update = render_needed_ || theme_changed ||
                            (scheduled_delay && *scheduled_delay <= 0.0);
        if (w != width_ || h != height_) {
            width_ = w;
            height_ = h;
            rml_context_->SetDimensions(Rml::Vector2i(w, h));
            needs_update = true;
            dialog_position_valid_ = false;
            last_mouse_valid_ = false;
        }

        if (needs_update) {
            LOG_TIMER("gui_render.menu_context_modal_render.modal_overlay.update");
            rml_context_->Update();
        }

        bool position_changed = false;
        if (el_dialog_ && active_) {
            LOG_TIMER("gui_render.menu_context_modal_render.modal_overlay.position");
            const float dialog_w = el_dialog_->GetOffsetWidth();
            const float dialog_h = el_dialog_->GetOffsetHeight();
            const float dialog_left = std::max(0.0f, (static_cast<float>(w) - dialog_w) * 0.5f);
            const float dialog_top = std::max(0.0f, (static_cast<float>(h) - dialog_h) * 0.5f);
            if (!dialog_position_valid_ || std::abs(dialog_left - last_dialog_left_) > 0.5f ||
                std::abs(dialog_top - last_dialog_top_) > 0.5f) {
                el_dialog_->SetProperty("left", std::format("{}px", dialog_left));
                el_dialog_->SetProperty("top", std::format("{}px", dialog_top));
                last_dialog_left_ = dialog_left;
                last_dialog_top_ = dialog_top;
                dialog_position_valid_ = true;
                position_changed = true;
                LOG_TIMER("gui_render.menu_context_modal_render.modal_overlay.position.update");
                rml_context_->Update();
            }
        }

        if (tooltip_.apply(document_ ? document_->GetElementById("body") : nullptr, last_mouse_x_, last_mouse_y_, w, h)) {
            rml_context_->Update();
            needs_update = true;
        }
        if (needs_update || position_changed) {
            next_update_at_.reset();
            const double delay = rml_context_->GetNextUpdateDelay();
            if (std::isfinite(delay))
                next_update_at_ = std::chrono::steady_clock::now() +
                                  std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                      std::chrono::duration<double>(delay));
        }
        const bool refresh_cache = needs_update || position_changed || direct_cache_.texture == 0;
        render_needed_ = false;
        LOG_TIMER("gui_render.menu_context_modal_render.modal_overlay.queue");
        rml_manager_->queueCachedVulkanContext({
            .context = rml_context_,
            .cache = &direct_cache_,
            .cache_width = w,
            .cache_height = h,
            .offset_x = 0.0f,
            .offset_y = 0.0f,
            .draw_width = static_cast<float>(w),
            .draw_height = static_cast<float>(h),
            .refresh = refresh_cache,
            .foreground = true,
            .clip = {},
        });
    }

    void RmlModalOverlay::releaseRendererResources() {
        if (rml_manager_)
            rml_manager_->releaseCachedVulkanContext(direct_cache_);
    }

    void RmlModalOverlay::OverlayEventListener::ProcessEvent(Rml::Event& event) {
        assert(overlay);
        const DispatchScope dispatch(*overlay, false);
        auto* target = event.GetTargetElement();
        if (!target)
            return;

        if (event == Rml::EventId::Submit && event.GetCurrentElement() == overlay->el_form_) {
            overlay->dismissFirstEnabledButton();
            event.StopPropagation();
            return;
        }

        if (event == Rml::EventId::Change && event.GetCurrentElement() == overlay->el_form_) {
            overlay->render_needed_ = true;
            const auto alive = target->GetObserverPtr();
            const bool submit = event.GetParameter<bool>("linebreak", false) &&
                                !event.GetParameter<bool>("numeric_step", false) && rml_input::isTextEditableElement(target);
            if (submit)
                event.StopPropagation();
            if (!overlay->setting_form_values_ && overlay->active_ && overlay->active_->on_change) {
                auto callback = overlay->active_->on_change;
                auto result = overlay->collectFormValues();
                result.changed_field = target->GetAttribute<Rml::String>("name", "");
                callback(result);
            }
            if (submit && alive) {
                overlay->dismissFirstEnabledButton();
            }
            return;
        }

        if (event == Rml::EventId::Click && event.GetCurrentElement() == overlay->el_form_) {
            for (auto* element = target; element && element != overlay->el_form_; element = element->GetParentNode()) {
                const auto action = element->GetAttribute<Rml::String>("data-form-action", "");
                if (action.empty())
                    continue;
                event.StopPropagation();
                if (overlay->active_ && overlay->active_->on_change) {
                    auto callback = overlay->active_->on_change;
                    auto result = overlay->collectFormValues();
                    result.form_action = action;
                    callback(result);
                }
                return;
            }
            return;
        }

        const auto& id = target->GetId();

        if (id == "modal-backdrop") {
            // A modal choice must be made explicitly through one of its
            // buttons. Clicking the backdrop is intentionally inert.
            event.StopPropagation();
            return;
        }

        if (id.starts_with("modal-btn-")) {
            if (target->IsClassSet("disabled"))
                return;

            const std::string idx_str = id.substr(10);
            const size_t idx = std::stoul(idx_str);
            if (overlay->active_ && idx < overlay->active_->buttons.size()) {
                overlay->dismiss(overlay->active_->buttons[idx].label);
            }
        }
    }

} // namespace lfs::vis::gui
