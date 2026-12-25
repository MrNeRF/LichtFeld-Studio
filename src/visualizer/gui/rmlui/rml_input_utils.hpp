#pragma once

#include "core/logger.hpp"
#include "gui/rmlui/rml_text_input_handler.hpp"
#include "gui/rmlui/sdl_rml_key_mapping.hpp"
#include "input/frame_input_buffer.hpp"
#include <cstdlib>

#include <RmlUi/Core.h>
#include <RmlUi/Core/EventListener.h>

#include <functional>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace lfs::vis::gui::rml_input {

    inline bool isTextEditableElement(Rml::Element* element) {
        if (!element)
            return false;

        const auto tag = element->GetTagName();
        if (tag == "textarea")
            return true;
        if (tag != "input")
            return false;

        const auto input_type = element->GetAttribute<Rml::String>("type", "text");
        return input_type.empty() || input_type == "text" || input_type == "password" ||
               input_type == "search" || input_type == "email" || input_type == "url";
    }

    template <typename Fn>
    void forEachTextEditableElement(Rml::Element* root, Fn&& fn) {
        auto visit = [&fn](auto&& self, Rml::Element* element) -> void {
            if (!element)
                return;

            if (isTextEditableElement(element))
                fn(*element);

            const int child_count = element->GetNumChildren();
            for (int i = 0; i < child_count; ++i)
                self(self, element->GetChild(i));
        };
        visit(visit, root);
    }

    inline Rml::Element* pointerDragTarget(Rml::Element* element, const int button) {
        for (; element; element = element->GetParentNode()) {
            if (element->GetAttribute<int>("data-pointer-drag", -1) == button ||
                element->GetAttribute<Rml::String>("data-pointer-drag", "") == "any")
                return element;
        }
        return nullptr;
    }

    inline bool hasFocusedKeyboardTarget(Rml::Element* element) {
        return element && element->GetTagName() != "body";
    }

    inline bool isDisplayedElement(Rml::Element* element) {
        return element && element->GetDisplay() != Rml::Style::Display::None && element->IsVisible();
    }

    inline bool isKeyboardPopupElement(Rml::Element* element) {
        if (!element)
            return false;

        const auto& tag = element->GetTagName();
        if (tag == "select")
            if (auto* select = dynamic_cast<Rml::ElementFormControlSelect*>(element); select && select->IsSelectBoxVisible())
                return true;

        const auto string_attribute = [element](const char* name) -> std::string_view {
            const auto* attribute = element->GetAttribute(name);
            return attribute && attribute->GetType() == Rml::Variant::STRING
                       ? std::string_view(attribute->GetReference<Rml::String>())
                       : std::string_view{};
        };
        const auto role = string_attribute("role");
        const auto aria_modal = string_attribute("aria-modal");
        if (tag == "dialog" || role == "dialog" || aria_modal == "true")
            return true;

        const auto classes = string_attribute("class");
        std::size_t start = 0;
        while (start < classes.size()) {
            const auto end = classes.find_first_of(" \t\r\n", start);
            const auto token = classes.substr(start, end == std::string_view::npos ? end : end - start);
            if (token.find("popup") != std::string_view::npos || token == "context-menu")
                return true;
            if (end == std::string_view::npos)
                break;
            start = end + 1;
        }
        return false;
    }

    inline bool hasOpenKeyboardPopup(Rml::Context* context) {
        if (!context)
            return false;

        auto visit = [](auto&& self, Rml::Element* element) -> bool {
            if (!isDisplayedElement(element))
                return false;
            if (isKeyboardPopupElement(element))
                return true;
            for (int i = 0; i < element->GetNumChildren(); ++i) {
                if (self(self, element->GetChild(i)))
                    return true;
            }
            return false;
        };

        for (int i = 0; i < context->GetNumDocuments(); ++i) {
            if (visit(visit, context->GetDocument(i)))
                return true;
        }
        return false;
    }

    inline bool wantsKeyboardCapture(Rml::Element* focused, Rml::Context* context) {
        return hasFocusedKeyboardTarget(focused) || hasOpenKeyboardPopup(context);
    }

    inline bool isCustomTextInputElement(Rml::Element* element) {
        return element && element->GetAttribute<Rml::String>("data-text-input", "") == "true";
    }

    inline bool wantsTextInput(Rml::Element* element) {
        return isTextEditableElement(element) || isCustomTextInputElement(element);
    }

    inline bool isSingleLineTextInput(Rml::Element* element) {
        return element && element->GetTagName() == "input" && isTextEditableElement(element);
    }

    inline bool isSelectRelatedElement(Rml::Element* element) {
        for (auto* current = element; current; current = current->GetParentNode()) {
            const auto tag = current->GetTagName();
            if (tag == "select" || tag == "selectbox")
                return true;
        }
        return false;
    }

    // Close visible select boxes when a click moves focus outside their control.
    inline bool hideOpenSelectBoxes(Rml::Context& context) {
        bool hidden = false;
        const auto visit = [&](auto&& self, Rml::Element* element) -> void {
            if (!element)
                return;
            if (auto* const select = dynamic_cast<Rml::ElementFormControlSelect*>(element);
                select && select->IsSelectBoxVisible()) {
                select->HideSelectBox();
                hidden = true;
            }
            const int child_count = element->GetNumChildren();
            for (int i = 0; i < child_count; ++i)
                self(self, element->GetChild(i));
        };
        const int document_count = context.GetNumDocuments();
        for (int i = 0; i < document_count; ++i)
            visit(visit, context.GetDocument(i));
        return hidden;
    }

    // Match cancelFocusedElement's targets so the Escape gate can reach every
    // supported cancellation (revert/blur) instead of forwarding an ordinary key.
    // Shared only by sidebar and viewport hosts. Modal/startup hosts keep their
    // own Escape rules, such as closing a modal instead of reverting a field.
    inline bool isEscapeCancelTarget(Rml::Element* element) {
        return element && (isTextEditableElement(element) || isSelectRelatedElement(element));
    }

    // During IME composition, reserve Escape for aborting composition, not field cancellation.
    inline bool shouldCancelOnEscape(Rml::Element* element, const bool composing) {
        return !composing && isEscapeCancelTarget(element);
    }

    inline bool cancelFocusedElement(Rml::Context& context) {
        auto* const focused = context.GetFocusElement();
        if (!focused)
            return false;

        if (isTextEditableElement(focused)) {
            const auto alive = focused->GetObserverPtr();
            Rml::Dictionary params;
            focused->DispatchEvent("escapecancel", params);
            if (alive)
                focused->Blur();
            return true;
        }

        if (!isSelectRelatedElement(focused))
            return false;

        focused->Blur();
        if (auto* const still_focused = context.GetFocusElement();
            still_focused && isSelectRelatedElement(still_focused)) {
            still_focused->Blur();
        }
        return true;
    }

    inline bool isRepeatedDialogAction(const FrameInputEvent& event, Rml::Element* focused = nullptr) {
        if (event.kind != FrameInputEventKind::KeyDown || !event.repeat)
            return false;
        if (event.scancode == SDL_SCANCODE_ESCAPE)
            return true;
        if (event.scancode == SDL_SCANCODE_SPACE)
            return !wantsTextInput(focused);
        return (event.scancode == SDL_SCANCODE_RETURN || event.scancode == SDL_SCANCODE_KP_ENTER) &&
               (!focused || focused->GetTagName() != "textarea");
    }

    // Mouse transitions share the keyboard timeline; never flush future text on blur.
    template <typename Pointer, typename Keyboard>
    void replayInputEvents(const std::vector<FrameInputEvent>& events,
                           const std::vector<FrameMouseButtonEvent>& buttons,
                           Pointer&& pointer, Keyboard&& keyboard) {
        for (const auto& event : events) {
            if (event.kind == FrameInputEventKind::MouseButton) {
                if (event.mouse_button_index < buttons.size())
                    pointer(buttons[event.mouse_button_index]);
            } else {
                keyboard(event);
            }
        }
    }

    // Replay one SDL event. Callers retain their own submit/cancel policies, but
    // must invoke them at the event's position in the stream, before later text.
    inline bool processKeyboardEvent(Rml::Context& context, const FrameInputEvent& event,
                                     RmlTextInputHandler* handler = nullptr) {
        if (event.kind == FrameInputEventKind::MouseButton)
            return false;
        const auto consumed = [&](bool value) {
            if (event.dispatch)
                event.dispatch->consumed |= value;
            return value;
        };
        auto* focused = context.GetFocusElement();
        // A control can become locked after it acquired focus. RmlUi retains that
        // focus, so release it before dispatching queued text or key events.
        if (focused && focused->GetComputedValues().focus() == Rml::Style::Focus::None) {
            if (auto* document = focused->GetOwnerDocument())
                document->Focus();
            return consumed(true);
        }
        const bool editable = isTextEditableElement(focused);
        const bool text_input = wantsTextInput(focused);
        if (event.kind == FrameInputEventKind::TextEditing) {
            return consumed(editable && handler && handler->handleTextEditing(event.text, event.editing_start, event.editing_length));
        }
        if (event.kind == FrameInputEventKind::Text) {
            if (std::getenv("LFS_TRACE_INPUT"))
                LOG_INFO("INPUT consumer context={} element={} text={}", context.GetName(), focused ? focused->GetTagName() : "none", event.text);
            if (!text_input)
                return false;
            if (!editable || !handler || !handler->handleTextInput(event.text))
                context.ProcessTextInput(event.text);
            consumed(true);
            return true;
        }
        const auto sc = event.scancode;
        if (handler && handler->isComposing() &&
            (sc == SDL_SCANCODE_RETURN || sc == SDL_SCANCODE_KP_ENTER || sc == SDL_SCANCODE_ESCAPE))
            return false;
        if (text_input &&
            ((sc >= SDL_SCANCODE_KP_1 && sc <= SDL_SCANCODE_KP_0) || sc == SDL_SCANCODE_KP_PERIOD))
            return false;
        const auto key = text_input
                             ? sdlTextShortcutToRml(sc, event.keycode, event.modifiers)
                             : sdlScancodeToRml(sc);
        if (key == Rml::Input::KI_UNKNOWN)
            return false;
        const int mods = sdlModsToRml(event.modifiers & SDL_KMOD_CTRL,
                                      event.modifiers & SDL_KMOD_SHIFT,
                                      event.modifiers & SDL_KMOD_ALT,
                                      event.modifiers & SDL_KMOD_GUI);
        if (event.kind == FrameInputEventKind::KeyDown) {
            if (!editable || !handler || !handler->handleKeyDown(key, mods)) {
                const bool line_break = (key == Rml::Input::KI_RETURN || key == Rml::Input::KI_NUMPADENTER) &&
                                        focused && focused->GetTagName() == "textarea" &&
                                        !(event.modifiers & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI));
                consumed(!context.ProcessKeyDown(key, mods));
                // SDL does not emit a text event for Enter. RmlUi expects the
                // newline separately, after key handlers and outside IME composition.
                if (line_break && context.GetFocusElement() == focused)
                    consumed(!context.ProcessTextInput('\n'));
            } else {
                consumed(true);
            }
        } else {
            consumed(!context.ProcessKeyUp(key, mods));
        }
        return true;
    }

    class TextInputEscapeRevertController final : public Rml::EventListener {
    public:
        using RestoreCallback = std::function<void(Rml::Element&)>;

        ~TextInputEscapeRevertController() override {
            if (Rml::GetSystemInterface())
                clear();
            else
                bindings_.clear();
        }

        void bind(Rml::Element* element, RestoreCallback restore_callback = {}) {
            if (!element || !isTextEditableElement(element) || bindings_.contains(element))
                return;

            Binding binding;
            binding.restore_callback = std::move(restore_callback);
            bindings_.emplace(element, std::move(binding));
            element->AddEventListener("focus", this);
            element->AddEventListener("blur", this);
            element->AddEventListener("escapecancel", this);
        }

        void clear() {
            for (auto& [element, _binding] : bindings_) {
                if (!element)
                    continue;
                element->RemoveEventListener("focus", this, false);
                element->RemoveEventListener("blur", this, false);
                element->RemoveEventListener("escapecancel", this, false);
            }
            bindings_.clear();
        }

        void ProcessEvent(Rml::Event& event) override {
            auto* const element = event.GetCurrentElement();
            if (!element)
                return;

            const auto it = bindings_.find(element);
            if (it == bindings_.end())
                return;

            const auto type = event.GetType();
            if (type == "focus") {
                it->second.snapshot = element->GetAttribute<Rml::String>("value", "");
                return;
            }

            if (type == "blur") {
                it->second.snapshot.clear();
                return;
            }

            if (type != "escapecancel")
                return;

            event.StopPropagation();
            const auto snapshot = it->second.snapshot;
            const bool changed = element->GetAttribute<Rml::String>("value", "") != snapshot;
            // Restoring may replace the form and clear this binding during the callback.
            auto callback = it->second.restore_callback;
            element->SetAttribute("value", snapshot);
            if (changed && callback)
                callback(*element);
        }

    private:
        struct Binding {
            Rml::String snapshot;
            RestoreCallback restore_callback;
        };

        std::unordered_map<Rml::Element*, Binding> bindings_;
    };

} // namespace lfs::vis::gui::rml_input
