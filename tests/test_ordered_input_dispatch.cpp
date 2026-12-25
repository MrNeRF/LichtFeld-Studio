/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/camera.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/image_io.hpp"
#include "core/native_fs.hpp"
#include "core/optimization_step_schedule.hpp"
#include "core/point_cloud.hpp"
#include "core/services.hpp"
#include "gui/bounds_gizmo.hpp"
#include "gui/editor/python_editor.hpp"
#include "gui/global_context_menu.hpp"
#include "gui/gui_focus_state.hpp"
#include "gui/gui_input.hpp"
#include "gui/gui_manager.hpp"
#include "gui/line_renderer.hpp"
#include "gui/line_renderer_overlays.hpp"
#include "gui/panel_input_utils.hpp"
#include "gui/rml_menu_bar.hpp"
#include "gui/rml_modal_overlay.hpp"
#include "gui/rml_sequencer_overlay.hpp"
#include "gui/rmlui/elements/python_editor_element.hpp"
#include "gui/rmlui/elements/scene_graph_element.hpp"
#include "gui/rmlui/elements/terminal_element.hpp"
#include "gui/rmlui/rml_input_utils.hpp"
#include "gui/rmlui/rml_panel_host.hpp"
#include "gui/rmlui/rml_theme.hpp"
#include "gui/rmlui/rmlui_vk_backend.hpp"
#include "gui/rotation_gizmo.hpp"
#include "gui/scale_gizmo.hpp"
#include "gui/scene_panel_native.hpp"
#include "gui/translation_gizmo.hpp"
#include "gui/ui_texture.hpp"
#include "gui/viewport_gizmo_geometry.hpp"
#include "input/frame_input_buffer.hpp"
#include "input/input_controller.hpp"
#include "input/key_codes.hpp"
#include "licht_test_support.hpp"
#include "media/video_frame_extractor.hpp"
#include "operation/undo_history.hpp"
#include "operator/operator_registry.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/render_constants.hpp"
#include "rendering/viewport_frame_desc.hpp"
#include "sequencer/sequencer_controller.hpp"
#include "test_view_targets.hpp"
#include "tools/unified_tool_registry.hpp"
#include "training/trainer.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer/scene_coordinate_utils.hpp"
#include "visualizer_impl.hpp"
#include "window/window_manager.hpp"
#include <RmlUi/Core.h>
#include <RmlUi/Core/Elements/ElementFormControlInput.h>
#include <RmlUi/Core/Elements/ElementFormControlSelect.h>
#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <future>
#include <glm/gtc/type_ptr.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <set>
#include <thread>
#include <unordered_set>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <cstdlib>
#endif

#ifndef _WIN32
namespace lfs_test_lsp {
    std::filesystem::path write_mock_lsp_server();
}
#endif

namespace lfs::vis {
    namespace {
        class NullRenderInterface final : public Rml::RenderInterface {
        public:
            Rml::CompiledGeometryHandle CompileGeometry(Rml::Span<const Rml::Vertex>,
                                                        Rml::Span<const int>) override {
                return Rml::CompiledGeometryHandle(1);
            }
            void RenderGeometry(Rml::CompiledGeometryHandle, Rml::Vector2f,
                                Rml::TextureHandle) override {}
            void ReleaseGeometry(Rml::CompiledGeometryHandle) override {}
            Rml::TextureHandle LoadTexture(Rml::Vector2i& dimensions, const Rml::String&) override {
                dimensions = Rml::Vector2i(1, 1);
                return Rml::TextureHandle(1);
            }
            Rml::TextureHandle GenerateTexture(Rml::Span<const Rml::byte>,
                                               Rml::Vector2i) override {
                return Rml::TextureHandle(1);
            }
            void ReleaseTexture(Rml::TextureHandle) override {}
            void EnableScissorRegion(bool) override {}
            void SetScissorRegion(Rml::Rectanglei) override {}
        };

        class InputEventRecorder final : public Rml::EventListener {
        public:
            void ProcessEvent(Rml::Event& event) override {
                log_.push_back(event.GetTargetElement()->GetId() + ":" + event.GetType());
            }
            int countOf(const Rml::String& entry) const {
                return static_cast<int>(std::count(log_.begin(), log_.end(), entry));
            }
            Rml::String joined() const {
                Rml::String result;
                for (const auto& entry : log_)
                    result += entry + " ";
                return result;
            }

        private:
            std::vector<Rml::String> log_;
        };

    } // namespace

    class OrderedPointerReplayTest : public ::testing::Test {
    protected:
        static void SetUpTestSuite() {
            render_interface_ = new NullRenderInterface();
            ASSERT_TRUE(Rml::Initialise());
        }

        static void TearDownTestSuite() {
            Rml::Shutdown();
            delete render_interface_;
            render_interface_ = nullptr;
        }

        void SetUp() override {
            context_ = Rml::CreateContext("pointer_delivery", Rml::Vector2i(400, 300),
                                          render_interface_);
            ASSERT_NE(context_, nullptr) << "headless RmlUi context could not be created";

            document_ = context_->LoadDocumentFromMemory(
                "<rml><head><style>body { width:400px; height:300px; }</style></head><body/></rml>");
            ASSERT_NE(document_, nullptr);
            document_->Show();
            context_->Update();
        }

        void TearDown() override {
            if (context_)
                Rml::RemoveContext(context_->GetName());
            context_ = nullptr;
            document_ = nullptr;
            gui::guiFocusState().reset();
        }

        static inline NullRenderInterface* render_interface_ = nullptr;
        Rml::Context* context_ = nullptr;
        Rml::ElementDocument* document_ = nullptr;
        InputEventRecorder recorder_;
    };

} // namespace lfs::vis

namespace lfs::vis {
    namespace {
        FrameInputBuffer orderedTypingFrame(const bool backspace) {
            FrameInputBuffer frame;
            SDL_Event event{};
            event.type = SDL_EVENT_TEXT_INPUT;
            event.text.text = backspace ? "a" : "(";
            frame.processEvent(event);
            if (!backspace) {
                event.text.text = ")";
                frame.processEvent(event);
            }
            event = {};
            event.type = SDL_EVENT_KEY_DOWN;
            event.key.scancode = backspace ? SDL_SCANCODE_BACKSPACE : SDL_SCANCODE_RETURN;
            frame.processEvent(event);
            event.type = SDL_EVENT_KEY_UP;
            frame.processEvent(event);
            if (backspace) {
                event = {};
                event.type = SDL_EVENT_TEXT_INPUT;
                event.text.text = "b";
                frame.processEvent(event);
            }
            return frame;
        }
    } // namespace

    TEST_F(OrderedPointerReplayTest, DocumentReceivesKeysWithoutTextFocus) {
        document_->SetId("keyboard-document");
        document_->AddEventListener("keydown", &recorder_);
        ASSERT_TRUE(document_->Focus());
        ASSERT_EQ(context_->GetFocusElement(), document_);
        const FrameInputEvent event{.kind = FrameInputEventKind::KeyDown, .scancode = SDL_SCANCODE_A};
        EXPECT_TRUE(gui::rml_input::processKeyboardEvent(*context_, event));
        EXPECT_EQ(recorder_.countOf("keyboard-document:keydown"), 1) << recorder_.joined();
        document_->RemoveEventListener("keydown", &recorder_);
    }

    TEST_F(OrderedPointerReplayTest, TextFieldConsumesSdlTextAndKeysInArrivalOrder) {
        ASSERT_TRUE(Rml::LoadFontFace((std::filesystem::path(PROJECT_ROOT_PATH) /
                                       "src/visualizer/gui/assets/fonts/Inter-Regular.ttf")
                                          .string()));
        auto element = document_->CreateElement("input");
        element->SetProperty("font-family", "Inter");
        element->SetProperty("font-size", "14px");
        element->SetProperty("width", "200px");
        element->SetProperty("height", "24px");
        auto* field = dynamic_cast<Rml::ElementFormControl*>(element.get());
        ASSERT_NE(field, nullptr);
        struct ValueOnKey : Rml::EventListener {
            explicit ValueOnKey(Rml::ElementFormControl& value) : field(value) {}
            Rml::ElementFormControl& field;
            std::string before_edit;
            void ProcessEvent(Rml::Event& event) override {
                const auto key = event.GetParameter<int>("key_identifier", 0);
                if (key == Rml::Input::KI_RETURN || key == Rml::Input::KI_BACK)
                    before_edit = field.GetValue();
            }
        } listener(*field);
        field->AddEventListener("keydown", &listener);
        document_->AppendChild(std::move(element));
        context_->Update();
        for (const bool backspace : {false, true}) {
            field->SetValue("");
            context_->Update();
            ASSERT_TRUE(field->Focus());
            const auto input = gui::buildPanelInputFromSDL(orderedTypingFrame(backspace));
            for (const auto& event : input.input_events)
                gui::rml_input::processKeyboardEvent(*context_, event);
            EXPECT_EQ(listener.before_edit, backspace ? "a" : "()");
            EXPECT_EQ(field->GetValue(), backspace ? "b" : "()");
        }
        field->RemoveEventListener("keydown", &listener);
    }

    TEST_F(OrderedPointerReplayTest, GlobalInputDispatchOwnsTextHandlerAndKeyReleases) {
        ASSERT_TRUE(Rml::LoadFontFace((std::filesystem::path(PROJECT_ROOT_PATH) /
                                       "src/visualizer/gui/assets/fonts/Inter-Regular.ttf")
                                          .string()));
        auto* other = Rml::CreateContext("other-input-context", {400, 300}, render_interface_);
        ASSERT_NE(other, nullptr);
        auto* other_document = other->CreateDocument();
        other_document->Show();
        gui::RmlTextInputHandler handler;
        Rml::SetTextInputHandler(&handler);
        {
            gui::RmlUIManager dispatcher;
            std::array<Rml::Context*, 2> contexts{context_, other};
            std::array<Rml::ElementFormControl*, 2> fields{};
            for (int i = 0; i < 2; ++i) {
                auto* doc = i ? other_document : document_;
                auto field = doc->CreateElement("input");
                field->SetProperty("font-family", "Inter");
                field->SetProperty("font-size", "14px");
                field->SetProperty("width", "200px");
                field->SetProperty("height", "24px");
                fields[i] = dynamic_cast<Rml::ElementFormControl*>(field.get());
                fields[i]->SetValue(i ? "" : "original");
                field->SetId(i ? "field-b" : "field-a");
                field->AddEventListener("keyup", &recorder_);
                doc->AppendChild(std::move(field));
                contexts[i]->Update();
            }
            // B registers first, matching the render order that used to retarget A's Ctrl+A.
            for (int i : {1, 0}) {
                dispatcher.routeInput(contexts[i], {}, [&, i](const gui::PanelInputState& input) {
                    if (input.mouse_clicked[0]) {
                        if (int(input.mouse_x) == i)
                            fields[i]->Focus();
                        else if (auto* focus = contexts[i]->GetFocusElement())
                            focus->Blur();
                    }
                    for (const auto& event : input.input_events)
                        gui::rml_input::processKeyboardEvent(*contexts[i], event, &handler);
                });
            }
            ASSERT_TRUE(fields[0]->Focus());
            SDL_Event event{};
            event.type = SDL_EVENT_KEY_DOWN;
            event.key.scancode = SDL_SCANCODE_A;
            event.key.mod = SDL_KMOD_CTRL;
            event.key.down = true;
            EXPECT_TRUE(dispatcher.dispatchInputEvent(event).consumed);
            event = {};
            event.type = SDL_EVENT_TEXT_INPUT;
            event.text.text = "x";
            EXPECT_TRUE(dispatcher.dispatchInputEvent(event).consumed);
            event = {};
            event.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
            event.button.button = SDL_BUTTON_LEFT;
            event.button.x = 1;
            dispatcher.dispatchInputEvent(event);
            event = {};
            event.type = SDL_EVENT_TEXT_EDITING;
            event.edit.text = "y";
            event.edit.start = 1;
            dispatcher.dispatchInputEvent(event);
            event.type = SDL_EVENT_TEXT_INPUT;
            event.text.text = "y";
            dispatcher.dispatchInputEvent(event);
            EXPECT_EQ(fields[0]->GetValue(), "x");
            EXPECT_EQ(fields[1]->GetValue(), "y");
            event = {};
            event.type = SDL_EVENT_KEY_UP;
            event.key.scancode = SDL_SCANCODE_A;
            EXPECT_TRUE(dispatcher.dispatchInputEvent(event).consumed);
            EXPECT_EQ(recorder_.countOf("field-a:keyup"), 1);
            EXPECT_EQ(recorder_.countOf("field-b:keyup"), 0);
            fields[1]->Blur();
            event.type = SDL_EVENT_KEY_DOWN;
            event.key.scancode = SDL_SCANCODE_LALT;
            event.key.down = true;
            EXPECT_FALSE(dispatcher.dispatchInputEvent(event).consumed);
            fields[0]->Focus();
            event.type = SDL_EVENT_KEY_UP;
            event.key.down = false;
            const auto release = dispatcher.dispatchInputEvent(event);
            EXPECT_FALSE(release.consumed);
            EXPECT_TRUE(release.owned_release);
            auto button = document_->CreateElement("button");
            auto* action = document_->AppendChild(std::move(button));
            ASSERT_TRUE(action->Focus());
            event.type = SDL_EVENT_KEY_DOWN;
            event.key.down = true;
            event.key.scancode = SDL_SCANCODE_Z;
            event.key.mod = SDL_KMOD_CTRL;
            EXPECT_FALSE(dispatcher.dispatchInputEvent(event).consumed);
            for (auto* field : fields)
                field->RemoveEventListener("keyup", &recorder_);
        }
        Rml::SetTextInputHandler(nullptr);
        Rml::RemoveContext("other-input-context");
    }

    TEST_F(OrderedPointerReplayTest, TerminalTextDispatchSurvivesRepeatedFocusChangesWithoutRendering) {
        static Rml::ElementInstancerGeneric<gui::TerminalElement> instancer;
        Rml::Factory::RegisterElementInstancer("terminal-view", &instancer);
        auto element = document_->CreateElement("terminal-view");
        auto* terminal = element.get();
        terminal->SetProperty("position", "absolute");
        terminal->SetProperty("left", "0px");
        terminal->SetProperty("top", "0px");
        terminal->SetProperty("width", "100px");
        terminal->SetProperty("height", "100px");
        document_->AppendChild(std::move(element));
        auto button = document_->CreateElement("button");
        auto* tab = document_->AppendChild(std::move(button));
        context_->Update();
        ASSERT_TRUE(SDL_InitSubSystem(SDL_INIT_VIDEO));
        auto* window = SDL_CreateWindow("Input collection", 100, 100, SDL_WINDOW_HIDDEN);
        ASSERT_NE(window, nullptr);
        {
            gui::RmlUIManager dispatcher(window);
            std::string received;
            dispatcher.routeInput(context_, {}, [&](const gui::PanelInputState& input) {
                if (!input.mouse_button_events.empty()) {
                    context_->ProcessMouseMove(50, 50, 0);
                    if (input.mouse_clicked[0])
                        context_->ProcessMouseButtonDown(0, 0);
                    if (input.mouse_released[0])
                        context_->ProcessMouseButtonUp(0, 0);
                }
                for (const auto& event : input.input_events)
                    if (event.kind == FrameInputEventKind::Text && context_->GetFocusElement() == terminal)
                        received += event.text;
            });
            for (int i = 0; i < 30; ++i) {
                ASSERT_TRUE(tab->Focus());
                dispatcher.syncTextInput();
                EXPECT_FALSE(gui::guiFocusState().want_text_input);
                EXPECT_FALSE(SDL_TextInputActive(window));
                EXPECT_FALSE(gui::guiFocusState().want_text_input);
                SDL_Event event{};
                event.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
                event.button.button = SDL_BUTTON_LEFT;
                event.button.x = event.button.y = 50;
                dispatcher.dispatchInputEvent(event);
                event.type = SDL_EVENT_MOUSE_BUTTON_UP;
                dispatcher.dispatchInputEvent(event);
                EXPECT_TRUE(gui::guiFocusState().want_text_input);
                event = {};
                event.type = SDL_EVENT_TEXT_INPUT;
                event.text.text = "x";
                EXPECT_TRUE(dispatcher.dispatchInputEvent(event).consumed);
                EXPECT_EQ(received, std::string(i + 1, 'x'));
                EXPECT_TRUE(SDL_TextInputActive(window));
            }
            ASSERT_TRUE(tab->Focus());
            dispatcher.syncTextInput();
            EXPECT_FALSE(SDL_TextInputActive(window));
        }
        SDL_DestroyWindow(window);
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
    }

    TEST_F(OrderedPointerReplayTest, TerminalClickClaimsTextInputFocus) {
        static Rml::ElementInstancerGeneric<gui::TerminalElement> instancer;
        Rml::Factory::RegisterElementInstancer("terminal-view", &instancer);
        auto element = document_->CreateElement("terminal-view");
        auto* terminal = element.get();
        terminal->SetProperty("position", "absolute");
        terminal->SetProperty("left", "0px");
        terminal->SetProperty("top", "0px");
        terminal->SetProperty("width", "100px");
        terminal->SetProperty("height", "100px");
        document_->AppendChild(std::move(element));
        context_->Update();
        EXPECT_TRUE(gui::rml_input::wantsTextInput(context_->GetElementAtPoint({50, 50})));
        context_->ProcessMouseMove(50, 50, 0);
        context_->ProcessMouseButtonDown(0, 0);
        context_->ProcessMouseButtonUp(0, 0);
        EXPECT_EQ(context_->GetFocusElement(), terminal);
        EXPECT_TRUE(gui::rml_input::wantsTextInput(context_->GetFocusElement()));
    }

    TEST_F(OrderedPointerReplayTest, FocusTransitionsSplitKeyboardReplayBetweenFields) {
        ASSERT_TRUE(Rml::LoadFontFace((std::filesystem::path(PROJECT_ROOT_PATH) /
                                       "src/visualizer/gui/assets/fonts/Inter-Regular.ttf")
                                          .string()));
        std::array<Rml::ElementFormControl*, 2> fields{};
        for (int i = 0; i < 2; ++i) {
            auto element = document_->CreateElement("input");
            element->SetProperty("font-family", "Inter");
            element->SetProperty("font-size", "14px");
            element->SetProperty("width", "200px");
            element->SetProperty("height", "24px");
            fields[i] = dynamic_cast<Rml::ElementFormControl*>(element.get());
            document_->AppendChild(std::move(element));
        }
        context_->Update();
        FrameInputBuffer frame;
        SDL_Event event{};
        const auto click = [&](float x) {
            event = {};
            event.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
            event.button.button = SDL_BUTTON_LEFT;
            event.button.x = x;
            frame.processEvent(event);
            event.type = SDL_EVENT_MOUSE_BUTTON_UP;
            frame.processEvent(event);
        };
        const auto text = [&](const char* value) {
            event = {};
            event.type = SDL_EVENT_TEXT_INPUT;
            event.text.text = value;
            frame.processEvent(event);
        };
        click(0);
        text("x");
        click(1);
        text("y");
        // Replay independently for each panel, as hosts do. The other panel's
        // click blurs this field at that point, without consuming future text.
        for (int panel = 0; panel < 2; ++panel) {
            gui::rml_input::replayInputEvents(frame.input_events, frame.mouse_button_events, [&](const FrameMouseButtonEvent& button) {
                    if (!button.down) return;
                    if (int(button.x) == panel) fields[panel]->Focus();
                    else if (auto* focused = context_->GetFocusElement()) focused->Blur(); }, [&](const FrameInputEvent& input) { gui::rml_input::processKeyboardEvent(*context_, input); });
        }
        EXPECT_EQ(fields[0]->GetValue(), "x");
        EXPECT_EQ(fields[1]->GetValue(), "y");
    }

    TEST_F(OrderedPointerReplayTest, RepeatedModalActionsDoNotCancelAfterFieldBlur) {
        auto element = document_->CreateElement("input");
        auto* field = element.get();
        document_->AppendChild(std::move(element));
        ASSERT_TRUE(field->Focus());
        const FrameInputEvent escape{.scancode = SDL_SCANCODE_ESCAPE};
        const FrameInputEvent repeated{.scancode = SDL_SCANCODE_ESCAPE, .repeat = true};
        ASSERT_FALSE(gui::rml_input::isRepeatedDialogAction(escape));
        EXPECT_TRUE(gui::rml_input::cancelFocusedElement(*context_));
        EXPECT_NE(context_->GetFocusElement(), field);
        EXPECT_TRUE(gui::rml_input::isRepeatedDialogAction(repeated));
        EXPECT_TRUE(gui::rml_input::isRepeatedDialogAction({.scancode = SDL_SCANCODE_RETURN, .repeat = true}));
        EXPECT_FALSE(gui::rml_input::isRepeatedDialogAction({.scancode = SDL_SCANCODE_BACKSPACE, .repeat = true}));
        EXPECT_FALSE(gui::rml_input::isRepeatedDialogAction({.scancode = SDL_SCANCODE_LEFT, .repeat = true}));
        auto multiline = document_->CreateElement("textarea");
        EXPECT_FALSE(gui::rml_input::isRepeatedDialogAction({.scancode = SDL_SCANCODE_RETURN, .repeat = true}, multiline.get()));
        EXPECT_TRUE(gui::rml_input::isRepeatedDialogAction(repeated, multiline.get()));
        auto button = document_->CreateElement("button");
        const FrameInputEvent space{.scancode = SDL_SCANCODE_SPACE, .repeat = true};
        EXPECT_TRUE(gui::rml_input::isRepeatedDialogAction(space, button.get()));
        EXPECT_FALSE(gui::rml_input::isRepeatedDialogAction(space, field));
        EXPECT_FALSE(gui::rml_input::isRepeatedDialogAction(space, multiline.get()));
        button->SetAttribute("type", "button");
        button->SetProperty("tab-index", "auto");
        button->SetProperty("width", "100px");
        button->SetProperty("height", "24px");
        auto* action = document_->AppendChild(std::move(button));
        action->SetId("repeat-action");
        action->AddEventListener("click", &recorder_);
        ASSERT_TRUE(action->Focus());
        if (!gui::rml_input::isRepeatedDialogAction(space, context_->GetFocusElement()))
            gui::rml_input::processKeyboardEvent(*context_, space);
        EXPECT_EQ(recorder_.countOf("repeat-action:click"), 0);
        context_->Update();
        gui::rml_input::processKeyboardEvent(*context_, {.scancode = SDL_SCANCODE_SPACE});
        gui::rml_input::processKeyboardEvent(*context_, {.kind = FrameInputEventKind::KeyUp, .scancode = SDL_SCANCODE_SPACE});
        EXPECT_EQ(recorder_.countOf("repeat-action:click"), 1);
        action->RemoveEventListener("click", &recorder_);
    }

    TEST_F(OrderedPointerReplayTest, PythonEditorConsumesSdlTextAndKeysInArrivalOrder) {
        static Rml::ElementInstancerGeneric<gui::PythonEditorElement> instancer;
        Rml::Factory::RegisterElementInstancer("python-editor", &instancer);
        editor::PythonEditor editor;
        auto element = document_->CreateElement("python-editor");
        auto* view = dynamic_cast<gui::PythonEditorElement*>(element.get());
        ASSERT_NE(view, nullptr);
        view->setEditor(&editor);
        document_->AppendChild(std::move(element));
        context_->Update();
        for (const bool backspace : {false, true}) {
            editor.setText("");
            ASSERT_TRUE(view->Focus());
            const auto input = gui::buildPanelInputFromSDL(orderedTypingFrame(backspace));
            for (const auto& event : input.input_events)
                gui::rml_input::processKeyboardEvent(*context_, event);
            EXPECT_EQ(editor.getText(), backspace ? "b" : "()\n");
        }
        editor.setText("a");
        ASSERT_TRUE(view->Focus());
        gui::rml_input::processKeyboardEvent(*context_, {.scancode = SDL_SCANCODE_A, .modifiers = SDL_KMOD_CTRL});
        gui::rml_input::processKeyboardEvent(*context_, {.kind = FrameInputEventKind::Text, .text = "£"});
        gui::rml_input::processKeyboardEvent(*context_, {.kind = FrameInputEventKind::Text, .text = "x"});
        EXPECT_EQ(editor.getText(), "£x");
        view->setEditor(nullptr);
    }

    TEST_F(OrderedPointerReplayTest, PythonEditorPasteAndUndoUsePrintedLettersAcrossLayouts) {
        ASSERT_TRUE(SDL_InitSubSystem(SDL_INIT_VIDEO) || SDL_WasInit(SDL_INIT_VIDEO) != 0);
        static Rml::ElementInstancerGeneric<gui::PythonEditorElement> instancer;
        Rml::Factory::RegisterElementInstancer("python-editor", &instancer);
        editor::PythonEditor editor;
        auto element = document_->CreateElement("python-editor");
        auto* view = dynamic_cast<gui::PythonEditorElement*>(element.get());
        ASSERT_NE(view, nullptr);
        view->setEditor(&editor);
        document_->AppendChild(std::move(element));
        context_->Update();

        struct LayoutShortcuts {
            const char* name;
            SDL_Scancode undo_scancode;
            SDL_Scancode redo_scancode;
            SDL_Scancode select_all_scancode;
        };
        const std::string pasted = "x = 1\r\nprint(x)";
        for (const LayoutShortcuts layout : {
                 LayoutShortcuts{"QWERTY", SDL_SCANCODE_Z, SDL_SCANCODE_Y, SDL_SCANCODE_A},
                 LayoutShortcuts{"AZERTY", SDL_SCANCODE_W, SDL_SCANCODE_Y, SDL_SCANCODE_Q},
                 LayoutShortcuts{"QWERTZ", SDL_SCANCODE_Y, SDL_SCANCODE_Z, SDL_SCANCODE_A},
             }) {
            SCOPED_TRACE(layout.name);
            editor.setText("");
            ASSERT_TRUE(view->Focus());
            ASSERT_TRUE(SDL_SetClipboardText(pasted.c_str()));

            // Paste into empty buffer, undo, redo, and undo again.
            gui::rml_input::processKeyboardEvent(
                *context_, {.scancode = SDL_SCANCODE_V, .keycode = SDLK_V, .modifiers = SDL_KMOD_CTRL});
            EXPECT_EQ(editor.getText(), pasted);

            gui::rml_input::processKeyboardEvent(
                *context_, {.scancode = layout.undo_scancode, .keycode = SDLK_Z, .modifiers = SDL_KMOD_CTRL});
            EXPECT_TRUE(editor.getText().empty());

            gui::rml_input::processKeyboardEvent(
                *context_, {.scancode = layout.redo_scancode, .keycode = SDLK_Y, .modifiers = SDL_KMOD_CTRL});
            EXPECT_EQ(editor.getText(), pasted);

            gui::rml_input::processKeyboardEvent(
                *context_, {.scancode = layout.undo_scancode, .keycode = SDLK_Z, .modifiers = SDL_KMOD_CTRL});
            EXPECT_TRUE(editor.getText().empty());

            // Select-all + paste replacement + undo restores previous content.
            editor.setText("original()");
            gui::rml_input::processKeyboardEvent(
                *context_, {.scancode = layout.select_all_scancode, .keycode = SDLK_A, .modifiers = SDL_KMOD_CTRL});
            gui::rml_input::processKeyboardEvent(
                *context_, {.scancode = SDL_SCANCODE_V, .keycode = SDLK_V, .modifiers = SDL_KMOD_CTRL});
            EXPECT_EQ(editor.getText(), pasted);

            gui::rml_input::processKeyboardEvent(
                *context_, {.scancode = layout.undo_scancode, .keycode = SDLK_Z, .modifiers = SDL_KMOD_CTRL});
            EXPECT_EQ(editor.getText(), "original()");
        }
        view->setEditor(nullptr);
    }

    TEST_F(OrderedPointerReplayTest, ShaderDocumentRendersEditsAndUndoesWithoutPythonAnalysis) {
        static Rml::ElementInstancerGeneric<gui::PythonEditorElement> instancer;
        Rml::Factory::RegisterElementInstancer("python-editor", &instancer);
        editor::PythonEditor editor;
        editor.setDocumentKind(editor::DocumentKind::Shader);
        editor.setText("import lfs;\n");
        auto element = document_->CreateElement("python-editor");
        auto* view = dynamic_cast<gui::PythonEditorElement*>(element.get());
        ASSERT_NE(view, nullptr);
        view->setEditor(&editor);
        document_->AppendChild(std::move(element));
        context_->Update();
        ASSERT_TRUE(view->Focus());
        gui::rml_input::processKeyboardEvent(*context_, {.kind = FrameInputEventKind::Text, .text = "x"});
        editor.renderRml(*view, 200.0f, 80.0f, 14.0f);
        EXPECT_FALSE(editor.pythonAnalysisActive());
        EXPECT_FALSE(editor.hasActiveCompletion());
        EXPECT_TRUE(editor.syntaxSymbols().empty());
        const auto edited = editor.getText();
        editor.setDocumentKind(editor::DocumentKind::Python);
        editor.setDocumentKind(editor::DocumentKind::Shader);
        EXPECT_EQ(editor.getText(), edited);
        gui::rml_input::processKeyboardEvent(*context_, {.scancode = SDL_SCANCODE_Z, .modifiers = SDL_KMOD_CTRL});
        EXPECT_EQ(editor.getText(), "import lfs;\n");
        gui::rml_input::processKeyboardEvent(*context_, {.scancode = SDL_SCANCODE_SPACE, .modifiers = SDL_KMOD_CTRL});
        editor.refreshSyntaxDiagnostics();
        editor.renderRml(*view, 200.0f, 80.0f, 14.0f);
        EXPECT_FALSE(editor.pythonAnalysisActive());
        EXPECT_FALSE(editor.hasActiveCompletion());
        view->setEditor(nullptr);
    }

    TEST_F(OrderedPointerReplayTest, DotOffersCompletionAfterThePanelConsumesTheEdit) {
#ifdef _WIN32
        GTEST_SKIP() << "Mock language server fixture is POSIX-only.";
#else
        const auto script = lfs_test_lsp::write_mock_lsp_server();
        setenv("LFS_PYTHON_LSP", script.c_str(), 1);
        setenv("LFS_PYTHON_LSP_WORKSPACE", (script.parent_path() / "workspace").c_str(), 1);
        static Rml::ElementInstancerGeneric<gui::PythonEditorElement> instancer;
        Rml::Factory::RegisterElementInstancer("python-editor", &instancer);
        editor::PythonEditor editor;
        auto element = document_->CreateElement("python-editor");
        auto* view = dynamic_cast<gui::PythonEditorElement*>(element.get());
        ASSERT_NE(view, nullptr);
        view->setEditor(&editor);
        document_->AppendChild(std::move(element));
        context_->Update();
        ASSERT_TRUE(view->Focus());
        for (const char* piece : {"l", "f", "."})
            gui::rml_input::processKeyboardEvent(*context_, {.kind = FrameInputEventKind::Text, .text = piece});
        EXPECT_EQ(editor.getText(), "lf.");
        // The docked console consumes the edit before the deferred Rml render.
        EXPECT_TRUE(editor.consumeTextChanged());
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!editor.hasActiveCompletion() && std::chrono::steady_clock::now() < deadline) {
            editor.renderRml(*view, 200.0f, 80.0f, 14.0f);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        EXPECT_TRUE(editor.hasActiveCompletion());
        editor.renderRml(*view, 200.0f, 80.0f, 14.0f);
        EXPECT_TRUE(gui::guiFocusState().want_text_input);
        view->setEditor(nullptr);
        unsetenv("LFS_PYTHON_LSP");
        unsetenv("LFS_PYTHON_LSP_WORKSPACE");
#endif
    }
} // namespace lfs::vis

namespace lfs::vis {
    class WindowInputDispatchTest : public ::testing::Test {
    protected:
        virtual bool keepSceneHandlers() const { return false; }
        void SetUp() override {
            ASSERT_TRUE(SDL_Init(SDL_INIT_VIDEO));
            ViewerOptions options;
            options.show_startup_overlay = false;
            options.safe_mode = true;
            viewer_ = std::make_unique<VisualizerImpl>(options);
            window_ = viewer_->getWindowManager();
            gui_ = viewer_->getGuiManager();
            if (!keepSceneHandlers()) {
                lfs::event::EventBridge::instance().clear_all();
            }
            window_->window_ = SDL_CreateWindow("Input dispatch", 400, 300, SDL_WINDOW_HIDDEN);
            ASSERT_NE(window_->window_, nullptr);
            ASSERT_TRUE(manager().initWithRenderInterface(window_->window_, 1.f,
                                                          std::make_unique<NullRenderInterface>(), nullptr));
            gui_->startup_overlay_.dismiss();
            controller_ = std::make_unique<InputController>(window_->window_, view_targets_);
            window_->setInputController(controller_.get());
            context_ = manager().createContext("dispatch-field", 400, 300);
            document_ = context_->LoadDocumentFromMemory(
                "<rml><head><style>body { width:400px; height:300px; font-family:Inter; font-size:14px; }"
                "input { position:absolute; left:10px; top:10px; width:180px; height:40px; }"
                "</style></head><body><input id='field' type='text'/></body></rml>");
            ASSERT_NE(document_, nullptr);
            document_->Show();
            context_->Update();
            field_ = dynamic_cast<Rml::ElementFormControlInput*>(document_->GetElementById("field"));
            ASSERT_NE(field_, nullptr);
            revert_.bind(field_);
            manager().trackContextFrame(context_, 0, 0);
            manager().routeInput(context_, {}, [this](const gui::PanelInputState& input) {
                for (const auto& button : input.mouse_button_events) {
                    context_->ProcessMouseMove(button.x, button.y, 0);
                    if (button.down)
                        context_->ProcessMouseButtonDown(button.button, 0);
                    else
                        context_->ProcessMouseButtonUp(button.button, 0);
                }
                for (const auto& event : input.input_events) {
                    if (event.kind == FrameInputEventKind::KeyDown && event.scancode == SDL_SCANCODE_ESCAPE &&
                        gui::rml_input::cancelFocusedElement(*context_)) {
                        event.dispatch->consumed = true;
                        continue;
                    }
                    gui::rml_input::processKeyboardEvent(*context_, event, manager().getTextInputHandler());
                }
            });
        }
        void TearDown() override {
            manager().ui_renderer_ = nullptr;
            // These entries exercise desktop input/stacking with real SDL windows,
            // without a GPU renderer. Remove them before normal context teardown.
            for (auto* context : desktop_contexts_) {
                manager().context_windows_.erase(context);
                manager().native_windows_.erase(context);
            }
            gui::PanelRegistry::instance().unregister_panel("test.input_float");
            gui::PanelRegistry::instance().unregister_panel("test.input_float_front");
            for (const char* id : kPropertiesTabs)
                gui::PanelRegistry::instance().unregister_panel(id);
            gui::cancelTranslationGizmoDrag();
            gui::cancelRotationGizmoDrag();
            gui::cancelScaleGizmoDrag();
            gui::cancelBoundsGizmoDrag();
            revert_.clear();
            gui_->startup_overlay_.shutdown();
            controller_.reset();
            viewer_.reset();
            Rml::SetSystemInterface(nullptr);
            Rml::SetRenderInterface(nullptr);
            services().clear();
            gui::guiFocusState().reset();
        }
        gui::RmlUIManager& manager() { return gui_->rmlui_manager_; }
        void setEventWatchActive(bool active) { window_->watching_event_ = active; }
        bool hasDesktopHost(const Rml::Context* context) { return manager().native_windows_.contains(context); }
        void failExternalGraphics(int& attempts) {
            manager().native_windows_enabled_ = true;
            manager().create_native_graphics_ = [&attempts]() -> std::unique_ptr<GraphicsContext> {
                ++attempts;
                return nullptr;
            };
        }
        void setKeyboardContext(Rml::Context* context, bool external_enabled) {
            manager().keyboard_context_ = context;
            manager().native_windows_enabled_ = external_enabled;
        }
        void mapContextWindow(Rml::Context* context, SDL_Window* window) {
            manager().context_windows_[context] = window;
        }
        std::vector<Rml::Context*> desktop_contexts_;
        bool applyPin(SDL_Window* window, bool pinned) {
            return manager().applyNativeWindowPin(window, pinned);
        }
        std::pair<Rml::Context*, SDL_Window*> attachDesktopContext(const char* name, const char* panel_id) {
            auto* context = manager().createContext(name, 200, 100);
            if (!context)
                return {nullptr, nullptr};
            auto* window = SDL_CreateWindow("Desktop pin regression", 200, 100, SDL_WINDOW_HIDDEN);
            if (!window)
                return {context, nullptr};
            auto native = std::make_unique<gui::RmlUIManager::NativeWindow>();
            native->window = window;
            native->name = name;
            native->graphics = createGraphicsContext();
            native->graphics->setAuxiliaryWindow(true);
            manager().native_windows_[context] = std::move(native);
            mapContextWindow(context, window);
            SDL_SetStringProperty(SDL_GetWindowProperties(window), "lfs.panel_id", panel_id);
            desktop_contexts_.push_back(context);
            return {context, window};
        }
        GraphicsContext* desktopGraphics(Rml::Context* context) {
            return manager().native_windows_.at(context)->graphics.get();
        }
        void attachInputHost(gui::RmlPanelHost& host, int width, int height, const char* markup) {
            // Input uses the real host and null geometry renderer, without a GPU frame.
            manager().ui_renderer_ = &input_renderer_;
            host.rml_context_ = manager().createContext(host.context_name_, width, height);
            std::string styled_markup = markup;
            styled_markup.insert(styled_markup.find("<style>") + 7, gui::rml_theme::getComponentsRCSS());
            host.document_ = host.rml_context_->LoadDocumentFromMemory(styled_markup);
            ASSERT_NE(host.document_, nullptr);
            host.document_->Show();
            host.rml_context_->Update();
            host.last_fbo_w_ = width;
            host.last_fbo_h_ = height;
        }
        void forwardHost(gui::RmlPanelHost& host, float x, float y, gui::PanelInputState input = {}) {
            host.setInput(&input);
            host.forwardInput(x, y);
            host.setInput(nullptr);
        }
        void registerInputFloat(float x = 100.f, std::function<void()> suspend = {},
                                const char* id = "test.input_float", gui::RmlPanelHost* host = nullptr) {
            class Panel final : public gui::IPanel {
            public:
                explicit Panel(std::function<void()> suspend, std::function<void(const gui::PanelDirectRenderRequest&)> draw)
                    : suspend_(std::move(suspend)), forward_(std::move(draw)) {}
                gui::PanelDirectRenderResult renderDirect(const gui::PanelDirectRenderRequest& request,
                                                          const gui::PanelDrawContext&) override {
                    if (forward_ && request.mode == gui::PanelDirectRenderMode::Draw)
                        forward_(request);
                    return {.handled = true, .height = 100.f};
                }
                void suspendInput() override {
                    if (suspend_)
                        suspend_();
                }
                void draw(const gui::PanelDrawContext&) override {}
                gui::PanelRenderCapabilities renderCapabilities() const override { return {.direct = true}; }

            private:
                std::function<void()> suspend_;
                std::function<void(const gui::PanelDirectRenderRequest&)> forward_;
            };
            gui::PanelInfo info;
            info.id = id;
            info.label = "Input float";
            info.space = gui::PanelSpace::Floating;
            info.initial_width = 180.f;
            info.panel = std::make_shared<Panel>(std::move(suspend), [this, host](const auto& request) {
                if (host && request.input)
                    forwardHost(*host, request.x, request.y, *request.input);
            });
            ASSERT_TRUE(gui::PanelRegistry::instance().register_panel(std::move(info)));
            auto state = gui::PanelRegistry::instance().capture_project_state();
            std::erase_if(state, [id](const auto& panel) {
                return panel.id == id || (panel.id != "test.input_float" && panel.id != "test.input_float_front");
            });
            state.push_back({
                .id = id,
                .space = gui::PanelSpace::Floating,
                .enabled = true,
                .float_x = x,
                .float_y = 60.f,
                .float_user_height = 100.f,
                .float_last_bounds_valid = true,
                .float_last_x = x,
                .float_last_y = 60.f,
                .float_last_w = 180.f,
                .float_last_h = 100.f,
                .float_auto_center = false,
            });
            gui::PanelRegistry::instance().apply_project_state(state);
            ASSERT_TRUE(gui::PanelRegistry::instance().isPositionOverFloatingPanel(x + 40, 100));
        }
        static bool hostOwnsPointer(const gui::RmlPanelHost& host) { return host.mouse_captured_[0]; }
        static constexpr std::array kPropertiesTabs{"test.tab_first", "test.tab_second", "test.tab_third",
                                                    "test.tab_fourth"};
        // Draws the default screen with four properties tabs, more than its short properties
        // area shows, and returns that area. The last one is a closeable plugin tab.
        screen::AreaId drawOverflowingPropertiesTabs() {
            class Panel final : public gui::IPanel {
                void draw(const gui::PanelDrawContext&) override {}
                gui::PanelRenderCapabilities renderCapabilities() const override { return {.direct = true}; }
            };
            for (const char* id : kPropertiesTabs) {
                gui::PanelInfo info;
                info.id = id;
                info.label = id;
                info.space = gui::PanelSpace::MainPanelTab;
                info.tab_closeable = std::string_view(id) == kPropertiesTabs.back();
                info.panel = std::make_shared<Panel>();
                EXPECT_TRUE(gui::PanelRegistry::instance().register_panel(std::move(info)));
            }
            gui_->screenHost().init({.screens = &viewer_->screens(), .rml = &manager(), .scene_manager = viewer_->getSceneManager()});
            gui_->screenHost().layout({0.0f, 0.0f, 1000.0f, 300.0f}, 1.0f);
            drawScreen();
            drawScreen();
            for (const auto& area : gui_->screenHost().areas())
                if (area.editor == screen::editors::kProperties)
                    return area.id;
            return {};
        }
        void drawScreen(const gui::PanelInputState& input = {}) {
            manager().beginFrameCursorTracking();
            const gui::UIContext ui{.viewer = viewer_.get(), .editor = &viewer_->getEditorContext()};
            gui_->screenHost().draw(ui, {.ui = &ui}, input, false, {});
        }
        Rml::ElementDocument* screenChrome() {
            auto* const context = Rml::GetContext("screen_chrome");
            return context ? context->GetDocument(0) : nullptr;
        }
        Rml::Element* tabStrip(const screen::AreaId area) {
            auto* const rail = screenChrome()->GetElementById("tab-rail-" + std::to_string(area.value));
            return rail ? rail->QuerySelector(".tab-strip") : nullptr;
        }
        Rml::Element* railTab(const std::string& id) { return screenChrome()->GetElementById("tab-" + id); }
        // The centre of the part of `element` the strip shows (the chrome covers the window here).
        glm::vec2 shownCentre(Rml::Element* const element, Rml::Element* const strip) {
            const auto position = element->GetAbsoluteOffset(Rml::BoxArea::Border);
            const auto size = element->GetBox().GetSize(Rml::BoxArea::Border);
            const float strip_top = strip->GetAbsoluteOffset(Rml::BoxArea::Border).y;
            const float top = std::max(position.y, strip_top);
            const float bottom = std::min(position.y + size.y, strip_top + strip->GetClientHeight());
            return {position.x + size.x * 0.5f, (top + bottom) * 0.5f};
        }
        // Whole in the strip, or down to its bottom when the tab is taller than the strip.
        bool railShows(const screen::AreaId area, const std::string& id) {
            auto* const strip = tabStrip(area);
            auto* const tab = railTab(id);
            const float top = tab->GetAbsoluteOffset(Rml::BoxArea::Border).y;
            const float bottom = top + tab->GetBox().GetSize(Rml::BoxArea::Border).y;
            const float strip_top = strip->GetAbsoluteOffset(Rml::BoxArea::Border).y;
            const float strip_bottom = strip_top + strip->GetClientHeight();
            return bottom <= strip_bottom + 0.5f && (top >= strip_top - 0.5f || bottom >= strip_bottom - 0.5f);
        }
        // A screen frame with the pointer at `at`. Native events sent after it reach the input
        // handlers it registered.
        void screenFrame(const glm::vec2 at, const float wheel = 0.0f) {
            gui::PanelInputState input;
            input.mouse_x = at.x;
            input.mouse_y = at.y;
            input.mouse_wheel = wheel;
            manager().beginFrameCursorTracking();
            gui_->screenHost().processInput(input, true);
            const gui::UIContext ui{.viewer = viewer_.get(), .editor = &viewer_->getEditorContext()};
            gui_->screenHost().draw(ui, {.ui = &ui}, input, false, {});
        }
        void clickScreen(const glm::vec2 at) {
            screenFrame(at);
            SDL_Event event{};
            event.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
            event.button.windowID = SDL_GetWindowID(window_->getWindow());
            event.button.button = SDL_BUTTON_LEFT;
            event.button.down = true;
            event.button.x = at.x;
            event.button.y = at.y;
            (void)manager().dispatchInputEvent(event);
            event.type = SDL_EVENT_MOUSE_BUTTON_UP;
            event.button.down = false;
            (void)manager().dispatchInputEvent(event);
            screenFrame(at);
        }
        // Scrolls the wheel at `at`; the frame after it carries the wheel to the editors.
        void wheelScreen(const glm::vec2 at, const float wheel) {
            screenFrame(at);
            SDL_Event event{};
            event.type = SDL_EVENT_MOUSE_WHEEL;
            event.wheel.windowID = SDL_GetWindowID(window_->getWindow());
            event.wheel.mouse_x = at.x;
            event.wheel.mouse_y = at.y;
            event.wheel.y = wheel;
            (void)manager().dispatchInputEvent(event);
            screenFrame(at, wheel);
        }
        RenderInterface_VK input_renderer_;
        // GuiManager keeps these listeners alive until their Rml context is shut down.
        gui::RmlViewportOverlay& viewportOverlay() { return gui_->rml_viewport_overlay_; }
        void dispatch(SDL_Event event) {
            event.common.timestamp = ++timestamp_;
            event.key.windowID = SDL_GetWindowID(window_->window_);
            window_->dispatchQueuedEvent(event);
        }
        void key(SDL_Scancode code, SDL_Keymod mods = SDL_KMOD_NONE, bool repeat = false) {
            SDL_Event event{};
            event.type = SDL_EVENT_KEY_DOWN;
            event.key.down = true;
            event.key.scancode = code;
            event.key.mod = mods;
            event.key.repeat = repeat;
            dispatch(event);
        }
        void text(const char* value) {
            SDL_Event event{};
            event.type = SDL_EVENT_TEXT_INPUT;
            event.text.text = value;
            dispatch(event);
        }
        void click(int x = 25, int y = 25) {
            SDL_Event event{};
            event.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
            event.button.button = SDL_BUTTON_LEFT;
            event.button.x = x;
            event.button.y = y;
            dispatch(event);
            event.type = SDL_EVENT_MOUSE_BUTTON_UP;
            dispatch(event);
        }
        void nativeClickThenText(const char* value) {
            // SDL invokes this same watch while translating native events. Text
            // is generated only if the preceding press enabled native text input.
            window_->pumping_events_ = true;
            SDL_AddEventWatch(WindowManager::watchEvent, window_);
            SDL_Event event{};
            event.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
            event.button.windowID = SDL_GetWindowID(window_->window_);
            event.button.button = SDL_BUTTON_LEFT;
            event.button.x = event.button.y = 25;
            ASSERT_TRUE(SDL_PushEvent(&event));
            EXPECT_TRUE(SDL_TextInputActive(window_->window_));
            event.type = SDL_EVENT_MOUSE_BUTTON_UP;
            ASSERT_TRUE(SDL_PushEvent(&event));
            if (SDL_TextInputActive(window_->window_)) {
                event = {};
                event.type = SDL_EVENT_TEXT_INPUT;
                event.text.windowID = SDL_GetWindowID(window_->window_);
                event.text.text = value;
                ASSERT_TRUE(SDL_PushEvent(&event));
            }
            SDL_RemoveEventWatch(WindowManager::watchEvent, window_);
            window_->pumping_events_ = false;
            SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
            window_->dispatched_events_.clear();
        }
        void watchNative(SDL_Event event) {
            window_->pumping_events_ = true;
            WindowManager::watchEvent(window_, &event);
            window_->pumping_events_ = false;
        }
        void poll() { window_->pollEvents(); }
        FrameInputBuffer& frameInput() { return window_->frame_input_; }
        void wait(double timeout) { window_->waitEvents(timeout); }
        SDL_Window* nativeWindow() { return window_->window_; }
        gui::RmlModalOverlay& modal() { return *gui_->rml_modal_overlay_; }
        gui::GlobalContextMenu& menu() { return *gui_->global_context_menu_; }
        void openStartupLanguage() {
            auto& overlay = gui_->startup_overlay_;
            overlay.init(&manager());
            overlay.visible_ = true;
            overlay.shown_frames_ = 3;
            overlay.rml_context_->SetDimensions({800, 600});
            overlay.rml_context_->Update();
            overlay.forwardInput({}, 0, 0, 800, 600);
            auto* select = overlay.document_->GetElementById("lang-select");
            ASSERT_NE(select, nullptr);
            ASSERT_TRUE(select->Focus());
            overlay.content_dirty_ = false;
            key(SDL_SCANCODE_SPACE);
            ASSERT_TRUE(overlay.isLanguageSelectOpen());
            EXPECT_TRUE(overlay.content_dirty_);
        }
        void setGizmoViewportLayout(const gui::ViewportLayout& layout, const bool hidden = true) {
            gui_->ui_hidden_ = hidden;
            gui_->viewport_layout_ = layout;
        }
        bool startupVisible() { return gui_->startup_overlay_.isVisible(); }
        bool languageOpen() { return gui_->startup_overlay_.isLanguageSelectOpen(); }

        void dragXAxisCenterlineAtViewTilt(const float tilt_degrees, const bool scale, const float y_offset = 0.0f,
                                           const float start_x = 236.0f) {
            auto& scene_manager = *viewer_->getSceneManager();
            auto& scene = viewer_->getScene();
            const core::NodeId node_id = scene.addGroup(
                std::string("Axis centerline drag ") + (scale ? "scale " : "translate ") + std::to_string(tilt_degrees));
            ASSERT_NE(node_id, core::NULL_NODE);
            scene_manager.selectNode(node_id);
            viewer_->getEditorContext().update(&scene_manager, viewer_->getTrainerManager());
            viewer_->getEditorContext().setActiveTool(scale ? ToolType::Scale : ToolType::Translate);
            UnifiedToolRegistry::instance().setActiveTool(scale ? "builtin.scale" : "builtin.translate");
            auto& gizmo = gui_->gizmo();
            gizmo.setOperation(scale ? gui::GizmoOperation::Scale : gui::GizmoOperation::Translate);
            gizmo.setTransformSpace(TransformSpace::World);
            gizmo.setPivotMode(PivotMode::Origin);

            auto& camera = viewer_->getViewport().camera;
            const float tilt = glm::radians(tilt_degrees);
            camera.t = {12.0f * std::sin(tilt), 0.0f, 12.0f * std::cos(tilt)};
            camera.pivot = {0.0f, 0.0f, 0.0f};
            camera.R = rendering::makeVisualizerLookAtRotation(camera.t, camera.pivot);
            controller_->setViewer(viewer_.get());
            controller_->updateViewportBounds(0.0f, 0.0f, 400.0f, 300.0f);

            gui::UIContext ui{.viewer = viewer_.get(), .editor = &viewer_->getEditorContext()};
            const gui::ViewportLayout layout{.view = viewer_->activeView().id, .pos = {0.0f, 0.0f}, .size = {400.0f, 300.0f}};
            gui_->ui_hidden_ = true;
            gui_->viewport_layout_ = layout;
            gizmo.updateToolState(ui, false);
            auto& frame = window_->frame_input_;
            const glm::vec2 start{start_x, 150.0f + y_offset};
            frame.mouse_x = start.x;
            frame.mouse_y = start.y;
            frame.mouse_down[0] = frame.mouse_clicked[0] = frame.mouse_released[0] = false;
            gui::guiFocusState().want_capture_mouse = false;
            gizmo.renderNodeTransformGizmo(ui, layout);
            const glm::mat4 before = scene.getNodeTransform(node_id);

            controller_->handleMouseButton(static_cast<int>(input::AppMouseButton::LEFT), input::ACTION_PRESS,
                                           start.x, start.y);
            frame.mouse_down[0] = true;
            frame.mouse_clicked[0] = true;
            frame.mouse_released[0] = false;
            frame.mouse_x = start.x;
            gizmo.renderNodeTransformGizmo(ui, layout);
            frame.mouse_x = start.x + 30.0f;
            gizmo.renderNodeTransformGizmo(ui, layout);
            const glm::mat4 after = scene.getNodeTransform(node_id);
            if (scale) {
                EXPECT_GT(std::abs(after[0][0] - before[0][0]), 1e-4f);
            } else {
                EXPECT_GT(std::abs(after[3].x - before[3].x), 1e-4f);
            }

            controller_->handleMouseButton(static_cast<int>(input::AppMouseButton::LEFT), input::ACTION_RELEASE,
                                           frame.mouse_x, frame.mouse_y);
            frame.mouse_down[0] = false;
            frame.mouse_released[0] = true;
            gizmo.renderNodeTransformGizmo(ui, layout);
        }

        void dragXYPlaneAtNormalView(const bool scale) {
            auto& scene_manager = *viewer_->getSceneManager();
            auto& scene = viewer_->getScene();
            const core::NodeId node_id = scene.addGroup(scale ? "Scale plane handle drag" : "Translate plane handle drag");
            ASSERT_NE(node_id, core::NULL_NODE);
            scene_manager.selectNode(node_id);
            viewer_->getEditorContext().update(&scene_manager, viewer_->getTrainerManager());
            viewer_->getEditorContext().setActiveTool(scale ? ToolType::Scale : ToolType::Translate);
            UnifiedToolRegistry::instance().setActiveTool(scale ? "builtin.scale" : "builtin.translate");
            auto& gizmo = gui_->gizmo();
            gizmo.setOperation(scale ? gui::GizmoOperation::Scale : gui::GizmoOperation::Translate);
            gizmo.setTransformSpace(TransformSpace::World);
            gizmo.setPivotMode(PivotMode::Origin);
            auto& camera = viewer_->getViewport().camera;
            camera.t = {0.0f, 0.0f, 12.0f};
            camera.pivot = {0.0f, 0.0f, 0.0f};
            camera.R = rendering::makeVisualizerLookAtRotation(camera.t, camera.pivot);
            controller_->setViewer(viewer_.get());
            controller_->updateViewportBounds(0.0f, 0.0f, 400.0f, 300.0f);

            gui::UIContext ui{.viewer = viewer_.get(), .editor = &viewer_->getEditorContext()};
            const gui::ViewportLayout layout{.view = viewer_->activeView().id, .pos = {0.0f, 0.0f}, .size = {400.0f, 300.0f}};
            gui_->ui_hidden_ = true;
            gui_->viewport_layout_ = layout;
            gizmo.updateToolState(ui, false);
            auto& frame = window_->frame_input_;
            constexpr glm::vec2 start{230.0f, 120.0f};
            frame.mouse_x = start.x;
            frame.mouse_y = start.y;
            frame.mouse_down[0] = frame.mouse_clicked[0] = frame.mouse_released[0] = false;
            gui::guiFocusState().want_capture_mouse = false;
            gizmo.renderNodeTransformGizmo(ui, layout);
            if (scale) {
                EXPECT_TRUE(gui::isScaleGizmoHovered());
            }
            const glm::mat4 before = scene.getNodeTransform(node_id);
            controller_->handleMouseButton(static_cast<int>(input::AppMouseButton::LEFT), input::ACTION_PRESS,
                                           start.x, start.y);
            frame.mouse_down[0] = true;
            frame.mouse_clicked[0] = true;
            frame.mouse_released[0] = false;
            gizmo.renderNodeTransformGizmo(ui, layout);
            frame.mouse_x = start.x + 12.0f;
            frame.mouse_y = start.y + (scale ? -12.0f : 12.0f);
            gizmo.renderNodeTransformGizmo(ui, layout);
            const glm::mat4 after = scene.getNodeTransform(node_id);
            if (scale) {
                EXPECT_GT(std::abs(after[0][0] - before[0][0]), 1e-4f);
                EXPECT_GT(std::abs(after[1][1] - before[1][1]), 1e-4f);
            } else {
                EXPECT_GT(std::abs(after[3].x - before[3].x), 1e-4f);
                EXPECT_GT(std::abs(after[3].y - before[3].y), 1e-4f);
                EXPECT_NEAR(after[3].x, 0.32914072f, 1e-6f);
                EXPECT_NEAR(after[3].y, 0.32914030f, 1e-6f);
            }

            controller_->handleMouseButton(static_cast<int>(input::AppMouseButton::LEFT), input::ACTION_RELEASE,
                                           frame.mouse_x, frame.mouse_y);
            frame.mouse_down[0] = false;
            frame.mouse_released[0] = true;
            gizmo.renderNodeTransformGizmo(ui, layout);
        }

        enum class TransformDragMode { Translate,
                                       Rotate,
                                       Scale,
                                       BoundsScale };
        enum class TransformDragFinish { Escape,
                                         RightClick,
                                         LeftRelease,
                                         ReleaseAtStart,
                                         ZeroLengthRelease };

        static bool sameMatrixBits(const glm::mat4& lhs, const glm::mat4& rhs) {
            return std::memcmp(glm::value_ptr(lhs), glm::value_ptr(rhs), sizeof(glm::mat4)) == 0;
        }

        void exerciseTransformDrag(const TransformDragMode mode, const TransformDragFinish finish) {
            auto& scene_manager = *viewer_->getSceneManager();
            auto& scene = viewer_->getScene();
            const bool bounds_scale = mode == TransformDragMode::BoundsScale;
            const std::string node_name = "Cancel drag " + std::to_string(static_cast<int>(mode));
            const core::NodeId node_id = bounds_scale
                                             ? scene.addSplat(node_name, lfs::test::licht::make_splat(3))
                                             : scene.addGroup(node_name);
            ASSERT_NE(node_id, core::NULL_NODE);
            scene_manager.changeContentType(SceneManager::ContentType::SplatFiles);
            scene_manager.selectNode(node_id);
            viewer_->getEditorContext().update(&scene_manager, viewer_->getTrainerManager());

            gui::GizmoOperation operation = gui::GizmoOperation::Translate;
            ToolType tool = ToolType::Translate;
            const char* tool_id = "builtin.translate";
            if (mode == TransformDragMode::Rotate) {
                operation = gui::GizmoOperation::Rotate;
                tool = ToolType::Rotate;
                tool_id = "builtin.rotate";
            } else if (mode == TransformDragMode::Scale || bounds_scale) {
                operation = gui::GizmoOperation::Scale;
                tool = ToolType::Scale;
                tool_id = "builtin.scale";
            }
            viewer_->getEditorContext().setActiveTool(tool);
            UnifiedToolRegistry::instance().setActiveTool(tool_id);
            auto& gizmo = gui_->gizmo();
            gizmo.setOperation(operation);
            gizmo.setTransformSpace(TransformSpace::World);
            gizmo.setPivotMode(PivotMode::Origin);

            auto& camera = viewer_->getViewport().camera;
            camera.t = {0.0f, 0.0f, 12.0f};
            camera.pivot = {0.0f, 0.0f, 0.0f};
            camera.R = rendering::makeVisualizerLookAtRotation(camera.t, camera.pivot);
            controller_->setViewer(viewer_.get());
            controller_->updateViewportBounds(0.0f, 0.0f, 400.0f, 300.0f);

            gui::UIContext ui{.viewer = viewer_.get(), .editor = &viewer_->getEditorContext()};
            const gui::ViewportLayout layout{.view = viewer_->activeView().id, .pos = {0.0f, 0.0f}, .size = {400.0f, 300.0f}};
            gui_->ui_hidden_ = true;
            gui_->viewport_layout_ = layout;
            gizmo.updateToolState(ui, false);
            auto& frame = window_->frame_input_;
            frame.mouse_down[0] = frame.mouse_clicked[0] = frame.mouse_released[0] = false;

            const auto hovered = [&] {
                switch (mode) {
                case TransformDragMode::Translate: return gui::isTranslationGizmoHovered();
                case TransformDragMode::Rotate: return gui::isRotationGizmoHovered();
                case TransformDragMode::Scale: return gui::isScaleGizmoHovered();
                case TransformDragMode::BoundsScale: return gui::isBoundsGizmoHovered();
                }
                return false;
            };
            glm::vec2 start{200.0f, 150.0f};
            if (mode == TransformDragMode::Translate)
                start += glm::vec2(55.0f, 3.0f);
            else if (mode == TransformDragMode::Rotate)
                start += glm::vec2(0.0f, -75.0f);
            else if (mode == TransformDragMode::Scale)
                start += glm::vec2(55.0f, 0.0f);
            else
                start += glm::vec2(65.0f, 0.0f);

            const auto probe = [&](const glm::vec2 pos) {
                frame.mouse_x = pos.x;
                frame.mouse_y = pos.y;
                gui::guiFocusState().want_capture_mouse = false;
                gizmo.renderNodeTransformGizmo(ui, layout);
                return hovered();
            };
            bool found = probe(start);
            if (!found) {
                for (int y = 48; y <= 252 && !found; y += 6) {
                    for (int x = 48; x <= 352 && !found; x += 6)
                        found = probe({static_cast<float>(x), static_cast<float>(y)});
                }
                if (found)
                    start = {frame.mouse_x, frame.mouse_y};
            }
            ASSERT_TRUE(found) << "no transform handle found for mode " << static_cast<int>(mode);

            const glm::mat4 before = scene.getNodeTransform(node_id);
            op::undoHistory().clear();
            const size_t undo_before = op::undoHistory().undoCount();
            gui::guiFocusState().want_capture_mouse = false;
            controller_->handleMouseButton(static_cast<int>(input::AppMouseButton::LEFT), input::ACTION_PRESS,
                                           start.x, start.y);
            frame.mouse_x = start.x;
            frame.mouse_y = start.y;
            frame.mouse_down[0] = true;
            frame.mouse_clicked[0] = true;
            frame.mouse_released[0] = false;
            gizmo.renderNodeTransformGizmo(ui, layout);

            if (finish == TransformDragFinish::ZeroLengthRelease) {
                controller_->handleMouseButton(static_cast<int>(input::AppMouseButton::LEFT), input::ACTION_RELEASE,
                                               start.x, start.y);
                frame.mouse_down[0] = false;
                frame.mouse_released[0] = true;
                gizmo.renderNodeTransformGizmo(ui, layout);
                frame.mouse_released[0] = false;
                gizmo.renderNodeTransformGizmo(ui, layout);
                EXPECT_TRUE(sameMatrixBits(before, scene.getNodeTransform(node_id)));
                EXPECT_EQ(op::undoHistory().undoCount(), undo_before);
                return;
            }

            if (finish == TransformDragFinish::ReleaseAtStart) {
                frame.mouse_x = start.x + 28.0f;
                frame.mouse_y = start.y;
                frame.mouse_clicked[0] = false;
                gizmo.renderNodeTransformGizmo(ui, layout);
                ASSERT_FALSE(sameMatrixBits(before, scene.getNodeTransform(node_id)))
                    << "pointer motion did not change the selected node transform";

                controller_->handleMouseButton(static_cast<int>(input::AppMouseButton::LEFT), input::ACTION_RELEASE,
                                               start.x, start.y);
                frame.mouse_x = start.x;
                frame.mouse_y = start.y;
                frame.mouse_down[0] = false;
                frame.mouse_released[0] = true;
                gizmo.renderNodeTransformGizmo(ui, layout);
                frame.mouse_released[0] = false;
                gizmo.renderNodeTransformGizmo(ui, layout);

                EXPECT_TRUE(sameMatrixBits(before, scene.getNodeTransform(node_id)));
                EXPECT_EQ(op::undoHistory().undoCount(), undo_before);
                return;
            }

            bool changed = false;
            for (const glm::vec2 delta : {glm::vec2(28.0f, 0.0f), glm::vec2(0.0f, 28.0f),
                                          glm::vec2(20.0f, 20.0f), glm::vec2(-24.0f, 0.0f)}) {
                frame.mouse_x = start.x + delta.x;
                frame.mouse_y = start.y + delta.y;
                frame.mouse_clicked[0] = false;
                gizmo.renderNodeTransformGizmo(ui, layout);
                if (!sameMatrixBits(before, scene.getNodeTransform(node_id))) {
                    changed = true;
                    break;
                }
            }
            ASSERT_TRUE(changed) << "pointer drag did not change the selected node transform";

            if (finish == TransformDragFinish::Escape) {
                controller_->handleKey(input::KEY_ESCAPE, input::ACTION_PRESS, input::KEYMOD_NONE);
            } else if (finish == TransformDragFinish::RightClick) {
                controller_->handleMouseButton(static_cast<int>(input::AppMouseButton::RIGHT), input::ACTION_PRESS,
                                               frame.mouse_x, frame.mouse_y);
            } else {
                controller_->handleMouseButton(static_cast<int>(input::AppMouseButton::LEFT), input::ACTION_RELEASE,
                                               frame.mouse_x, frame.mouse_y);
                frame.mouse_down[0] = false;
                frame.mouse_released[0] = true;
                gizmo.renderNodeTransformGizmo(ui, layout);
            }

            const glm::mat4 after = scene.getNodeTransform(node_id);
            if (finish == TransformDragFinish::LeftRelease) {
                EXPECT_FALSE(sameMatrixBits(before, after));
                EXPECT_EQ(op::undoHistory().undoCount(), undo_before + 1);
            } else {
                EXPECT_TRUE(sameMatrixBits(before, after));
                EXPECT_EQ(op::undoHistory().undoCount(), undo_before);
            }
        }

        void exerciseCropToolGizmoEscape(const bool ellipsoid, const bool crop_tool = true) {
            auto& sm = *viewer_->getSceneManager();
            auto& scene = sm.getScene();
            auto& gizmo = gui_->gizmo();
            auto& camera = viewer_->getViewport().camera;
            camera.t = {0.0f, 0.0f, 12.0f};
            camera.pivot = {0.0f, 0.0f, 0.0f};
            camera.R = rendering::makeVisualizerLookAtRotation(camera.t, camera.pivot);

            const auto shape = ellipsoid ? "ellipsoid" : "box";
            const auto parent = scene.addSplat(std::string("Escape crop parent ") + shape,
                                               lfs::test::licht::make_splat(3));
            ASSERT_NE(parent, core::NULL_NODE);
            const auto volume = ellipsoid ? scene.addEllipsoid(std::string("Escape crop ") + shape, parent)
                                          : scene.addCropBox(std::string("Escape crop ") + shape, parent);
            ASSERT_NE(volume, core::NULL_NODE);
            sm.changeContentType(SceneManager::ContentType::SplatFiles);
            sm.selectNode(volume);
            viewer_->getEditorContext().update(&sm, viewer_->getTrainerManager());
            if (crop_tool) {
                UnifiedToolRegistry::instance().setActiveTool("builtin.cropbox");
                gizmo.setCropToolShape(shape);
            } else {
                viewer_->getEditorContext().setActiveTool(ToolType::Translate);
                UnifiedToolRegistry::instance().setActiveTool("builtin.translate");
            }
            gizmo.setOperation(gui::GizmoOperation::Translate);
            gizmo.setTransformSpace(TransformSpace::World);
            const gui::UIContext ui{.viewer = viewer_.get(), .editor = &viewer_->getEditorContext()};
            gizmo.updateToolState(ui, false);
            controller_->setViewer(viewer_.get());
            controller_->updateViewportBounds(0.0f, 0.0f, 400.0f, 300.0f);

            const gui::ViewportLayout layout{.view = viewer_->activeView().id,
                                             .pos = {0.0f, 0.0f},
                                             .size = {400.0f, 300.0f}};
            gui_->ui_hidden_ = true;
            gui_->viewport_layout_ = layout;
            auto& frame = frameInput();
            frame.mouse_down[0] = frame.mouse_clicked[0] = frame.mouse_released[0] = false;
            const auto render = [&] {
                if (ellipsoid)
                    gizmo.renderEllipsoidGizmo(ui, layout);
                else
                    gizmo.renderCropBoxGizmo(ui, layout);
            };
            bool found = false;
            for (int y = 45; y <= 255 && !found; y += 3) {
                for (int x = 45; x <= 355 && !found; x += 3) {
                    frame.mouse_x = static_cast<float>(x);
                    frame.mouse_y = static_cast<float>(y);
                    gui::guiFocusState().want_capture_mouse = false;
                    render();
                    found = gui::isTranslationGizmoHovered();
                }
            }
            ASSERT_TRUE(found) << "no crop " << shape << " translation handle found";

            const glm::mat4 before_transform = scene.getNodeTransform(volume);
            const auto before_box = scene.getNodeById(volume)->cropbox
                                        ? std::optional{*scene.getNodeById(volume)->cropbox}
                                        : std::nullopt;
            const auto before_ellipsoid = scene.getNodeById(volume)->ellipsoid
                                              ? std::optional{*scene.getNodeById(volume)->ellipsoid}
                                              : std::nullopt;
            op::undoHistory().clear();
            const size_t undo_before = op::undoHistory().undoCount();
            const glm::vec2 start(frame.mouse_x, frame.mouse_y);
            controller_->handleMouseButton(static_cast<int>(input::AppMouseButton::LEFT), input::ACTION_PRESS,
                                           start.x, start.y);
            frame.mouse_down[0] = true;
            frame.mouse_clicked[0] = true;
            frame.mouse_released[0] = false;
            render();
            frame.mouse_clicked[0] = false;
            frame.mouse_x = start.x + 24.0f;
            frame.mouse_y = start.y + 12.0f;
            render();
            ASSERT_TRUE(gui::isTranslationGizmoActive());

            controller_->handleKey(input::KEY_ESCAPE, input::ACTION_PRESS, input::KEYMOD_NONE);
            controller_->handleMouseButton(static_cast<int>(input::AppMouseButton::LEFT), input::ACTION_RELEASE,
                                           frame.mouse_x, frame.mouse_y);
            frame.mouse_down[0] = false;
            frame.mouse_released[0] = true;
            render();
            frame.mouse_released[0] = false;

            EXPECT_TRUE(sameMatrixBits(before_transform, scene.getNodeTransform(volume)));
            ASSERT_NE(scene.getNodeById(volume), nullptr);
            if (ellipsoid) {
                ASSERT_NE(scene.getNodeById(volume)->ellipsoid, nullptr);
                EXPECT_EQ(scene.getNodeById(volume)->ellipsoid->radii, before_ellipsoid->radii);
            } else {
                ASSERT_NE(scene.getNodeById(volume)->cropbox, nullptr);
                EXPECT_EQ(scene.getNodeById(volume)->cropbox->min, before_box->min);
                EXPECT_EQ(scene.getNodeById(volume)->cropbox->max, before_box->max);
            }
            EXPECT_EQ(op::undoHistory().undoCount(), undo_before);
            gizmo.deactivateAllTools();
            op::undoHistory().clear();
        }

        void exerciseViewportGizmoEscape() {
            auto& gizmo = gui_->gizmo();
            auto& camera = viewer_->getViewport().camera;
            camera.t = {0.0f, 0.0f, 12.0f};
            camera.pivot = {0.0f, 0.0f, 0.0f};
            camera.R = rendering::makeVisualizerLookAtRotation(camera.t, camera.pivot);
            const glm::vec3 before_position = camera.t;
            const glm::vec3 before_pivot = camera.pivot;
            const glm::mat4 before_rotation(camera.R);
            const gui::ViewportLayout layout{.view = viewer_->activeView().id,
                                             .pos = {0.0f, 0.0f},
                                             .size = {400.0f, 300.0f}};
            gui_->ui_hidden_ = true;
            gui_->viewport_layout_ = layout;
            controller_->setViewer(viewer_.get());
            controller_->updateViewportBounds(0.0f, 0.0f, 400.0f, 300.0f);
            auto& frame = frameInput();
            frame.mouse_down[0] = frame.mouse_clicked[0] = frame.mouse_released[0] = false;
            gui::guiFocusState().want_capture_mouse = false;

            bool found = false;
            for (int y = 12; y < 118 && !found; y += 2) {
                for (int x = 280; x < 398 && !found; x += 2) {
                    camera.t = before_position;
                    camera.pivot = before_pivot;
                    camera.R = glm::mat3(before_rotation);
                    frame.mouse_x = static_cast<float>(x);
                    frame.mouse_y = static_cast<float>(y);
                    frame.mouse_down[0] = frame.mouse_clicked[0] = true;
                    gizmo.renderViewportGizmo(layout);
                    found = gizmo.viewportGizmoDragView() != lfs::vis::kNoView;
                    frame.mouse_down[0] = frame.mouse_clicked[0] = false;
                    if (!found)
                        gizmo.renderViewportGizmo(layout);
                }
            }
            ASSERT_TRUE(found) << "no empty area of the viewport orientation gizmo found";

            op::undoHistory().clear();
            const size_t undo_before = op::undoHistory().undoCount();
            frame.mouse_x += 18.0f;
            frame.mouse_y += 11.0f;
            frame.mouse_dx = 18.0f;
            frame.mouse_dy = 11.0f;
            frame.mouse_down[0] = true;
            gizmo.renderViewportGizmo(layout);
            frame.mouse_dx = frame.mouse_dy = 0.0f;
            EXPECT_FALSE(sameMatrixBits(before_rotation, glm::mat4(camera.R)));

            controller_->handleKey(input::KEY_ESCAPE, input::ACTION_PRESS, input::KEYMOD_NONE);
            controller_->handleMouseButton(static_cast<int>(input::AppMouseButton::LEFT), input::ACTION_RELEASE,
                                           frame.mouse_x, frame.mouse_y);
            frame.mouse_down[0] = false;
            frame.mouse_released[0] = true;
            gizmo.renderViewportGizmo(layout);
            frame.mouse_released[0] = false;

            EXPECT_TRUE(sameMatrixBits(before_rotation, glm::mat4(camera.R)));
            EXPECT_EQ(camera.t, before_position);
            EXPECT_EQ(camera.pivot, before_pivot);
            EXPECT_EQ(op::undoHistory().undoCount(), undo_before);
            EXPECT_EQ(gizmo.viewportGizmoDragView(), lfs::vis::kNoView);
        }

        // The axis widget as drawn for the 400x300 test viewport, looking down -Z.
        gui::ViewportGizmoLayout prepareViewportGizmo() {
            auto& camera = viewer_->getViewport().camera;
            camera.t = {0.0f, 0.0f, 12.0f};
            camera.pivot = {0.0f, 0.0f, 0.0f};
            camera.R = rendering::makeVisualizerLookAtRotation(camera.t, camera.pivot);
            setGizmoViewportLayout({.view = viewer_->activeView().id, .pos = {0.0f, 0.0f}, .size = {400.0f, 300.0f}});
            controller_->setViewer(viewer_.get());
            controller_->updateViewportBounds(0.0f, 0.0f, 400.0f, 300.0f);
            auto& frame = frameInput();
            frame.mouse_down[0] = frame.mouse_clicked[0] = frame.mouse_released[0] = false;
            frame.mouse_dx = frame.mouse_dy = 0.0f;
            gui::guiFocusState().want_capture_mouse = false;
            return *gui::buildViewportGizmoLayout(viewer_->getViewport().getRotationMatrix(), {0.0f, 0.0f},
                                                  {400.0f, 300.0f}, 1.0f);
        }

        void pressViewportGizmo(const gui::ViewportLayout& layout, const glm::vec2& point) {
            auto& frame = frameInput();
            frame.mouse_x = point.x;
            frame.mouse_y = point.y;
            frame.mouse_down[0] = frame.mouse_clicked[0] = true;
            gui_->gizmo().renderViewportGizmo(layout);
            frame.mouse_clicked[0] = false;
        }

        // A point on the sphere outside every marker.
        static glm::vec2 viewportGizmoSpherePoint(const gui::ViewportGizmoLayout& gizmo_layout) {
            for (float y = gizmo_layout.top_left.y; y < gizmo_layout.top_left.y + gizmo_layout.size; y += 2.0f)
                for (float x = gizmo_layout.top_left.x; x < gizmo_layout.top_left.x + gizmo_layout.size; x += 2.0f)
                    if (gizmo_layout.discContains({x, y}) && gui::hitTestViewportGizmoMarkers(gizmo_layout.markers, {x, y}) < 0)
                        return {x, y};
            ADD_FAILURE() << "no free point on the axis widget sphere";
            return gizmo_layout.center;
        }

        void exerciseViewportGizmoEdgeDrag() {
            auto& gizmo = gui_->gizmo();
            auto& camera = viewer_->getViewport().camera;
            const auto gizmo_layout = prepareViewportGizmo();
            const gui::ViewportLayout layout{.view = viewer_->activeView().id, .pos = {0.0f, 0.0f}, .size = {400.0f, 300.0f}};
            auto& frame = frameInput();
            pressViewportGizmo(layout, viewportGizmoSpherePoint(gizmo_layout));
            ASSERT_TRUE(gizmo.isViewportGizmoDragging());

            // At the window edge SDL clamps the position, so only relative motion moves on.
            // Panels claiming the pointer must not stall the drag either.
            for (const bool ui_wants_mouse : {false, true}) {
                gui::guiFocusState().want_capture_mouse = ui_wants_mouse;
                const glm::mat4 before(camera.R);
                frame.mouse_dx = 25.0f;
                gizmo.renderViewportGizmo(layout);
                EXPECT_FALSE(sameMatrixBits(before, glm::mat4(camera.R))) << ui_wants_mouse;
            }
            frame.mouse_dx = 0.0f;
            frame.mouse_down[0] = false;
            gizmo.renderViewportGizmo(layout);
            EXPECT_FALSE(gizmo.isViewportGizmoDragging());
            gui::guiFocusState().want_capture_mouse = false;
        }

        void exerciseViewportGizmoMarkerPress() {
            auto& gizmo = gui_->gizmo();
            auto& camera = viewer_->getViewport().camera;
            const auto gizmo_layout = prepareViewportGizmo();
            const glm::vec2 x_marker = gizmo_layout.markers[0].screen_pos;
            ASSERT_EQ(gui::hitTestViewportGizmoMarkers(gizmo_layout.markers, x_marker), 0);
            const glm::mat4 before(camera.R);
            auto x_view = camera;
            x_view.setAxisAlignedView(0, false);
            const gui::ViewportLayout layout{.view = viewer_->activeView().id, .pos = {0.0f, 0.0f}, .size = {400.0f, 300.0f}};
            auto& frame = frameInput();

            // A click views along the axis on release.
            pressViewportGizmo(layout, x_marker);
            EXPECT_TRUE(sameMatrixBits(before, glm::mat4(camera.R)));
            frame.mouse_down[0] = false;
            gizmo.renderViewportGizmo(layout);
            EXPECT_TRUE(sameMatrixBits(glm::mat4(x_view.R), glm::mat4(camera.R)));

            // Pressing a marker and moving orbits like the sphere.
            prepareViewportGizmo();
            pressViewportGizmo(layout, x_marker);
            frame.mouse_x += 12.0f;
            frame.mouse_dx = 12.0f;
            gizmo.renderViewportGizmo(layout);
            frame.mouse_dx = 0.0f;
            EXPECT_TRUE(gizmo.isViewportGizmoDragging());
            EXPECT_FALSE(sameMatrixBits(before, glm::mat4(camera.R)));
            EXPECT_FALSE(sameMatrixBits(glm::mat4(x_view.R), glm::mat4(camera.R)));
            frame.mouse_down[0] = false;
            gizmo.renderViewportGizmo(layout);
            EXPECT_FALSE(gizmo.isViewportGizmoDragging());
        }

        // Each change of what the widget shows under the pointer wakes one frame.
        void exerciseViewportGizmoHoverDemand() {
            prepareViewportGizmo();
            // Hover wakes frames only with the UI shown, where the view's rect comes from the area layout.
            setGizmoViewportLayout({.view = viewer_->activeView().id, .pos = {0.0f, 0.0f}, .size = {400.0f, 300.0f}}, false);
            gui_->screenHost().init({.screens = &viewer_->screens(), .rml = &manager(), .scene_manager = viewer_->getSceneManager()});
            gui_->screenHost().layout({0.0f, 0.0f, 400.0f, 300.0f}, 1.0f);
            const auto view = viewer_->activeView();
            ASSERT_TRUE(view.valid());
            const auto gizmo_layout = *gui::buildViewportGizmoLayout(view.viewport->getRotationMatrix(), view.pos, view.size, 1.0f);
            auto& gizmo = gui_->gizmo();
            const glm::vec2 away(200.0f, 200.0f);
            context_->ProcessMouseMove(static_cast<int>(away.x), static_cast<int>(away.y), 0);
            gui_->drawn_viewport_gizmo_hover_ = gizmo.viewportGizmoHover(away.x, away.y);
            ASSERT_FALSE(gui_->passiveMouseMoveNeedsRender(away.x, away.y));
            for (const glm::vec2 point : {viewportGizmoSpherePoint(gizmo_layout), gizmo_layout.markers[0].screen_pos, away}) {
                context_->ProcessMouseMove(static_cast<int>(point.x), static_cast<int>(point.y), 0);
                EXPECT_TRUE(gui_->passiveMouseMoveNeedsRender(point.x, point.y)) << point.x << "," << point.y;
                gui_->drawn_viewport_gizmo_hover_ = gizmo.viewportGizmoHover(point.x, point.y);
                EXPECT_FALSE(gui_->passiveMouseMoveNeedsRender(point.x, point.y)) << point.x << "," << point.y;
            }
        }

        Viewport viewport_{400, 300};
        TestViewTargets view_targets_{viewport_};
        std::unique_ptr<VisualizerImpl> viewer_;
        WindowManager* window_ = nullptr;
        gui::GuiManager* gui_ = nullptr;
        std::unique_ptr<InputController> controller_;
        Rml::Context* context_ = nullptr;
        Rml::ElementDocument* document_ = nullptr;
        Rml::ElementFormControlInput* field_ = nullptr;
        uint64_t timestamp_ = 0;
        gui::rml_input::TextInputEscapeRevertController revert_;
    };

    TEST_F(WindowInputDispatchTest, GamepadDiscoveryLifetimeFollowsVisibleDiagnostics) {
        window_->setInputController(nullptr);
        EXPECT_FALSE(window_->gamepads().snapshot().available);
        window_->setGamepadDiagnosticsActive(true);
        ASSERT_TRUE(window_->gamepads().snapshot().available);
        window_->pollEvents();
        EXPECT_TRUE(window_->gamepads().snapshot().available);
        window_->setGamepadDiagnosticsActive(false);
        EXPECT_FALSE(window_->gamepads().snapshot().available);
        window_->pollEvents();
        EXPECT_FALSE(window_->gamepads().snapshot().available);
    }

    TEST_F(WindowInputDispatchTest, GamepadHandleChangesWaitUntilTheEventWatchReturns) {
        window_->setInputController(nullptr);
        setEventWatchActive(true);
        window_->setGamepadDiagnosticsActive(true);
        EXPECT_FALSE(window_->gamepads().snapshot().available);
        setEventWatchActive(false);
        window_->pollEvents();
        ASSERT_TRUE(window_->gamepads().snapshot().available);
        setEventWatchActive(true);
        window_->setGamepadDiagnosticsActive(false);
        EXPECT_TRUE(window_->gamepads().snapshot().available);
        setEventWatchActive(false);
        window_->pollEvents();
        EXPECT_FALSE(window_->gamepads().snapshot().available);
    }

    TEST_F(WindowInputDispatchTest, WindowPumpPreservesShortTriggerCrossingsAcrossDiagnosticReads) {
        window_->setInputController(nullptr);
        window_->setGamepadDiagnosticsActive(true);
        SDL_VirtualJoystickDesc desc;
        SDL_INIT_INTERFACE(&desc);
        desc.type = SDL_JOYSTICK_TYPE_GAMEPAD;
        desc.naxes = SDL_GAMEPAD_AXIS_COUNT;
        desc.nbuttons = SDL_GAMEPAD_BUTTON_COUNT;
        desc.axis_mask = (1u << SDL_GAMEPAD_AXIS_COUNT) - 1;
        desc.button_mask = (1u << SDL_GAMEPAD_BUTTON_COUNT) - 1;
        desc.name = "LichtFeld trigger dispatch test";
        const auto id = SDL_AttachVirtualJoystick(&desc);
        ASSERT_NE(id, 0u);
        window_->pollEvents();
        ASSERT_TRUE(window_->gamepads().selectNavigation(id));
        ASSERT_TRUE(window_->gamepads().select(id));
        SDL_Event event{};
        event.type = SDL_EVENT_GAMEPAD_AXIS_MOTION;
        event.gaxis.which = id;
        event.gaxis.axis = SDL_GAMEPAD_AXIS_RIGHT_TRIGGER;
        event.gaxis.value = 24000;
        ASSERT_TRUE(SDL_PushEvent(&event));
        event.gaxis.value = 0;
        ASSERT_TRUE(SDL_PushEvent(&event));
        window_->pollEvents();
        window_->pollEvents();
        EXPECT_FLOAT_EQ(window_->gamepads().navigationSample().axes[SDL_GAMEPAD_AXIS_RIGHT_TRIGGER], 0.f);
        EXPECT_TRUE(window_->gamepads().navigationSample().trigger_pressed[1]);
        EXPECT_FLOAT_EQ(window_->gamepads().takeDiagnosticSnapshot().sample.axes[SDL_GAMEPAD_AXIS_RIGHT_TRIGGER], 0.f);
        (void)window_->gamepads().takeDiagnosticSnapshot();
        EXPECT_TRUE(window_->gamepads().navigationSample().trigger_pressed[1]);
        EXPECT_TRUE(SDL_DetachVirtualJoystick(id));
        window_->setGamepadDiagnosticsActive(false);
    }

    TEST_F(WindowInputDispatchTest, MainWindowFocusLossPreservesFocusedFieldWithExternalWindowsOnOrOff) {
        for (const bool enabled : {false, true}) {
            SCOPED_TRACE(enabled);
            ASSERT_TRUE(field_->Focus());
            field_->SetValue("half-typed");
            setKeyboardContext(context_, enabled);
            SDL_Event event{};
            event.type = SDL_EVENT_WINDOW_FOCUS_LOST;
            event.window.windowID = SDL_GetWindowID(window_->getWindow());
            manager().dispatchInputEvent(event);
            EXPECT_EQ(context_->GetFocusElement(), field_);
            EXPECT_EQ(field_->GetValue(), "half-typed");
        }
    }

    TEST_F(WindowInputDispatchTest, UnvalidatedPanelsStayInternalIncludingExplicitDesktopRequests) {
        int attempts = 0;
        failExternalGraphics(attempts);
        for (const auto* name : {"lfs.asset_manager", "lfs.histogram", "plugin.custom", "modal"}) {
            auto* context = manager().createContext(name, 400, 300, true);
            ASSERT_NE(context, nullptr);
            EXPECT_FALSE(hasDesktopHost(context));
            EXPECT_TRUE(manager().externalWindowsAllowed());
            manager().destroyContext(name);
        }
        EXPECT_EQ(attempts, 0);
    }

    TEST_F(WindowInputDispatchTest, ValidatedBuiltinWindowsUseTheSharedDesktopFallback) {
        for (const auto* name : {"native.mesh2splat", "lfs.collision", "lfs.splat_simplify", "lfs.camera_selection",
                                 "lfs.logging", "lfs.about", "lfs.scripts", "lfs.bug_report", "lfs.getting_started",
                                 "lfs.export", "lfs.new_project", "lfs.resume_checkpoint", "lfs.gallery_file", "lfs.image_preview"}) {
            SCOPED_TRACE(name);
            int attempts = 0;
            failExternalGraphics(attempts);
            auto* context = manager().createContext(name, 420, 300, true);
            ASSERT_NE(context, nullptr);
            EXPECT_EQ(attempts, 1);
            EXPECT_FALSE(hasDesktopHost(context));
            EXPECT_FALSE(manager().externalWindowsAllowed());
            manager().destroyContext(name);
        }
    }

    TEST_F(WindowInputDispatchTest, OnlyFloatingHostsAcceptDesktopGeometryAndFallbackKeepsRequestedSize) {
        int attempts = 0;
        failExternalGraphics(attempts);
        gui::RmlPanelHost host(&manager(), "lfs.collision", "rmlui/collision.rml");
        EXPECT_FALSE(host.configureExternal(10, 20, 780, 440, true));
        host.setFloating(true);
        ASSERT_TRUE(host.configureExternal(10, 20, 780, 440, true));
        ASSERT_TRUE(host.ensureContext());
        ASSERT_NE(host.getContext(), nullptr);
        EXPECT_EQ(host.getContext()->GetDimensions(), Rml::Vector2i(780, 440));
        EXPECT_EQ(attempts, 1);
        EXPECT_EQ(host.nativeWindow(), nullptr);
        EXPECT_FALSE(host.configureExternal(30, 40, 800, 600, true));
    }

    TEST_F(WindowInputDispatchTest, DesktopPinChangesOnlyTopmostState) {
        std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> window(
            SDL_CreateWindow("Pin state regression", 200, 100, SDL_WINDOW_HIDDEN | SDL_WINDOW_RESIZABLE),
            SDL_DestroyWindow);
        ASSERT_NE(window, nullptr);
        const auto flags = SDL_GetWindowFlags(window.get());
        const bool pinned = applyPin(window.get(), true);
        EXPECT_EQ(pinned, bool(SDL_GetWindowFlags(window.get()) & SDL_WINDOW_ALWAYS_ON_TOP));
        EXPECT_EQ(SDL_GetWindowFlags(window.get()) & ~SDL_WINDOW_ALWAYS_ON_TOP, flags);
        EXPECT_EQ(applyPin(window.get(), true), pinned);
        ASSERT_TRUE(applyPin(window.get(), false));
        EXPECT_EQ(SDL_GetWindowFlags(window.get()), flags);
        int width = 0, height = 0;
        ASSERT_TRUE(SDL_GetWindowSize(window.get(), &width, &height));
        EXPECT_EQ(width, 200);
        EXPECT_EQ(height, 100);
    }

    TEST_F(WindowInputDispatchTest, MainExclusiveInputBlocksDesktopPanelUntilDismissed) {
        auto* external_window = SDL_CreateWindow("Modal input regression", 200, 100, SDL_WINDOW_HIDDEN);
        ASSERT_NE(external_window, nullptr);
        auto* external_context = manager().createContext("external-modal-input", 200, 100);
        ASSERT_NE(external_context, nullptr);
        mapContextWindow(external_context, external_window);
        auto* document = external_context->LoadDocumentFromMemory(
            "<rml><head><style>body {width:200px;height:100px;} input {width:180px;height:80px;}</style></head>"
            "<body><input id='external-field' type='text'/></body></rml>");
        ASSERT_NE(document, nullptr);
        document->Show();
        external_context->Update();
        auto* field = document->GetElementById("external-field");
        ASSERT_NE(field, nullptr);
        int external_events = 0;
        int passive_updates = 0;
        const auto handler = [&](const gui::PanelInputState& input) {
            external_events += static_cast<int>(input.input_events.size()) + (input.mouse_wheel != 0.0f ? 1 : 0);
            ++passive_updates;
        };
        manager().activateInput(external_context, handler, false);
        manager().trackContextFrame(external_context, 0, 0);
        const auto send = [&](Uint32 type) {
            SDL_Event event{};
            event.type = type;
            if (type == SDL_EVENT_KEY_DOWN) {
                event.key.windowID = SDL_GetWindowID(external_window);
                event.key.scancode = SDL_SCANCODE_A;
            } else if (type == SDL_EVENT_MOUSE_WHEEL) {
                event.wheel.windowID = SDL_GetWindowID(external_window);
                event.wheel.y = 1;
                event.wheel.mouse_x = 20;
                event.wheel.mouse_y = 20;
            } else {
                event.button.windowID = SDL_GetWindowID(external_window);
                event.button.button = SDL_BUTTON_LEFT;
                event.button.x = 20;
                event.button.y = 20;
            }
            manager().dispatchInputEvent(event);
        };
        const auto send_all = [&] {
            send(SDL_EVENT_MOUSE_BUTTON_DOWN);
            send(SDL_EVENT_MOUSE_BUTTON_UP);
            send(SDL_EVENT_MOUSE_WHEEL);
            send(SDL_EVENT_KEY_DOWN);
        };
        EXPECT_TRUE(field->Focus());
        setKeyboardContext(external_context, true);
        send_all();
        EXPECT_GE(external_events, 4);
        manager().activateInput(context_, [](const gui::PanelInputState&) {});
        EXPECT_TRUE(field->Focus());
        setKeyboardContext(external_context, true);
        const int before_popup = external_events;
        send_all();
        EXPECT_GE(external_events - before_popup, 4);
        manager().activateInput(context_, [](const gui::PanelInputState&) {}, true, {}, true);
        const int before_modal = external_events;
        const int before_passive = passive_updates;
        send_all();
        manager().routeInput(external_context, {}, handler);
        EXPECT_EQ(external_events, before_modal);
        EXPECT_EQ(passive_updates, before_passive);
        manager().deactivateInput(context_);
        manager().routeInput(external_context, {}, handler);
        EXPECT_TRUE(field->Focus());
        setKeyboardContext(external_context, true);
        send_all();
        EXPECT_GE(external_events - before_modal, 4);
        manager().destroyContext("external-modal-input");
        SDL_DestroyWindow(external_window);
    }

    TEST_F(WindowInputDispatchTest, DesktopPinSuspensionRestoresChoiceAndRejectsUnsupportedBackends) {
        auto main_textures = createGraphicsContext();
        main_textures->setAuxiliaryWindow(true);
        const gui::ScopedUiTextureGraphics main_texture_scope(main_textures.get());
        auto suspensions = std::make_shared<int>(0);
        registerInputFloat(100.f, [this, suspensions] {
            ++*suspensions;
            auto* context = manager().getContext("pin-state");
            ASSERT_NE(context, nullptr);
            EXPECT_EQ(gui::uiTextureGraphics(), desktopGraphics(context));
            manager().deactivateInput(context);
        });
        const auto [context, window] = attachDesktopContext("pin-state", "test.input_float");
        ASSERT_NE(context, nullptr);
        ASSERT_NE(window, nullptr);
        const auto topmost = [&] { return bool(SDL_GetWindowFlags(window) & SDL_WINDOW_ALWAYS_ON_TOP); };
        manager().activateInput(context, [](const gui::PanelInputState&) {}, false);
        const auto generation = lfs::python::redraw_request_generation();
        const bool supported = manager().setNativeWindowPinned("test.input_float", true);
        if (!manager().nativeWindowPinned("test.input_float").has_value()) {
            EXPECT_FALSE(supported);
            EXPECT_FALSE(topmost());
            EXPECT_EQ(lfs::python::redraw_request_generation(), generation);
            return;
        }
        EXPECT_EQ(supported, topmost());
        EXPECT_EQ(manager().nativeWindowPinned("test.input_float"), supported);
        EXPECT_EQ(lfs::python::redraw_request_generation() > generation, supported);
        const auto unchanged = lfs::python::redraw_request_generation();
        EXPECT_EQ(manager().setNativeWindowPinned("test.input_float", true), supported);
        EXPECT_EQ(lfs::python::redraw_request_generation(), unchanged);
        manager().activateInput(context_, [](const gui::PanelInputState&) {}, true, {}, true);
        EXPECT_FALSE(topmost());
        EXPECT_EQ(*suspensions, 1);
        ASSERT_TRUE(manager().setNativeWindowPinned("test.input_float", false));
        ASSERT_TRUE(manager().setNativeWindowPinned("test.input_float", true));
        EXPECT_EQ(manager().nativeWindowPinned("test.input_float"), true);
        EXPECT_FALSE(topmost());
        auto* second_modal = manager().createContext("second-pin-modal", 200, 100);
        ASSERT_NE(second_modal, nullptr);
        manager().activateInput(second_modal, [](const gui::PanelInputState&) {}, true, {}, true);
        manager().deactivateInput(context_);
        EXPECT_FALSE(topmost());
        manager().destroyContext("second-pin-modal");
        EXPECT_EQ(topmost(), supported);
        EXPECT_EQ(*suspensions, 1);
        EXPECT_EQ(manager().nativeWindowPinned("test.input_float"), supported);
        manager().deactivateInput(context);
        manager().activateInput(context_, [](const gui::PanelInputState&) {}, true, {}, true);
        EXPECT_EQ(*suspensions, 2);
        EXPECT_EQ(gui::uiTextureGraphics(), main_textures.get());
        manager().deactivateInput(context_);
        EXPECT_EQ(topmost(), supported);
        EXPECT_TRUE(manager().setNativeWindowPinned("test.input_float", false));
        EXPECT_FALSE(topmost());
    }

    TEST_F(WindowInputDispatchTest, InternalPanelsCannotBePinned) {
        registerInputFloat();
        ASSERT_TRUE(gui::PanelRegistry::instance().get_panel("test.input_float").has_value());
        const auto [context, window] = attachDesktopContext("other-desktop", "test.other_desktop");
        ASSERT_NE(context, nullptr);
        ASSERT_NE(window, nullptr);
        EXPECT_FALSE(manager().nativeWindowPinned("test.input_float").has_value());
        EXPECT_FALSE(manager().setNativeWindowPinned("test.input_float", true));
        EXPECT_FALSE(manager().nativeWindowPinned("unknown").has_value());
        EXPECT_FALSE(manager().setNativeWindowPinned("unknown", true));
    }

    TEST_F(WindowInputDispatchTest, NativeWaylandDoesNotExposeDesktopPin) {
        const char* const driver = SDL_GetCurrentVideoDriver();
        if (!driver || std::string_view(driver) != "wayland")
            GTEST_SKIP() << "Requires the native Wayland video driver";

        registerInputFloat();
        const auto [context, window] = attachDesktopContext("wayland-pin", "test.input_float");
        ASSERT_NE(context, nullptr);
        ASSERT_NE(window, nullptr);
        EXPECT_FALSE(manager().nativeWindowPinned("test.input_float").has_value());
        EXPECT_FALSE(manager().setNativeWindowPinned("test.input_float", true));
        EXPECT_FALSE(gui::PanelRegistry::instance().native_window_pinned("test.input_float"));

        manager().activateInput(context_, [](const gui::PanelInputState&) {}, true, {}, true);
        EXPECT_FALSE(manager().setNativeWindowPinned("test.input_float", true));
        EXPECT_FALSE(manager().nativeWindowPinned("test.input_float").has_value());
        EXPECT_FALSE(gui::PanelRegistry::instance().native_window_pinned("test.input_float"));
        manager().deactivateInput(context_);
    }

    TEST_F(WindowInputDispatchTest, UnvalidatedPanelsCannotCreateExternalHosts) {
        int attempts = 0;
        failExternalGraphics(attempts);
        for (const auto* name : {"lfs.asset_manager", "lfs.histogram", "plugin.custom", "modal"}) {
            auto* context = manager().createContext(name, 400, 300, true);
            ASSERT_NE(context, nullptr);
            EXPECT_FALSE(hasDesktopHost(context));
            EXPECT_TRUE(manager().externalWindowsAllowed());
            manager().destroyContext(name);
        }
        EXPECT_EQ(attempts, 0);
        EXPECT_TRUE(gui::RmlUIManager::validatedExternalPanel("lfs.preferences"));
        EXPECT_TRUE(gui::RmlUIManager::validatedExternalPanel("lfs.plugin_marketplace"));
        EXPECT_TRUE(gui::RmlUIManager::validatedExternalPanel("video_extractor"));
    }

    TEST_F(WindowInputDispatchTest, FailedExternalHostDisablesFurtherAttemptsForTheSession) {
        int attempts = 0;
        failExternalGraphics(attempts);
        auto* first = manager().createContext("video_extractor", 400, 300, true);
        ASSERT_NE(first, nullptr);
        EXPECT_FALSE(hasDesktopHost(first));
        EXPECT_FALSE(manager().externalWindowsAllowed());
        for (int frame = 0; frame < 10; ++frame) {
            const std::string name = "lfs.preferences";
            auto* fallback = manager().createContext(name, 400, 300, true);
            ASSERT_NE(fallback, nullptr);
            EXPECT_FALSE(hasDesktopHost(fallback));
            EXPECT_FALSE(manager().externalWindowsAllowed());
            manager().destroyContext(name);
        }
        EXPECT_EQ(attempts, 1);
        manager().destroyContext("video_extractor");
    }

    TEST_F(WindowInputDispatchTest, SecondaryWindowMouseDoesNotReachMainWindowContext) {
        auto* secondary = SDL_CreateWindow("Secondary input", 400, 300, SDL_WINDOW_HIDDEN | SDL_WINDOW_HIGH_PIXEL_DENSITY);
        ASSERT_NE(secondary, nullptr);
        auto* context = manager().createContext("secondary-input", 400, 300);
        ASSERT_NE(context, nullptr);
        mapContextWindow(context, secondary);
        int main_presses = 0;
        int secondary_presses = 0;
        float secondary_x = 0.0f;
        float press_x = 0.0f;
        manager().routeInput(context_, {}, [&](const gui::PanelInputState& input) {
            main_presses += static_cast<int>(input.mouse_button_events.size());
        });
        manager().routeInput(context, {}, [&](const gui::PanelInputState& input) {
            secondary_presses += static_cast<int>(input.mouse_button_events.size());
            if (!input.mouse_button_events.empty()) {
                secondary_x = input.mouse_x;
                press_x = input.mouse_button_events.front().x;
            }
        });
        SDL_Event event{};
        event.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
        event.button.windowID = SDL_GetWindowID(secondary);
        event.button.button = SDL_BUTTON_LEFT;
        event.button.x = event.button.y = 20;
        manager().dispatchInputEvent(event);
        EXPECT_EQ(main_presses, 0);
        EXPECT_EQ(secondary_presses, 1);
        const auto scale = input::windowPixelScale(secondary);
        EXPECT_FLOAT_EQ(secondary_x, 20 * scale.x);
        EXPECT_FLOAT_EQ(press_x, 20 * scale.x);
        manager().destroyContext("secondary-input");
        SDL_DestroyWindow(secondary);
    }

    TEST_F(WindowInputDispatchTest, MainWindowTextCannotReachSecondaryExclusiveContext) {
        auto* secondary = SDL_CreateWindow("Secondary keyboard", 400, 300, SDL_WINDOW_HIDDEN);
        ASSERT_NE(secondary, nullptr);
        auto* context = manager().createContext("secondary-keyboard", 400, 300);
        ASSERT_NE(context, nullptr);
        mapContextWindow(context, secondary);
        int text_events = 0;
        manager().activateInput(context, [&](const gui::PanelInputState& input) {
            text_events += static_cast<int>(input.input_events.size());
        });
        SDL_Event event{};
        event.type = SDL_EVENT_TEXT_INPUT;
        event.text.windowID = SDL_GetWindowID(window_->getWindow());
        event.text.text = "main only";
        manager().dispatchInputEvent(event);
        EXPECT_EQ(text_events, 0);
        event.text.windowID = SDL_GetWindowID(secondary);
        manager().dispatchInputEvent(event);
        EXPECT_EQ(text_events, 1);
        manager().destroyContext("secondary-keyboard");
        SDL_DestroyWindow(secondary);
    }

    TEST_F(WindowInputDispatchTest, EmbeddedPointerCoordinatesConvertToPixelsOnlyOnce) {
        context_->SetDensityIndependentPixelRatio(2.0f);
        float move_x = -1, press_x = -1;
        manager().routeInput(context_, {}, [&](const gui::PanelInputState& input) {
            move_x = input.mouse_x;
            if (!input.mouse_button_events.empty())
                press_x = input.mouse_button_events.front().x;
        });
        SDL_Event event{};
        event.type = SDL_EVENT_MOUSE_MOTION;
        event.motion.windowID = SDL_GetWindowID(window_->getWindow());
        event.motion.x = 37;
        event.motion.y = 23;
        manager().dispatchInputEvent(event);
        const auto scale = input::windowPixelScale(window_->getWindow());
        EXPECT_FLOAT_EQ(move_x, 37 * scale.x);
        event = {};
        event.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
        event.button.windowID = SDL_GetWindowID(window_->getWindow());
        event.button.button = SDL_BUTTON_LEFT;
        event.button.x = 37;
        event.button.y = 23;
        manager().dispatchInputEvent(event);
        EXPECT_FLOAT_EQ(move_x, 37 * scale.x);
        EXPECT_FLOAT_EQ(press_x, 37 * scale.x);
    }

    TEST_F(WindowInputDispatchTest, NodeDeletionPreservesTransformToolThroughReselectionAndHistory) {
        auto& sm = *viewer_->getSceneManager();
        auto& scene = viewer_->getScene();
        auto& editor = viewer_->getEditorContext();
        auto& gizmo = gui_->gizmo();
        gizmo.setupEvents();
        int index = 0;
        for (const auto tool : {ToolType::Translate, ToolType::Rotate, ToolType::Scale}) {
            for (const auto pivot : {PivotMode::Origin, PivotMode::BoundsCenter}) {
                for (const bool remove_selected : {true, false}) {
                    SCOPED_TRACE(static_cast<int>(tool));
                    SCOPED_TRACE(remove_selected);
                    const auto survivor_name = "Survivor " + std::to_string(index);
                    const auto removed_name = "Removed " + std::to_string(index++);
                    const auto survivor = scene.addSplat(survivor_name, lfs::test::licht::make_splat(3));
                    const auto removed = scene.addSplat(removed_name, lfs::test::licht::make_splat(3));
                    sm.changeContentType(SceneManager::ContentType::SplatFiles);
                    sm.selectNode(remove_selected ? removed : survivor);
                    editor.update(&sm, viewer_->getTrainerManager());
                    core::events::tools::SetToolbarTool{.tool_mode = static_cast<int>(tool)}.emit();
                    gizmo.setPivotMode(pivot);
                    const auto operation = gizmo.getOperation();
                    const auto tool_id = app_store().active_tool.get();
                    ASSERT_EQ(editor.getActiveTool(), tool);
                    ASSERT_FALSE(tool_id.empty());
                    const auto check_tool = [&] {
                        EXPECT_EQ(editor.getActiveTool(), tool);
                        EXPECT_EQ(app_store().active_tool.get(), tool_id);
                        EXPECT_EQ(UnifiedToolRegistry::instance().getActiveTool(), tool_id);
                        EXPECT_EQ(gizmo.getOperation(), operation);
                        EXPECT_EQ(gizmo.getPivotMode(), pivot);
                    };
                    op::undoHistory().clear();
                    ASSERT_TRUE(sm.removeNodeWithResult(removed, false));
                    ASSERT_EQ(scene.getNode(removed_name), nullptr);
                    check_tool();
                    sm.selectNode(survivor);
                    editor.update(&sm, viewer_->getTrainerManager());
                    ASSERT_TRUE(editor.canTransformSelectedNode());
                    check_tool();
                    ASSERT_TRUE(op::undoHistory().undo().success);
                    ASSERT_NE(scene.getNode(removed_name), nullptr);
                    check_tool();
                    ASSERT_TRUE(op::undoHistory().redo().success);
                    ASSERT_EQ(scene.getNode(removed_name), nullptr);
                    sm.selectNode(survivor_name);
                    editor.update(&sm, viewer_->getTrainerManager());
                    check_tool();
                }
            }
        }
        op::undoHistory().clear();
        core::events::state::SceneCleared{}.emit();
        EXPECT_EQ(editor.getActiveTool(), ToolType::None);
        EXPECT_TRUE(app_store().active_tool.get().empty());
        EXPECT_EQ(gizmo.getOperation(), gui::GizmoOperation::Translate);
    }

    TEST_F(WindowInputDispatchTest, UnrelatedDeletionPreservesCropToolAndVolumeDeletionLeavesIt) {
        auto& sm = *viewer_->getSceneManager();
        auto& scene = viewer_->getScene();
        auto& editor = viewer_->getEditorContext();
        auto& gizmo = gui_->gizmo();
        gizmo.setupEvents();
        int index = 0;
        for (const bool ellipsoid : {false, true}) {
            for (const auto operation : {gui::GizmoOperation::Translate, gui::GizmoOperation::Rotate,
                                         gui::GizmoOperation::Scale}) {
                SCOPED_TRACE(ellipsoid);
                SCOPED_TRACE(static_cast<int>(operation));
                const auto suffix = std::to_string(index++);
                const auto parent = scene.addSplat("Crop parent " + suffix, lfs::test::licht::make_splat(3));
                const auto other = scene.addSplat("Other " + suffix, lfs::test::licht::make_splat(3));
                const auto volume = ellipsoid ? scene.addEllipsoid("Volume " + suffix, parent)
                                              : scene.addCropBox("Volume " + suffix, parent);
                sm.changeContentType(SceneManager::ContentType::SplatFiles);
                sm.selectNode(volume);
                editor.update(&sm, viewer_->getTrainerManager());
                gizmo.setOperation(operation);
                ASSERT_EQ(editor.getActiveOperator(), "builtin.cropbox");
                ASSERT_TRUE(sm.removeNodeWithResult(other, false));
                EXPECT_EQ(editor.getActiveOperator(), "builtin.cropbox");
                EXPECT_EQ(app_store().active_tool.get(), "builtin.cropbox");
                EXPECT_EQ(UnifiedToolRegistry::instance().getActiveTool(), "builtin.cropbox");
                EXPECT_EQ(gizmo.getOperation(), operation);
                EXPECT_EQ(sm.getSelectedNodeIds(), std::vector<core::NodeId>{volume});
                ASSERT_TRUE(sm.removeNodeWithResult(volume, false));
                EXPECT_EQ(sm.getSelectedNodeIds(), std::vector<core::NodeId>{parent});
                EXPECT_FALSE(editor.hasActiveOperator());
                EXPECT_TRUE(UnifiedToolRegistry::instance().getActiveTool().empty());
                op::undoHistory().clear();
            }
        }
    }

#define TRANSFORM_DRAG_CANCEL_TEST(test_name, drag_mode, finish_mode) \
    TEST_F(WindowInputDispatchTest, test_name) {                      \
        exerciseTransformDrag(TransformDragMode::drag_mode,           \
                              TransformDragFinish::finish_mode);      \
    }

    TRANSFORM_DRAG_CANCEL_TEST(EscapeCancelsTranslateAndAddsNoUndo, Translate, Escape)
    TRANSFORM_DRAG_CANCEL_TEST(RightClickCancelsTranslateAndAddsNoUndo, Translate, RightClick)
    TRANSFORM_DRAG_CANCEL_TEST(LeftReleaseCommitsTranslateAndAddsOneUndo, Translate, LeftRelease)
    TRANSFORM_DRAG_CANCEL_TEST(EscapeCancelsRotateAndAddsNoUndo, Rotate, Escape)
    TRANSFORM_DRAG_CANCEL_TEST(RightClickCancelsRotateAndAddsNoUndo, Rotate, RightClick)
    TRANSFORM_DRAG_CANCEL_TEST(LeftReleaseCommitsRotateAndAddsOneUndo, Rotate, LeftRelease)
    TRANSFORM_DRAG_CANCEL_TEST(EscapeCancelsScaleAndAddsNoUndo, Scale, Escape)
    TRANSFORM_DRAG_CANCEL_TEST(RightClickCancelsScaleAndAddsNoUndo, Scale, RightClick)
    TRANSFORM_DRAG_CANCEL_TEST(LeftReleaseCommitsScaleAndAddsOneUndo, Scale, LeftRelease)
    TRANSFORM_DRAG_CANCEL_TEST(EscapeCancelsBoundsScaleAndAddsNoUndo, BoundsScale, Escape)
    TRANSFORM_DRAG_CANCEL_TEST(RightClickCancelsBoundsScaleAndAddsNoUndo, BoundsScale, RightClick)
    TRANSFORM_DRAG_CANCEL_TEST(LeftReleaseCommitsBoundsScaleAndAddsOneUndo, BoundsScale, LeftRelease)

    TEST_F(WindowInputDispatchTest, EscapeCancelsCropBoxGizmoDragAndAddsNoUndo) {
        exerciseCropToolGizmoEscape(false);
    }

    TEST_F(WindowInputDispatchTest, EscapeCancelsCropEllipsoidGizmoDragAndAddsNoUndo) {
        exerciseCropToolGizmoEscape(true);
    }

    TEST_F(WindowInputDispatchTest, EscapeCancelsPassiveCropBoxGizmoDragAndAddsNoUndo) {
        exerciseCropToolGizmoEscape(false, false);
    }

    TEST_F(WindowInputDispatchTest, EscapeCancelsPassiveEllipsoidGizmoDragAndAddsNoUndo) {
        exerciseCropToolGizmoEscape(true, false);
    }

    // The polygon crop tool edits its outline from vertex handles on the cap facing the
    // camera: a primary drag moves a vertex, winning over the bounds corner under it, and
    // the key map's insert and remove clicks add a vertex on an edge and delete one. Each
    // is one undo step, and the other vertices keep their world positions.
    TEST_F(WindowInputDispatchTest, CropPolygonVertexHandlesMoveInsertAndRemoveVertices) {
        auto& sm = *viewer_->getSceneManager();
        auto& scene = sm.getScene();
        auto& gizmo = gui_->gizmo();
        auto& camera = viewer_->getViewport().camera;
        camera.t = {0.0f, 0.0f, 12.0f};
        camera.pivot = {0.0f, 0.0f, 0.0f};
        camera.R = rendering::makeVisualizerLookAtRotation(camera.t, camera.pivot);

        const auto parent = scene.addSplat("Polygon parent", lfs::test::licht::make_splat(3));
        core::CropPolygonData data;
        data.vertices = {{-3.0f, -2.0f}, {3.0f, -2.0f}, {3.0f, 2.0f}, {-3.0f, 2.0f}};
        data.half_depth = 0.5f;
        const auto polygon = scene.addCropPolygon("Polygon", parent, data);
        ASSERT_NE(polygon, core::NULL_NODE);
        sm.changeContentType(SceneManager::ContentType::SplatFiles);
        sm.selectNode(polygon);
        viewer_->getEditorContext().update(&sm, viewer_->getTrainerManager());
        UnifiedToolRegistry::instance().setActiveTool("builtin.cropbox");
        gizmo.setCropToolShape("polygon");
        gizmo.setOperation(gui::GizmoOperation::Scale);
        const gui::UIContext ui{.viewer = viewer_.get(), .editor = &viewer_->getEditorContext()};
        gizmo.updateToolState(ui, false);
        controller_->setViewer(viewer_.get());
        controller_->updateViewportBounds(0.0f, 0.0f, 400.0f, 300.0f);
        const gui::ViewportLayout layout{.view = viewer_->activeView().id, .pos = {0.0f, 0.0f}, .size = {400.0f, 300.0f}};
        setGizmoViewportLayout(layout);

        auto& frame = frameInput();
        frame.mouse_down[0] = frame.mouse_clicked[0] = frame.mouse_released[0] = false;
        frame.mouse_button_events.clear();
        frame.key_mods = SDL_KMOD_NONE;
        const auto render = [&] {
            gui::guiFocusState().want_capture_mouse = false;
            gui::beginScaleGizmoFrame();
            gui::beginBoundsGizmoFrame();
            gizmo.renderEllipsoidGizmo(ui, layout);
        };
        // The handles as the tool projects them, on the cap facing the camera.
        const auto handles = [&] {
            const auto settings = viewer_->getRenderingManager()->getSettings();
            const auto& viewport = viewer_->getViewport();
            const glm::mat4 view = viewport.getViewMatrix();
            const glm::mat4 view_projection =
                rendering::createProjectionMatrixFromFocal(
                    glm::ivec2(400, 300), settings.focal_length_mm, settings.orthographic, settings.ortho_scale) *
                view;
            const glm::mat4 to_world = scene_coords::nodeVisualizerWorldTransform(scene, polygon);
            const glm::vec3 eye(glm::inverse(view)[3]);
            const auto* const outline = scene.getCropPolygonData(polygon);
            const float z = glm::dot(glm::vec3(to_world[2]), eye - glm::vec3(to_world[3])) >= 0.0f
                                ? outline->half_depth
                                : -outline->half_depth;
            std::vector<glm::vec2> points;
            for (const glm::vec2& vertex : outline->vertices) {
                const glm::vec4 clip = view_projection * to_world * glm::vec4(vertex, z, 1.0f);
                points.emplace_back((clip.x / clip.w * 0.5f + 0.5f) * 400.0f, (0.5f - clip.y / clip.w * 0.5f) * 300.0f);
            }
            return points;
        };
        const auto world = [&] {
            std::vector<glm::vec3> points;
            for (const glm::vec2& vertex : scene.getCropPolygonData(polygon)->vertices)
                points.emplace_back(scene.getWorldTransform(polygon) * glm::vec4(vertex, 0.0f, 1.0f));
            return points;
        };
        const auto expectSamePoint = [](const glm::vec3& actual, const glm::vec3& expected) {
            EXPECT_NEAR(glm::distance(actual, expected), 0.0f, 1e-4f);
        };
        // Hover first, as a pointer does, then press with the given modifiers.
        const auto press = [&](const glm::vec2 point, const SDL_Keymod mods) {
            frame.mouse_x = point.x;
            frame.mouse_y = point.y;
            frame.key_mods = mods;
            render();
            frame.mouse_down[0] = frame.mouse_clicked[0] = true;
            frame.mouse_button_events = {{.button = 0, .down = true, .x = point.x, .y = point.y}};
            render();
            frame.mouse_clicked[0] = false;
            frame.mouse_button_events.clear();
        };
        const auto release = [&] {
            frame.mouse_down[0] = false;
            frame.mouse_released[0] = true;
            frame.mouse_button_events = {{.button = 0, .down = false, .x = frame.mouse_x, .y = frame.mouse_y}};
            render();
            frame.mouse_released[0] = false;
            frame.mouse_button_events.clear();
            frame.key_mods = SDL_KMOD_NONE;
        };

        render();
        op::undoHistory().clear();
        const auto start = handles();
        ASSERT_EQ(start.size(), 4u);
        for (const glm::vec2& point : start) {
            ASSERT_GT(point.x, 20.0f);
            ASSERT_LT(point.x, 380.0f);
            ASSERT_GT(point.y, 20.0f);
            ASSERT_LT(point.y, 280.0f);
        }
        const auto drawn = world();

        // A primary drag on vertex 0 moves it with the pointer, not the bounds corner.
        press(start[0], SDL_KMOD_NONE);
        EXPECT_FALSE(gui::isBoundsGizmoActive());
        frame.mouse_x = start[0].x - 30.0f;
        frame.mouse_y = start[0].y + 20.0f;
        render();
        release();
        const auto moved = handles();
        ASSERT_EQ(moved.size(), 4u);
        EXPECT_NEAR(moved[0].x, start[0].x - 30.0f, 0.5f);
        EXPECT_NEAR(moved[0].y, start[0].y + 20.0f, 0.5f);
        const auto after_move = world();
        for (size_t i = 1; i < 4; ++i)
            expectSamePoint(after_move[i], drawn[i]);
        const glm::mat4 transform = scene.getNodeById(polygon)->local_transform.get();
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_NEAR(glm::length(glm::vec3(transform[axis])), 1.0f, 1e-5f);
        EXPECT_EQ(op::undoHistory().undoCount(), 1u);

        // The insert click puts a vertex on the edge from vertex 1 to vertex 2, under the pointer.
        const glm::vec2 on_edge = glm::mix(moved[1], moved[2], 0.25f);
        press(on_edge, SDL_KMOD_SHIFT);
        release();
        const auto inserted = handles();
        ASSERT_EQ(inserted.size(), 5u);
        EXPECT_NEAR(inserted[2].x, on_edge.x, 0.5f);
        EXPECT_NEAR(inserted[2].y, on_edge.y, 0.5f);
        const auto after_insert = world();
        for (size_t i = 0; i < 5; ++i) {
            if (i != 2)
                expectSamePoint(after_insert[i], after_move[i < 2 ? i : i - 1]);
        }
        EXPECT_EQ(op::undoHistory().undoCount(), 2u);

        // The remove click deletes it again.
        press(inserted[2], SDL_KMOD_CTRL);
        release();
        ASSERT_EQ(handles().size(), 4u);
        const auto after_remove = world();
        for (size_t i = 0; i < 4; ++i)
            expectSamePoint(after_remove[i], after_move[i]);
        EXPECT_EQ(op::undoHistory().undoCount(), 3u);

        for (int step = 0; step < 3; ++step)
            ASSERT_TRUE(op::undoHistory().undo().success);
        EXPECT_EQ(scene.getCropPolygonData(polygon)->vertices, data.vertices);
        EXPECT_EQ(scene.getNodeById(polygon)->local_transform.get(), glm::mat4(1.0f));
        gizmo.deactivateAllTools();
        op::undoHistory().clear();
    }

    TEST_F(WindowInputDispatchTest, EscapeCancelsViewportGizmoDragAndRestoresCamera) {
        exerciseViewportGizmoEscape();
    }

    TEST_F(WindowInputDispatchTest, ViewportGizmoOrbitKeepsTurningAtTheWindowEdgeAndOverUi) {
        exerciseViewportGizmoEdgeDrag();
    }

    TEST_F(WindowInputDispatchTest, ViewportGizmoMarkerClickSnapsAndMarkerDragOrbits) {
        exerciseViewportGizmoMarkerPress();
    }

    TEST_F(WindowInputDispatchTest, ViewportGizmoHoverChangesRequestAFrame) {
        exerciseViewportGizmoHoverDemand();
    }

    TEST_F(WindowInputDispatchTest, SameFrameReleaseAppliesFinalTranslatePosition) {
        exerciseTransformDrag(TransformDragMode::Translate, TransformDragFinish::ReleaseAtStart);
    }

    TEST_F(WindowInputDispatchTest, SameFrameReleaseAppliesFinalRotatePosition) {
        exerciseTransformDrag(TransformDragMode::Rotate, TransformDragFinish::ReleaseAtStart);
    }

    TEST_F(WindowInputDispatchTest, SameFrameReleaseAppliesFinalScalePosition) {
        exerciseTransformDrag(TransformDragMode::Scale, TransformDragFinish::ReleaseAtStart);
    }

    TEST_F(WindowInputDispatchTest, SameFrameReleaseAppliesFinalBoundsPosition) {
        exerciseTransformDrag(TransformDragMode::BoundsScale, TransformDragFinish::ReleaseAtStart);
    }

    TEST_F(WindowInputDispatchTest, ZeroLengthGizmoClickDragsAddNoUndoEntry) {
        for (const auto mode : {TransformDragMode::Translate, TransformDragMode::Rotate,
                                TransformDragMode::Scale, TransformDragMode::BoundsScale}) {
            SCOPED_TRACE(static_cast<int>(mode));
            exerciseTransformDrag(mode, TransformDragFinish::ZeroLengthRelease);
        }
    }

#undef TRANSFORM_DRAG_CANCEL_TEST

    TEST_F(WindowInputDispatchTest, CropScaleHandleChangesTransformAndPreservesExtentsUnderNestedParents) {
        auto& sm = *viewer_->getSceneManager();
        auto& scene = sm.getScene();
        auto& gizmo = gui_->gizmo();
        auto& camera = viewer_->getViewport().camera;
        camera.t = {0.0f, 0.0f, 12.0f};
        camera.pivot = {0.0f, 0.0f, 0.0f};
        camera.R = rendering::makeVisualizerLookAtRotation(camera.t, camera.pivot);
        gui::UIContext ui{.viewer = viewer_.get(), .editor = &viewer_->getEditorContext()};
        const gui::ViewportLayout layout{.view = viewer_->activeView().id, .pos = {0.0f, 0.0f}, .size = {400.0f, 300.0f}};
        setGizmoViewportLayout(layout);
        const auto render_frame = [&] {
            gui::beginScaleGizmoFrame();
            gui::beginBoundsGizmoFrame();
            gizmo.renderCropBoxGizmo(ui, layout);
        };
        auto& frame = frameInput();
        for (const bool nested : {false, true}) {
            SCOPED_TRACE(nested);
            const auto outer = scene.addGroup(nested ? "Outer" : "Root");
            const auto inner = scene.addGroup(nested ? "Nested inner" : "Root inner", outer);
            if (nested) {
                auto transform = glm::rotate(glm::mat4(1.0f), 0.2f, glm::vec3(1, 0, 0));
                transform = glm::rotate(transform, -0.12f, glm::vec3(0, 1, 0));
                transform = glm::rotate(transform, 0.25f, glm::vec3(0, 0, 1));
                scene.setNodeTransform(outer, glm::scale(transform, glm::vec3(1.25f, 0.82f, 1.1f)));
            }
            const auto model = scene.addSplat(nested ? "Nested model" : "Root model", lfs::test::licht::make_splat(3), inner);
            const auto volume = scene.addCropBox(nested ? "Nested box" : "Root box", model);
            core::CropBoxData data;
            data.min = glm::vec3(-0.05f);
            data.max = glm::vec3(0.05f);
            if (!nested) {
                data.min.y = -1e-5f;
                data.max.y = 1e-5f;
            }
            scene.setCropBoxData(volume, data);
            sm.changeContentType(SceneManager::ContentType::SplatFiles);
            sm.selectNode(volume);
            viewer_->getEditorContext().update(&sm, viewer_->getTrainerManager());
            UnifiedToolRegistry::instance().setActiveTool("builtin.cropbox");
            gizmo.setCropToolShape("box");
            gizmo.setOperation(gui::GizmoOperation::Scale);
            gizmo.setTransformSpace(TransformSpace::World);
            gizmo.updateToolState(ui, false);
            frame.mouse_down[0] = frame.mouse_clicked[0] = frame.mouse_released[0] = false;
            bool found = false;
            for (int y = 105; y <= 195 && !found; ++y) {
                frame.mouse_x = 290.0f;
                frame.mouse_y = static_cast<float>(y);
                render_frame();
                found = gui::isScaleGizmoHovered();
            }
            ASSERT_TRUE(found);
            const glm::vec2 start(frame.mouse_x, frame.mouse_y);
            const auto drag_to = [&](const glm::vec2 end, const bool reverse = false) {
                frame.mouse_x = start.x;
                frame.mouse_y = start.y;
                frame.mouse_down[0] = frame.mouse_clicked[0] = true;
                render_frame();
                EXPECT_TRUE(gui::isScaleGizmoActive());
                frame.mouse_clicked[0] = false;
                if (reverse) {
                    frame.mouse_x = start.x - 200.0f;
                    render_frame();
                }
                frame.mouse_x = end.x;
                frame.mouse_y = end.y;
                render_frame();
                frame.mouse_down[0] = false;
                frame.mouse_released[0] = true;
                render_frame();
                frame.mouse_released[0] = false;
            };
            if (!nested) {
                op::undoHistory().clear();
                drag_to(start + glm::vec2(24.0f, 0.0f), true);
                const auto grown = *scene.getNodeById(volume)->cropbox;
                EXPECT_EQ(grown.min, data.min);
                EXPECT_EQ(grown.max, data.max);
                // The numeric scale field multiplies these same basis columns.
                const auto scaled_transform = sm.getNodeTransform(scene.getNodeById(volume)->name);
                EXPECT_NEAR(glm::length(glm::vec3(scaled_transform[0])), 1.25f, 1e-5f);
                EXPECT_NEAR(glm::length(glm::vec3(scaled_transform[1])), 1.0f, 1e-5f);
                ASSERT_TRUE(op::undoHistory().undo().success);
                EXPECT_EQ(scene.getNodeById(volume)->cropbox->min, data.min);
                EXPECT_NEAR(glm::length(glm::vec3(sm.getNodeTransform(scene.getNodeById(volume)->name)[0])), 1.0f, 1e-5f);
                ASSERT_TRUE(op::undoHistory().redo().success);
                EXPECT_EQ(scene.getNodeById(volume)->cropbox->min, grown.min);
                EXPECT_EQ(sm.getNodeTransform(scene.getNodeById(volume)->name), scaled_transform);
                ASSERT_TRUE(op::undoHistory().undo().success);
            }
            const auto world_scale = [&] {
                const glm::mat4 world = scene.getWorldTransform(volume);
                return glm::vec3(glm::length(glm::vec3(world[0])), glm::length(glm::vec3(world[1])),
                                 glm::length(glm::vec3(world[2])));
            };
            const glm::vec3 scale_before = world_scale();
            // Each drag can shrink to 1 %, so three drags fall far below the floor without the clamp.
            for (int drag = 0; drag < 3; ++drag)
                drag_to(start - glm::normalize(start - glm::vec2(200.0f, 150.0f)) * 200.0f);
            const auto* node = scene.getNodeById(volume);
            ASSERT_NE(node, nullptr);
            EXPECT_EQ(node->cropbox->min, data.min);
            EXPECT_EQ(node->cropbox->max, data.max);
            const glm::vec3 scale = world_scale();
            EXPECT_NEAR(scale.x, gui::gizmo_ops::MIN_VOLUME_AXIS_SCALE, 1e-6f);
            EXPECT_NEAR(scale.y, nested ? gui::gizmo_ops::MIN_VOLUME_AXIS_SCALE : scale_before.y, 1e-5f);
            EXPECT_NEAR(scale.z, scale_before.z, 1e-5f);
            gizmo.deactivateAllTools();
            op::undoHistory().clear();
        }
    }

    TEST_F(WindowInputDispatchTest, CropScaleHandleFloorIsReversibleWithinOneDrag) {
        auto& sm = *viewer_->getSceneManager();
        auto& scene = sm.getScene();
        auto& gizmo = gui_->gizmo();
        auto& camera = viewer_->getViewport().camera;
        camera.t = {0.0f, 0.0f, 12.0f};
        camera.pivot = {0.0f, 0.0f, 0.0f};
        camera.R = rendering::makeVisualizerLookAtRotation(camera.t, camera.pivot);
        const auto model = scene.addSplat("Floor model", lfs::test::licht::make_splat(3));
        const auto volume = scene.addCropBox("Floor box", model);
        core::CropBoxData data;
        data.min = glm::vec3(-0.5f);
        data.max = glm::vec3(0.5f);
        scene.setCropBoxData(volume, data);
        scene.setNodeTransform(volume, glm::scale(glm::mat4(1.0f), glm::vec3(0.05f, 1.0f, 1.0f)));
        sm.changeContentType(SceneManager::ContentType::SplatFiles);
        sm.selectNode(volume);
        viewer_->getEditorContext().update(&sm, viewer_->getTrainerManager());
        UnifiedToolRegistry::instance().setActiveTool("builtin.cropbox");
        gizmo.setCropToolShape("box");
        gizmo.setOperation(gui::GizmoOperation::Scale);
        gizmo.setTransformSpace(TransformSpace::World);
        gui::UIContext ui{.viewer = viewer_.get(), .editor = &viewer_->getEditorContext()};
        const gui::ViewportLayout layout{.view = viewer_->activeView().id, .pos = {0.0f, 0.0f}, .size = {400.0f, 300.0f}};
        setGizmoViewportLayout(layout);
        const auto render_frame = [&] {
            gui::beginScaleGizmoFrame();
            gui::beginBoundsGizmoFrame();
            gizmo.renderCropBoxGizmo(ui, layout);
        };
        gizmo.updateToolState(ui, false);
        auto& frame = frameInput();
        bool found = false;
        for (int y = 105; y <= 195 && !found; ++y) {
            frame.mouse_x = 290.0f;
            frame.mouse_y = static_cast<float>(y);
            render_frame();
            found = gui::isScaleGizmoHovered();
        }
        ASSERT_TRUE(found);
        const glm::vec2 start(frame.mouse_x, frame.mouse_y);
        const auto x_scale = [&] { return glm::length(glm::vec3(scene.getWorldTransform(volume)[0])); };
        frame.mouse_down[0] = frame.mouse_clicked[0] = true;
        render_frame();
        ASSERT_TRUE(gui::isScaleGizmoActive());
        frame.mouse_clicked[0] = false;
        // Past the centre the gizmo factor bottoms out at 1 %, far below the 0.001 floor here.
        const glm::vec2 past_center = start - glm::normalize(start - glm::vec2(200.0f, 150.0f)) * 200.0f;
        frame.mouse_x = past_center.x;
        frame.mouse_y = past_center.y;
        render_frame();
        frame.mouse_x = start.x;
        frame.mouse_y = start.y;
        render_frame();
        frame.mouse_down[0] = false;
        frame.mouse_released[0] = true;
        render_frame();
        frame.mouse_released[0] = false;
        // Chaining per-frame deltas onto the clamped transform would end at 0.1 instead.
        EXPECT_NEAR(x_scale(), 0.05f, 1e-5f);
        gizmo.deactivateAllTools();
        op::undoHistory().clear();
    }

    TEST_F(WindowInputDispatchTest, EllipsoidScaleHandleMatchesNumericTransformScale) {
        auto& sm = *viewer_->getSceneManager();
        auto& scene = sm.getScene();
        auto& gizmo = gui_->gizmo();
        auto& camera = viewer_->getViewport().camera;
        camera.t = {0.0f, 0.0f, 12.0f};
        camera.pivot = {0.0f, 0.0f, 0.0f};
        camera.R = rendering::makeVisualizerLookAtRotation(camera.t, camera.pivot);
        const auto model = scene.addSplat("Scale model", lfs::test::licht::make_splat(3));
        const auto volume = scene.addEllipsoid("Scale ellipsoid", model);
        core::EllipsoidData data;
        data.radii = glm::vec3(0.05f);
        scene.setEllipsoidData(volume, data);
        sm.changeContentType(SceneManager::ContentType::SplatFiles);
        sm.selectNode(volume);
        viewer_->getEditorContext().update(&sm, viewer_->getTrainerManager());
        UnifiedToolRegistry::instance().setActiveTool("builtin.cropbox");
        gizmo.setCropToolShape("ellipsoid");
        gizmo.setOperation(gui::GizmoOperation::Scale);
        gui::UIContext ui{.viewer = viewer_.get(), .editor = &viewer_->getEditorContext()};
        const gui::ViewportLayout layout{.view = viewer_->activeView().id, .pos = {0.0f, 0.0f}, .size = {400.0f, 300.0f}};
        setGizmoViewportLayout(layout);
        const auto render_frame = [&] {
            gui::beginScaleGizmoFrame();
            gui::beginBoundsGizmoFrame();
            gizmo.renderEllipsoidGizmo(ui, layout);
        };
        gizmo.updateToolState(ui, false);
        const auto original = sm.getNodeTransform(scene.getNodeById(volume)->name);
        auto& frame = frameInput();
        bool found = false;
        for (int y = 105; y <= 195 && !found; ++y) {
            frame.mouse_x = 290.0f;
            frame.mouse_y = static_cast<float>(y);
            render_frame();
            found = gui::isScaleGizmoHovered();
        }
        ASSERT_TRUE(found);
        frame.mouse_down[0] = frame.mouse_clicked[0] = true;
        render_frame();
        ASSERT_TRUE(gui::isScaleGizmoActive());
        frame.mouse_clicked[0] = false;
        frame.mouse_x += 24.0f;
        render_frame();
        frame.mouse_down[0] = false;
        frame.mouse_released[0] = true;
        render_frame();
        frame.mouse_released[0] = false;
        const auto* node = scene.getNodeById(volume);
        EXPECT_EQ(node->ellipsoid->radii, data.radii);
        const auto expected = glm::scale(original, glm::vec3(1.25f, 1.0f, 1.0f));
        const auto actual = sm.getNodeTransform(node->name);
        for (int column = 0; column < 4; ++column)
            for (int row = 0; row < 4; ++row)
                EXPECT_NEAR(actual[column][row], expected[column][row], 1e-5f);

        const glm::vec2 start(290.0f, frame.mouse_y);
        const glm::vec2 end = start - glm::normalize(start - glm::vec2(200.0f, 150.0f)) * 200.0f;
        for (int drag = 0; drag < 3; ++drag) {
            frame.mouse_x = start.x;
            frame.mouse_y = start.y;
            frame.mouse_down[0] = frame.mouse_clicked[0] = true;
            render_frame();
            ASSERT_TRUE(gui::isScaleGizmoActive());
            frame.mouse_clicked[0] = false;
            frame.mouse_x = end.x;
            frame.mouse_y = end.y;
            render_frame();
            frame.mouse_down[0] = false;
            frame.mouse_released[0] = true;
            render_frame();
            frame.mouse_released[0] = false;
        }
        const glm::mat4 world = scene.getWorldTransform(volume);
        EXPECT_NEAR(glm::length(glm::vec3(world[0])), gui::gizmo_ops::MIN_VOLUME_AXIS_SCALE, 1e-6f);
        EXPECT_EQ(scene.getNodeById(volume)->ellipsoid->radii, data.radii);
        gizmo.deactivateAllTools();
        op::undoHistory().clear();
    }

    TEST_F(WindowInputDispatchTest, CropToolGizmoDrawsInEveryIndependentSplitPanel) {
        auto& sm = *viewer_->getSceneManager();
        auto& scene = sm.getScene();
        auto& gizmo = gui_->gizmo();
        auto* const rendering = viewer_->getRenderingManager();
        ASSERT_NE(rendering, nullptr);
        auto& screens = viewer_->screens();
        const auto first = screens.activeView();
        const auto second = screens.screen().split(screen::AreaId{first}, screen::SplitAxis::Columns, 0.5f).value;
        ASSERT_NE(second, kNoView);
        screens.screen().setActiveView(screen::AreaId{first});
        gui_->screenHost().init({.screens = &screens, .rml = &manager(), .scene_manager = &sm});
        gui_->screenHost().layout({0.0f, 0.0f, 400.0f, 300.0f}, 1.0f);
        for (const auto id : {first, second}) {
            auto& camera = screens.view3D(id)->camera.camera;
            camera.t = {id == first ? 0.0f : 6.0f, 0.0f, 12.0f};
            camera.pivot = {0.0f, 0.0f, 0.0f};
            camera.R = rendering::makeVisualizerLookAtRotation(camera.t, camera.pivot);
        }

        const auto model = scene.addSplat("Split model", lfs::test::licht::make_splat(3));
        const auto box = scene.addCropBox("Split box", model);
        core::CropBoxData data;
        data.min = glm::vec3(-0.5f);
        data.max = glm::vec3(0.5f);
        scene.setCropBoxData(box, data);
        const auto ellipsoid = scene.addEllipsoid("Split ellipsoid", model);
        sm.changeContentType(SceneManager::ContentType::SplatFiles);

        gui::UIContext ui{.viewer = viewer_.get(), .editor = &viewer_->getEditorContext()};
        UnifiedToolRegistry::instance().setActiveTool("builtin.cropbox");
        for (const auto& [shape, volume] : {std::pair{"box", box}, std::pair{"ellipsoid", ellipsoid}}) {
            sm.selectNode(volume);
            viewer_->getEditorContext().update(&sm, viewer_->getTrainerManager());
            gizmo.setCropToolShape(shape);
            for (const auto operation :
                 {gui::GizmoOperation::Translate, gui::GizmoOperation::Rotate, gui::GizmoOperation::Scale}) {
                SCOPED_TRACE(std::string(shape) + " " + std::to_string(static_cast<int>(operation)));
                gizmo.setOperation(operation);
                gizmo.updateToolState(ui, false);
                (void)gui::consumeLineRendererCommands();
                // GuiManager renders each independent view with its own target and camera.
                for (const auto id : {first, second}) {
                    const auto target = viewer_->findView(id);
                    ASSERT_TRUE(target.valid());
                    const gui::ViewportLayout layout{.view = id, .pos = target.pos, .size = target.size};
                    gizmo.renderCropBoxGizmo(ui, layout);
                    gizmo.renderEllipsoidGizmo(ui, layout);
                }
                // Every split panel draws the gizmo, each clipped to its own rectangle.
                std::set<std::pair<int, int>> clips;
                for (const auto& command : gui::consumeLineRendererCommands()) {
                    if (command.clip_rect)
                        clips.emplace(command.clip_rect->x, command.clip_rect->x + command.clip_rect->width);
                }
                ASSERT_EQ(clips.size(), 2u);
                EXPECT_GE(clips.begin()->first, 0);
                EXPECT_LE(clips.begin()->second, std::next(clips.begin())->first);
                EXPECT_LE(std::next(clips.begin())->second, 400);
            }
        }
        gizmo.deactivateAllTools();
        ASSERT_TRUE(screens.screen().close(screen::AreaId{second}));
        op::undoHistory().clear();
    }

    TEST(OverlayDrawListClip, PrimitivesStayInsideTheirClipRect) {
        (void)gui::consumeLineRendererCommands();
        const auto color = gui::overlayColor(255, 0, 0, 255);
        gui::NativeOverlayDrawList draw_list;
        draw_list.PushClipRect({0.0f, 0.0f}, {200.0f, 300.0f});
        draw_list.AddLine({50.0f, 150.0f}, {350.0f, 150.0f}, color, 3.0f);
        draw_list.AddTriangleFilled({150.0f, 100.0f}, {350.0f, 150.0f}, {150.0f, 200.0f}, color);
        draw_list.AddCircleFilled({195.0f, 60.0f}, 20.0f, color);
        draw_list.AddCircle({195.0f, 240.0f}, 20.0f, color, 16, 2.0f);
        draw_list.PopClipRect();

        ViewportFrameDesc params;
        params.viewport_pos = {0.0f, 0.0f};
        params.viewport_size = {400.0f, 300.0f};
        gui::detail::appendLineRendererOverlays(params);

        ASSERT_FALSE(params.ui_shape_overlay_triangles.empty());
        for (const auto& vertex : params.ui_shape_overlay_triangles)
            EXPECT_LE(vertex.screen_position.x, 200.0f + 1e-3f);
        ASSERT_FALSE(params.overlay_triangles.empty());
        for (const auto& vertex : params.overlay_triangles)
            EXPECT_LE((vertex.position.x + 1.0f) * 0.5f * params.viewport_size.x, 200.0f + 1e-3f);
    }

    // Catches gizmo hover that outlives the crop gizmo: the deleted volume's last hover
    // made every later viewport press look like a gizmo grab, so orbit never started.
    TEST_F(WindowInputDispatchTest, ApplyingCropWhileHoveringItsGizmoKeepsViewportOrbit) {
        auto& scene_manager = *viewer_->getSceneManager();
        auto& scene = viewer_->getScene();
        const core::NodeId splat_id = scene.addSplat("Crop orbit", lfs::test::licht::make_splat(3));
        ASSERT_NE(splat_id, core::NULL_NODE);
        scene_manager.changeContentType(SceneManager::ContentType::SplatFiles);
        const core::NodeId cropbox_id = scene.addCropBox("Crop orbit_cropbox", splat_id);
        ASSERT_NE(cropbox_id, core::NULL_NODE);
        scene_manager.selectNode(cropbox_id);
        viewer_->getEditorContext().update(&scene_manager, viewer_->getTrainerManager());
        UnifiedToolRegistry::instance().setActiveTool("builtin.cropbox");
        auto& gizmo = gui_->gizmo();
        gizmo.setCropToolShape("box");
        gizmo.setOperation(gui::GizmoOperation::Translate);

        auto& camera = viewer_->getViewport().camera;
        camera.t = {0.0f, 0.0f, 12.0f};
        camera.pivot = {0.0f, 0.0f, 0.0f};
        camera.R = rendering::makeVisualizerLookAtRotation(camera.t, camera.pivot);

        gui::UIContext ui{.viewer = viewer_.get(), .editor = &viewer_->getEditorContext()};
        const gui::ViewportLayout layout{.view = viewer_->activeView().id, .pos = {0.0f, 0.0f}, .size = {400.0f, 300.0f}};
        setGizmoViewportLayout(layout);
        gizmo.updateToolState(ui, false);
        auto& frame = frameInput();
        frame.mouse_down[0] = frame.mouse_clicked[0] = frame.mouse_released[0] = false;
        bool hovered = false;
        for (int y = 48; y <= 252 && !hovered; y += 4) {
            for (int x = 48; x <= 352 && !hovered; x += 4) {
                frame.mouse_x = static_cast<float>(x);
                frame.mouse_y = static_cast<float>(y);
                gizmo.renderCropBoxGizmo(ui, layout);
                hovered = gui::isTranslationGizmoHovered();
            }
        }
        ASSERT_TRUE(hovered) << "no crop gizmo handle found under the pointer";

        gizmo.applyActiveCropTool();
        ASSERT_EQ(scene.getNodeById(cropbox_id), nullptr);
        ASSERT_EQ(UnifiedToolRegistry::instance().getActiveTool(), "");
        gizmo.updateToolState(ui, false);
        gizmo.renderCropBoxGizmo(ui, layout);
        gizmo.renderNodeTransformGizmo(ui, layout);
        gui::guiFocusState().want_capture_mouse = false;

        Viewport orbit_viewport(400, 300);
        TestViewTargets orbit_views{orbit_viewport};
        InputController orbit_controller(nullptr, orbit_views);
        orbit_controller.updateViewportBounds(0.0f, 0.0f, 400.0f, 300.0f);
        orbit_controller.handleMouseButton(static_cast<int>(input::AppMouseButton::MIDDLE), input::ACTION_PRESS,
                                           60.0, 250.0);
        EXPECT_TRUE(orbit_controller.isCameraDragging());
    }

    // A translate drag ends with the pointer still over the handle. That hover must not
    // swallow a middle-button orbit, and it must not outlive the pointer leaving the gizmo.
    TEST_F(WindowInputDispatchTest, TranslateReleaseHoverKeepsMiddleOrbitAndClearsOnLeave) {
        auto& scene_manager = *viewer_->getSceneManager();
        auto& scene = viewer_->getScene();
        const core::NodeId node_id = scene.addGroup("Orbit after translate");
        ASSERT_NE(node_id, core::NULL_NODE);
        scene_manager.selectNode(node_id);
        viewer_->getEditorContext().update(&scene_manager, viewer_->getTrainerManager());
        viewer_->getEditorContext().setActiveTool(ToolType::Translate);
        UnifiedToolRegistry::instance().setActiveTool("builtin.translate");
        auto& gizmo = gui_->gizmo();
        gizmo.setOperation(gui::GizmoOperation::Translate);
        gizmo.setTransformSpace(TransformSpace::World);
        gizmo.setPivotMode(PivotMode::Origin);

        auto& camera = viewer_->getViewport().camera;
        camera.t = {0.0f, 0.0f, 12.0f};
        camera.pivot = {0.0f, 0.0f, 0.0f};
        camera.R = rendering::makeVisualizerLookAtRotation(camera.t, camera.pivot);

        gui::UIContext ui{.viewer = viewer_.get(), .editor = &viewer_->getEditorContext()};
        const gui::ViewportLayout layout{.view = viewer_->activeView().id, .pos = {0.0f, 0.0f}, .size = {400.0f, 300.0f}};
        setGizmoViewportLayout(layout, false);
        gui_->screenHost().init({.screens = &viewer_->screens(), .rml = &manager(), .scene_manager = &scene_manager});
        gui_->screenHost().layout({0.0f, 0.0f, 400.0f, 300.0f}, 1.0f);
        gizmo.updateToolState(ui, false);
        auto& frame = frameInput();
        const auto render_at = [&](const float x, const float y, const bool down, const bool clicked) {
            frame.mouse_x = x;
            frame.mouse_y = y;
            frame.mouse_down[0] = down;
            frame.mouse_clicked[0] = clicked;
            frame.mouse_released[0] = false;
            gui::beginTranslationGizmoFrame();
            gui::guiFocusState().want_capture_mouse = false;
            gizmo.renderNodeTransformGizmo(ui, layout);
        };

        render_at(236.0f, 150.0f, false, false);
        ASSERT_TRUE(gui::isTranslationGizmoHovered());
        render_at(236.0f, 150.0f, true, true);
        render_at(266.0f, 150.0f, true, false);
        ASSERT_TRUE(gui::isTranslationGizmoActive());
        render_at(266.0f, 150.0f, false, false);
        ASSERT_FALSE(gui::isTranslationGizmoActive());
        ASSERT_TRUE(gui::isTranslationGizmoHovered());
        gui::guiFocusState().want_capture_mouse = false;

        Viewport orbit_viewport(400, 300);
        TestViewTargets orbit_views{orbit_viewport};
        InputController orbit_controller(nullptr, orbit_views);
        orbit_controller.updateViewportBounds(0.0f, 0.0f, 400.0f, 300.0f);
        orbit_controller.handleMouseButton(static_cast<int>(input::AppMouseButton::MIDDLE), input::ACTION_PRESS,
                                           266.0, 150.0);
        EXPECT_TRUE(orbit_controller.isCameraDragging());
        orbit_controller.handleMouseButton(static_cast<int>(input::AppMouseButton::MIDDLE), input::ACTION_RELEASE,
                                           266.0, 150.0);

        // Below the view: inside it an active transform tool redraws on every move.
        context_->ProcessMouseMove(60, 320, 0);
        ASSERT_FALSE(gui_->isPositionInViewport(60.0, 320.0));
        EXPECT_TRUE(gui_->passiveMouseMoveNeedsRender(60.0f, 320.0f));
        render_at(60.0f, 320.0f, false, false);
        EXPECT_FALSE(gui::isTranslationGizmoHovered());
        gui::guiFocusState().want_capture_mouse = false;
        EXPECT_FALSE(gui_->passiveMouseMoveNeedsRender(60.0f, 320.0f));
    }

    TEST_F(WindowInputDispatchTest, TranslateXAxisCenterlineDragSurvivesSmallViewTilts) {
        for (const float tilt : {0.0f, 1.0f, 2.0f, 3.0f, 5.0f}) {
            SCOPED_TRACE(tilt);
            dragXAxisCenterlineAtViewTilt(tilt, false);
        }
    }

    TEST_F(WindowInputDispatchTest, ScaleXAxisCenterlineDragSurvivesSmallViewTilts) {
        for (const float tilt : {0.0f, 1.0f, 2.0f, 3.0f, 5.0f}) {
            SCOPED_TRACE(tilt);
            dragXAxisCenterlineAtViewTilt(tilt, true);
        }
    }

    TEST_F(WindowInputDispatchTest, TranslateXAxisThreePixelOffsetStillDrags) {
        dragXAxisCenterlineAtViewTilt(0.0f, false, 3.0f, 255.0f);
    }

    TEST_F(WindowInputDispatchTest, TranslateXYPlaneHandleStillDragsAtNormalView) {
        dragXYPlaneAtNormalView(false);
    }

    TEST_F(WindowInputDispatchTest, ScaleXYPlaneHandleStillDragsAtNormalView) {
        dragXYPlaneAtNormalView(true);
    }

    TEST_F(WindowInputDispatchTest, OpeningAndClosingModalChangesOwnerWithinOneBatch) {
        click();
        text("underlying");
        lfs::event::ScopedHandler handlers;
        std::string submitted;
        int shortcuts = 0;
        handlers.subscribe<core::events::cmd::ProjectSave>([&](const auto&) {
            core::ModalRequest request;
            request.title = "Input";
            request.has_input = true;
            request.input_default = "placeholder";
            request.buttons = {{"OK", "primary"}};
            request.on_result = [&](const auto& result) { submitted = result.input_value; };
            gui_->enqueueModal(std::move(request));
        });
        handlers.subscribe<core::events::cmd::ToggleSplitView>([&](const auto&) { ++shortcuts; });
        key(SDL_SCANCODE_S, SDL_KMOD_CTRL);
        ASSERT_TRUE(modal().isOpen());
        // A background panel must not steal the modal's focus or text handler.
        field_->Focus();
        key(SDL_SCANCODE_A, SDL_KMOD_CTRL);
        text("modal");
        EXPECT_EQ(field_->GetValue(), "underlying");
        key(SDL_SCANCODE_RETURN);
        EXPECT_EQ(submitted, "modal");
        EXPECT_FALSE(modal().isOpen());
        key(SDL_SCANCODE_V);
        EXPECT_EQ(shortcuts, 1);
        EXPECT_FALSE(SDL_TextInputActive(nativeWindow()));
    }

    TEST_F(WindowInputDispatchTest, MenuOwnershipStartsAndEndsWithoutRendering) {
        click();
        text("field");
        int shortcuts = 0;
        lfs::event::ScopedHandler handlers;
        handlers.subscribe<core::events::cmd::ToggleSplitView>([&](const auto&) { ++shortcuts; });
        menu().request({}, 200, 100, {});
        key(SDL_SCANCODE_V);
        text("hidden");
        EXPECT_EQ(field_->GetValue(), "field");
        EXPECT_EQ(shortcuts, 0);
        key(SDL_SCANCODE_ESCAPE);
        key(SDL_SCANCODE_V);
        EXPECT_EQ(shortcuts, 1);
    }

    TEST_F(WindowInputDispatchTest, ProductionMenubarPopupOwnsShortcutUntilEscape) {
        gui::RmlMenuBar bar;
        bar.init(&manager());
        struct ShutdownMenuBar {
            gui::RmlMenuBar& bar;
            ~ShutdownMenuBar() { bar.shutdown(); }
        } shutdown{bar};
        bar.updateLabels({"File"}, {"file"});
        auto* const context = manager().getContext("menu_bar");
        ASSERT_NE(context, nullptr);
        gui::PanelInputState layout_input;
        layout_input.screen_w = 400;
        layout_input.screen_h = 300;
        bar.processInput(layout_input);
        context->Update();
        auto* const items = context->GetDocument(0)->GetElementById("menu-items");
        ASSERT_NE(items, nullptr);
        ASSERT_GT(items->GetNumChildren(), 0);
        auto* const first = items->GetChild(0);
        const auto offset = first->GetAbsoluteOffset(Rml::BoxArea::Border);
        const auto size = first->GetBox().GetSize(Rml::BoxArea::Border);

        click(static_cast<int>(offset.x + size.x * 0.5f), static_cast<int>(offset.y + size.y * 0.5f));
        ASSERT_TRUE(bar.isOpen());
        manager().syncTextInput();
        ASSERT_TRUE(manager().wantsModalKeyboardCapture());

        int shortcuts = 0;
        lfs::event::ScopedHandler handlers;
        handlers.subscribe<core::events::cmd::ToggleSplitView>([&](const auto&) { ++shortcuts; });
        key(SDL_SCANCODE_V);
        EXPECT_EQ(shortcuts, 0);
        key(SDL_SCANCODE_ESCAPE);
        EXPECT_FALSE(bar.isOpen());
        EXPECT_FALSE(manager().wantsModalKeyboardCapture());
        key(SDL_SCANCODE_V);
        EXPECT_EQ(shortcuts, 1);

        ASSERT_TRUE(field_->Focus());
        field_->Blur();
        manager().syncTextInput();
        for (const bool unload_document : {true, false}) {
            SCOPED_TRACE(unload_document ? "document unload" : "window focus loss");
            auto* popup_document = context_->LoadDocumentFromMemory(
                "<rml><head><style>body { width:400px; height:300px; }</style></head>"
                "<body><div id='popup' class='dropdown-popup'/></body></rml>");
            ASSERT_NE(popup_document, nullptr);
            popup_document->Show();
            context_->Update();
            manager().syncTextInput();
            ASSERT_TRUE(manager().wantsModalKeyboardCapture());

            if (unload_document) {
                popup_document->DispatchEvent("unload", {});
                auto* popup = popup_document->GetElementById("popup");
                popup->GetParentNode()->RemoveChild(popup);
            } else {
                auto* popup = popup_document->GetElementById("popup");
                popup->GetParentNode()->RemoveChild(popup);
                SDL_Event focus_lost{};
                focus_lost.type = SDL_EVENT_WINDOW_FOCUS_LOST;
                dispatch(focus_lost);
            }
            manager().syncTextInput();
            EXPECT_FALSE(manager().wantsModalKeyboardCapture());
            const int previous_shortcuts = shortcuts;
            key(SDL_SCANCODE_V);
            EXPECT_EQ(shortcuts, previous_shortcuts + 1);
        }
    }

    TEST_F(WindowInputDispatchTest, SaveAndBindingCapturePrecedeTextConsumption) {
        click();
        int saves = 0;
        lfs::event::ScopedHandler handlers;
        handlers.subscribe<core::events::cmd::ProjectSave>([&](const auto&) { ++saves; });
        key(SDL_SCANCODE_S, SDL_KMOD_CTRL);
        EXPECT_EQ(saves, 1);
        controller_->getBindings().startCapture(input::ToolMode::GLOBAL, input::Action::TOOL_ALIGN);
        key(SDL_SCANCODE_B);
        const auto captured = controller_->getBindings().getAndClearCaptured();
        ASSERT_TRUE(captured);
        const auto* trigger = std::get_if<input::KeyTrigger>(&*captured);
        ASSERT_NE(trigger, nullptr);
        EXPECT_EQ(trigger->key, input::KEY_B);
    }

    TEST_F(WindowInputDispatchTest, ClickEscapeThenViewportShortcutHasNoPhantomTextFocus) {
        int shortcuts = 0;
        lfs::event::ScopedHandler handlers;
        handlers.subscribe<core::events::cmd::ToggleSplitView>([&](const auto&) { ++shortcuts; });
        click();
        text("changed");
        key(SDL_SCANCODE_ESCAPE);
        key(SDL_SCANCODE_V);
        EXPECT_FALSE(manager().wantsTextInput());
        EXPECT_FALSE(SDL_TextInputActive(nativeWindow()));
        EXPECT_EQ(shortcuts, 1);
    }

    TEST_F(WindowInputDispatchTest, NativePressEnablesTextBeforeTranslationAndBlurStopsIt) {
        for (int i = 0; i < 30; ++i) {
            EXPECT_FALSE(SDL_TextInputActive(nativeWindow()));
            nativeClickThenText("abcdefghijklmnopqrstuvwxy");
            EXPECT_EQ(field_->GetValue(), "abcdefghijklmnopqrstuvwxy");
            key(SDL_SCANCODE_ESCAPE);
            EXPECT_FALSE(SDL_TextInputActive(nativeWindow()));
            EXPECT_EQ(field_->GetValue(), "");
        }
    }
} // namespace lfs::vis

namespace lfs::vis {
    TEST_F(WindowInputDispatchTest, EscapeClosesLanguageDropdownWithoutDismissingStartup) {
        openStartupLanguage();
        key(SDL_SCANCODE_ESCAPE);
        EXPECT_FALSE(languageOpen());
        EXPECT_TRUE(startupVisible());
        key(SDL_SCANCODE_ESCAPE);
        EXPECT_FALSE(startupVisible());
    }

    TEST_F(WindowInputDispatchTest, FloatingSelectDoesNotPressDockedHostBehindIt) {
        gui::RmlPanelHost docked(&manager(), "test-input-docked", "");
        gui::RmlPanelHost floating(&manager(), "test-input-floating", "");
        attachInputHost(docked, 400, 300,
                        "<rml><head><style>body { width:400px; height:300px; }"
                        "div { width:400px; height:300px; }</style></head>"
                        "<body><div id='chart'/></body></rml>");
        attachInputHost(floating, 180, 100,
                        "<rml><head><style>body { width:180px; height:100px; font-family:Inter; font-size:14px; }"
                        "select { position:absolute; left:20px; top:20px; width:140px; height:30px; }"
                        "selectbox { position:absolute; top:30px; width:140px; height:120px; }"
                        "option { display:block; height:40px; }</style></head>"
                        "<body><select id='scale'><option value='100'>100%</option>"
                        "<option value='125'>125%</option><option value='150'>150%</option>"
                        "</select></body></rml>");
        // The host's render surface leaves room for dropdowns outside its panel bounds.
        floating.getContext()->SetDimensions({400, 300});
        floating.getContext()->Update();
        floating.setFloating(true);
        registerInputFloat();
        auto* select = dynamic_cast<Rml::ElementFormControlSelect*>(floating.getDocument()->GetElementById("scale"));
        ASSERT_NE(select, nullptr);
        auto* chart = docked.getDocument()->GetElementById("chart");
        InputEventRecorder recorder;
        chart->AddEventListener("mousedown", &recorder);
        chart->AddEventListener("mouseup", &recorder);
        chart->AddEventListener("click", &recorder);
        const auto frame = [&] {
            manager().beginFrameCursorTracking();
            forwardHost(docked, 0, 0);
            forwardHost(floating, 100, 60);
        };
        frame();
        frame();

        click(140, 95);
        EXPECT_TRUE(select->IsSelectBoxVisible());
        EXPECT_TRUE(gui::rml_input::hasOpenKeyboardPopup(floating.getContext()));
        EXPECT_EQ(recorder.countOf("chart:mousedown"), 0) << recorder.joined();
        EXPECT_EQ(recorder.countOf("chart:mouseup"), 0) << recorder.joined();
        EXPECT_EQ(recorder.countOf("chart:click"), 0) << recorder.joined();

        floating.getContext()->Update();
        floating.getContext()->Render();
        frame();
        frame();
        ASSERT_TRUE(select->IsSelectBoxVisible());
        auto* option = select->GetOption(2);
        const auto position = option->GetAbsoluteOffset(Rml::BoxArea::Border);
        const int option_x = 100 + static_cast<int>(position.x) + 5;
        const int option_y = 60 + static_cast<int>(position.y) + 5;
        ASSERT_GT(option_y, 160); // The dropdown extends beyond the floating panel.
        click(option_x, option_y);
        EXPECT_EQ(select->GetValue(), "150");
        EXPECT_FALSE(select->IsSelectBoxVisible());
        EXPECT_FALSE(gui::rml_input::hasOpenKeyboardPopup(floating.getContext()));
        EXPECT_EQ(recorder.countOf("chart:mousedown"), 0) << recorder.joined();
        EXPECT_EQ(recorder.countOf("chart:mouseup"), 0) << recorder.joined();
        frame();
        frame();

        // Blank panel space also occludes, while a point outside still reaches the chart.
        click(260, 145);
        EXPECT_EQ(recorder.countOf("chart:mousedown"), 0);
        click(330, 240);
        EXPECT_EQ(recorder.countOf("chart:mousedown"), 1);
        EXPECT_EQ(recorder.countOf("chart:mouseup"), 1);
        EXPECT_EQ(recorder.countOf("chart:click"), 1);

        gui::PanelRegistry::instance().set_panel_enabled("test.input_float", false);
        manager().deactivateInput(floating.getContext());
        click(140, 95);
        EXPECT_EQ(recorder.countOf("chart:click"), 2);
        chart->RemoveEventListener("mousedown", &recorder);
        chart->RemoveEventListener("mouseup", &recorder);
        chart->RemoveEventListener("click", &recorder);
    }

    TEST_F(WindowInputDispatchTest, FloatingCloseButtonDisablesItsPanel) {
        gui::RmlPanelHost host(&manager(), "test.input_float", "");
        attachInputHost(host, 180, 100,
                        "<rml><head><style>body { width:180px; height:100px; }</style></head>"
                        "<body id='window-frame'><div id='title-bar'><span id='close-btn'>x</span></div>"
                        "<div id='body'>log</div></body></rml>");
        host.setFloating(true);
        host.getContext()->Update();
        registerInputFloat();
        forwardHost(host, 100, 60);
        ASSERT_TRUE(gui::PanelRegistry::instance().is_panel_enabled("test.input_float"));

        click(120, 140);
        EXPECT_TRUE(gui::PanelRegistry::instance().is_panel_enabled("test.input_float"));

        auto* button = host.getDocument()->GetElementById("close-btn");
        ASSERT_NE(button, nullptr);
        const auto origin = button->GetAbsoluteOffset(Rml::BoxArea::Border);
        const auto size = button->GetBox().GetSize(Rml::BoxArea::Border);
        ASSERT_GT(size.x, 0.f);
        ASSERT_GT(size.y, 0.f);
        click(100 + static_cast<int>(origin.x + size.x * 0.5f),
              60 + static_cast<int>(origin.y + size.y * 0.5f));
        EXPECT_FALSE(gui::PanelRegistry::instance().is_panel_enabled("test.input_float"));
    }

    TEST_F(WindowInputDispatchTest, FloatingOcclusionPreservesDockedGestureOwnership) {
        gui::RmlPanelHost docked(&manager(), "test-input-drag", "");
        attachInputHost(docked, 400, 300,
                        "<rml><head><style>body { width:400px; height:300px; }"
                        "div { width:400px; height:300px; }</style></head>"
                        "<body><div id='chart'/></body></rml>");
        registerInputFloat();
        forwardHost(docked, 0, 0);
        auto* chart = docked.getDocument()->GetElementById("chart");
        InputEventRecorder recorder;
        chart->AddEventListener("mousedown", &recorder);
        chart->AddEventListener("mouseup", &recorder);
        const auto button = [&](bool down, float x, float y) {
            SDL_Event event{};
            event.type = down ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
            event.button.button = SDL_BUTTON_LEFT;
            event.button.x = x;
            event.button.y = y;
            dispatch(event);
        };
        button(true, 140, 95);
        button(false, 330, 240);
        EXPECT_EQ(recorder.countOf("chart:mousedown"), 0);
        EXPECT_EQ(recorder.countOf("chart:mouseup"), 0);
        button(true, 330, 240);
        button(false, 140, 95);
        EXPECT_EQ(recorder.countOf("chart:mousedown"), 1);
        EXPECT_EQ(recorder.countOf("chart:mouseup"), 1);

        SDL_Event motion{};
        motion.type = SDL_EVENT_MOUSE_MOTION;
        motion.motion.y = 240.f;
        const auto start = std::chrono::steady_clock::now();
        constexpr int updates = 10000;
        for (int i = 0; i < updates; ++i) {
            motion.motion.x = 320.f + static_cast<float>(i % 10);
            dispatch(motion);
        }
        const auto elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start);
        RecordProperty("pointer_update_us", std::to_string(elapsed.count() / updates));
        EXPECT_EQ(docked.getContext()->GetHoverElement(), chart);
        chart->RemoveEventListener("mousedown", &recorder);
        chart->RemoveEventListener("mouseup", &recorder);
    }

    TEST_F(WindowInputDispatchTest, EnterThatOpensATextInputLeavesItFocused) {
        // ScrubFieldController opens its text input from the field's Enter key-down.
        struct OpenEditor final : Rml::EventListener {
            Rml::Element* editor = nullptr;
            void ProcessEvent(Rml::Event& event) override {
                if (event.GetParameter<int>("key_identifier", 0) == Rml::Input::KI_RETURN)
                    editor->Focus();
            }
        } open_editor;
        gui::RmlPanelHost host(&manager(), "test-input-enter", "");
        attachInputHost(host, 200, 100,
                        "<rml><head><style>body { width:200px; height:100px; }</style></head>"
                        "<body><div id='field' class='scrub-field'>1</div>"
                        "<input id='editor' type='text'/></body></rml>");
        auto* const field = host.getDocument()->GetElementById("field");
        auto* const editor = host.getDocument()->GetElementById("editor");
        open_editor.editor = editor;
        field->AddEventListener(Rml::EventId::Keydown, &open_editor);
        setKeyboardContext(host.getContext(), false);
        const auto press_enter = [&] {
            forwardHost(host, 0, 0);
            key(SDL_SCANCODE_RETURN);
        };
        ASSERT_TRUE(field->Focus());
        press_enter();
        EXPECT_EQ(host.getContext()->GetFocusElement(), editor);
        // Enter in an input that already had focus still ends the edit.
        press_enter();
        EXPECT_NE(host.getContext()->GetFocusElement(), editor);
        field->RemoveEventListener(Rml::EventId::Keydown, &open_editor);
    }

    TEST_F(WindowInputDispatchTest, CapturedReleaseOutsidePanelEndsScrubDrag) {
        // Body listeners match ScrubFieldController: press the field, move and release on the body.
        struct Scrub final : Rml::EventListener {
            bool active = false;
            float value = 1.f, x = 0.f;
            int ups = 0, clicks = 0;
            void ProcessEvent(Rml::Event& event) override {
                const float mx = event.GetParameter("mouse_x", 0.f);
                if (event.GetId() == Rml::EventId::Mousedown) {
                    active = true;
                    x = mx;
                } else if (event.GetId() == Rml::EventId::Mousemove && active) {
                    value += (mx - x) * 0.01f;
                    x = mx;
                } else if (event.GetId() == Rml::EventId::Mouseup && active) {
                    active = false;
                    ++ups;
                } else if (event.GetId() == Rml::EventId::Click) {
                    ++clicks;
                }
            }
        } scrub;
        gui::RmlPanelHost host(&manager(), "test-scrub-release", "");
        attachInputHost(host, 200, 160,
                        "<rml><head><style>body{width:200px;height:160px;}"
                        "#field{position:absolute;left:20px;top:40px;width:100px;height:28px;}"
                        "</style></head><body id='body'><div id='field'/></body></rml>");
        forwardHost(host, 0, 0);
        auto* field = host.getDocument()->GetElementById("field");
        auto* body = host.getDocument()->GetElementById("body");
        ASSERT_NE(field, nullptr);
        ASSERT_NE(body, nullptr);
        field->AddEventListener(Rml::EventId::Mousedown, &scrub);
        field->AddEventListener(Rml::EventId::Click, &scrub);
        body->AddEventListener(Rml::EventId::Mousemove, &scrub);
        body->AddEventListener(Rml::EventId::Mouseup, &scrub);
        const auto at = [&](uint32_t type, float x, float y) {
            SDL_Event event{};
            event.type = type;
            if (type == SDL_EVENT_MOUSE_MOTION) {
                event.motion.x = x;
                event.motion.y = y;
            } else {
                event.button.button = SDL_BUTTON_LEFT;
                event.button.x = x;
                event.button.y = y;
            }
            dispatch(event);
        };
        at(SDL_EVENT_MOUSE_BUTTON_DOWN, 70, 54);
        at(SDL_EVENT_MOUSE_MOTION, 150, 54);
        const float dragged = scrub.value;
        ASSERT_GT(dragged, 1.f);
        ASSERT_TRUE(scrub.active);
        at(SDL_EVENT_MOUSE_MOTION, 320, 200);
        ASSERT_FLOAT_EQ(scrub.value, dragged);
        at(SDL_EVENT_MOUSE_BUTTON_UP, 320, 200);
        at(SDL_EVENT_MOUSE_MOTION, 70, 54);
        EXPECT_FALSE(scrub.active);
        EXPECT_EQ(scrub.ups, 1);
        EXPECT_FLOAT_EQ(scrub.value, dragged);
        EXPECT_EQ(scrub.clicks, 0);
        at(SDL_EVENT_MOUSE_BUTTON_DOWN, 70, 54);
        at(SDL_EVENT_MOUSE_BUTTON_UP, 70, 54);
        EXPECT_EQ(scrub.clicks, 1);
        EXPECT_FALSE(scrub.active);
        field->RemoveEventListener(Rml::EventId::Mousedown, &scrub);
        field->RemoveEventListener(Rml::EventId::Click, &scrub);
        body->RemoveEventListener(Rml::EventId::Mousemove, &scrub);
        body->RemoveEventListener(Rml::EventId::Mouseup, &scrub);
    }

    TEST_F(WindowInputDispatchTest, DispatchReusesEventStorage) {
        click();
        const FrameInputEvent* storage = nullptr;
        manager().routeInput(context_, {}, [&](const gui::PanelInputState& input) {
            if (input.input_events.empty())
                return;
            if (storage)
                EXPECT_EQ(storage, input.input_events.data());
            storage = input.input_events.data();
            for (const auto& event : input.input_events)
                gui::rml_input::processKeyboardEvent(*context_, event, manager().getTextInputHandler());
        });
        for (int i = 0; i < 100; ++i)
            text("x");
        EXPECT_EQ(field_->GetValue(), std::string(100, 'x'));
    }
} // namespace lfs::vis

namespace lfs::vis {
    TEST_F(WindowInputDispatchTest, WorkerWakeDoesNotWaitForTheNativeInputCallback) {
        std::future<void> wake;
        bool called = false;
        manager().routeInput(context_, {}, [&](const gui::PanelInputState& input) {
            for (const auto& button : input.mouse_button_events) {
                context_->ProcessMouseMove(button.x, button.y, 0);
                if (button.down)
                    context_->ProcessMouseButtonDown(button.button, 0);
                else
                    context_->ProcessMouseButtonUp(button.button, 0);
            }
            for (const auto& event : input.input_events) {
                if (event.kind != FrameInputEventKind::Text)
                    continue;
                called = true;
                wake = std::async(std::launch::async, [&] { window_->wakeEventLoop(); });
                // A native callback can need work from a thread holding the
                // Python lock. Waking the viewer must not wait for this callback.
                EXPECT_EQ(wake.wait_for(std::chrono::milliseconds(200)), std::future_status::ready);
            }
        });
        nativeClickThenText("x");
        EXPECT_TRUE(called);
        if (wake.valid())
            wake.get();
    }
} // namespace lfs::vis

namespace lfs::vis {
    TEST_F(WindowInputDispatchTest, FreshPressIsNotMaskedByPreviousFramePointerState) {
        click();
        gui::PanelInputState masked;
        masked.mouse_x = masked.mouse_y = -1.e9f;
        int presses = 0;
        manager().routeInput(context_, masked, [&](const gui::PanelInputState& input) {
            for (const auto& event : input.mouse_button_events) {
                if (event.down) {
                    ++presses;
                    field_->Blur();
                }
            }
        });
        int shortcuts = 0;
        lfs::event::ScopedHandler handlers;
        handlers.subscribe<core::events::cmd::ToggleSplitView>([&](const auto&) { ++shortcuts; });
        click(300, 200);
        key(SDL_SCANCODE_V);
        EXPECT_EQ(presses, 1);
        EXPECT_FALSE(SDL_TextInputActive(nativeWindow()));
        EXPECT_EQ(shortcuts, 1);
    }

    TEST_F(WindowInputDispatchTest, EditorFocusRequestPrecedesTheNextPointerTransition) {
        editor::PythonEditor editor;
        auto element = document_->CreateElement("python-editor-view");
        auto* view = dynamic_cast<gui::PythonEditorElement*>(element.get());
        ASSERT_NE(view, nullptr);
        view->setEditor(&editor);
        view->SetProperty("position", "absolute");
        view->SetProperty("left", "210px");
        view->SetProperty("top", "10px");
        view->SetProperty("width", "160px");
        view->SetProperty("height", "60px");
        document_->AppendChild(std::move(element));
        context_->Update();
        click(225, 25);
        click();
        ASSERT_EQ(context_->GetFocusElement(), field_);
        editor.focus();
        EXPECT_EQ(context_->GetFocusElement(), view);
        click();
        text("next");
        EXPECT_EQ(field_->GetValue(), "next");
        EXPECT_FALSE(editor.isFocused());
        view->setEditor(nullptr);
    }
} // namespace lfs::vis

namespace lfs::vis {
    TEST_F(WindowInputDispatchTest, WorkerEventsPrecedeLaterWatchedEventsAndAreNotReplayed) {
        click();
        SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
        const auto event = [&](const char* value, Uint64 stamp) {
            SDL_Event result{};
            result.type = SDL_EVENT_TEXT_INPUT;
            result.text.windowID = SDL_GetWindowID(nativeWindow());
            result.text.text = value;
            result.common.timestamp = stamp;
            return result;
        };
        auto a = event("a", 100);
        watchNative(a);
        ASSERT_EQ(SDL_PeepEvents(&a, 1, SDL_ADDEVENT, 0, 0), 1);
        auto worker = std::async(std::launch::async, [&] {
            auto b = event("b", 101);
            return SDL_PeepEvents(&b, 1, SDL_ADDEVENT, 0, 0);
        });
        ASSERT_EQ(worker.get(), 1);
        auto c = event("c", 102);
        watchNative(c);
        ASSERT_EQ(SDL_PeepEvents(&c, 1, SDL_ADDEVENT, 0, 0), 1);
        poll();
        EXPECT_EQ(field_->GetValue(), "abc");
    }

    TEST_F(WindowInputDispatchTest, QueuedWakeReturnsWithoutAnAdditionalIdleWait) {
        SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
        window_->wakeEventLoop();
        const auto start = std::chrono::steady_clock::now();
        wait(.2);
        EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(100));
    }

    TEST_F(WindowInputDispatchTest, SequencerMenuAndViewportEditsReceiveKeysWithoutDomFocus) {
        SequencerController controller;
        gui::RmlSequencerOverlay overlay(controller, &manager());
        overlay.showContextMenu(200, 100, std::nullopt, 0, gui::SequencerViewportEditMode::None);
        ASSERT_TRUE(overlay.isContextMenuOpen());
        key(SDL_SCANCODE_ESCAPE);
        EXPECT_FALSE(overlay.isContextMenuOpen());
        overlay.hideContextMenu();
        overlay.updateEditOverlay(0, 1, 1, 400, 0);
        key(SDL_SCANCODE_U);
        auto action = overlay.consumeAction();
        ASSERT_TRUE(action);
        EXPECT_EQ(action->action, gui::RmlSequencerOverlay::Action::APPLY_EDIT);
        key(SDL_SCANCODE_ESCAPE);
        action = overlay.consumeAction();
        ASSERT_TRUE(action);
        EXPECT_EQ(action->action, gui::RmlSequencerOverlay::Action::REVERT_EDIT);
    }
} // namespace lfs::vis

namespace lfs::vis {
    TEST_F(WindowInputDispatchTest, ExplicitOcclusionBlocksViewportPressAndItsRelease) {
        auto& overlay = viewportOverlay();
        overlay.init(&manager());
        overlay.setViewportBounds({0, 0}, {400, 300}, {0, 0});
        auto* context = Rml::GetContext("viewport_overlay");
        ASSERT_NE(context, nullptr);
        auto* document = context->LoadDocumentFromMemory(
            "<rml><head><style>body { width:400px; height:300px; font-family:Inter; }"
            "input { position:absolute; left:220px; top:100px; width:100px; height:40px; }"
            "</style></head><body><input id='covered' type='text'/></body></rml>");
        ASSERT_NE(document, nullptr);
        document->Show();
        context->Update();
        auto* field = document->GetElementById("covered");
        struct PointerListener : Rml::EventListener {
            std::vector<Rml::String> events;
            void ProcessEvent(Rml::Event& event) override { events.push_back(event.GetType()); }
        } listener;
        field->AddEventListener("mousedown", &listener);
        field->AddEventListener("mouseup", &listener);
        bool blocked = true;
        overlay.processInput({}, [&](float x, float y) { return blocked && x >= 200 && y >= 80; });
        SDL_Event press{};
        press.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
        press.button.button = SDL_BUTTON_LEFT;
        press.button.x = 240;
        press.button.y = 115;
        dispatch(press);
        EXPECT_NE(context->GetFocusElement(), field);
        blocked = false;
        press.type = SDL_EVENT_MOUSE_BUTTON_UP;
        dispatch(press);
        EXPECT_TRUE(listener.events.empty());
        click(240, 115);
        EXPECT_EQ(context->GetFocusElement(), field);
        EXPECT_EQ(listener.events.size(), 2);
        field->RemoveEventListener("mousedown", &listener);
        field->RemoveEventListener("mouseup", &listener);
    }

    TEST_F(WindowInputDispatchTest, ViewportClickDismissesOpenDropdown) {
        gui::RmlPanelHost panel(&manager(), "test-dropdown-panel", "");
        attachInputHost(panel, 200, 300,
                        "<rml><head><style>body { width:200px; height:300px; font-family:Inter; font-size:14px; }"
                        "select { position:absolute; left:20px; top:20px; width:140px; height:30px; }"
                        "</style></head><body><select id='tone'><option value='none'>None</option>"
                        "<option value='aces'>ACES</option></select></body></rml>");
        auto* panel_select = dynamic_cast<Rml::ElementFormControlSelect*>(
            panel.getDocument()->GetElementById("tone"));
        ASSERT_NE(panel_select, nullptr);

        auto& overlay = viewportOverlay();
        overlay.init(&manager());
        overlay.setViewportBounds({0, 0}, {400, 300}, {0, 0});
        auto* overlay_context = Rml::GetContext("viewport_overlay");
        ASSERT_NE(overlay_context, nullptr);
        auto* overlay_document = overlay_context->LoadDocumentFromMemory(
            "<rml><head><style>body { width:400px; height:300px; font-family:Inter; font-size:14px; }"
            "select { position:absolute; left:10px; top:10px; width:80px; height:24px; }"
            "</style></head><body><select id='depth'><option value='palette'>Color</option>"
            "<option value='gray'>Gray</option></select></body></rml>");
        ASSERT_NE(overlay_document, nullptr);
        overlay_document->Show();
        overlay_context->Update();
        struct DocumentGuard {
            Rml::Context* context = nullptr;
            Rml::ElementDocument* document = nullptr;
            ~DocumentGuard() {
                if (context && document)
                    context->UnloadDocument(document);
            }
        } guard{overlay_context, overlay_document};
        auto* overlay_select = dynamic_cast<Rml::ElementFormControlSelect*>(
            overlay_document->GetElementById("depth"));
        ASSERT_NE(overlay_select, nullptr);

        const auto pump = [&] {
            manager().beginFrameCursorTracking();
            forwardHost(panel, 200, 0);
            overlay.processInput({});
        };

        pump();
        click(230, 35);
        EXPECT_TRUE(panel_select->IsSelectBoxVisible());
        panel.getContext()->Update();
        panel.getContext()->Render();
        click(230, 35);
        EXPECT_FALSE(panel_select->IsSelectBoxVisible());

        ASSERT_TRUE(panel.getDocument()->Focus());
        panel_select->ShowSelectBox();
        panel.getContext()->Update();
        panel.getContext()->Render();
        ASSERT_TRUE(panel_select->IsSelectBoxVisible());
        EXPECT_NE(panel.getContext()->GetFocusElement(), panel_select);
        click(60, 180);
        EXPECT_FALSE(panel_select->IsSelectBoxVisible());

        pump();
        click(30, 18);
        EXPECT_TRUE(overlay_select->IsSelectBoxVisible());
        overlay_context->Update();
        overlay_context->Render();
        click(30, 18);
        EXPECT_FALSE(overlay_select->IsSelectBoxVisible());

        ASSERT_TRUE(overlay_document->Focus());
        overlay_select->ShowSelectBox();
        overlay_context->Update();
        overlay_context->Render();
        ASSERT_TRUE(overlay_select->IsSelectBoxVisible());
        EXPECT_NE(overlay_context->GetFocusElement(), overlay_select);
        click(60, 180);
        EXPECT_FALSE(overlay_select->IsSelectBoxVisible());
    }

    // Fails if Ctrl+Tab over a properties area stops cycling its tabs through the key map, or
    // cycles them while the pointer is over another area.
    TEST_F(WindowInputDispatchTest, SidebarCategoryKeysCycleThePropertiesTabsUnderThePointer) {
        // The screen reads the key map through the application's input controller.
        controller_->initialize();
        ASSERT_EQ(InputController::instance(), controller_.get());
        const auto properties = drawOverflowingPropertiesTabs();
        ASSERT_TRUE(properties.valid());
        const auto* const area = gui_->screenHost().area(properties);
        ASSERT_NE(area, nullptr);
        const auto tabs = gui::PanelRegistry::instance().get_panels_for_space(gui::PanelSpace::MainPanelTab);
        ASSERT_GE(tabs.size(), 2u);
        const auto stepped = [&](const std::string& from, const int direction) {
            const int count = static_cast<int>(tabs.size());
            const int index = static_cast<int>(std::ranges::find(tabs, from, &gui::PanelSummary::id) - tabs.begin());
            return tabs[static_cast<size_t>(((index + direction) % count + count) % count)].id;
        };
        const auto hover = [&](const float x, const float y) {
            gui::PanelInputState input;
            input.mouse_x = x;
            input.mouse_y = y;
            manager().beginFrameCursorTracking();
            gui_->screenHost().processInput(input, true);
            const gui::UIContext ui{.viewer = viewer_.get(), .editor = &viewer_->getEditorContext()};
            gui_->screenHost().draw(ui, {.ui = &ui}, input, false, {});
        };
        const auto category_key = [&](const SDL_Keymod mods) {
            SDL_Event event{};
            event.type = SDL_EVENT_KEY_DOWN;
            event.key.windowID = SDL_GetWindowID(window_->getWindow());
            event.key.scancode = SDL_SCANCODE_TAB;
            event.key.key = SDLK_TAB;
            event.key.mod = mods;
            const bool consumed = manager().dispatchInputEvent(event).consumed;
            event.type = SDL_EVENT_KEY_UP;
            (void)manager().dispatchInputEvent(event);
            return consumed;
        };
        auto& editor = gui_->screenHost().properties();
        const std::string first = tabs.front().id;
        editor.setActiveTab(first);
        hover(area->content.x + area->content.w * 0.5f, area->content.y + area->content.h * 0.5f);
        EXPECT_TRUE(category_key(SDL_KMOD_LCTRL));
        EXPECT_EQ(editor.activeTab(), stepped(first, 1));
        EXPECT_TRUE(category_key(static_cast<SDL_Keymod>(SDL_KMOD_LCTRL | SDL_KMOD_LSHIFT)));
        EXPECT_EQ(editor.activeTab(), first);
        EXPECT_TRUE(category_key(static_cast<SDL_Keymod>(SDL_KMOD_LCTRL | SDL_KMOD_LSHIFT)));
        EXPECT_EQ(editor.activeTab(), stepped(first, -1));
        // The tab the key wrapped to scrolls into the rail.
        hover(area->content.x + area->content.w * 0.5f, area->content.y + area->content.h * 0.5f);
        EXPECT_TRUE(railShows(properties, editor.activeTab()));

        const auto other = std::ranges::find_if(gui_->screenHost().areas(), [](const gui::AreaFrame& frame) {
            return frame.editor != screen::editors::kProperties && !frame.content.empty();
        });
        ASSERT_NE(other, gui_->screenHost().areas().end());
        const auto before = editor.activeTab();
        hover(other->content.x + other->content.w * 0.5f, other->content.y + other->content.h * 0.5f);
        EXPECT_FALSE(category_key(SDL_KMOD_LCTRL));
        EXPECT_EQ(editor.activeTab(), before);
    }

    // Fails if a tab selected elsewhere stays scrolled out of the overflowing rail.
    TEST_F(WindowInputDispatchTest, ActiveTabScrollsIntoTheOverflowingRail) {
        const auto properties = drawOverflowingPropertiesTabs();
        ASSERT_TRUE(properties.valid());
        auto* const strip = tabStrip(properties);
        ASSERT_NE(strip, nullptr);
        for (const char* active : {"test.tab_first", "test.tab_fourth", "test.tab_second"}) {
            SCOPED_TRACE(active);
            gui_->screenHost().properties().setActiveTab(active);
            drawScreen();
            EXPECT_TRUE(railTab(active)->IsClassSet("active"));
            EXPECT_GT(strip->GetScrollHeight(), strip->GetClientHeight());
            EXPECT_TRUE(railShows(properties, active));
        }
    }

    // Fails if a click on a rail tab stops selecting it, the wheel over the rail scrolls the panels
    // or the selection instead of the tabs, the scroll buttons stop paging, or a plugin tab's
    // close button selects the tab instead of handing it to the owner to unload.
    TEST_F(WindowInputDispatchTest, PropertiesTabRailTakesClicksWheelAndCloseButtons) {
        const auto properties = drawOverflowingPropertiesTabs();
        ASSERT_TRUE(properties.valid());
        auto& editor = gui_->screenHost().properties();
        editor.setActiveTab(kPropertiesTabs[0]);
        drawScreen();
        auto* const strip = tabStrip(properties);
        ASSERT_NE(strip, nullptr);
        auto* const rail = strip->GetParentNode();
        ASSERT_TRUE(rail->IsClassSet("overflow"));
        EXPECT_EQ(strip->GetScrollTop(), 0.0f);

        wheelScreen(shownCentre(strip, strip), -1.0f);
        const float wheeled = strip->GetScrollTop();
        EXPECT_GT(wheeled, 0.0f);
        EXPECT_EQ(editor.activeTab(), kPropertiesTabs[0]);
        EXPECT_EQ(editor.scroll(), 0.0f);

        auto* const down = rail->QuerySelector(".tab-scroll-down");
        clickScreen(shownCentre(down, down));
        EXPECT_GT(strip->GetScrollTop(), wheeled);
        EXPECT_EQ(editor.activeTab(), kPropertiesTabs[0]);
        for (int i = 0; i < 8 && !down->HasAttribute("disabled"); ++i)
            clickScreen(shownCentre(down, down));
        EXPECT_TRUE(down->HasAttribute("disabled"));

        // Tabs sort by label, so the third one ends the rail scrolled to its end.
        clickScreen(shownCentre(railTab(kPropertiesTabs[2]), strip));
        EXPECT_EQ(editor.activeTab(), kPropertiesTabs[2]);

        auto* const close = railTab(kPropertiesTabs[3])->QuerySelector(".tab-close");
        ASSERT_NE(close, nullptr);
        strip->SetScrollTop(strip->GetScrollTop() + close->GetAbsoluteTop() - strip->GetAbsoluteTop() - 8.0f);
        clickScreen(shownCentre(close, strip));
        EXPECT_EQ(editor.takeClosedTab(), kPropertiesTabs[3]);
        EXPECT_EQ(editor.activeTab(), kPropertiesTabs[2]);
    }

    // Fails if an idle frame lays the rail out again, which a pointer-free redraw does not need.
    TEST_F(WindowInputDispatchTest, IdleFramesLeaveThePropertiesTabRailAlone) {
        const auto properties = drawOverflowingPropertiesTabs();
        ASSERT_TRUE(properties.valid());
        gui::PanelInputState idle;
        idle.mouse_x = idle.mouse_y = -1.0e9f;
        drawScreen(idle);
        gui_->screenHost().queueOverlay();
        auto* const tab = railTab(kPropertiesTabs[0]);
        // A stale height that only a new layout pass would replace.
        tab->SetProperty("height", "3px");
        for (int frame = 0; frame < 3; ++frame) {
            drawScreen(idle);
            gui_->screenHost().queueOverlay();
        }
        EXPECT_EQ(tab->GetLocalProperty("height")->Get<float>(), 3.0f);
        EXPECT_FALSE(gui_->screenHost().needsAnimationFrame());
        gui_->screenHost().properties().setActiveTab(kPropertiesTabs[1]);
        drawScreen(idle);
        EXPECT_NEAR(tab->GetBox().GetSize(Rml::BoxArea::Border).y,
                    tab->GetFirstChild()->GetBox().GetSize().x + 18.0f, 1.0f);
    }

    TEST_F(WindowInputDispatchTest, SequencerEditShortcutsRespectTextFocusAndVisibility) {
        SequencerController controller;
        gui::RmlSequencerOverlay overlay(controller, &manager());
        overlay.updateEditOverlay(0, 1, 1, 400, 0);
        click();
        key(SDL_SCANCODE_U);
        text("u");
        EXPECT_EQ(field_->GetValue(), "u");
        EXPECT_FALSE(overlay.consumeAction());
        key(SDL_SCANCODE_ESCAPE);
        EXPECT_FALSE(overlay.consumeAction());
        key(SDL_SCANCODE_U);
        ASSERT_TRUE(overlay.consumeAction());
        overlay.hideEditOverlay();
        key(SDL_SCANCODE_U);
        EXPECT_FALSE(overlay.consumeAction());
        EXPECT_FALSE(manager().wantsCaptureKeyboard());
    }
} // namespace lfs::vis

namespace lfs::vis {
    TEST_F(WindowInputDispatchTest, SequencerOwnerCanBeDestroyedAfterUiShutdown) {
        SequencerController controller;
        gui::RmlSequencerOverlay overlay(controller, &manager());
        overlay.showContextMenu(200, 100, std::nullopt, 0, gui::SequencerViewportEditMode::None);
        key(SDL_SCANCODE_ESCAPE);
        EXPECT_FALSE(overlay.isContextMenuOpen());
        revert_.clear();
        manager().shutdown();
    }
} // namespace lfs::vis

namespace lfs::vis {
    TEST_F(WindowInputDispatchTest, SequencerEditShortcutsFallThroughFromUnconsumedContainerFocus) {
        SequencerController controller;
        gui::RmlSequencerOverlay overlay(controller, &manager());
        overlay.updateEditOverlay(0, 1, 1, 400, 0);
        auto* container = document_->AppendChild(document_->CreateElement("div"));
        ASSERT_TRUE(container->Focus());
        ASSERT_EQ(context_->GetFocusElement(), container);
        key(SDL_SCANCODE_U);
        auto action = overlay.consumeAction();
        ASSERT_TRUE(action);
        EXPECT_EQ(action->action, gui::RmlSequencerOverlay::Action::APPLY_EDIT);
        key(SDL_SCANCODE_ESCAPE);
        action = overlay.consumeAction();
        ASSERT_TRUE(action);
        EXPECT_EQ(action->action, gui::RmlSequencerOverlay::Action::REVERT_EDIT);
    }
} // namespace lfs::vis

namespace lfs::vis {
    TEST_F(WindowInputDispatchTest, AcceptedDragKeepsMotionAndReleaseAcrossOcclusion) {
        auto* handle = document_->AppendChild(document_->CreateElement("div"));
        handle->SetProperty("position", "absolute");
        handle->SetProperty("left", "220px");
        handle->SetProperty("top", "100px");
        handle->SetProperty("width", "50px");
        handle->SetProperty("height", "50px");
        handle->SetProperty("drag", "drag");
        context_->Update();
        struct DragListener : Rml::EventListener {
            int starts = 0, moves = 0, ends = 0;
            float x = 0;
            void ProcessEvent(Rml::Event& event) override {
                if (event.GetType() == "dragstart")
                    ++starts;
                else if (event.GetType() == "drag") {
                    ++moves;
                    x = event.GetParameter("mouse_x", 0.0f);
                } else if (event.GetType() == "dragend")
                    ++ends;
            }
        } listener;
        for (const auto* type : {"dragstart", "drag", "dragend"})
            handle->AddEventListener(type, &listener);
        const auto forward = [&](const gui::PanelInputState& input) {
            context_->ProcessMouseMove(input.mouse_x, input.mouse_y, 0);
            for (const auto& button : input.mouse_button_events) {
                if (button.down)
                    context_->ProcessMouseButtonDown(button.button, 0);
                else
                    context_->ProcessMouseButtonUp(button.button, 0);
            }
        };
        const auto blocked = [](float x, float) { return x >= 280; };
        manager().routeInput(context_, {}, forward, false, blocked);
        SDL_Event event{};
        event.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
        event.button.button = SDL_BUTTON_LEFT;
        event.button.x = 240;
        event.button.y = 115;
        dispatch(event);
        const auto move = [&](float x, float y) {
            SDL_Event motion{};
            motion.type = SDL_EVENT_MOUSE_MOTION;
            motion.motion.x = x;
            motion.motion.y = y;
            dispatch(motion);
        };
        move(260, 130);
        EXPECT_EQ(listener.starts, 1);
        move(300, 160);
        EXPECT_EQ(listener.x, 300);
        // A render pass may still provide hover-masked coordinates mid-drag.
        gui::PanelInputState masked;
        masked.mouse_x = masked.mouse_y = -1e9f;
        manager().routeInput(context_, masked, forward, false, blocked);
        EXPECT_EQ(listener.x, 300);
        event.type = SDL_EVENT_MOUSE_BUTTON_UP;
        event.button.x = 300;
        event.button.y = 160;
        dispatch(event);
        EXPECT_EQ(listener.ends, 1);
        const int moves_after_release = listener.moves;
        move(240, 220);
        EXPECT_EQ(listener.moves, moves_after_release);
        for (const auto* type : {"dragstart", "drag", "dragend"})
            handle->RemoveEventListener(type, &listener);
    }
} // namespace lfs::vis

namespace lfs::vis {
    TEST_F(WindowInputDispatchTest, ExpiredExclusiveOverlayDoesNotBlockAreaPresses) {
        auto* overlay = manager().createContext("expired-overlay", 400, 300);
        manager().routeInput(overlay, {}, [](const gui::PanelInputState&) {}, true);
        manager().beginFrameCursorTracking();
        int presses = 0;
        int releases = 0;
        manager().routeInput(context_, {}, [&](const gui::PanelInputState& input) {
            presses += input.mouse_clicked[0];
            releases += input.mouse_released[0];
        });
        click();
        EXPECT_EQ(presses, 1);
        EXPECT_EQ(releases, 1);
    }

    TEST_F(WindowInputDispatchTest, AcceptedPointerReleaseSurvivesExclusiveFocusChange) {
        int releases = 0;
        float motion_x = 0;
        manager().routeInput(context_, {}, [&](const gui::PanelInputState& input) {
            motion_x = input.mouse_x;
            releases += input.mouse_released[0];
        });
        SDL_Event event{};
        event.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
        event.button.button = SDL_BUTTON_LEFT;
        event.button.x = event.button.y = 25;
        dispatch(event);
        auto* modal = manager().createContext("pointer-modal", 400, 300);
        manager().activateInput(modal, [](const gui::PanelInputState&) {});
        SDL_Event motion{};
        motion.type = SDL_EVENT_MOUSE_MOTION;
        motion.motion.x = 300;
        motion.motion.y = 200;
        dispatch(motion);
        EXPECT_EQ(motion_x, 300);
        event.type = SDL_EVENT_MOUSE_BUTTON_UP;
        event.button.x = 300;
        event.button.y = 200;
        dispatch(event);
        EXPECT_EQ(releases, 1);
        manager().deactivateInput(modal);
    }
} // namespace lfs::vis

namespace lfs::vis {
    TEST_F(WindowInputDispatchTest, OverlappingFloatingPanelsOnlyGiveTheFrontPanelThePress) {
        gui::RmlPanelHost back(&manager(), "test.input_float", "");
        gui::RmlPanelHost front(&manager(), "test.input_float_front", "");
        constexpr auto markup =
            "<rml><head><style>body,div { width:180px; height:100px; margin:0; }</style></head>"
            "<body><div/></body></rml>";
        attachInputHost(back, 180, 100, markup);
        attachInputHost(front, 180, 100, markup);
        back.setFloating(true);
        front.setFloating(true);
        registerInputFloat(100.f, {}, "test.input_float", &back);
        registerInputFloat(130.f, {}, "test.input_float_front", &front);

        auto& registry = gui::PanelRegistry::instance();
        gui::PanelInputState input;
        input.screen_w = 400;
        input.screen_h = 300;
        gui::PanelDrawContext ctx;
        ctx.screen_bounds = gui::PanelDrawBounds{0, 0, 400, 300};
        const auto draw = [&](const float x, const bool clicked = false) {
            input.mouse_x = x;
            input.mouse_clicked[0] = clicked;
            input.mouse_y = 100;
            manager().beginFrameCursorTracking();
            registry.render_panels({.target = gui::PanelRenderTarget::for_space(gui::PanelSpace::Floating),
                                    .input = &input},
                                   ctx);
        };

        // Render back-to-front, including the per-frame reset of live bounds.
        draw(115);
        EXPECT_NE(back.getContext()->GetHoverElement(), nullptr);
        draw(160);
        EXPECT_EQ(back.getContext()->GetHoverElement(), nullptr);
        EXPECT_NE(front.getContext()->GetHoverElement(), nullptr);

        SDL_Event event{};
        event.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
        event.button.button = SDL_BUTTON_LEFT;
        event.button.x = 160;
        event.button.y = 100;
        dispatch(event);
        EXPECT_TRUE(hostOwnsPointer(front));
        EXPECT_FALSE(hostOwnsPointer(back));

        event.type = SDL_EVENT_MOUSE_BUTTON_UP;
        dispatch(event);
        EXPECT_FALSE(hostOwnsPointer(front));
        ASSERT_TRUE(registry.bring_panel_to_front("test.input_float"));
        draw(160);
        EXPECT_EQ(front.getContext()->GetHoverElement(), nullptr);
        EXPECT_NE(back.getContext()->GetHoverElement(), nullptr);
        event.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
        dispatch(event);
        EXPECT_FALSE(hostOwnsPointer(front));
        EXPECT_TRUE(hostOwnsPointer(back));
        event.type = SDL_EVENT_MOUSE_BUTTON_UP;
        dispatch(event);
        EXPECT_FALSE(hostOwnsPointer(back));

        // The action raises front, but this same click still hits back's
        // exposed area. The automatic raise must not undo the action.
        ASSERT_TRUE(registry.bring_panel_to_front("test.input_float_front"));
        draw(115, true);
        draw(160);
        EXPECT_EQ(back.getContext()->GetHoverElement(), nullptr);
        EXPECT_NE(front.getContext()->GetHoverElement(), nullptr);

        // A later click on the exposed panel still raises it normally.
        draw(115, true);
        draw(160);
        EXPECT_EQ(front.getContext()->GetHoverElement(), nullptr);
        EXPECT_NE(back.getContext()->GetHoverElement(), nullptr);
    }

    class PointerCancellationDispatchTest : public WindowInputDispatchTest {
    protected:
        struct Listener : Rml::EventListener {
            int starts = 0, moves = 0, ends = 0, drops = 0, clicks = 0, cancelled_ends = 0;
            std::function<void(Rml::Event&)> callback;
            void ProcessEvent(Rml::Event& event) override {
                const auto& type = event.GetType();
                starts += type == "dragstart";
                moves += type == "drag";
                ends += type == "dragend";
                cancelled_ends += type == "dragend" && event.GetParameter("cancelled", false);
                drops += type == "dragdrop";
                clicks += type == "click";
                if (callback)
                    callback(event);
            }
        } listener_;
        Rml::ObserverPtr<Rml::Element> handle_{nullptr};
        float delivered_x_ = 0;
        bool delivered_down_ = false;

        void SetUp() override {
            WindowInputDispatchTest::SetUp();
            auto* handle = document_->AppendChild(document_->CreateElement("div"));
            handle_ = handle->GetObserverPtr();
            for (const auto& [name, value] : std::initializer_list<std::pair<const char*, const char*>>{
                     {"position", "absolute"},
                     {"left", "220px"},
                     {"top", "100px"},
                     {"width", "50px"},
                     {"height", "50px"},
                     {"drag", "drag-drop"}})
                handle->SetProperty(name, value);
            for (const auto* type : {"dragstart", "drag", "dragend", "click"})
                handle->AddEventListener(type, &listener_);
            document_->AddEventListener("dragdrop", &listener_, true);
            context_->Update();
            registerPointer();
        }
        void TearDown() override {
            if (handle_) {
                handle_->GetOwnerDocument()->RemoveEventListener("dragdrop", &listener_, true);
                for (const auto* type : {"dragstart", "drag", "dragend", "click"})
                    handle_->RemoveEventListener(type, &listener_);
            }
            WindowInputDispatchTest::TearDown();
        }
        void registerPointer() {
            manager().routeInput(context_, {}, [&](const gui::PanelInputState& input) {
                delivered_x_ = input.mouse_x;
                delivered_down_ = input.mouse_down[0];
                context_->ProcessMouseMove(input.mouse_x, input.mouse_y, 0);
                for (const auto& button : input.mouse_button_events) {
                    if (button.down)
                        context_->ProcessMouseButtonDown(button.button, 0);
                    else
                        context_->ProcessMouseButtonUp(button.button, 0);
                } }, false, [](float x, float) { return x >= 280; });
        }
        void pointer(Uint32 type, float x = 240, float y = 115) {
            SDL_Event event{};
            event.type = type;
            if (type == SDL_EVENT_MOUSE_MOTION) {
                event.motion.x = x;
                event.motion.y = y;
            } else {
                event.button.button = SDL_BUTTON_LEFT;
                event.button.x = x;
                event.button.y = y;
            }
            dispatch(event);
        }
        void drainLifecycle() {
            SDL_Event event{};
            event.type = SDL_EVENT_WINDOW_FOCUS_GAINED;
            dispatch(event);
        }
        void startDrag() {
            pointer(SDL_EVENT_MOUSE_BUTTON_DOWN);
            pointer(SDL_EVENT_MOUSE_MOTION, 250, 130);
            ASSERT_EQ(listener_.starts, 1);
        }
        void expectCancelled() {
            EXPECT_EQ(listener_.ends, 1);
            EXPECT_EQ(listener_.cancelled_ends, 1);
            EXPECT_EQ(listener_.drops, 0);
            EXPECT_EQ(listener_.clicks, 0);
        }
        void expectNoDragAfterReopen() {
            registerPointer();
            EXPECT_FALSE(delivered_down_);
            const int moves = listener_.moves;
            pointer(SDL_EVENT_MOUSE_MOTION, 310, 210);
            EXPECT_LT(delivered_x_, 0);
            EXPECT_FALSE(delivered_down_);
            pointer(SDL_EVENT_MOUSE_MOTION, 250, 140);
            EXPECT_FALSE(delivered_down_);
            EXPECT_EQ(listener_.moves, moves);
            expectCancelled();
        }
        void releaseAndReopen() {
            pointer(SDL_EVENT_MOUSE_BUTTON_UP, 300, 200);
            expectNoDragAfterReopen();
        }
    };

    TEST_F(PointerCancellationDispatchTest, DeactivationCancelsBeforeReleaseAndReopen) {
        startDrag();
        manager().deactivateInput(context_);
        drainLifecycle();
        expectCancelled();
        releaseAndReopen();
    }

    TEST_F(PointerCancellationDispatchTest, FocusLossCancelsBeforeReleaseAndRefocus) {
        startDrag();
        SDL_Event event{};
        event.type = SDL_EVENT_WINDOW_FOCUS_LOST;
        dispatch(event);
        expectCancelled();
        event.type = SDL_EVENT_WINDOW_FOCUS_GAINED;
        dispatch(event);
        // The physical release happened outside the application and was lost.
        expectNoDragAfterReopen();
    }

    TEST_F(PointerCancellationDispatchTest, HidingOwningDocumentCancelsDrag) {
        startDrag();
        document_->Hide();
        drainLifecycle();
        expectCancelled();
        document_->Show();
        context_->Update();
        releaseAndReopen();
    }

    TEST_F(PointerCancellationDispatchTest, UnloadingOwningDocumentEndsDragBeforeRemoval) {
        startDrag();
        revert_.clear();
        document_->Close();
        drainLifecycle();
        expectCancelled();
        context_->Update();
        releaseAndReopen();
    }

    TEST_F(PointerCancellationDispatchTest, UnloadingSecondaryPressDocumentEndsPrimaryDragOnce) {
        startDrag();
        auto* other = context_->LoadDocumentFromMemory(
            "<rml><head><style>body { position:absolute; left:0px; top:180px; width:100px; height:100px; }"
            "</style></head><body/></rml>");
        ASSERT_NE(other, nullptr);
        other->Show();
        context_->Update();
        ASSERT_EQ(context_->GetElementAtPoint({40, 200})->GetOwnerDocument(), other);
        SDL_Event event{};
        event.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
        event.button.button = SDL_BUTTON_RIGHT;
        event.button.x = 40;
        event.button.y = 200;
        dispatch(event);
        other->Close();
        drainLifecycle();
        expectCancelled();
        context_->Update();
        event.type = SDL_EVENT_MOUSE_BUTTON_UP;
        dispatch(event);
        releaseAndReopen();
    }

    TEST_F(PointerCancellationDispatchTest, DestroyingContextRetiresGestureBeforeRemoval) {
        startDrag();
        revert_.clear();
        manager().destroyContext("dispatch-field");
        drainLifecycle();
        EXPECT_EQ(listener_.ends, 0);
        EXPECT_EQ(listener_.drops, 0);
        pointer(SDL_EVENT_MOUSE_BUTTON_UP, 300, 200);
        EXPECT_FALSE(handle_);
    }

    TEST_F(PointerCancellationDispatchTest, HidingAnotherDocumentKeepsAcceptedDrag) {
        auto* other = context_->LoadDocumentFromMemory("<rml><body/></rml>");
        other->Show();
        startDrag();
        other->Hide();
        EXPECT_EQ(listener_.ends, 0);
        pointer(SDL_EVENT_MOUSE_BUTTON_UP, 300, 200);
        EXPECT_EQ(listener_.ends, 1);
    }

    TEST_F(PointerCancellationDispatchTest, HideDuringDragStartCancelsAfterRmlReturns) {
        listener_.callback = [&](Rml::Event& event) {
            if (event.GetType() == "dragstart")
                document_->Hide();
        };
        startDrag();
        expectCancelled();
        listener_.callback = {};
    }

    TEST_F(PointerCancellationDispatchTest, CancelCallbackCanDestroyItsContext) {
        listener_.callback = [&](Rml::Event& event) {
            if (event.GetType() == "dragend") {
                revert_.clear();
                manager().destroyContext("dispatch-field");
                EXPECT_NE(Rml::GetContext("dispatch-field"), nullptr);
            }
        };
        startDrag();
        SDL_Event event{};
        event.type = SDL_EVENT_WINDOW_FOCUS_LOST;
        dispatch(event);
        EXPECT_EQ(manager().getContext("dispatch-field"), nullptr);
        EXPECT_FALSE(handle_);
        expectCancelled();
    }

    TEST_F(PointerCancellationDispatchTest, DestroyDuringDragStartWaitsForRmlCaller) {
        listener_.callback = [&](Rml::Event& event) {
            if (event.GetType() == "dragstart") {
                revert_.clear();
                manager().destroyContext("dispatch-field");
                EXPECT_NE(Rml::GetContext("dispatch-field"), nullptr);
            }
        };
        startDrag();
        EXPECT_EQ(manager().getContext("dispatch-field"), nullptr);
        EXPECT_FALSE(handle_);
        EXPECT_EQ(listener_.ends, 0);
        EXPECT_EQ(listener_.drops, 0);
    }

    TEST_F(PointerCancellationDispatchTest, EarlierRootListenerNeverReceivesCancelledDrop) {
        auto* root = context_->GetRootElement();
        root->AddEventListener("dragdrop", &listener_, true);
        startDrag();
        SDL_Event event{};
        event.type = SDL_EVENT_WINDOW_FOCUS_LOST;
        dispatch(event);
        expectCancelled();
        root->RemoveEventListener("dragdrop", &listener_, true);
    }

    TEST_F(PointerCancellationDispatchTest, MouseoutRestoringHoverCannotClickOnCancel) {
        bool restored = false;
        listener_.callback = [&](Rml::Event& event) {
            if (event.GetType() == "mouseout" && !restored) {
                restored = true;
                context_->ProcessMouseMove(240, 115, 0);
            }
        };
        auto* root = context_->GetRootElement();
        pointer(SDL_EVENT_MOUSE_BUTTON_DOWN);
        root->AddEventListener("mouseout", &listener_, true);
        SDL_Event event{};
        event.type = SDL_EVENT_WINDOW_FOCUS_LOST;
        dispatch(event);
        EXPECT_TRUE(restored);
        pointer(SDL_EVENT_MOUSE_BUTTON_UP);
        EXPECT_EQ(listener_.clicks, 0);
        EXPECT_EQ(listener_.drops, 0);
        root->RemoveEventListener("mouseout", &listener_, true);
        listener_.callback = {};
    }

    TEST_F(PointerCancellationDispatchTest, HidingPayloadSourceCannotReleaseIntoViewport) {
        uint64_t token = 0;
        listener_.callback = [&](Rml::Event& event) {
            if (event.GetType() == "dragstart") {
                token = manager().beginDragPayload("project", "drag-project", "Project");
            } else if (event.GetType() == "dragend")
                manager().endDragPayload(token);
        };
        startDrag();
        document_->Hide();
        drainLifecycle();
        EXPECT_NE(token, 0);
        EXPECT_FALSE(manager().dragPayload());
        EXPECT_FALSE(manager().takeReleasedDragPayload());
        expectCancelled();
        listener_.callback = {};
    }

    TEST_F(PointerCancellationDispatchTest, DeactivatingPayloadSourceCannotReleaseIntoViewport) {
        uint64_t token = 0;
        listener_.callback = [&](Rml::Event& event) {
            if (event.GetType() == "dragstart") {
                token = manager().beginDragPayload("project", "drag-project", "Project");
            } else if (event.GetType() == "dragend")
                manager().endDragPayload(token);
        };
        startDrag();
        manager().deactivateInput(context_);
        drainLifecycle();
        EXPECT_NE(token, 0);
        EXPECT_FALSE(manager().dragPayload());
        EXPECT_FALSE(manager().takeReleasedDragPayload());
        expectCancelled();
        listener_.callback = {};
    }

    TEST_F(PointerCancellationDispatchTest, HideBeforePayloadCreationRejectsPayload) {
        listener_.callback = [&](Rml::Event& event) {
            if (event.GetType() == "dragstart") {
                document_->Hide();
                EXPECT_EQ(manager().beginDragPayload("project", "drag-project", "Project"), 0);
            }
        };
        startDrag();
        expectCancelled();
        EXPECT_FALSE(manager().dragPayload());
        listener_.callback = {};
    }

    TEST_F(PointerCancellationDispatchTest, HideDuringReleaseDragStartRejectsPayload) {
        uint64_t token = 0;
        listener_.callback = [&](Rml::Event& event) {
            if (event.GetType() == "dragstart") {
                document_->Hide();
                token = manager().beginDragPayload("project", "drag-project", "Project");
                EXPECT_EQ(token, 0);
            } else if (event.GetType() == "dragend")
                EXPECT_FALSE(manager().endDragPayload(token));
        };
        pointer(SDL_EVENT_MOUSE_BUTTON_DOWN);
        // The release position starts the drag before the button-up is delivered.
        pointer(SDL_EVENT_MOUSE_BUTTON_UP, 250, 130);
        EXPECT_EQ(listener_.starts, 1);
        EXPECT_EQ(listener_.ends, 1);
        EXPECT_FALSE(manager().dragPayload());
        EXPECT_FALSE(manager().takeReleasedDragPayload());
        listener_.callback = {};
    }

    TEST_F(PointerCancellationDispatchTest, ReleaseDragStartWithoutHideReleasesPayload) {
        uint64_t token = 0;
        listener_.callback = [&](Rml::Event& event) {
            if (event.GetType() == "dragstart")
                token = manager().beginDragPayload("project", "drag-project", "Project");
            else if (event.GetType() == "dragend")
                EXPECT_TRUE(manager().endDragPayload(token));
        };
        pointer(SDL_EVENT_MOUSE_BUTTON_DOWN);
        pointer(SDL_EVENT_MOUSE_BUTTON_UP, 250, 130);
        EXPECT_EQ(listener_.starts, 1);
        EXPECT_EQ(listener_.ends, 1);
        EXPECT_NE(token, 0);
        auto released = manager().takeReleasedDragPayload();
        ASSERT_TRUE(released);
        EXPECT_EQ(released->token, token);
        listener_.callback = {};
    }

    TEST_F(PointerCancellationDispatchTest, CancelCallbackCanCloseDocument) {
        listener_.callback = [&](Rml::Event& event) {
            if (event.GetType() == "dragend") {
                revert_.clear();
                document_->Close();
            }
        };
        startDrag();
        manager().deactivateInput(context_);
        drainLifecycle();
        expectCancelled();
        context_->Update();
        EXPECT_FALSE(handle_);
        listener_.callback = {};
    }

    TEST_F(PointerCancellationDispatchTest, ReopenedPanelSuppressesCancelledPressUntilRelease) {
        startDrag();
        document_->Hide();
        drainLifecycle();
        document_->Show();
        context_->Update();
        gui::PanelInputState held;
        held.mouse_down[0] = true;
        manager().routeInput(context_, held, [&](const gui::PanelInputState& input) {
            EXPECT_FALSE(input.mouse_down[0]);
            EXPECT_TRUE(input.mouse_button_events.empty());
        });
        pointer(SDL_EVENT_MOUSE_BUTTON_UP);
        expectCancelled();
    }

    TEST_F(PointerCancellationDispatchTest, RetiredCancellationCannotAffectReplacementContext) {
        startDrag();
        document_->Hide();
        revert_.clear();
        manager().destroyContext("dispatch-field");
        auto* replacement = manager().createContext("dispatch-field", 400, 300);
        ASSERT_NE(replacement, nullptr);
        auto* document = replacement->LoadDocumentFromMemory("<rml><body>replacement</body></rml>");
        document->Show();
        drainLifecycle();
        EXPECT_EQ(manager().getContext("dispatch-field"), replacement);
        EXPECT_TRUE(document->IsVisible());
        EXPECT_EQ(listener_.ends, 0);
        EXPECT_FALSE(handle_);
    }

    TEST_F(PointerCancellationDispatchTest, UnrelatedDeactivationPreservesNormalPayloadRelease) {
        uint64_t token = 0;
        listener_.callback = [&](Rml::Event& event) {
            if (event.GetType() == "dragstart")
                token = manager().beginDragPayload("project", "drag-project", "Project");
            else if (event.GetType() == "dragend")
                manager().endDragPayload(token);
        };
        startDrag();
        auto* other = manager().createContext("other-payload-context", 400, 300);
        manager().activateInput(other, [](const gui::PanelInputState&) {}, false);
        manager().deactivateInput(other);
        drainLifecycle();
        ASSERT_TRUE(manager().dragPayload());
        EXPECT_EQ(manager().dragPayload()->token, token);
        pointer(SDL_EVENT_MOUSE_BUTTON_UP, 300, 200);
        auto released = manager().takeReleasedDragPayload();
        ASSERT_TRUE(released);
        EXPECT_EQ(released->token, token);
        EXPECT_EQ(listener_.ends, 1);
        EXPECT_EQ(listener_.cancelled_ends, 0);
        listener_.callback = {};
    }
} // namespace lfs::vis

namespace lfs::vis {
    class ScenePanelRefreshTest : public WindowInputDispatchTest {
    protected:
        bool keepSceneHandlers() const override { return true; }

        void SetUp() override {
            WindowInputDispatchTest::SetUp();
            viewer_->getTrainerManager()->setScene(
                &viewer_->getSceneManager()->getScene());
        }

        core::NodeId addCamera(core::Scene& scene, const std::string& name,
                               const core::NodeId parent, const std::filesystem::path& image_path,
                               const int uid) {
            return scene.addCamera(name, parent, std::make_shared<core::Camera>(core::Tensor::eye(3, core::Device::CPU), core::Tensor::zeros({3}, core::Device::CPU), 100.f, 110.f, 32.f, 24.f, core::Tensor{}, core::Tensor{}, core::CameraModelType::PINHOLE, name, image_path, std::filesystem::path{}, 64, 48, uid));
        }

        Rml::ElementDocument* openCameraMenu(gui::NativeScenePanel& panel,
                                             gui::PanelDrawContext& ctx, const core::NodeId id) {
            menu().request({}, 0, 0);
            ctx.scene_generation = python::get_scene_generation();
            ++ctx.frame_serial;
            panel.preload(ctx);
            panel.renderDirect({.mode = gui::PanelDirectRenderMode::Preload, .width = 400, .height = 600}, ctx);
            auto* const context = manager().getContext("scene_panel_native");
            if (!context) {
                ADD_FAILURE() << "Missing Scene panel";
                return nullptr;
            }
            auto* const document = context->GetDocument(0);
            if (!document) {
                ADD_FAILURE() << "Missing Scene panel document";
                return nullptr;
            }
            document->Show();
            auto* const tree = dynamic_cast<gui::SceneGraphElement*>(document->GetElementById("tree-container"));
            if (!tree) {
                ADD_FAILURE() << "Missing Scene tree";
                return nullptr;
            }
            tree->SetProperty("height", "500px");
            context->SetDimensions({400, 600});
            context->Update();
            static_cast<void>(tree->syncFromScene(ctx));
            context->Update();
            auto* const row = document->QuerySelector("[data-node-id='" + std::to_string(id) + "']");
            if (!row) {
                ADD_FAILURE() << "Missing Scene row " << id << " height=" << tree->GetClientHeight();
                return nullptr;
            }
            row->DispatchEvent("mousedown", {{"button", Rml::Variant(1)},
                                             {"mouse_x", Rml::Variant(10.f)},
                                             {"mouse_y", Rml::Variant(10.f)}});
            auto* const menu_context = manager().getContext("global_context_menu");
            if (!menu_context || !menu_context->GetDocument(0)) {
                ADD_FAILURE() << "Missing context menu";
                return nullptr;
            }
            return menu_context->GetDocument(0);
        }

        void checkMutation(const bool cached, const bool add_group, const bool from_menu = false,
                           const bool point_cloud = false) {
            auto& scene_manager = *viewer_->getSceneManager();
            auto& scene = scene_manager.getScene();
            const auto original = point_cloud
                                      ? scene.addPointCloud("Original", std::make_shared<core::PointCloud>(
                                                                            core::Tensor::zeros({2, 3}, core::Device::CPU),
                                                                            core::Tensor::ones({2, 3}, core::Device::CPU)))
                                      : scene.addGroup("Original");
            gui::NativeScenePanel panel(&manager());
            gui::PanelDrawContext ctx;
            ctx.scene = &scene;
            ctx.scene_generation = python::get_scene_generation();
            ctx.frame_serial = 1;
            panel.preload(ctx);
            auto* context = manager().getContext("scene_panel_native");
            ASSERT_NE(context, nullptr);
            auto* tree = dynamic_cast<gui::SceneGraphElement*>(
                context->GetDocument(0)->GetElementById("tree-container"));
            ASSERT_NE(tree, nullptr);
            ASSERT_EQ(tree->nodeCount(), 1u);
            auto& ledger = viewer_->getRenderingManager()->frameDemandLedger();
            const auto consume = [&] {
                static_cast<void>(app_store().store().drain_dirty_into_frame());
                return ledger.plan(FrameClock::now());
            };
            static_cast<void>(consume());

            // The frame context was captured before the action mutated the scene.
            if (from_menu) {
                const auto action = add_group ? std::string("scene_panel:add_group_root")
                                              : "scene_panel:duplicate:" + std::to_string(original);
                menu().request({{"Create node", action}}, 0, 0);
                auto* menu_context = manager().getContext("global_context_menu");
                ASSERT_NE(menu_context, nullptr);
                auto* item = menu_context->GetDocument(0)->QuerySelector("[data-ctx-action]");
                ASSERT_NE(item, nullptr);
                item->DispatchEvent("click", {});
            } else {
                if (add_group)
                    scene_manager.addGroupNode("Added");
                else
                    ASSERT_FALSE(scene_manager.duplicateNodeTree(original).empty());
                EXPECT_TRUE(consume().present);
            }
            gui::PanelInputState input;
            input.mouse_clicked[0] = from_menu;
            gui::PanelDirectRenderRequest request;
            request.input = cached ? nullptr : &input;
            request.mode = cached ? gui::PanelDirectRenderMode::Cached : gui::PanelDirectRenderMode::Preload;
            request.width = 400;
            request.height = 300;
            panel.renderDirect(request, ctx);
            EXPECT_EQ(tree->nodeCount(), 2u);
            if (from_menu)
                EXPECT_TRUE(consume().present);

            // A fresh idle frame must neither retain stale rows nor request more frames.
            ctx.scene_generation = python::get_scene_generation();
            ++ctx.frame_serial;
            request.mode = gui::PanelDirectRenderMode::Cached;
            request.input = nullptr;
            panel.renderDirect(request, ctx);
            EXPECT_EQ(tree->nodeCount(), 2u);
            EXPECT_TRUE(consume().empty());
            EXPECT_FALSE(ledger.nextDeadline(FrameClock::now()).has_value());
        }
    };

    TEST_F(ScenePanelRefreshTest, KeyframeTrashDeletesTimelineEntryAndSupportsUndoRedo) {
        auto& scene = viewer_->getSceneManager()->getScene();
        auto& sequencer = gui_->sequencer();
        std::array<sequencer::KeyframeId, 3> ids;
        for (size_t i = 0; i < ids.size(); ++i) {
            sequencer::Keyframe keyframe;
            keyframe.time = static_cast<float>(i);
            ids[i] = sequencer.addKeyframe(keyframe);
        }
        core::events::state::KeyframeListChanged{.count = ids.size()}.emit();
        gui::NativeScenePanel panel(&manager());
        gui::PanelDrawContext ctx;
        ctx.scene = &scene;
        panel.preload(ctx);
        panel.renderDirect({.mode = gui::PanelDirectRenderMode::Preload, .width = 400, .height = 600}, ctx);
        auto* context = manager().getContext("scene_panel_native");
        ASSERT_NE(context, nullptr);
        auto* document = context->GetDocument(0);
        auto* tree = dynamic_cast<gui::SceneGraphElement*>(document->GetElementById("tree-container"));
        ASSERT_NE(tree, nullptr);
        document->Show();
        tree->SetProperty("height", "500px");
        context->SetDimensions({400, 600});
        context->Update();
        const auto* group = scene.getNode("Keyframes");
        ASSERT_NE(group, nullptr);
        auto* group_trash = document->QuerySelector(".trash-icon[data-node-id='" + std::to_string(group->id) + "']");
        ASSERT_NE(group_trash, nullptr);
        EXPECT_EQ(group_trash->GetProperty<Rml::Style::Display>("display"), Rml::Style::Display::None);
        auto& history = op::undoHistory();
        for (const size_t index : {1u, 0u, 2u}) {
            history.clear();
            ctx.scene_generation = python::get_scene_generation();
            ++ctx.frame_serial;
            static_cast<void>(tree->syncFromScene(ctx));
            context->Update();
            const auto* node = scene.getNode(std::format("Keyframe {}", index + 1));
            ASSERT_NE(node, nullptr);
            if (index == 0) {
                auto* menu_document = openCameraMenu(panel, ctx, node->id);
                ASSERT_NE(menu_document, nullptr);
                EXPECT_NE(menu_document->QuerySelector("[data-ctx-action='scene_panel:delete:" + std::to_string(node->id) + "']"), nullptr);
                menu().request({}, 0, 0);
            }
            auto* icon = document->QuerySelector(".trash-icon[data-node-id='" + std::to_string(node->id) + "']");
            ASSERT_NE(icon, nullptr);
            EXPECT_EQ(icon->GetProperty<Rml::Style::Display>("display"), Rml::Style::Display::Inline);
            icon->DispatchEvent("click", {});
            EXPECT_EQ(sequencer.timeline().getKeyframeById(ids[index]), nullptr);
            EXPECT_EQ(sequencer.timeline().realKeyframeCount(), 2u);
            EXPECT_EQ(scene.getNodes().size(), 3u); // Group and two remaining keyframes.
            ASSERT_EQ(history.undoCount(), 1u);
            ASSERT_TRUE(history.undo().success);
            EXPECT_NE(sequencer.timeline().getKeyframeById(ids[index]), nullptr);
            EXPECT_EQ(scene.getNodes().size(), 4u);
            ASSERT_TRUE(history.redo().success);
            EXPECT_EQ(sequencer.timeline().getKeyframeById(ids[index]), nullptr);
            ASSERT_TRUE(history.undo().success);
        }
        history.clear();
    }

    TEST_F(ScenePanelRefreshTest, KeyframeContextDeleteRespectsLocksAndPreservesOtherSelection) {
        auto& scene = viewer_->getSceneManager()->getScene();
        auto& sequencer = gui_->sequencer();
        std::array<sequencer::KeyframeId, 3> ids;
        for (size_t i = 0; i < ids.size(); ++i) {
            sequencer::Keyframe keyframe;
            keyframe.time = static_cast<float>(i);
            ids[i] = sequencer.addKeyframe(keyframe);
        }
        core::events::state::KeyframeListChanged{.count = ids.size()}.emit();
        gui::NativeScenePanel panel(&manager());
        gui::PanelDrawContext ctx;
        ctx.scene = &scene;
        auto& history = op::undoHistory();
        for (const size_t index : {0u, 1u, 2u}) {
            for (const auto [locked_at_open, locked] : {std::pair{true, true}, {false, true}, {false, false}}) {
                SCOPED_TRACE(std::format("index={} locked_at_open={} locked_at_click={}", index, locked_at_open, locked));
                history.clear();
                const auto name = std::format("Keyframe {}", index + 1);
                scene.setNodeLocked(name, locked_at_open);
                const auto* node = scene.getNode(name);
                ASSERT_NE(node, nullptr);
                auto* menu_document = openCameraMenu(panel, ctx, node->id);
                ASSERT_NE(menu_document, nullptr);
                auto* remove = menu_document->QuerySelector("[data-ctx-action^='scene_panel:delete']");
                ASSERT_NE(remove, nullptr);
                EXPECT_EQ(remove->HasAttribute("disabled"), locked_at_open);
                const auto other = ids[(index + 1) % ids.size()];
                ASSERT_TRUE(sequencer.selectKeyframeById(other));
                // Validate the live lock even when it changes after opening the menu.
                scene.setNodeLocked(name, locked);
                remove->DispatchEvent("click", {});
                panel.preload(ctx);
                EXPECT_EQ(sequencer.selectedKeyframeId(), other);
                if (locked) {
                    ASSERT_EQ(sequencer.timeline().realKeyframeCount(), ids.size());
                    EXPECT_NE(sequencer.timeline().getKeyframeById(ids[index]), nullptr);
                    EXPECT_EQ(history.undoCount(), 0u);
                    continue;
                }
                EXPECT_EQ(sequencer.timeline().realKeyframeCount(), 2u);
                for (size_t i = 0; i < ids.size(); ++i)
                    EXPECT_EQ(sequencer.timeline().getKeyframeById(ids[i]) == nullptr, i == index);
                ASSERT_EQ(history.undoCount(), 1u);
                ASSERT_TRUE(history.undo().success);
                for (const auto id : ids)
                    EXPECT_NE(sequencer.timeline().getKeyframeById(id), nullptr);
                ASSERT_TRUE(history.redo().success);
                for (size_t i = 0; i < ids.size(); ++i)
                    EXPECT_EQ(sequencer.timeline().getKeyframeById(ids[i]) == nullptr, i == index);
                ASSERT_TRUE(history.undo().success);
            }
        }
        history.clear();
    }

    TEST_F(ScenePanelRefreshTest, SelectionBarDeletesKeyframesAsOneUndoableOperation) {
        auto& scene_manager = *viewer_->getSceneManager();
        auto& scene = scene_manager.getScene();
        auto& sequencer = gui_->sequencer();
        std::array<sequencer::KeyframeId, 3> ids;
        for (size_t i = 0; i < ids.size(); ++i) {
            sequencer::Keyframe keyframe;
            keyframe.time = static_cast<float>(i);
            ids[i] = sequencer.addKeyframe(keyframe);
        }
        core::events::state::KeyframeListChanged{.count = ids.size()}.emit();
        const auto other = scene.addGroup("Other");
        gui::NativeScenePanel panel(&manager());
        gui::PanelDrawContext ctx;
        ctx.scene = &scene;
        panel.preload(ctx);
        auto* context = manager().getContext("scene_panel_native");
        ASSERT_NE(context, nullptr);
        auto* document = context->GetDocument(0);
        document->Show();
        auto* tree = dynamic_cast<gui::SceneGraphElement*>(document->GetElementById("tree-container"));
        ASSERT_NE(tree, nullptr);
        tree->SetProperty("height", "500px");
        auto* remove = document->GetElementById("selection-delete");
        ASSERT_NE(remove, nullptr);
        auto refresh = [&] {
            ctx.scene_generation = python::get_scene_generation();
            ++ctx.frame_serial;
            panel.preload(ctx);
            panel.renderDirect({.mode = gui::PanelDirectRenderMode::Preload, .width = 400, .height = 600}, ctx);
            context->Update();
        };
        auto& history = op::undoHistory();
        for (const auto& indices : {std::vector<size_t>{0}, {0, 2}, {0, 1, 2}}) {
            history.clear();
            std::vector<core::NodeId> selected;
            for (const auto index : indices)
                selected.push_back(scene.getNode(std::format("Keyframe {}", index + 1))->id);
            scene_manager.selectNodesById(selected);
            refresh();
            EXPECT_FALSE(remove->IsClassSet("disabled"));
            remove->DispatchEvent("click", {});
            EXPECT_EQ(sequencer.timeline().realKeyframeCount(), ids.size() - indices.size());
            for (size_t i = 0; i < ids.size(); ++i)
                EXPECT_EQ(sequencer.timeline().getKeyframeById(ids[i]) == nullptr,
                          std::ranges::find(indices, i) != indices.end());
            EXPECT_NE(scene.getNodeById(other), nullptr);
            refresh();
            EXPECT_TRUE(scene_manager.getSelectedNodeIds().empty());
            ASSERT_EQ(history.undoCount(), 1u);
            ASSERT_TRUE(history.undo().success);
            for (const auto id : ids)
                EXPECT_NE(sequencer.timeline().getKeyframeById(id), nullptr);
            ASSERT_TRUE(history.redo().success);
            EXPECT_EQ(sequencer.timeline().realKeyframeCount(), ids.size() - indices.size());
            for (size_t i = 0; i < ids.size(); ++i)
                EXPECT_EQ(sequencer.timeline().getKeyframeById(ids[i]) == nullptr,
                          std::ranges::find(indices, i) != indices.end());
            ASSERT_TRUE(history.undo().success);
        }
        history.clear();
        scene_manager.selectNode(scene.getNode("Keyframe 1")->id);
        refresh();
        tree->Blur();
        EXPECT_FALSE(tree->IsPseudoClassSet("focus"));
        ASSERT_TRUE(panel.requestDeleteSelectionIfAvailable());
        EXPECT_EQ(sequencer.timeline().getKeyframeById(ids[0]), nullptr);
        ASSERT_EQ(history.undoCount(), 1u);
        ASSERT_TRUE(history.undo().success);
        history.clear();
        const auto first = scene.getNode("Keyframe 1")->id;
        const auto group = scene.getNode("Keyframes")->id;
        for (const auto& selected : {std::vector<core::NodeId>{first, other}, {group}, {first}}) {
            scene.setNodeLocked("Keyframe 1", selected.size() == 1 && selected.front() == first);
            scene_manager.selectNodesById(selected);
            refresh();
            EXPECT_TRUE(remove->IsClassSet("disabled"));
            remove->DispatchEvent("click", {});
            EXPECT_EQ(sequencer.timeline().realKeyframeCount(), ids.size());
            EXPECT_NE(scene.getNodeById(other), nullptr);
            EXPECT_EQ(history.undoCount(), 0u);
        }
    }

    TEST_F(ScenePanelRefreshTest, UnchangedPanelStaysIdle) {
        auto& scene = viewer_->getSceneManager()->getScene();
        scene.addGroup("Existing");
        gui::NativeScenePanel panel(&manager());
        gui::PanelDrawContext ctx;
        ctx.scene = &scene;
        ctx.scene_generation = python::get_scene_generation();
        panel.preload(ctx);
        auto& ledger = viewer_->getRenderingManager()->frameDemandLedger();
        static_cast<void>(app_store().store().drain_dirty_into_frame());
        static_cast<void>(ledger.plan(FrameClock::now()));
        const auto start = std::chrono::steady_clock::now();
        constexpr int repeats = 10000;
        for (int i = 0; i < repeats; ++i) {
            panel.renderDirect({.mode = gui::PanelDirectRenderMode::Cached,
                                .width = 400,
                                .height = 300},
                               ctx);
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        RecordProperty("idle_update_ns", std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count() / repeats);
        EXPECT_TRUE(ledger.plan(FrameClock::now()).empty());
        EXPECT_FALSE(ledger.nextDeadline(FrameClock::now()).has_value());
        const auto sync_start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i)
            panel.preload(ctx);
        const auto sync_elapsed = std::chrono::steady_clock::now() - sync_start;
        RecordProperty("live_sync_ns", std::chrono::duration_cast<std::chrono::nanoseconds>(sync_elapsed).count() / repeats);
        EXPECT_TRUE(ledger.plan(FrameClock::now()).empty());
    }

    TEST_F(ScenePanelRefreshTest, CameraMenusOnlyOfferActionsWithTargets) {
        auto& scene_manager = *viewer_->getSceneManager();
        auto& scene = scene_manager.getScene();
        const auto empty = scene.addCameraGroup("Empty", core::NULL_NODE, 99);
        const auto empty_nested = scene.addCameraGroup("Empty nested", core::NULL_NODE, 0);
        scene.addGroup("Not a camera", empty_nested);
        const auto full = scene.addCameraGroup("Full", core::NULL_NODE, 0);
        const auto no_image = addCamera(scene, "No image", core::NULL_NODE, {}, 41);
        const auto with_image = addCamera(scene, "With image", core::NULL_NODE, "image.png", 42);
        const auto child = addCamera(scene, "Child", full, {}, 43);
        gui::NativeScenePanel panel(&manager());
        gui::PanelDrawContext ctx;
        ctx.scene = &scene;
        const auto open_menu = [&](const core::NodeId id) {
            if (auto* const document = openCameraMenu(panel, ctx, id))
                return document->GetInnerRML();
            return std::string{};
        };
        auto html = open_menu(no_image);
        EXPECT_EQ(html.find("scene_panel:go_to_image:"), std::string::npos);
        EXPECT_NE(html.find("scene_panel:go_to_camera:"), std::string::npos);
        html = open_menu(with_image);
        EXPECT_NE(html.find("scene_panel:go_to_image:42"), std::string::npos);
        EXPECT_NE(html.find("scene_panel:go_to_camera:42"), std::string::npos);
        for (const auto id : {empty, empty_nested}) {
            html = open_menu(id);
            EXPECT_EQ(html.find("scene_panel:enable_group_train:"), std::string::npos);
            EXPECT_EQ(html.find("scene_panel:disable_group_train:"), std::string::npos);
            EXPECT_EQ(html.find("scene_panel:camera_selection:blurry:"), std::string::npos);
            EXPECT_EQ(html.find("scene_panel:duplicate:"), std::string::npos);
        }
        html = open_menu(full);
        EXPECT_NE(html.find("scene_panel:enable_group_train:"), std::string::npos);
        EXPECT_NE(html.find("scene_panel:disable_group_train:"), std::string::npos);
        EXPECT_NE(html.find("scene_panel:camera_selection:blurry:" + std::to_string(full)), std::string::npos);
        EXPECT_EQ(html.find("scene_panel:enable_all_selected_train"), std::string::npos);
        EXPECT_EQ(html.find("scene_panel:disable_all_selected_train"), std::string::npos);
        EXPECT_EQ(html.find("scene_panel:duplicate:"), std::string::npos);

        scene_manager.selectNodesById({empty, empty_nested});
        html = open_menu(empty);
        EXPECT_EQ(html.find("scene_panel:enable_all_selected_train"), std::string::npos);
        EXPECT_EQ(html.find("scene_panel:disable_all_selected_train"), std::string::npos);
        scene_manager.selectNodesById({empty, with_image});
        html = open_menu(empty);
        EXPECT_NE(html.find("scene_panel:enable_all_selected_train"), std::string::npos);
        EXPECT_NE(html.find("scene_panel:disable_all_selected_train"), std::string::npos);
        EXPECT_TRUE(scene.getNodeById(child)->training_enabled);
    }

    TEST_F(ScenePanelRefreshTest, CamerasParentMenuScopesActionsToOrderedChildGroups) {
        auto& scene = viewer_->getSceneManager()->getScene();
        const auto cameras = scene.addGroup("Cameras");
        const auto training = scene.addCameraGroup("Training", cameras, 1);
        const auto validation = scene.addCameraGroup("Validation", cameras, 1);
        addCamera(scene, "Train", training, {}, 101);
        addCamera(scene, "Validate", validation, {}, 102);
        gui::NativeScenePanel panel(&manager());
        gui::PanelDrawContext ctx;
        ctx.scene = &scene;

        auto* document = openCameraMenu(panel, ctx, cameras);
        ASSERT_NE(document, nullptr);
        const auto html = document->GetInnerRML();
        const auto training_action = html.find(
            "scene_panel:enable_group_train:" + std::to_string(training));
        const auto validation_action = html.find(
            "scene_panel:enable_group_train:" + std::to_string(validation));
        ASSERT_NE(training_action, std::string::npos);
        ASSERT_NE(validation_action, std::string::npos);
        EXPECT_LT(training_action, validation_action);
        EXPECT_NE(html.find("scene_panel:camera_selection:every_n:" +
                            std::to_string(training)),
                  std::string::npos);
        EXPECT_NE(html.find("scene_panel:camera_selection:every_n:" +
                            std::to_string(validation)),
                  std::string::npos);
        EXPECT_NE(html.find("scene_panel:add_group:" + std::to_string(cameras)),
                  std::string::npos);
        EXPECT_NE(html.find("scene_panel:ungroup:" + std::to_string(cameras)),
                  std::string::npos);

        const auto temporal_dataset = scene.addDataset("Temporal");
        const auto temporal_group = scene.addCameraGroup(
            "Temporal observations", temporal_dataset, 1);
        auto temporal_camera = addCamera(scene, "Frame", temporal_group, {}, 103);
        scene.getNodeById(temporal_camera)->camera->set_capture_seconds(1.0);
        scene.setCameraTrainingEnabled(temporal_camera, false);
        document = openCameraMenu(panel, ctx, temporal_group);
        ASSERT_NE(document, nullptr);
        auto* remove = document->QuerySelector(
            "[data-ctx-action='scene_panel:remove_disabled_cameras:" +
            std::to_string(temporal_group) + "']");
        ASSERT_NE(remove, nullptr);
        EXPECT_TRUE(remove->HasAttribute("disabled"));
    }

    TEST_F(ScenePanelRefreshTest, CameraGroupMenuPreservesChildSelectionAndTrainingTargets) {
        auto& scene_manager = *viewer_->getSceneManager();
        auto& scene = scene_manager.getScene();
        const auto group = scene.addCameraGroup("Cameras", core::NULL_NODE, 0);
        const auto first = addCamera(scene, "First", group, {}, 61);
        const auto second = addCamera(scene, "Second", group, {}, 62);
        const auto untouched = addCamera(scene, "Untouched", group, {}, 63);
        const auto other_group = scene.addCameraGroup("Other cameras", core::NULL_NODE, 0);
        const auto other_camera = addCamera(scene, "Other", other_group, {}, 64);
        gui::NativeScenePanel panel(&manager());
        gui::PanelDrawContext ctx;
        ctx.scene = &scene;

        scene_manager.clearSelection();
        auto* group_menu = openCameraMenu(panel, ctx, group);
        ASSERT_NE(group_menu, nullptr);
        EXPECT_EQ(scene_manager.getSelectedNodeIds(), std::vector<core::NodeId>{group});
        EXPECT_EQ(group_menu->GetInnerRML().find("scene_panel:disable_all_selected_train"), std::string::npos);
        EXPECT_NE(group_menu->GetInnerRML().find("scene_panel:disable_group_train:" + std::to_string(group)), std::string::npos);
        EXPECT_TRUE(scene.getNodeById(first)->training_enabled);
        EXPECT_TRUE(scene.getNodeById(second)->training_enabled);
        EXPECT_TRUE(scene.getNodeById(untouched)->training_enabled);

        for (const auto& selection : {std::vector<core::NodeId>{first},
                                      std::vector<core::NodeId>{first, second}}) {
            scene_manager.selectNodesById(selection);
            const auto selected_before = scene_manager.getSelectedNodeIds();
            auto* document = openCameraMenu(panel, ctx, group);
            ASSERT_NE(document, nullptr);
            EXPECT_EQ(scene_manager.getSelectedNodeIds(), selected_before);
            EXPECT_NE(document->GetInnerRML().find("scene_panel:disable_group_train:" + std::to_string(group)), std::string::npos);
            for (const bool enabled : {false, true}) {
                const auto action = enabled ? "enable_all_selected_train" : "disable_all_selected_train";
                auto* item = document->QuerySelector("[data-ctx-action='scene_panel:" + std::string(action) + "']");
                ASSERT_NE(item, nullptr);
                item->DispatchEvent("click", {});
                panel.preload(ctx);
                EXPECT_EQ(scene.getNodeById(first)->training_enabled, enabled);
                EXPECT_EQ(scene.getNodeById(second)->training_enabled, selection.size() == 1 || enabled);
                EXPECT_TRUE(scene.getNodeById(untouched)->training_enabled);
                EXPECT_TRUE(scene.getNodeById(other_camera)->training_enabled);
                EXPECT_EQ(scene_manager.getSelectedNodeIds(), selected_before);
                document = openCameraMenu(panel, ctx, group);
                ASSERT_NE(document, nullptr);
            }

            auto* hierarchy = document->QuerySelector("[data-ctx-action='scene_panel:select_hierarchy']");
            ASSERT_NE(hierarchy, nullptr);
            hierarchy->DispatchEvent("click", {});
            panel.preload(ctx);
            const auto selected = scene_manager.getSelectedNodeIds();
            EXPECT_EQ(std::set<core::NodeId>(selected.begin(), selected.end()),
                      (std::set<core::NodeId>{group, first, second, untouched}));
        }

        // A different group's menu must retain normal right-click selection semantics.
        auto* document = openCameraMenu(panel, ctx, other_group);
        ASSERT_NE(document, nullptr);
        EXPECT_EQ(scene_manager.getSelectedNodeIds(), std::vector<core::NodeId>{other_group});
        EXPECT_EQ(document->GetInnerRML().find("scene_panel:disable_all_selected_train"), std::string::npos);
        EXPECT_TRUE(scene.getNodeById(first)->training_enabled);
        EXPECT_TRUE(scene.getNodeById(second)->training_enabled);

        scene_manager.selectNodesById({first, other_camera});
        document = openCameraMenu(panel, ctx, group);
        ASSERT_NE(document, nullptr);
        EXPECT_EQ(scene_manager.getSelectedNodeIds(), std::vector<core::NodeId>{group});
        EXPECT_EQ(document->GetInnerRML().find("scene_panel:disable_all_selected_train"), std::string::npos);

        // Group-wide actions remain available and operate independently of tree selection.
        scene_manager.selectNodesById({first, second});
        for (const bool enabled : {false, true}) {
            document = openCameraMenu(panel, ctx, group);
            ASSERT_NE(document, nullptr);
            const auto action = enabled ? "enable_group_train:" : "disable_group_train:";
            auto* item = document->QuerySelector("[data-ctx-action='scene_panel:" + std::string(action) + std::to_string(group) + "']");
            ASSERT_NE(item, nullptr);
            item->DispatchEvent("click", {});
            panel.preload(ctx);
            auto& tasks = viewer_->getGuiManager()->asyncTasks();
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            auto status = tasks.cameraSelectionStatus();
            ASSERT_TRUE(status.has_value());
            while (status->running() && std::chrono::steady_clock::now() < deadline) {
                tasks.pollCameraSelectionCompletion();
                std::this_thread::yield();
                status = tasks.cameraSelectionStatus();
                ASSERT_TRUE(status.has_value());
            }
            ASSERT_EQ(status->status, JobStatus::Completed) << status->error;
            EXPECT_EQ(scene.getNodeById(first)->training_enabled, enabled);
            EXPECT_EQ(scene.getNodeById(second)->training_enabled, enabled);
            EXPECT_EQ(scene.getNodeById(untouched)->training_enabled, enabled);
            EXPECT_TRUE(scene.getNodeById(other_camera)->training_enabled);
            const auto selected = scene_manager.getSelectedNodeIds();
            EXPECT_EQ(std::set<core::NodeId>(selected.begin(), selected.end()), (std::set<core::NodeId>{first, second}));
        }
    }

    TEST_F(ScenePanelRefreshTest, BlurryCameraSelectionOnlySelectsEnabledImagesAndCommitsOnSuccess) {
        lfs::test::licht::TemporaryDirectory temp("blurry-cameras");
        std::filesystem::create_directories(temp.path / "sharp");
        std::filesystem::create_directories(temp.path / "blurred");
        const auto sharp_path = temp.path / "sharp" / "image.png";
        const auto blurred_path = temp.path / "blurred" / "image.png";
        std::vector<uint8_t> pixels(64 * 48 * 3, 128);
        ASSERT_TRUE(core::save_png(blurred_path, pixels.data(), 64, 48, 3, 8, 1));
        for (int y = 0; y < 48; ++y)
            for (int x = 0; x < 64; ++x)
                for (int channel = 0; channel < 3; ++channel)
                    pixels[(y * 64 + x) * 3 + channel] = (x / 4 + y / 4) % 2 ? 255 : 0;
        ASSERT_TRUE(core::save_png(sharp_path, pixels.data(), 64, 48, 3, 8, 1));
        const auto sharp_score = io::computeSharpnessScore(pixels.data(), 64, 48, io::SharpnessAlgorithm::COMBINED);
        ASSERT_GT(sharp_score, 10.0);
        auto& manager = *viewer_->getSceneManager();
        auto& scene = manager.getScene();
        const auto group = scene.addCameraGroup("Cameras", core::NULL_NODE, 0);
        const auto sharp = addCamera(scene, "Sharp", group, sharp_path, 71);
        const auto blurred = addCamera(scene, "Blurred", group, blurred_path, 72);
        const auto disabled = addCamera(scene, "Disabled", group, temp.path / "missing.png", 73);
        const auto other = addCamera(scene, "Other", core::NULL_NODE, {}, 74);
        const auto unavailable = addCamera(scene, "Unavailable image", group, {}, 76);
        scene.getNodeById(unavailable)->camera->set_has_image(false);
        scene.setCameraTrainingEnabled(disabled, false);
        auto* const parameters = viewer_->getParameterManager();
        ASSERT_NE(parameters, nullptr);
        ASSERT_TRUE(parameters->ensureLoaded());
        lfs::core::param::TrainingParameters defaults;
        defaults.optimization =
            lfs::core::param::OptimizationParameters::mrnf_defaults();
        parameters->setSessionDefaults(defaults);
        auto* const trainer_manager = viewer_->getTrainerManager();
        trainer_manager->setTrainer(
            std::make_unique<lfs::training::Trainer>(scene));
        const auto schedule_before_blurry =
            parameters->copyActiveParams().to_json();
        const auto marker_before_blurry =
            trainer_manager->autoScheduleGeneration();
        auto& tasks = viewer_->getGuiManager()->asyncTasks();
        const auto start = [&](double threshold) {
            return tasks.startCameraSelection({.operation = gui::AsyncTaskManager::CameraSelectionOperation::Blurry,
                                               .sharpness_threshold = threshold,
                                               .camera_group_id = group});
        };
        const auto finish = [&] {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            auto state = tasks.cameraSelectionStatus();
            while (state && state->running() && std::chrono::steady_clock::now() < deadline) {
                tasks.pollCameraSelectionCompletion();
                std::this_thread::yield();
                state = tasks.cameraSelectionStatus();
            }
            return state;
        };
        manager.selectNodesById({other});
        const auto generation = scene.renderGeneration();
        ASSERT_TRUE(start(sharp_score));
        EXPECT_FALSE(tasks.activeCameraSelectionMutatesTrainingMask());
        scene.syncTrainingModelTopology(42);
        const auto refined_generation = scene.renderGeneration();
        ASSERT_NE(refined_generation, generation);
        auto state = finish();
        ASSERT_TRUE(state);
        ASSERT_EQ(state->status, JobStatus::Completed) << state->error;
        EXPECT_EQ(manager.getSelectedNodeIds(), (std::vector<core::NodeId>{blurred}));
        EXPECT_EQ(scene.renderGeneration(), refined_generation);
        EXPECT_TRUE(scene.getNodeById(sharp)->training_enabled);
        EXPECT_TRUE(scene.getNodeById(blurred)->training_enabled);
        EXPECT_FALSE(scene.getNodeById(disabled)->training_enabled);
        EXPECT_TRUE(scene.getNodeById(other)->training_enabled);
        EXPECT_TRUE(scene.getNodeById(unavailable)->training_enabled);
        EXPECT_EQ(parameters->copyActiveParams().to_json(),
                  schedule_before_blurry);
        EXPECT_EQ(trainer_manager->autoScheduleGeneration(),
                  marker_before_blurry);

        ASSERT_TRUE(start(0.0));
        state = finish();
        ASSERT_TRUE(state);
        ASSERT_EQ(state->status, JobStatus::Completed) << state->error;
        EXPECT_TRUE(manager.getSelectedNodeIds().empty());
        manager.selectNodesById({sharp});
        scene.setCameraTrainingEnabled(disabled, true);
        ASSERT_TRUE(start(10.0));
        state = finish();
        ASSERT_TRUE(state);
        ASSERT_EQ(state->status, JobStatus::Completed) << state->error;
        EXPECT_FALSE(state->stage.empty());
        EXPECT_EQ(manager.getSelectedNodeIds(), (std::vector<core::NodeId>{blurred}));
        scene.setCameraTrainingEnabled(disabled, false);

        manager.selectNodesById({sharp});
        scene.setCameraTrainingEnabled(sharp, false);
        scene.setCameraTrainingEnabled(blurred, false);
        scene.setCameraTrainingEnabled(unavailable, false);
        ASSERT_TRUE(start(10.0));
        state = finish();
        ASSERT_TRUE(state);
        ASSERT_EQ(state->status, JobStatus::Completed) << state->error;
        EXPECT_TRUE(state->stage.empty());
        EXPECT_EQ(manager.getSelectedNodeIds(), (std::vector<core::NodeId>{sharp}));
        scene.setCameraTrainingEnabled(sharp, true);
        scene.setCameraTrainingEnabled(blurred, true);
        scene.setCameraTrainingEnabled(unavailable, true);

        ASSERT_TRUE(start(10.0));
        tasks.cancelCameraSelection();
        state = finish();
        ASSERT_TRUE(state);
        EXPECT_EQ(state->status, JobStatus::Canceled);
        EXPECT_EQ(manager.getSelectedNodeIds(), (std::vector<core::NodeId>{sharp}));
        ASSERT_TRUE(start(10.0));
        scene.setCameraTrainingEnabled(blurred, false);
        state = finish();
        ASSERT_TRUE(state);
        EXPECT_EQ(state->status, JobStatus::Failed);
        EXPECT_EQ(manager.getSelectedNodeIds(), (std::vector<core::NodeId>{sharp}));
        scene.setCameraTrainingEnabled(blurred, true);

        auto& blurred_camera = *scene.getNodeById(blurred)->camera;
        ASSERT_TRUE(start(10.0));
        blurred_camera.set_has_image(false);
        state = finish();
        ASSERT_TRUE(state);
        EXPECT_EQ(state->status, JobStatus::Failed);
        EXPECT_EQ(manager.getSelectedNodeIds(), (std::vector<core::NodeId>{sharp}));
        blurred_camera.set_has_image(true);

        ASSERT_TRUE(start(10.0));
        blurred_camera.rebase_asset_paths(temp.path, temp.path / "relocated");
        ASSERT_NE(blurred_camera.image_path(), blurred_path);
        state = finish();
        ASSERT_TRUE(state);
        EXPECT_EQ(state->status, JobStatus::Failed);
        EXPECT_EQ(manager.getSelectedNodeIds(), (std::vector<core::NodeId>{sharp}));
        blurred_camera.rebase_asset_paths(temp.path / "relocated", temp.path);

        ASSERT_TRUE(start(10.0));
        addCamera(scene, "New camera", group, sharp_path, 75);
        state = finish();
        ASSERT_TRUE(state);
        EXPECT_EQ(state->status, JobStatus::Failed);
        EXPECT_EQ(manager.getSelectedNodeIds(), (std::vector<core::NodeId>{sharp}));
        EXPECT_FALSE(start(-1.0));
        EXPECT_FALSE(start(101.0));
        EXPECT_FALSE(start(std::numeric_limits<double>::quiet_NaN()));

#ifdef _WIN32
        // Deny payload reads while leaving the path and its metadata untouched.
        {
            const auto native_path = core::native_fs::native_path(blurred_path);
            const HANDLE handle = CreateFileW(native_path.c_str(), GENERIC_READ, FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            ASSERT_NE(handle, INVALID_HANDLE_VALUE);
            const std::unique_ptr<void, decltype(&CloseHandle)> held(handle, &CloseHandle);
            EXPECT_THROW(static_cast<void>(core::load_image(blurred_path)), std::runtime_error);
            ASSERT_TRUE(start(10.0));
            state = finish();
            ASSERT_TRUE(state);
            ASSERT_EQ(state->status, JobStatus::Completed) << state->error;
            EXPECT_EQ(manager.getSelectedNodeIds(), (std::vector<core::NodeId>{blurred}));
        }
#endif

        // A replacement with a preserved timestamp must still invalidate a different file size.
        const auto old_write_time = std::filesystem::last_write_time(blurred_path);
        const auto old_size = std::filesystem::file_size(blurred_path);
        ASSERT_TRUE(core::save_png(blurred_path, pixels.data(), 64, 48, 3, 8, 1));
        ASSERT_NE(std::filesystem::file_size(blurred_path), old_size);
        std::filesystem::last_write_time(blurred_path, old_write_time);
        ASSERT_TRUE(start(10.0));
        state = finish();
        ASSERT_TRUE(state);
        ASSERT_EQ(state->status, JobStatus::Completed) << state->error;
        EXPECT_TRUE(manager.getSelectedNodeIds().empty());
    }

    TEST_F(ScenePanelRefreshTest, EveryNUsesImageCandidatesAndIgnoresUnrelatedRenderChanges) {
        auto& scene = viewer_->getSceneManager()->getScene();
        const auto group = scene.addCameraGroup("Training", core::NULL_NODE, 6);
        std::vector<core::NodeId> cameras;
        for (int index = 0; index < 6; ++index)
            cameras.push_back(addCamera(scene, std::format("Camera {}", index),
                                        group, {}, 110 + index));
        scene.getNodeById(cameras[1])->camera->set_has_image(false);
        scene.getNodeById(cameras[4])->camera->set_has_image(false);
        viewer_->getTrainerManager()->setTrainer(
            std::make_unique<lfs::training::Trainer>(scene));
        auto& tasks = viewer_->getGuiManager()->asyncTasks();

        const auto started = tasks.startCameraSelection({
            .operation = gui::AsyncTaskManager::CameraSelectionOperation::EveryN,
            .every_n = 2,
            .camera_group_id = group,
        });
        ASSERT_TRUE(started) << started.error().user_message();
        EXPECT_TRUE(tasks.activeCameraSelectionMutatesTrainingMask());
        EXPECT_FALSE(viewer_->getTrainerManager()
                         ->getResourceBlockedReason(TrainingAction::Start)
                         .empty());
        EXPECT_TRUE(viewer_->getTrainerManager()
                        ->getResourceBlockedReason(TrainingAction::Resume)
                        .empty());
        EXPECT_EQ(app_store().camera_selection_state.get().handle, started->id);
        scene.syncTrainingModelTopology(17);

        const auto pending_deadline = std::chrono::steady_clock::now() +
                                      std::chrono::seconds(5);
        auto pending = tasks.cameraSelectionStatus();
        while (pending && pending->status != JobStatus::CompletionPending &&
               std::chrono::steady_clock::now() < pending_deadline) {
            std::this_thread::yield();
            pending = tasks.cameraSelectionStatus();
        }
        ASSERT_TRUE(pending);
        ASSERT_EQ(pending->status, JobStatus::CompletionPending);
        EXPECT_FALSE(viewer_->getTrainerManager()
                         ->getResourceBlockedReason(TrainingAction::Start)
                         .empty());
        EXPECT_TRUE(viewer_->getTrainerManager()
                        ->getResourceBlockedReason(TrainingAction::Resume)
                        .empty());

        const auto finish = [&] {
            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::seconds(5);
            auto state = tasks.cameraSelectionStatus();
            while (state && state->running() &&
                   std::chrono::steady_clock::now() < deadline) {
                tasks.pollCameraSelectionCompletion();
                std::this_thread::yield();
                state = tasks.cameraSelectionStatus();
            }
            return state;
        };
        auto state = finish();
        ASSERT_TRUE(state);
        ASSERT_EQ(state->status, JobStatus::Completed) << state->error;
        const auto skipped_images =
            LOCF("scene.camera_selection_images_skipped", 2);
        EXPECT_EQ(state->stage, skipped_images);
        EXPECT_TRUE(viewer_->getTrainerManager()
                        ->getResourceBlockedReason(TrainingAction::Start)
                        .empty());
        EXPECT_TRUE(scene.getNodeById(cameras[0])->training_enabled);
        EXPECT_FALSE(scene.getNodeById(cameras[1])->training_enabled);
        EXPECT_FALSE(scene.getNodeById(cameras[2])->training_enabled);
        EXPECT_TRUE(scene.getNodeById(cameras[3])->training_enabled);
        EXPECT_FALSE(scene.getNodeById(cameras[4])->training_enabled);
        EXPECT_FALSE(scene.getNodeById(cameras[5])->training_enabled);

        const auto unchanged = tasks.startCameraSelection({
            .operation = gui::AsyncTaskManager::CameraSelectionOperation::EveryN,
            .every_n = 2,
            .camera_group_id = group,
        });
        ASSERT_TRUE(unchanged);
        state = finish();
        ASSERT_TRUE(state);
        ASSERT_EQ(state->status, JobStatus::Completed) << state->error;
        EXPECT_EQ(state->stage,
                  std::format("{} {}", skipped_images,
                              LOC("scene.camera_selection_no_change")));

        const auto random_all = tasks.startCameraSelection({
            .operation = gui::AsyncTaskManager::CameraSelectionOperation::Random,
            .percentage = 100.0F,
            .camera_group_id = group,
        });
        ASSERT_TRUE(random_all);
        state = finish();
        ASSERT_TRUE(state);
        ASSERT_EQ(state->status, JobStatus::Completed) << state->error;
        EXPECT_TRUE(scene.getNodeById(cameras[0])->training_enabled);
        EXPECT_FALSE(scene.getNodeById(cameras[1])->training_enabled);
        EXPECT_TRUE(scene.getNodeById(cameras[2])->training_enabled);
        EXPECT_TRUE(scene.getNodeById(cameras[3])->training_enabled);
        EXPECT_FALSE(scene.getNodeById(cameras[4])->training_enabled);
        EXPECT_TRUE(scene.getNodeById(cameras[5])->training_enabled);

        for (const int invalid : {0, -1, 1'000'001}) {
            const auto rejected = tasks.startCameraSelection({
                .operation = gui::AsyncTaskManager::CameraSelectionOperation::EveryN,
                .every_n = invalid,
                .camera_group_id = group,
            });
            ASSERT_FALSE(rejected);
            EXPECT_EQ(rejected.error().code(), lfs::ErrorCode::InvalidArgument);
        }

        const auto blurry = tasks.startCameraSelection({
            .operation = gui::AsyncTaskManager::CameraSelectionOperation::Blurry,
            .sharpness_threshold = 10.0,
            .camera_group_id = group,
        });
        ASSERT_TRUE(blurry);
        EXPECT_TRUE(viewer_->getTrainerManager()
                        ->getResourceBlockedReason(TrainingAction::Start)
                        .empty());
        EXPECT_TRUE(viewer_->getTrainerManager()
                        ->getResourceBlockedReason(TrainingAction::Resume)
                        .empty());
        tasks.cancelCameraSelection();
        state = finish();
        ASSERT_TRUE(state);
        EXPECT_FALSE(state->running());

        const auto disable_all = tasks.startCameraSelection({
            .operation = gui::AsyncTaskManager::CameraSelectionOperation::DisableAll,
            .camera_group_id = group,
        });
        ASSERT_TRUE(disable_all);
        state = finish();
        ASSERT_TRUE(state);
        ASSERT_EQ(state->status, JobStatus::Completed) << state->error;
        EXPECT_FALSE(viewer_->getTrainerManager()->startTraining());
        EXPECT_EQ(viewer_->getTrainerManager()->getLastError(),
                  LOC("training.no_usable_cameras"));
    }

    TEST_F(ScenePanelRefreshTest, SceneChangedReconcilesScheduleWithoutPythonPanel) {
        auto& scene = viewer_->getSceneManager()->getScene();
        auto* const parameters = viewer_->getParameterManager();
        ASSERT_NE(parameters, nullptr);
        ASSERT_TRUE(parameters->ensureLoaded());
        lfs::core::param::TrainingParameters defaults;
        defaults.optimization =
            lfs::core::param::OptimizationParameters::mrnf_defaults();
        parameters->setSessionDefaults(defaults);
        const auto group = scene.addCameraGroup("Training", core::NULL_NODE, 310);
        std::vector<core::Scene::CameraTrainingFlag> reduced;
        reduced.reserve(310);
        for (int index = 0; index < 310; ++index) {
            const auto camera = addCamera(
                scene, std::format("Camera {}", index), group, {}, 500 + index);
            reduced.push_back({.camera_id = camera, .enabled = index < 300});
        }

        viewer_->getTrainerManager()->setTrainer(
            std::make_unique<lfs::training::Trainer>(scene));
        EXPECT_EQ(parameters->copyActiveParams().iterations, 16'300u);

        const auto changed = scene.setCameraTrainingFlags(reduced);
        ASSERT_TRUE(changed);
        ASSERT_TRUE(*changed);
        EXPECT_EQ(parameters->copyActiveParams().iterations, 16'000u);
        const auto start_snapshot = viewer_->getTrainerManager()->pendingTrainingParams(
            viewer_->getTrainerManager()->getTrainer()->getParams());
        EXPECT_EQ(start_snapshot.optimization.iterations, 16'000u);
        EXPECT_EQ(scene.getActiveTrainingViewCount(false), 300u);
    }

    TEST_F(ScenePanelRefreshTest, CameraTrainingMaskUndoRedoReconcilesSchedule) {
        auto& scene_manager = *viewer_->getSceneManager();
        auto& scene = scene_manager.getScene();
        auto* const parameters = viewer_->getParameterManager();
        ASSERT_NE(parameters, nullptr);
        ASSERT_TRUE(parameters->ensureLoaded());
        lfs::core::param::TrainingParameters defaults;
        defaults.optimization =
            lfs::core::param::OptimizationParameters::mrnf_defaults();
        parameters->setSessionDefaults(defaults);

        const auto group = scene.addCameraGroup("Training", core::NULL_NODE, 600);
        std::vector<core::NodeId> cameras;
        std::unordered_set<core::NodeId> first_half;
        cameras.reserve(600);
        for (int index = 0; index < 600; ++index) {
            const auto camera = addCamera(
                scene, std::format("Camera {}", index), group, {}, 900 + index);
            cameras.push_back(camera);
            if (index < 300)
                first_half.insert(camera);
        }

        viewer_->getTrainerManager()->setTrainer(
            std::make_unique<lfs::training::Trainer>(scene));
        ASSERT_EQ(parameters->copyActiveParams().iterations, 24'300u);
        op::undoHistory().clear();
        const auto selected =
            scene_manager.setCameraGroupTrainingSelectionWithHistory(group, first_half);
        ASSERT_TRUE(selected) << selected.error().user_message();
        ASSERT_EQ(*selected,
                  SceneManager::CameraTrainingCommitOutcome::Changed);
        EXPECT_EQ(scene.getActiveTrainingViewCount(false), 300u);
        EXPECT_EQ(parameters->copyActiveParams().iterations, 16'000u);
        const auto start_snapshot = viewer_->getTrainerManager()->pendingTrainingParams(
            viewer_->getTrainerManager()->getTrainer()->getParams());
        EXPECT_EQ(start_snapshot.optimization.iterations, 16'000u);

        ASSERT_TRUE(op::undoHistory().undo().success);
        EXPECT_EQ(scene.getActiveTrainingViewCount(false), 600u);
        EXPECT_EQ(parameters->copyActiveParams().iterations, 24'300u);
        EXPECT_TRUE(scene.getNodeById(cameras.front())->training_enabled);
        EXPECT_TRUE(scene.getNodeById(cameras.back())->training_enabled);

        ASSERT_TRUE(op::undoHistory().redo().success);
        EXPECT_EQ(scene.getActiveTrainingViewCount(false), 300u);
        EXPECT_EQ(parameters->copyActiveParams().iterations, 16'000u);
        EXPECT_TRUE(scene.getNodeById(cameras.front())->training_enabled);
        EXPECT_FALSE(scene.getNodeById(cameras.back())->training_enabled);
    }

    TEST_F(ScenePanelRefreshTest, SingleToggleFailureKeepsMaskUntilLaterChangeRepairsSchedule) {
        auto& scene_manager = *viewer_->getSceneManager();
        auto& scene = scene_manager.getScene();
        auto* const parameters = viewer_->getParameterManager();
        ASSERT_NE(parameters, nullptr);
        ASSERT_TRUE(parameters->ensureLoaded());
        lfs::core::param::TrainingParameters defaults;
        defaults.optimization =
            lfs::core::param::OptimizationParameters::mrnf_defaults();
        parameters->setSessionDefaults(defaults);

        const auto group = scene.addCameraGroup("Training", core::NULL_NODE, 600);
        std::vector<core::NodeId> cameras;
        cameras.reserve(600);
        for (int index = 0; index < 600; ++index) {
            cameras.push_back(scene.addCamera(
                std::format("Camera {}", index), group,
                std::make_shared<core::Camera>(
                    core::Tensor::eye(3, core::Device::CPU),
                    core::Tensor::zeros({3}, core::Device::CPU), 100.f, 110.f,
                    32.f, 24.f, core::Tensor{}, core::Tensor{},
                    core::CameraModelType::PINHOLE, std::format("Camera {}", index),
                    std::filesystem::path{}, std::filesystem::path{}, 64, 48,
                    1'600 + index),
                index < 300));
        }

        auto* const trainer_manager = viewer_->getTrainerManager();
        trainer_manager->setTrainer(
            std::make_unique<lfs::training::Trainer>(scene));
        ASSERT_EQ(parameters->copyActiveParams().iterations, 16'000u);
        parameters->modifyActiveParams([](auto& params) {
            params.iterations =
                static_cast<size_t>(std::numeric_limits<int>::max());
        });

        const auto first =
            scene_manager.setCameraTrainingEnabledWithHistory(cameras[300], true);
        ASSERT_TRUE(first) << first.error().user_message();
        EXPECT_TRUE(scene.getNodeById(cameras[300])->training_enabled);
        const auto unresolved = trainer_manager->autoScheduleUnresolvedError();
        ASSERT_FALSE(unresolved.empty());
        EXPECT_FALSE(trainer_manager->startTraining());
        EXPECT_EQ(trainer_manager->getLastError(), unresolved);

        parameters->modifyActiveParams(
            [](auto& params) { params.iterations = 30'000; });
        const auto second =
            scene_manager.setCameraTrainingEnabledWithHistory(cameras[301], true);
        ASSERT_TRUE(second) << second.error().user_message();
        EXPECT_TRUE(scene.getNodeById(cameras[301])->training_enabled);
        EXPECT_TRUE(trainer_manager->autoScheduleUnresolvedError().empty());
        EXPECT_EQ(parameters->copyActiveParams().iterations, 30'200u);
    }

    TEST_F(ScenePanelRefreshTest, TemporalStartRequiresTwoDistinctCaptureTimes) {
        auto& scene = viewer_->getSceneManager()->getScene();
        const auto dataset = scene.addDataset("Temporal");
        const auto group = scene.addCameraGroup("Training", dataset, 2);
        for (int index = 0; index < 2; ++index) {
            const auto camera = addCamera(
                scene, std::format("Observation {}", index), group, {}, 2'300 + index);
            scene.getNodeById(camera)->camera->set_capture_seconds(0.0);
        }

        auto trainer = std::make_unique<lfs::training::Trainer>(scene);
        auto temporal = trainer->getParams();
        temporal.temporal_training = true;
        temporal.apply_temporal_defaults();
        trainer->setParams(temporal);
        ASSERT_TRUE(trainer->getParams().temporal_training);
        auto* const trainer_manager = viewer_->getTrainerManager();
        trainer_manager->setTrainer(std::move(trainer));

        EXPECT_FALSE(trainer_manager->startTraining());
        EXPECT_EQ(trainer_manager->getLastError(),
                  LOC("training.temporal_two_capture_times"));
    }

    TEST_F(ScenePanelRefreshTest, LossyUndoRedoRestoresExactScheduleAndGuardsManualEdits) {
        auto& scene_manager = *viewer_->getSceneManager();
        auto& scene = scene_manager.getScene();
        auto* const parameters = viewer_->getParameterManager();
        ASSERT_NE(parameters, nullptr);
        ASSERT_TRUE(parameters->ensureLoaded());
        lfs::core::param::TrainingParameters defaults;
        defaults.optimization =
            lfs::core::param::OptimizationParameters::mrnf_defaults();
        ASSERT_EQ(defaults.optimization.refine_every, 163u);
        parameters->setSessionDefaults(defaults);

        const auto group = scene.addCameraGroup("Training", core::NULL_NODE, 602);
        std::vector<core::NodeId> cameras;
        std::unordered_set<core::NodeId> every_second;
        cameras.reserve(602);
        for (int index = 0; index < 602; ++index) {
            const auto camera = addCamera(
                scene, std::format("Camera {}", index), group, {}, 3'000 + index);
            cameras.push_back(camera);
            if (index % 2 == 0)
                every_second.insert(camera);
        }

        auto* const trainer_manager = viewer_->getTrainerManager();
        trainer_manager->setTrainer(std::make_unique<lfs::training::Trainer>(scene));
        ASSERT_EQ(parameters->copyActiveParams().iterations, 24'300u);
        ASSERT_EQ(parameters->copyActiveParams().refine_every, 145u);
        EXPECT_EQ(trainer_manager->getTotalIterations(), 24'300);
        op::undoHistory().clear();

        const auto applied =
            scene_manager.setCameraGroupTrainingSelectionWithHistory(group, every_second);
        ASSERT_TRUE(applied) << applied.error().user_message();
        ASSERT_EQ(scene.getActiveTrainingViewCount(false), 301u);
        EXPECT_EQ(parameters->copyActiveParams().iterations, 16'000u);
        EXPECT_EQ(parameters->copyActiveParams().refine_every, 125u);
        EXPECT_EQ(trainer_manager->getTotalIterations(), 16'000);

        // Unrelated non-schedule edits between apply and undo must survive exact schedule restore.
        parameters->modifyActiveParams([](auto& params) { params.lambda_dssim = 0.42f; });

        ASSERT_TRUE(op::undoHistory().undo().success);
        EXPECT_EQ(scene.getActiveTrainingViewCount(false), 602u);
        EXPECT_EQ(parameters->copyActiveParams().iterations, 24'300u);
        EXPECT_EQ(parameters->copyActiveParams().refine_every, 145u);
        EXPECT_FLOAT_EQ(parameters->copyActiveParams().lambda_dssim, 0.42f);
        EXPECT_EQ(trainer_manager->getTotalIterations(), 24'300);

        // Subsequent reconciliation must keep the exact restored schedule.
        const auto after_reconcile = trainer_manager->reconcileTrainingSchedule(false);
        EXPECT_EQ(after_reconcile.outcome, AutoSchedulePolicy::Outcome::Unchanged);
        EXPECT_EQ(parameters->copyActiveParams().refine_every, 145u);

        ASSERT_TRUE(op::undoHistory().redo().success);
        EXPECT_EQ(scene.getActiveTrainingViewCount(false), 301u);
        EXPECT_EQ(parameters->copyActiveParams().iterations, 16'000u);
        EXPECT_EQ(parameters->copyActiveParams().refine_every, 125u);

        // An independent manual schedule edit must not be overwritten by undo.
        parameters->modifyActiveParams([](auto& params) { params.refine_every = 200; });
        ASSERT_TRUE(trainer_manager->setAutoScheduleLocked(false).outcome ==
                    AutoSchedulePolicy::Outcome::Unchanged);
        // Leaving Auto moves the edit to the classic run length in proportion.
        ASSERT_EQ(parameters->copyActiveParams().iterations, 30'100u);
        ASSERT_EQ(parameters->copyActiveParams().refine_every, 376u);
        ASSERT_TRUE(op::undoHistory().undo().success);
        EXPECT_EQ(scene.getActiveTrainingViewCount(false), 602u);
        EXPECT_EQ(parameters->copyActiveParams().refine_every, 376u);
    }

    TEST_F(ScenePanelRefreshTest, IncrementalSceneMutationsThenEveryNReconcilesWithoutDrift) {
        auto& scene_manager = *viewer_->getSceneManager();
        auto& scene = scene_manager.getScene();
        auto* const parameters = viewer_->getParameterManager();
        ASSERT_NE(parameters, nullptr);
        ASSERT_TRUE(parameters->ensureLoaded());
        lfs::core::param::TrainingParameters defaults;
        defaults.optimization =
            lfs::core::param::OptimizationParameters::mrnf_defaults();
        parameters->setSessionDefaults(defaults);

        const auto group = scene.addCameraGroup("Training", core::NULL_NODE, 1200);
        std::vector<core::NodeId> cameras;
        cameras.reserve(1200);
        for (int index = 0; index < 1200; ++index) {
            cameras.push_back(addCamera(
                scene, std::format("Camera {}", index), group, {}, 4'000 + index));
        }

        auto* const trainer_manager = viewer_->getTrainerManager();
        trainer_manager->setTrainer(std::make_unique<lfs::training::Trainer>(scene));
        ASSERT_EQ(parameters->copyActiveParams().iterations, 36'800u);
        EXPECT_EQ(trainer_manager->getTotalIterations(), 36'800);

        for (int index = 1199; index >= 1000; --index) {
            const auto disabled =
                scene_manager.setCameraTrainingEnabledWithHistory(cameras[index], false);
            ASSERT_TRUE(disabled) << disabled.error().user_message();
            EXPECT_EQ(parameters->copyActiveParams().iterations,
                      lfs::core::param::automatic_mrnf_target_iterations(static_cast<size_t>(index)));
        }
        ASSERT_EQ(scene.getActiveTrainingViewCount(false), 1000u);
        ASSERT_EQ(parameters->copyActiveParams().iterations, 32'900u);

        // Now run Every 2 on the remaining 1000 enabled cameras via a batch selection.
        std::unordered_set<core::NodeId> half_of_thousand;
        for (int index = 0; index < 1000; index += 2)
            half_of_thousand.insert(cameras[index]);
        const auto selected =
            scene_manager.setCameraGroupTrainingSelectionWithHistory(group, half_of_thousand);
        ASSERT_TRUE(selected) << selected.error().user_message();
        EXPECT_EQ(scene.getActiveTrainingViewCount(false), 500u);
        EXPECT_EQ(parameters->copyActiveParams().iterations, 21'700u);
        EXPECT_EQ(trainer_manager->getTotalIterations(), 21'700);
    }

    TEST_F(ScenePanelRefreshTest, PublicStartPreflightRejectsEmptyTrainingSplitBeforeProjectPrep) {
        auto& scene_manager = *viewer_->getSceneManager();
        auto& scene = scene_manager.getScene();
        auto* const parameters = viewer_->getParameterManager();
        ASSERT_NE(parameters, nullptr);
        ASSERT_TRUE(parameters->ensureLoaded());

        lfs::core::param::TrainingParameters defaults;
        defaults.optimization =
            lfs::core::param::OptimizationParameters::mrnf_defaults();
        defaults.optimization.enable_eval = true;
        defaults.optimization.eval_all = false;
        parameters->setSessionDefaults(defaults);

        const auto cameras_root = scene.addGroup("Cameras");
        const auto train_group = scene.addCameraGroup("Training", cameras_root, 300);
        const auto val_group = scene.addCameraGroup("Validation", cameras_root, 300);
        for (int index = 0; index < 300; ++index) {
            const auto train_id = addCamera(
                scene, std::format("Train {}", index), train_group, {}, 6'000 + index);
            scene.getNodeById(train_id)->camera->set_split(core::CameraSplit::Train);
            const auto val_id = addCamera(
                scene, std::format("Val {}", index), val_group, {}, 6'500 + index);
            scene.getNodeById(val_id)->camera->set_split(core::CameraSplit::Eval);
        }

        auto trainer = std::make_unique<lfs::training::Trainer>(scene);
        trainer->setParams(defaults);
        auto* const trainer_manager = viewer_->getTrainerManager();
        trainer_manager->setTrainer(std::move(trainer));
        EXPECT_EQ(parameters->copyActiveParams().iterations, 24'300u);

        // Disable all Training cameras while leaving all 300 Validation cameras enabled.
        const auto disabled =
            scene_manager.setCameraGroupTrainingSelectionWithHistory(train_group, {});
        ASSERT_TRUE(disabled) << disabled.error().user_message();
        // Auto schedule continues counting the enabled Validation cameras.
        EXPECT_EQ(scene.getActiveTrainingViewCount(false), 300u);
        EXPECT_EQ(parameters->copyActiveParams().iterations, 16'000u);

        // Public Viewer::startTraining rejects synchronously before project preparation starts.
        const auto started = viewer_->startTraining();
        EXPECT_FALSE(started);
        EXPECT_FALSE(viewer_->isTrainingStartPending());
        EXPECT_EQ(trainer_manager->getState(), TrainingState::Ready);
        EXPECT_NE(started.error().find("no training images"), std::string::npos);
    }

    TEST_F(ScenePanelRefreshTest, UnlockingAutoClearsObsoleteErrorAndUnblocksStart) {
        auto& scene_manager = *viewer_->getSceneManager();
        auto& scene = scene_manager.getScene();
        auto* const parameters = viewer_->getParameterManager();
        ASSERT_NE(parameters, nullptr);
        ASSERT_TRUE(parameters->ensureLoaded());
        lfs::core::param::TrainingParameters defaults;
        defaults.optimization =
            lfs::core::param::OptimizationParameters::mrnf_defaults();
        parameters->setSessionDefaults(defaults);

        const auto group = scene.addCameraGroup("Training", core::NULL_NODE, 600);
        std::vector<core::NodeId> cameras;
        cameras.reserve(600);
        for (int index = 0; index < 600; ++index) {
            cameras.push_back(scene.addCamera(
                std::format("Camera {}", index), group,
                std::make_shared<core::Camera>(
                    core::Tensor::eye(3, core::Device::CPU),
                    core::Tensor::zeros({3}, core::Device::CPU), 100.f, 110.f,
                    32.f, 24.f, core::Tensor{}, core::Tensor{},
                    core::CameraModelType::PINHOLE, std::format("Camera {}", index),
                    std::filesystem::path{}, std::filesystem::path{}, 64, 48,
                    7'000 + index),
                index < 300));
        }

        auto* const trainer_manager = viewer_->getTrainerManager();
        trainer_manager->setTrainer(std::make_unique<lfs::training::Trainer>(scene));
        parameters->modifyActiveParams([](auto& params) {
            params.iterations = static_cast<size_t>(std::numeric_limits<int>::max());
        });

        const auto toggled = scene_manager.setCameraTrainingEnabledWithHistory(cameras[300], true);
        ASSERT_TRUE(toggled) << toggled.error().user_message();
        ASSERT_FALSE(trainer_manager->autoScheduleUnresolvedError().empty());
        EXPECT_FALSE(trainer_manager->preflightFreshStart());

        // Switching to Manual with a valid manual schedule clears the obsolete automatic error.
        ASSERT_FALSE(trainer_manager->setAutoScheduleLocked(false).failed());
        parameters->modifyActiveParams([](auto& params) { params.iterations = 25'000; });
        EXPECT_TRUE(trainer_manager->autoScheduleUnresolvedError().empty());
        const auto preflight = trainer_manager->preflightFreshStart();
        EXPECT_TRUE(preflight) << preflight.error().user_message();
    }

    TEST_F(ScenePanelRefreshTest, EnableAllRejectsInterveningFlagEditsAsStale) {
        auto& scene = viewer_->getSceneManager()->getScene();
        const auto group = scene.addCameraGroup("Training", core::NULL_NODE, 4);
        std::vector<core::NodeId> cameras;
        for (int index = 0; index < 4; ++index) {
            cameras.push_back(addCamera(
                scene, std::format("Camera {}", index), group, {}, 8'000 + index));
            scene.setCameraTrainingEnabled(cameras.back(), false);
        }

        auto& tasks = viewer_->getGuiManager()->asyncTasks();
        const auto started = tasks.startCameraSelection({
            .operation = gui::AsyncTaskManager::CameraSelectionOperation::EnableAll,
            .camera_group_id = group,
        });
        ASSERT_TRUE(started) << started.error().user_message();

        const auto pending_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        auto state = tasks.cameraSelectionStatus();
        while (state && state->status != JobStatus::CompletionPending &&
               std::chrono::steady_clock::now() < pending_deadline) {
            std::this_thread::yield();
            state = tasks.cameraSelectionStatus();
        }
        ASSERT_TRUE(state);
        ASSERT_EQ(state->status, JobStatus::CompletionPending);

        // Intervening flag edit before completion invalidates EnableAll as stale.
        scene.setCameraTrainingEnabled(cameras[0], true);
        tasks.pollCameraSelectionCompletion();
        state = tasks.cameraSelectionStatus();
        ASSERT_TRUE(state);
        EXPECT_EQ(state->status, JobStatus::Failed);
        EXPECT_EQ(state->error, LOC("scene.camera_selection_stale"));
        EXPECT_TRUE(scene.getNodeById(cameras[0])->training_enabled);
        EXPECT_FALSE(scene.getNodeById(cameras[1])->training_enabled);
    }

    TEST_F(ScenePanelRefreshTest, LegacyAutoScaleStepsRespectsNativePolicyLockAndOverride) {
        auto& scene = viewer_->getSceneManager()->getScene();
        auto* const parameters = viewer_->getParameterManager();
        ASSERT_NE(parameters, nullptr);
        ASSERT_TRUE(parameters->ensureLoaded());
        lfs::core::param::TrainingParameters defaults;
        defaults.optimization =
            lfs::core::param::OptimizationParameters::mrnf_defaults();
        parameters->setSessionDefaults(defaults);

        const auto group = scene.addCameraGroup("Training", core::NULL_NODE, 300);
        for (int index = 0; index < 300; ++index)
            addCamera(scene, std::format("Camera {}", index), group, {}, 8'500 + index);

        auto* const trainer_manager = viewer_->getTrainerManager();
        trainer_manager->setTrainer(std::make_unique<lfs::training::Trainer>(scene));
        ASSERT_EQ(parameters->copyActiveParams().iterations, 16'000u);

        // Unlocked Auto blocks legacy auto_scale_steps.
        ASSERT_FALSE(trainer_manager->setAutoScheduleLocked(false).failed());
        EXPECT_EQ(trainer_manager->applyLegacyAutoScaleSteps(600).outcome,
                  AutoSchedulePolicy::Outcome::Skipped);
        EXPECT_EQ(parameters->copyActiveParams().iterations, 30'000u);

        // Re-lock and set static manual override: legacy call without resume_manual skips.
        // Unlocking chose the linear schedule, and locking again keeps it.
        ASSERT_FALSE(trainer_manager->setAutoScheduleLocked(true).failed());
        EXPECT_EQ(parameters->copyActiveParams().training_schedule, "linear");
        trainer_manager->markAutoScheduleStaticManualOverride();
        EXPECT_EQ(trainer_manager->applyLegacyAutoScaleSteps(600, false).outcome,
                  AutoSchedulePolicy::Outcome::Skipped);
        EXPECT_EQ(parameters->copyActiveParams().iterations, 30'000u);

        // With resume_manual=true, legacy call clears static override and applies cleanly.
        EXPECT_EQ(trainer_manager->applyLegacyAutoScaleSteps(600, true).outcome,
                  AutoSchedulePolicy::Outcome::Applied);
        EXPECT_FALSE(trainer_manager->autoScheduleStaticManualOverride());
        EXPECT_EQ(parameters->copyActiveParams().iterations, 60'000u);

        // The fast schedule comes back only when it is chosen, for the views of the scene.
        parameters->setTrainingSchedule("fast");
        ASSERT_FALSE(trainer_manager->reconcileTrainingSchedule(false).failed());
        EXPECT_TRUE(parameters->copyActiveParams().fast_schedule);
        EXPECT_EQ(parameters->copyActiveParams().iterations, 16'000u);
    }

    TEST_F(ScenePanelRefreshTest, TemporalUndoDoesNotRestoreObsoleteScheduleWhenObservationBecomesUnavailable) {
        auto& scene_manager = *viewer_->getSceneManager();
        auto& scene = scene_manager.getScene();
        auto* const parameters = viewer_->getParameterManager();
        ASSERT_NE(parameters, nullptr);
        ASSERT_TRUE(parameters->ensureLoaded());

        lfs::core::param::TrainingParameters defaults;
        defaults.temporal_training = true;
        defaults.optimization =
            lfs::core::param::OptimizationParameters::mrnf_defaults();
        defaults.apply_temporal_defaults();
        ASSERT_TRUE(defaults.validate().empty()) << defaults.validate();
        parameters->setSessionDefaults(defaults);

        const auto group = scene.addCameraGroup("Training", core::NULL_NODE, 61);
        ASSERT_NE(group, core::NULL_NODE);
        std::vector<core::NodeId> cameras;
        cameras.reserve(61);
        for (int index = 0; index < 61; ++index) {
            const auto camera_id =
                addCamera(scene, std::format("Frame {:03d}", index), group, {}, 9'000 + index);
            ASSERT_NE(camera_id, core::NULL_NODE);
            auto* const node = scene.getNodeById(camera_id);
            ASSERT_NE(node, nullptr);
            ASSERT_NE(node->camera, nullptr);
            node->camera->set_capture_seconds(static_cast<double>(index + 1));
            cameras.push_back(camera_id);
        }

        auto trainer = std::make_unique<lfs::training::Trainer>(scene);
        trainer->setParams(defaults);
        auto* const trainer_manager = viewer_->getTrainerManager();
        trainer_manager->setTrainer(std::move(trainer));
        ASSERT_EQ(parameters->copyActiveParams().iterations, 6'100u);
        ASSERT_EQ(trainer_manager->getTotalIterations(), 6'100);

        // Disable one observation: 61 -> 60 distinct eligible capture times -> 6,000 iterations.
        const auto disabled = scene_manager.setCameraTrainingEnabledWithHistory(cameras.back(), false);
        ASSERT_TRUE(disabled);
        ASSERT_EQ(*disabled, SceneManager::CameraTrainingCommitOutcome::Changed);
        EXPECT_EQ(parameters->copyActiveParams().iterations, 6'000u);
        EXPECT_EQ(trainer_manager->getTotalIterations(), 6'000);
        EXPECT_GT(op::undoHistory().totalBytes(), sizeof(op::CameraTrainingMaskEntry));

        // The disabled observation loses its image before Undo.
        ASSERT_TRUE(scene.setCameraImageAvailable(cameras.back(), false));
        EXPECT_EQ(parameters->copyActiveParams().iterations, 6'000u);

        // Undoing re-enables the observation flag, but since it has no image, only 60 capture
        // times remain eligible; exact history restoration must be rejected so the budget stays 6,000.
        const auto undo_result = op::undoHistory().undo();
        ASSERT_TRUE(undo_result.success) << undo_result.error;
        EXPECT_TRUE(scene.getNodeById(cameras.back())->training_enabled);
        EXPECT_FALSE(scene.getNodeById(cameras.back())->camera->has_image());
        EXPECT_EQ(parameters->copyActiveParams().iterations, 6'000u);
        EXPECT_EQ(trainer_manager->getTotalIterations(), 6'000);

        // Subsequent reconciliation and fresh-start preflight must stay at 6,000 (not 6,100).
        EXPECT_FALSE(trainer_manager->reconcileTrainingSchedule(false).failed());
        EXPECT_EQ(parameters->copyActiveParams().iterations, 6'000u);
        EXPECT_TRUE(trainer_manager->preflightFreshStart());
        EXPECT_EQ(trainer_manager->getTotalIterations(), 6'000);
    }

    TEST_F(ScenePanelRefreshTest, CameraMenuRemovesDisabledCameras) {
        auto& scene_manager = *viewer_->getSceneManager();
        auto& scene = scene_manager.getScene();
        const auto group = scene.addCameraGroup("Cameras", core::NULL_NODE, 0);
        const auto enabled_camera = addCamera(scene, "Enabled", group, {}, 51);
        const auto disabled_camera = addCamera(scene, "Disabled", group, {}, 52);
        const auto disabled_uuid = scene.getNodeUuid(disabled_camera);
        ASSERT_NE(group, core::NULL_NODE);
        ASSERT_NE(enabled_camera, core::NULL_NODE);
        ASSERT_NE(disabled_camera, core::NULL_NODE);

        gui::NativeScenePanel panel(&manager());
        gui::PanelDrawContext ctx;
        ctx.scene = &scene;
        const auto action = "scene_panel:remove_disabled_cameras:" + std::to_string(group);

        auto* menu_document = openCameraMenu(panel, ctx, group);
        ASSERT_NE(menu_document, nullptr);
        auto* remove_disabled = menu_document->QuerySelector("[data-ctx-action='" + action + "']");
        ASSERT_NE(remove_disabled, nullptr);
        EXPECT_TRUE(remove_disabled->HasAttribute("disabled"));
        remove_disabled->DispatchEvent("click", {});
        panel.preload(ctx);
        EXPECT_NE(scene.getNodeById(enabled_camera), nullptr);
        EXPECT_NE(scene.getNodeById(disabled_camera), nullptr);

        scene.setCameraTrainingEnabled(disabled_camera, false);
        scene_manager.selectNodesById({disabled_camera});
        menu_document = openCameraMenu(panel, ctx, group);
        ASSERT_NE(menu_document, nullptr);
        EXPECT_EQ(scene_manager.getSelectedNodeIds(), std::vector<core::NodeId>{disabled_camera});
        remove_disabled = menu_document->QuerySelector("[data-ctx-action='" + action + "']");
        ASSERT_NE(remove_disabled, nullptr);
        EXPECT_FALSE(remove_disabled->HasAttribute("disabled"));
        remove_disabled->DispatchEvent("click", {});
        panel.preload(ctx);
        EXPECT_NE(scene.getNodeById(enabled_camera), nullptr);
        EXPECT_EQ(scene.getNodeById(disabled_camera), nullptr);
        EXPECT_TRUE(scene_manager.getSelectedNodeIds().empty());

        const auto undo = op::undoHistory().undo();
        ASSERT_TRUE(undo.success) << undo.error;
        const auto* restored = scene.getNodeByUuid(disabled_uuid);
        ASSERT_NE(restored, nullptr);
        EXPECT_FALSE(restored->training_enabled);
    }

    TEST_F(ScenePanelRefreshTest, ContextMenuDuplicateRefreshesLiveTree) {
        checkMutation(false, false, true);
    }
    TEST_F(ScenePanelRefreshTest, ContextMenuDuplicateRefreshesCachedTree) {
        checkMutation(true, false, true);
    }
    TEST_F(ScenePanelRefreshTest, ContextMenuPointCloudDuplicateRefreshesLiveTreeThenStaysIdle) {
        checkMutation(false, false, true, true);
    }
    TEST_F(ScenePanelRefreshTest, ContextMenuPointCloudDuplicateRefreshesCachedTreeThenStaysIdle) {
        checkMutation(true, false, true, true);
    }
    TEST_F(ScenePanelRefreshTest, ContextMenuAddGroupRefreshesCachedTree) {
        checkMutation(true, true, true);
    }
    TEST_F(ScenePanelRefreshTest, DuplicateRefreshesLiveTreeWithCapturedFrameContext) {
        checkMutation(false, false);
    }
    TEST_F(ScenePanelRefreshTest, DuplicateRefreshesCachedTreeWithCapturedFrameContext) {
        checkMutation(true, false);
    }
    TEST_F(WindowInputDispatchTest, MouseMotionBurstCoalescesAndPreservesClickOrder) {
        const SDL_WindowID window_id = SDL_GetWindowID(window_->getWindow());
        ASSERT_NE(window_id, 0u);

        auto push_motion = [window_id](const float x, const float y,
                                       const float dx, const float dy,
                                       const Uint64 ts) {
            SDL_Event ev{};
            ev.type = SDL_EVENT_MOUSE_MOTION;
            ev.common.timestamp = ts;
            ev.motion.windowID = window_id;
            ev.motion.which = 1;
            ev.motion.state = 0;
            ev.motion.x = x;
            ev.motion.y = y;
            ev.motion.xrel = dx;
            ev.motion.yrel = dy;
            SDL_PeepEvents(&ev, 1, SDL_ADDEVENT, 0, 0);
        };

        for (int i = 1; i <= 5; ++i) {
            push_motion(10.0f + static_cast<float>(i) * 4.0f,
                        20.0f + static_cast<float>(i) * 2.0f,
                        4.0f, 2.0f, static_cast<Uint64>(100 + i));
        }

        SDL_Event click{};
        click.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
        click.common.timestamp = 200;
        click.button.windowID = window_id;
        click.button.button = SDL_BUTTON_LEFT;
        click.button.x = 30.0f;
        click.button.y = 30.0f;
        click.button.clicks = 1;
        SDL_PeepEvents(&click, 1, SDL_ADDEVENT, 0, 0);

        for (int i = 1; i <= 3; ++i) {
            push_motion(30.0f + static_cast<float>(i) * 3.0f,
                        30.0f + static_cast<float>(i) * 1.0f,
                        3.0f, 1.0f, static_cast<Uint64>(300 + i));
        }

        window_->pollEvents();
        const auto& input = window_->frameInput();
        EXPECT_TRUE(input.mouse_moved);
        EXPECT_FLOAT_EQ(input.mouse_dx, 29.0f);
        EXPECT_FLOAT_EQ(input.mouse_dy, 13.0f);
        ASSERT_EQ(input.mouse_button_events.size(), 1u);
        EXPECT_TRUE(input.mouse_button_events[0].down);
        EXPECT_FLOAT_EQ(input.mouse_button_events[0].x, 30.0f);
        EXPECT_FLOAT_EQ(input.mouse_button_events[0].y, 30.0f);
    }

    TEST_F(ScenePanelRefreshTest, AddGroupRefreshesCachedTreeWithCapturedFrameContext) {
        checkMutation(true, true);
    }
} // namespace lfs::vis
