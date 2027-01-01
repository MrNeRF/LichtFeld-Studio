/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include <RmlUi/Core.h>
#include <RmlUi/Core/ElementDocument.h>
#include <RmlUi/Core/Elements/ElementFormControlInput.h>
#include <RmlUi/Core/Elements/ElementFormControlTextArea.h>
#include <RmlUi/Core/EventListener.h>
#include <RmlUi/Core/RenderInterface.h>

#include "gui/rmlui/rml_input_utils.hpp"
#include "gui/rmlui/rmlui_manager.hpp"

#include <filesystem>
#include <gtest/gtest.h>

namespace {

    class StubRenderInterface final : public Rml::RenderInterface {
    public:
        Rml::CompiledGeometryHandle CompileGeometry(Rml::Span<const Rml::Vertex>,
                                                    Rml::Span<const int>) override {
            return 1;
        }

        void RenderGeometry(Rml::CompiledGeometryHandle,
                            Rml::Vector2f,
                            Rml::TextureHandle) override {}

        void ReleaseGeometry(Rml::CompiledGeometryHandle) override {}

        Rml::TextureHandle LoadTexture(Rml::Vector2i& dimensions,
                                       const Rml::String&) override {
            dimensions = {16, 16};
            return 1;
        }

        Rml::TextureHandle GenerateTexture(Rml::Span<const Rml::byte>,
                                           Rml::Vector2i) override {
            return 1;
        }

        void ReleaseTexture(Rml::TextureHandle) override {}
        void EnableScissorRegion(bool) override {}
        void SetScissorRegion(Rml::Rectanglei) override {}
    };

    class ChangeListener final : public Rml::EventListener {
    public:
        void ProcessEvent(Rml::Event& event) override {
            ++count;
            value = event.GetParameter<Rml::String>("value", "");
        }

        int count = 0;
        Rml::String value;
    };

    constexpr const char* kDocumentRml = R"RML(
<rml>
    <head>
        <title>native-text-input-keys</title>
        <style>
            input, textarea { font-family: Inter; font-size: 12px; }
        </style>
    </head>
    <body>
        <input id="text-input" type="text" value="hello"/>
    </body>
</rml>
)RML";

    class RmlTextInputNativeKeysTest : public ::testing::Test {
    protected:
        static void SetUpTestSuite() {
            ASSERT_TRUE(Rml::Initialise());
            const auto font_path = std::filesystem::path(PROJECT_ROOT_PATH) /
                                   "src/visualizer/gui/assets/fonts/Inter-Regular.ttf";
            ASSERT_TRUE(Rml::LoadFontFace(font_path.string()));
        }

        static void TearDownTestSuite() {
            Rml::Shutdown();
        }

        void SetUp() override {
            context_ = Rml::CreateContext("native_text_input_keys", {320, 80},
                                          &render_interface_, &text_input_handler_);
            ASSERT_TRUE(context_);
            document_ = context_->LoadDocumentFromMemory(kDocumentRml);
            ASSERT_TRUE(document_);
            document_->Show();
            context_->Update();
            input_ = rmlui_dynamic_cast<Rml::ElementFormControlInput*>(
                document_->GetElementById("text-input"));
            ASSERT_NE(input_, nullptr);
            input_->Focus();
            context_->Update();
        }

        void TearDown() override {
            ASSERT_TRUE(Rml::RemoveContext("native_text_input_keys"));
            context_ = nullptr;
            document_ = nullptr;
            input_ = nullptr;
        }

        void loadLockableControls() {
            document_->Close();
            const auto resource_path = std::filesystem::path(PROJECT_ROOT_PATH) /
                                       "src/visualizer/gui/rmlui/resources/test.rml";
            // RmlUi parses the source as a URL, so a Windows drive colon takes its '|' form.
            const auto source_url = Rml::StringUtilities::Replace(resource_path.generic_string(), ':', '|');
            document_ = context_->LoadDocumentFromMemory(R"RML(
<rml><head><link type="text/rcss" href="components.rcss"/></head><body>
    <input id="search" type="text"/>
    <div id="locked" class="disabled-overlay">
        <select id="strategy"><option>First</option><option>Second</option></select>
        <button id="lock">Lock</button>
        <div><input id="iterations" type="text" value="30000"/></div>
        <input id="toggle" type="checkbox"/>
        <button id="step">+</button>
    </div>
    <input id="after" type="text"/>
</body></rml>)RML",
                                                         source_url);
            ASSERT_NE(document_, nullptr);
            context_->SetDimensions({640, 480});
            document_->Show();
            context_->Update();
            input_ = rmlui_dynamic_cast<Rml::ElementFormControlInput*>(
                document_->GetElementById("iterations"));
            ASSERT_NE(input_, nullptr);
        }

        inline static StubRenderInterface render_interface_;
        lfs::vis::gui::RmlTextInputHandler text_input_handler_;
        Rml::Context* context_ = nullptr;
        Rml::ElementDocument* document_ = nullptr;
        Rml::ElementFormControlInput* input_ = nullptr;
    };

    TEST_F(RmlTextInputNativeKeysTest, SlamSiftWheelStepsRespectStartupBounds) {
        lfs::vis::gui::RmlUIManager manager;
        const auto resource = std::filesystem::path(PROJECT_ROOT_PATH) /
                              "src/visualizer/gui/rmlui/resources/slam_panel.rml";
        document_->Close();
        document_ = context_->LoadDocument(resource.generic_string());
        ASSERT_NE(document_, nullptr);

        auto* root = context_->GetRootElement();
        root->AddEventListener(Rml::EventId::Mousescroll, &manager);
        const auto check_bounds = [&](const char* id, const char* min, const char* max, const char* next_from_min) {
            SCOPED_TRACE(id);
            auto* control = document_->GetElementById(id);
            ASSERT_NE(control, nullptr);
            control->SetAttribute("value", Rml::String(min));
            const auto wheel = [&](float delta) {
                Rml::Dictionary parameters;
                parameters["ctrl_key"] = true;
                parameters["wheel_delta_y"] = delta;
                EXPECT_FALSE(control->DispatchEvent(Rml::EventId::Mousescroll, parameters));
            };
            wheel(1.0f);
            EXPECT_EQ(control->GetAttribute<Rml::String>("value", ""), min);
            wheel(-1.0f);
            EXPECT_EQ(control->GetAttribute<Rml::String>("value", ""), next_from_min);
            control->SetAttribute("value", Rml::String(max));
            wheel(-1.0f);
            EXPECT_EQ(control->GetAttribute<Rml::String>("value", ""), max);
        };
        check_bounds("slam-sift-octaves", "1", "6", "2");
        check_bounds("slam-sift-filter-max-extrema", "500", "10000", "600");
        root->RemoveEventListener(Rml::EventId::Mousescroll, &manager);
    }

    TEST_F(RmlTextInputNativeKeysTest, WheelStepsNumericControlsAndPreservesFocusedText) {
        lfs::vis::gui::RmlUIManager manager;
        context_->SetDimensions({480, 200});
        int bound_steps = 0;
        auto model = context_->CreateDataModel("wheel_test");
        model.BindEventCallback("step", [&bound_steps](Rml::DataModelHandle, Rml::Event& event,
                                                       const Rml::VariantList& args) {
            if (!args.empty())
                bound_steps += args.front().Get<int>();
            event.StopPropagation();
        });
        document_->Close();
        document_ = context_->LoadDocumentFromMemory(R"RML(
<rml><head><style>
input { position:absolute; top:10px; width:80px; height:20px; font-family:Inter; font-size:12px; }
</style></head>
<body data-model="wheel_test"><div id="scroll" style="display:block; position:relative; overflow-y:scroll; width:440px; height:100px;">
    <input id="range" style="left:10px;" type="range" value="4" min="0" max="6" step="2"/>
    <input id="number" style="left:110px;" type="text" value="4" min="0" max="6" step="2"/>
    <input id="disabled" style="left:210px;" type="text" value="4" min="0" max="6" step="2" disabled/>
    <input id="bound" style="left:310px;" type="text" data-event-numericstep="step(ev.direction)"/>
<div style="display:block; height:600px;"></div></div></body></rml>)RML");
        ASSERT_NE(document_, nullptr);
        document_->Show();
        context_->Update();
        auto* scroll = document_->GetElementById("scroll");
        ASSERT_NE(scroll, nullptr);
        ASSERT_GT(scroll->GetScrollHeight(), scroll->GetClientHeight());
        auto* range = document_->GetElementById("range");
        auto* number = document_->GetElementById("number");
        auto* disabled = document_->GetElementById("disabled");
        auto* bound = document_->GetElementById("bound");
        ASSERT_NE(range, nullptr);
        ASSERT_NE(number, nullptr);
        ASSERT_NE(disabled, nullptr);
        ASSERT_NE(bound, nullptr);

        const auto hover = [this](Rml::Element* element) {
            const auto offset = element->GetAbsoluteOffset(Rml::BoxArea::Border);
            context_->ProcessMouseMove(static_cast<int>(offset.x + element->GetOffsetWidth() / 2),
                                       static_cast<int>(offset.y + element->GetOffsetHeight() / 2), 0);
            auto* target = context_->GetHoverElement();
            while (target && target != element)
                target = target->GetParentNode();
            EXPECT_EQ(target, element) << element->GetId();
        };
        const auto value = [](const Rml::Element* element) {
            return element->GetAttribute<float>("value", -1.0f);
        };
        context_->SetDefaultScrollBehavior(Rml::ScrollBehavior::Instant, 1.0f);
        auto* root = context_->GetRootElement();
        root->AddEventListener(Rml::EventId::Mousescroll, &manager);
        for (auto* control : {range, number}) {
            ChangeListener changes;
            control->AddEventListener(Rml::EventId::Change, &changes);
            hover(control);
            EXPECT_FALSE(context_->ProcessMouseWheel(-1.0f, Rml::Input::KM_CTRL));
            EXPECT_FLOAT_EQ(value(control), 6.0f);
            EXPECT_EQ(changes.count, 1);
            EXPECT_FALSE(context_->ProcessMouseWheel(-1.0f, Rml::Input::KM_CTRL));
            EXPECT_FLOAT_EQ(value(control), 6.0f);
            if (control == number)
                EXPECT_EQ(changes.count, 1);
            EXPECT_FALSE(context_->ProcessMouseWheel(1.0f, Rml::Input::KM_CTRL));
            EXPECT_FLOAT_EQ(value(control), 4.0f);
            const int vertical_changes = changes.count;
            context_->ProcessMouseWheel({1.0f, 0.0f}, Rml::Input::KM_CTRL);
            EXPECT_FLOAT_EQ(value(control), 4.0f);
            EXPECT_EQ(changes.count, vertical_changes);
            EXPECT_FLOAT_EQ(Rml::Variant(changes.value).Get<float>(-1.0f), 4.0f);
            control->RemoveEventListener(Rml::EventId::Change, &changes);
        }

        EXPECT_FLOAT_EQ(scroll->GetScrollTop(), 0.0f);
        hover(number);
        context_->ProcessMouseWheel(1.0f, 0);
        context_->Update();
        EXPECT_FLOAT_EQ(value(number), 4.0f);
        EXPECT_GT(scroll->GetScrollTop(), 0.0f);
        scroll->SetScrollTop(0);
        context_->Update();

        hover(number);
        number->Focus();
        number->SetAttribute("value", Rml::String("3"));
        context_->ProcessMouseWheel(1.0f, Rml::Input::KM_CTRL);
        context_->Update();
        EXPECT_FLOAT_EQ(value(number), 3.0f);
        EXPECT_GT(scroll->GetScrollTop(), 0.0f);
        scroll->SetScrollTop(0);
        context_->Update();
        hover(number);

        ChangeListener draft_changes;
        number->AddEventListener(Rml::EventId::Change, &draft_changes);
        number->SetAttribute("data-wheel-draft", true);
        EXPECT_FALSE(context_->ProcessMouseWheel(-1.0f, Rml::Input::KM_CTRL));
        EXPECT_FLOAT_EQ(value(number), 5.0f);
        EXPECT_EQ(draft_changes.count, 0);
        number->RemoveEventListener(Rml::EventId::Change, &draft_changes);

        hover(disabled);
        context_->ProcessMouseWheel(1.0f, Rml::Input::KM_CTRL);
        context_->Update();
        EXPECT_FLOAT_EQ(value(disabled), 4.0f);
        EXPECT_GT(scroll->GetScrollTop(), 0.0f);
        scroll->SetScrollTop(0);
        context_->Update();

        hover(bound);
        for (int i = 0; i < 9; ++i)
            EXPECT_FALSE(context_->ProcessMouseWheel(-0.1f, Rml::Input::KM_CTRL));
        EXPECT_EQ(bound_steps, 0);
        EXPECT_FALSE(context_->ProcessMouseWheel(-0.1f, Rml::Input::KM_CTRL));
        EXPECT_EQ(bound_steps, 1);
        EXPECT_FALSE(context_->ProcessMouseWheel(2.0f, Rml::Input::KM_CTRL));
        EXPECT_EQ(bound_steps, -1);
        EXPECT_FLOAT_EQ(scroll->GetScrollTop(), 0.0f);

        root->RemoveEventListener(Rml::EventId::Mousescroll, &manager);
    }

    TEST_F(RmlTextInputNativeKeysTest, EnterInsertsNewlinesOnlyInMultilineControls) {
        using namespace lfs::vis;
        auto element = document_->CreateElement("textarea");
        auto* textarea = rmlui_dynamic_cast<Rml::ElementFormControlTextArea*>(element.get());
        ASSERT_NE(textarea, nullptr);
        document_->AppendChild(std::move(element));
        context_->Update();
        for (const auto scancode : {SDL_SCANCODE_RETURN, SDL_SCANCODE_KP_ENTER}) {
            ASSERT_TRUE(textarea->Focus());
            textarea->SetValue("person");
            textarea->SetSelectionRange(6, 6);
            FrameInputEvent event{.kind = FrameInputEventKind::KeyDown, .scancode = scancode};
            gui::rml_input::processKeyboardEvent(*context_, event, &text_input_handler_);
            context_->ProcessTextInput("car");
            EXPECT_EQ(textarea->GetValue(), "person\ncar");
            event.kind = FrameInputEventKind::KeyUp;
            gui::rml_input::processKeyboardEvent(*context_, event, &text_input_handler_);
            EXPECT_EQ(textarea->GetValue(), "person\ncar");

            ASSERT_TRUE(input_->Focus());
            input_->SetValue("hello");
            event.kind = FrameInputEventKind::KeyDown;
            gui::rml_input::processKeyboardEvent(*context_, event, &text_input_handler_);
            EXPECT_EQ(input_->GetValue(), "hello");
        }
        for (const auto modifiers : {SDL_KMOD_CTRL, SDL_KMOD_ALT, SDL_KMOD_GUI}) {
            ASSERT_TRUE(textarea->Focus());
            textarea->SetValue("person");
            textarea->SetSelectionRange(6, 6);
            FrameInputEvent shortcut{.kind = FrameInputEventKind::KeyDown, .scancode = SDL_SCANCODE_RETURN, .modifiers = static_cast<SDL_Keymod>(modifiers)};
            gui::rml_input::processKeyboardEvent(*context_, shortcut, &text_input_handler_);
            EXPECT_EQ(textarea->GetValue(), "person");
        }
        ASSERT_TRUE(textarea->Focus());
        textarea->SetValue("");
        ASSERT_TRUE(text_input_handler_.handleTextEditing("person", 6, 0));
        FrameInputEvent enter{.kind = FrameInputEventKind::KeyDown, .scancode = SDL_SCANCODE_RETURN};
        EXPECT_FALSE(gui::rml_input::processKeyboardEvent(*context_, enter, &text_input_handler_));
        EXPECT_TRUE(text_input_handler_.isComposing());
        EXPECT_EQ(textarea->GetValue(), "person");
        EXPECT_TRUE(text_input_handler_.handleTextInput("person"));
        EXPECT_FALSE(text_input_handler_.isComposing());
    }

    TEST_F(RmlTextInputNativeKeysTest, DeletionUpdatesValueAndDispatchesChange) {
        ChangeListener listener;
        input_->AddEventListener(Rml::EventId::Change, &listener);

        input_->SetSelectionRange(5, 5);
        context_->ProcessKeyDown(Rml::Input::KI_BACK, 0);
        EXPECT_EQ(input_->GetValue(), "hell");
        EXPECT_EQ(listener.count, 1);
        EXPECT_EQ(listener.value, "hell");

        input_->SetValue("hello");
        input_->SetSelectionRange(0, 0);
        context_->ProcessKeyDown(Rml::Input::KI_DELETE, 0);
        EXPECT_EQ(input_->GetValue(), "ello");
        EXPECT_EQ(listener.count, 2);
        EXPECT_EQ(listener.value, "ello");

        input_->RemoveEventListener(Rml::EventId::Change, &listener);
    }

    TEST_F(RmlTextInputNativeKeysTest, EditingShortcutsUsePrintedLetters) {
        using namespace lfs::vis;
        struct Shortcut {
            SDL_Scancode scancode;
            SDL_Keycode keycode;
            const char* result;
        };
        // A and Q exchange physical positions on AZERTY.
        for (const Shortcut shortcut : {
                 Shortcut{SDL_SCANCODE_Q, SDLK_A, ""},
                 Shortcut{SDL_SCANCODE_A, SDLK_A, ""},
                 Shortcut{SDL_SCANCODE_A, SDLK_Q, "ab"},
             }) {
            input_->SetValue("abc");
            input_->SetSelectionRange(3, 3);
            FrameInputBuffer buffer;
            SDL_Event key{};
            key.type = SDL_EVENT_KEY_DOWN;
            key.key.scancode = shortcut.scancode;
            key.key.key = shortcut.keycode;
            key.key.mod = SDL_KMOD_CTRL;
            buffer.processEvent(key);
            ASSERT_EQ(buffer.input_events.size(), 1u);
            gui::rml_input::processKeyboardEvent(*context_, buffer.input_events.front(), &text_input_handler_);
            context_->ProcessKeyDown(Rml::Input::KI_BACK, 0);
            EXPECT_EQ(input_->GetValue(), shortcut.result) << static_cast<int>(shortcut.scancode);
        }
    }

    TEST_F(RmlTextInputNativeKeysTest, CustomTextInputShortcutsUsePrintedLetters) {
        using namespace lfs::vis;
        struct KeydownRecorder final : Rml::EventListener {
            void ProcessEvent(Rml::Event& event) override {
                last_key = static_cast<Rml::Input::KeyIdentifier>(
                    event.GetParameter("key_identifier", static_cast<int>(Rml::Input::KI_UNKNOWN)));
            }
            Rml::Input::KeyIdentifier last_key = Rml::Input::KI_UNKNOWN;
        };

        auto element = document_->CreateElement("div");
        element->SetAttribute("tabindex", "0");
        element->SetAttribute("data-text-input", "true");
        auto* custom = element.get();
        KeydownRecorder recorder;
        custom->AddEventListener(Rml::EventId::Keydown, &recorder);
        document_->AppendChild(std::move(element));
        context_->Update();
        ASSERT_TRUE(custom->Focus());

        struct ShortcutCase {
            SDL_Scancode scancode;
            SDL_Keycode keycode;
            Rml::Input::KeyIdentifier expected;
        };
        // Z sits on physical W on AZERTY and physical Y on QWERTZ; A sits on Q on AZERTY.
        for (const ShortcutCase test_case : {
                 ShortcutCase{SDL_SCANCODE_W, SDLK_Z, Rml::Input::KI_Z},
                 ShortcutCase{SDL_SCANCODE_Y, SDLK_Z, Rml::Input::KI_Z},
                 ShortcutCase{SDL_SCANCODE_Z, SDLK_Y, Rml::Input::KI_Y},
                 ShortcutCase{SDL_SCANCODE_Q, SDLK_A, Rml::Input::KI_A},
             }) {
            recorder.last_key = Rml::Input::KI_UNKNOWN;
            FrameInputBuffer buffer;
            SDL_Event key{};
            key.type = SDL_EVENT_KEY_DOWN;
            key.key.scancode = test_case.scancode;
            key.key.key = test_case.keycode;
            key.key.mod = SDL_KMOD_CTRL;
            buffer.processEvent(key);
            ASSERT_EQ(buffer.input_events.size(), 1u);
            gui::rml_input::processKeyboardEvent(*context_, buffer.input_events.front(), &text_input_handler_);
            EXPECT_EQ(recorder.last_key, test_case.expected) << static_cast<int>(test_case.scancode);
        }

        custom->RemoveEventListener(Rml::EventId::Keydown, &recorder);
    }

    TEST_F(RmlTextInputNativeKeysTest, SdlTextInputPreservesUtf8) {
        using namespace lfs::vis;
        for (const char* text : {"é", "é", "漢字"}) {
            input_->SetValue("");
            input_->SetSelectionRange(0, 0);
            SDL_Event event{};
            event.type = SDL_EVENT_TEXT_INPUT;
            event.text.text = text;
            FrameInputBuffer buffer;
            buffer.processEvent(event);
            ASSERT_EQ(buffer.input_events.size(), 1u);
            gui::rml_input::processKeyboardEvent(*context_, buffer.input_events.front(),
                                                 &text_input_handler_);
            EXPECT_EQ(input_->GetValue(), text);
        }
    }

    TEST_F(RmlTextInputNativeKeysTest, ComposedTextPreservesUtf8) {
        using namespace lfs::vis;
        input_->SetValue("");
        input_->SetSelectionRange(0, 0);
        SDL_Event editing{};
        editing.type = SDL_EVENT_TEXT_EDITING;
        editing.edit.text = "漢";
        editing.edit.start = 1;
        FrameInputBuffer buffer;
        buffer.processEvent(editing);
        ASSERT_EQ(buffer.input_events.size(), 1u);
        gui::rml_input::processKeyboardEvent(*context_, buffer.input_events.front(),
                                             &text_input_handler_);
        SDL_Event commit{};
        commit.type = SDL_EVENT_TEXT_INPUT;
        commit.text.text = "漢字";
        FrameInputBuffer committed;
        committed.processEvent(commit);
        ASSERT_EQ(committed.input_events.size(), 1u);
        gui::rml_input::processKeyboardEvent(*context_, committed.input_events.front(),
                                             &text_input_handler_);
        EXPECT_EQ(input_->GetValue(), "漢字");
    }

    TEST_F(RmlTextInputNativeKeysTest, DisabledOverlaySkipsAllControlsInBothTabDirections) {
        loadLockableControls();
        auto* search = document_->GetElementById("search");
        auto* after = document_->GetElementById("after");
        ASSERT_TRUE(search->Focus());
        context_->ProcessKeyDown(Rml::Input::KI_TAB, 0);
        EXPECT_EQ(context_->GetFocusElement(), after);
        context_->ProcessKeyDown(Rml::Input::KI_TAB, Rml::Input::KM_SHIFT);
        EXPECT_EQ(context_->GetFocusElement(), search);
        for (const char* id : {"strategy", "lock", "iterations", "toggle", "step"}) {
            EXPECT_FALSE(document_->GetElementById(id)->Focus()) << id;
        }
        EXPECT_EQ(input_->GetValue(), "30000");
    }

    TEST_F(RmlTextInputNativeKeysTest, OpenPopupRequiresDisplayedVisibleAncestor) {
        auto container = document_->CreateElement("div");
        container->SetId("popup-container");
        container->SetProperty("display", "none");
        auto popup = document_->CreateElement("div");
        popup->SetAttribute("class", "dropdown-popup");
        container->AppendChild(std::move(popup));
        document_->AppendChild(std::move(container));
        context_->Update();

        EXPECT_FALSE(lfs::vis::gui::rml_input::hasOpenKeyboardPopup(context_));
        document_->GetElementById("popup-container")->SetProperty("display", "block");
        context_->Update();
        EXPECT_TRUE(lfs::vis::gui::rml_input::hasOpenKeyboardPopup(context_));

        document_->GetElementById("popup-container")->SetProperty("visibility", "hidden");
        context_->Update();
        EXPECT_FALSE(lfs::vis::gui::rml_input::hasOpenKeyboardPopup(context_));
        document_->GetElementById("popup-container")->SetProperty("visibility", "visible");

        document_->GetElementById("popup-container")->SetProperty("display", "none");
        context_->Update();
        EXPECT_FALSE(lfs::vis::gui::rml_input::hasOpenKeyboardPopup(context_));
    }

    TEST_F(RmlTextInputNativeKeysTest, DisabledOverlayBlocksMouseAndUnlockRestoresKeyboardEditing) {
        loadLockableControls();
        auto* search = document_->GetElementById("search");
        ASSERT_TRUE(search->Focus());
        const auto position = input_->GetAbsoluteOffset(Rml::BoxArea::Content);
        context_->ProcessMouseMove(static_cast<int>(position.x + 2), static_cast<int>(position.y + 2), 0);
        context_->ProcessMouseButtonDown(0, 0);
        context_->ProcessMouseButtonUp(0, 0);
        EXPECT_NE(context_->GetFocusElement(), input_);
        document_->GetElementById("locked")->SetClass("disabled-overlay", false);
        context_->Update();
        ASSERT_TRUE(search->Focus());
        context_->ProcessKeyDown(Rml::Input::KI_TAB, 0);
        EXPECT_EQ(context_->GetFocusElement(), document_->GetElementById("strategy"));
        ASSERT_TRUE(input_->Focus());
        input_->SetSelectionRange(0, 5);
        context_->ProcessTextInput("5000");
        EXPECT_EQ(input_->GetValue(), "5000");
    }

    TEST_F(RmlTextInputNativeKeysTest, LockingFocusedControlRejectsQueuedKeyboardInput) {
        using namespace lfs::vis;
        loadLockableControls();
        auto* locked = document_->GetElementById("locked");
        for (const auto kind : {FrameInputEventKind::Text, FrameInputEventKind::TextEditing,
                                FrameInputEventKind::KeyDown, FrameInputEventKind::KeyUp}) {
            locked->SetClass("disabled-overlay", false);
            context_->Update();
            ASSERT_TRUE(input_->Focus());
            input_->SetValue("30000");
            input_->SetSelectionRange(0, 5);
            locked->SetClass("disabled-overlay", true);
            context_->Update();
            InputEventDispatch dispatch;
            FrameInputEvent event{.kind = kind, .scancode = SDL_SCANCODE_BACKSPACE, .text = "5000", .dispatch = &dispatch};
            EXPECT_TRUE(gui::rml_input::processKeyboardEvent(*context_, event));
            EXPECT_TRUE(dispatch.consumed);
            EXPECT_EQ(input_->GetValue(), "30000");
            EXPECT_NE(context_->GetFocusElement(), input_);
        }
    }

} // namespace
