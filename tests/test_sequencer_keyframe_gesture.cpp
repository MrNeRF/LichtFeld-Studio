/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/event_bridge/event_bridge.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/scene.hpp"
#include "gui/rmlui/elements/viewport_select.hpp"
#include "gui/rmlui/rmlui_manager.hpp"
#include "sequencer/rml_sequencer_panel.hpp"
#include "shaders/shader_service.hpp"
#include <RmlUi/Core.h>
#include <RmlUi/Core/Elements/ElementFormControlSelect.h>
#include <gtest/gtest.h>
#include <memory>
#include <string>

namespace lfs::vis {
    class SequencerKeyframeGestureTest : public testing::TestWithParam<float> {
    protected:
        void SetUp() override {
            lfs::event::EventBridge::instance().clear_all();
            scale_ = GetParam();
            ui_.snap_to_grid = true;
            ui_.snap_interval = .5f;
            controller_.setClipDuration(10.f);
            for (const float time : {0.f, 2.13f, 8.f}) {
                sequencer::Keyframe key;
                key.time = time;
                const auto id = controller_.addKeyframeAtTime(key, time);
                if (time == 2.13f)
                    key_ = id;
            }
            panel_.cached_dp_ratio_ = scale_;
            ASSERT_FLOAT_EQ(controller_.timeline().clipDuration(), 10.f);
            panel_.cached_panel_width_ = width_;
            panel_.cached_total_height_ = 200.f * scale_;
            controller_.setKeyframeTimeCommitCallback([this](auto, float before, float after,
                                                             float duration_before, float duration_after) {
                ++commits_;
                committed_before_ = before;
                committed_after_ = after;
                committed_duration_before_ = duration_before;
                committed_duration_after_ = duration_after;
            });
            core::events::cmd::SequencerSelectKeyframe::when([this](const auto& event) {
                EXPECT_TRUE(controller_.selectKeyframe(event.keyframe_index));
            });
            core::events::cmd::SequencerGoToKeyframe::when([this](const auto&) { ++visits_; });
        }
        void TearDown() override { lfs::event::EventBridge::instance().clear_all(); }
        float x(float time) const { return (time - panel_.pan_offset_) * width_ * panel_.zoom_level_ / 10.f; }
        void zoomTimeline() { panel_.zoom_level_ = 2.f; }
        bool editingTime() const { return panel_.editing_keyframe_time_; }
        Rml::EventListener& revealListener() { return panel_.reveal_listener_; }
        struct ScopedPanelDocument {
            RmlSequencerPanel& panel;
            ScopedPanelDocument(RmlSequencerPanel& p, Rml::ElementDocument* doc) : panel(p) { panel.document_ = doc; }
            ~ScopedPanelDocument() { panel.document_ = nullptr; }
        };
        // Connects the clip duration field of a test document to the panel while it is alive.
        struct ScopedDurationField {
            RmlSequencerPanel& panel;
            Rml::Element* field;
            Rml::Element* input;
            ScopedDurationField(RmlSequencerPanel& p, Rml::ElementDocument& doc)
                : panel(p), field(doc.GetElementById("duration-field")), input(doc.GetElementById("duration-input")) {
                panel.el_duration_field_ = field;
                panel.el_duration_input_ = input;
                Rml::EventListener& listener = panel.duration_listener_;
                field->AddEventListener(Rml::EventId::Click, &listener);
                input->AddEventListener(Rml::EventId::Blur, &listener);
            }
            ~ScopedDurationField() {
                Rml::EventListener& listener = panel.duration_listener_;
                field->RemoveEventListener(Rml::EventId::Click, &listener);
                input->RemoveEventListener(Rml::EventId::Blur, &listener);
                panel.el_duration_field_ = nullptr;
                panel.el_duration_input_ = nullptr;
                panel.duration_editing_ = false;
            }
            void type(const char* text) {
                field->DispatchEvent(Rml::EventId::Click, {});
                EXPECT_TRUE(panel.duration_editing_);
                input->SetAttribute("value", text);
                input->DispatchEvent(Rml::EventId::Blur, {});
                EXPECT_FALSE(panel.duration_editing_) << text;
                EXPECT_FALSE(field->IsClassSet("is-editing")) << text;
            }
        };
        ScopedDurationField bindDurationField(Rml::ElementDocument& doc) { return {panel_, doc}; }
        ScopedPanelDocument bindPanelDocument(Rml::ElementDocument* doc) { return {panel_, doc}; }
        float time() const { return controller_.timeline().getKeyframeById(key_)->time; }
        void input(float mouse_x, bool clicked, bool down, bool ctrl = false, float wheel = 0.f) {
            PanelInputState state;
            state.mouse_x = mouse_x;
            state.mouse_y = 50.f * scale_;
            state.mouse_clicked[0] = clicked;
            state.mouse_down[0] = down;
            state.key_ctrl = ctrl;
            state.mouse_wheel = wheel;
            state.time = clock_;
            clock_ += .01f;
            panel_.handleTimelineInteraction({0.f, 0.f}, width_, 80.f * scale_, state);
        }
        gui::RmlUIManager manager_;
        SequencerController controller_;
        gui::panels::SequencerUIState ui_;
        RmlSequencerPanel panel_{controller_, ui_, &manager_};
        sequencer::KeyframeId key_ = sequencer::INVALID_KEYFRAME_ID;
        float scale_ = 1.f;
        float clock_ = 10.f;
        static constexpr float width_ = 1000.f;
        int commits_ = 0;
        int visits_ = 0;
        float committed_before_ = 0.f;
        float committed_after_ = 0.f;
        float committed_duration_before_ = 0.f;
        float committed_duration_after_ = 0.f;
    };

    TEST_P(SequencerKeyframeGestureTest, ClickingOffCenterAndSmallJitterNeverRetimesOrCommits) {
        for (const float offset : {-4.f, 0.f, 4.f}) {
            const auto revision = controller_.timelineRevision();
            const float press_x = x(2.13f) + offset * scale_;
            input(press_x, true, true);
            EXPECT_FLOAT_EQ(time(), 2.13f);
            input(press_x + 2.f * scale_, false, true);
            EXPECT_FLOAT_EQ(time(), 2.13f);
            input(press_x, false, false);
            EXPECT_FLOAT_EQ(time(), 2.13f);
            EXPECT_EQ(controller_.timelineRevision(), revision);
            EXPECT_EQ(commits_, 0);
            clock_ += .4f;
        }
        EXPECT_EQ(visits_, 3);
        EXPECT_EQ(controller_.selectedKeyframeId(), key_);
    }

    TEST_P(SequencerKeyframeGestureTest, DragPreservesGrabOffsetAndCommitsOnce) {
        const float press_x = x(2.13f) + 4.f * scale_;
        // Ctrl disables snapping after the initial selection click.
        input(press_x, true, true);
        input(press_x + 20.f * scale_, false, true, true);
        EXPECT_NEAR(time(), 2.13f + .2f * scale_, .00001f);
        input(press_x + 40.f * scale_, false, true, true);
        EXPECT_EQ(commits_, 0);
        input(press_x + 40.f * scale_, false, false, true);
        EXPECT_EQ(commits_, 1);
        EXPECT_FLOAT_EQ(committed_before_, 2.13f);
        EXPECT_NEAR(committed_after_, 2.13f + .4f * scale_, .00001f);
        EXPECT_EQ(visits_, 0);
    }

    TEST_P(SequencerKeyframeGestureTest, DraggingTheLastKeyframePastTheEndExtendsTheClipOnRelease) {
        ui_.snap_to_grid = false;
        auto last = sequencer::INVALID_KEYFRAME_ID;
        for (const auto& keyframe : controller_.timeline().keyframes())
            if (!keyframe.is_loop_point && keyframe.time == 8.f)
                last = keyframe.id;
        ASSERT_NE(last, sequencer::INVALID_KEYFRAME_ID);
        input(x(8.f), true, true);
        input(x(12.f), false, true);
        // The visible range follows the clip duration, so it must not change mid-drag.
        EXPECT_FLOAT_EQ(controller_.timeline().clipDuration(), 10.f);
        input(x(12.f), false, false);
        const float released = controller_.timeline().getKeyframeById(last)->time;
        EXPECT_GT(released, 10.f);
        EXPECT_FLOAT_EQ(controller_.timeline().clipDuration(), released);
        EXPECT_EQ(commits_, 1);
        EXPECT_FLOAT_EQ(committed_duration_before_, 10.f);
        EXPECT_FLOAT_EQ(committed_duration_after_, released);
    }

    TEST_P(SequencerKeyframeGestureTest, PanningDuringDragKeepsTheGrabPointUnderThePointer) {
        zoomTimeline();
        ui_.snap_to_grid = false;
        const float grab_offset = 4.f * scale_;
        const float press_x = x(2.13f) + grab_offset;
        input(press_x, true, true);
        const float mouse = press_x + 20.f * scale_;
        input(mouse, false, true);
        input(mouse, false, true, false, -1.f);
        EXPECT_NEAR(x(time()), mouse - grab_offset, .001f);
        input(mouse, false, false);
        EXPECT_EQ(commits_, 1);
    }

    TEST_P(SequencerKeyframeGestureTest, SecondPressCanDragButOnlyAReleasedDoubleClickOpensEditing) {
        const float press_x = x(2.13f) + 4.f * scale_;
        input(press_x, true, true);
        input(press_x, false, false);
        clock_ = 10.1f;
        input(press_x, true, true);
        EXPECT_FALSE(editingTime());
        input(press_x + 20.f * scale_, false, true, true);
        input(press_x + 20.f * scale_, false, false, true);
        EXPECT_FALSE(editingTime());
        EXPECT_EQ(commits_, 1);
        const float next_x = x(time()) + 4.f * scale_;
        clock_ = 10.2f;
        input(next_x, true, true);
        input(next_x, false, false);
        EXPECT_FALSE(editingTime()); // the preceding drag is not a first click
        clock_ = 10.3f;
        input(next_x, true, true);
        EXPECT_FALSE(editingTime());
        input(next_x, false, false);
        EXPECT_TRUE(editingTime());
    }

    TEST_P(SequencerKeyframeGestureTest, LongSecondPressAndWidelySpacedClicksDoNotOpenEditing) {
        const float press_x = x(2.13f) + 4.f * scale_;
        input(press_x, true, true);
        input(press_x, false, false);
        EXPECT_EQ(visits_, 1);
        clock_ = 10.1f;
        input(press_x, true, true);
        clock_ = 11.f;
        input(press_x, false, false);
        EXPECT_FALSE(editingTime());
        EXPECT_EQ(visits_, 2); // a long release still goes to the keyframe
        clock_ = 11.1f;
        input(press_x, true, true);
        input(press_x, false, false);
        EXPECT_FALSE(editingTime()); // the long press did not seed a double click
        EXPECT_EQ(visits_, 3);
        clock_ = 12.f;
        input(press_x, true, true);
        input(press_x, false, false);
        EXPECT_FALSE(editingTime());
        EXPECT_EQ(visits_, 4);
        EXPECT_FLOAT_EQ(time(), 2.13f);
        EXPECT_EQ(commits_, 0);
    }

    namespace {
        class StubRevealLinker final : public shaders::HostLinker {
        public:
            Result<shaders::LinkedHost> link(std::span<const shaders::EffectSource>, const std::string& host,
                                             shaders::CompileDiagnostics&) override {
                shaders::LinkedHost linked;
                linked.program.label = host;
                return linked;
            }
        };

        struct RevealSelectTestEnv {
            class SystemInterface final : public Rml::SystemInterface {
                bool LogMessage(Rml::Log::Type type, const Rml::String& message) override {
                    if (type == Rml::Log::LT_ASSERT)
                        ADD_FAILURE() << message;
                    return true;
                }
            } system_interface;

            class Renderer final : public Rml::RenderInterface {
                Rml::CompiledGeometryHandle CompileGeometry(Rml::Span<const Rml::Vertex>, Rml::Span<const int>) override { return 1; }
                void RenderGeometry(Rml::CompiledGeometryHandle, Rml::Vector2f, Rml::TextureHandle) override {}
                void ReleaseGeometry(Rml::CompiledGeometryHandle) override {}
                Rml::TextureHandle LoadTexture(Rml::Vector2i&, const Rml::String&) override { return 0; }
                Rml::TextureHandle GenerateTexture(Rml::Span<const Rml::byte>, Rml::Vector2i) override { return 1; }
                void ReleaseTexture(Rml::TextureHandle) override {}
                void EnableScissorRegion(bool) override {}
                void SetScissorRegion(Rml::Rectanglei) override {}
            } renderer;

            Rml::ElementInstancerGeneric<gui::ViewportSelect> select_instancer;
            Rml::Context* context = nullptr;
            Rml::ElementDocument* document = nullptr;
            Rml::EventListener* listener = nullptr;
            SequencerController* controller = nullptr;

            RevealSelectTestEnv(SequencerController& c, Rml::EventListener& l, const float scale)
                : listener(&l), controller(&c) {
                Rml::SetSystemInterface(&system_interface);
                EXPECT_TRUE(Rml::Initialise());
                Rml::Factory::RegisterElementInstancer("select", &select_instancer);
                context = Rml::CreateContext("reveal-gesture", {static_cast<int>(1000.f * scale), static_cast<int>(200.f * scale)}, &renderer);
                EXPECT_NE(context, nullptr);
                if (!context)
                    return;
                context->SetDensityIndependentPixelRatio(scale);
                document = context->LoadDocumentFromMemory(
                    "<rml><head><style>"
                    "body { width: 100%; height: 100%; }"
                    ".hidden { display: none; }"
                    "#reveal-strip { position: absolute; left: 0dp; top: 30dp; width: 1000dp; height: 40dp; }"
                    "#reveal-settings { position: absolute; left: 0dp; top: 120dp; width: 400dp; height: 30dp; }"
                    "</style></head><body>"
                    "<div id='reveal-strip'/>"
                    "<div id='reveal-settings' class='hidden'>"
                    "<input id='reveal-start' type='text'/>"
                    "<input id='reveal-end' type='text'/>"
                    "<input id='reveal-softness' type='text'/>"
                    "<select id='reveal-shader' class='hidden'/>"
                    "</div>"
                    "<div id='duration-field'><input id='duration-input' type='text'/></div>"
                    "</body></rml>");
                EXPECT_NE(document, nullptr);
                if (!document)
                    return;
                document->Show();
                context->Update();
                if (auto* select = document->GetElementById("reveal-shader"))
                    select->AddEventListener(Rml::EventId::Change, listener);
                for (const char* id : {"reveal-start", "reveal-end", "reveal-softness"}) {
                    if (auto* el = document->GetElementById(id)) {
                        el->AddEventListener(Rml::EventId::Change, listener);
                        el->AddEventListener(Rml::EventId::Blur, listener);
                    }
                }
            }

            ~RevealSelectTestEnv() {
                if (document && listener) {
                    if (auto* select = document->GetElementById("reveal-shader"))
                        select->RemoveEventListener(Rml::EventId::Change, listener);
                    for (const char* id : {"reveal-start", "reveal-end", "reveal-softness"}) {
                        if (auto* el = document->GetElementById(id)) {
                            el->RemoveEventListener(Rml::EventId::Change, listener);
                            el->RemoveEventListener(Rml::EventId::Blur, listener);
                        }
                    }
                }
                if (controller)
                    controller->setShaderService(nullptr);
                if (context)
                    Rml::RemoveContext("reveal-gesture");
                Rml::Shutdown();
                Rml::SetSystemInterface(nullptr);
            }
        };

        constexpr const char* kIssue4250ShaderSource =
            "import lfs;\n"
            "\n"
            "LfsElement effect(LfsElement e, LfsContext ctx) {\n"
            "    e.opacity *= ctx.progress;\n"
            "    return e;\n"
            "}\n";
    } // namespace

    TEST_P(SequencerKeyframeGestureTest, DraggingCustomRevealShaderDoesNotRecurseOrRejectClip) {
        core::Scene scene;
        shaders::ShaderService shader_service(
            scene, [] { return std::make_unique<StubRevealLinker>(); }, [] {});
        controller_.setShaderService(&shader_service);

        const auto created = shader_service.command(
            shaders::SetShaderSource{std::nullopt, kIssue4250ShaderSource, "untitled shader", std::nullopt});
        ASSERT_TRUE(created.has_value()) << created.error().user_message();
        const core::Uuid shader_id = *created;

        int reveal_commits = 0;
        controller_.setRevealCommitCallback([&](auto, auto, float, float) { ++reveal_commits; });

        const sequencer::RevealClip initial_clip{0.0f, 3.0f, 0.1f, sequencer::RevealEffect::Custom, shader_id};
        ASSERT_TRUE(controller_.setRevealClip(initial_clip, false, false).has_value());

        RevealSelectTestEnv env(controller_, revealListener(), scale_);
        ASSERT_NE(env.document, nullptr);
        const auto bound_doc = bindPanelDocument(env.document);

        const float press_x = x(1.5f);
        input(press_x, true, true);
        env.context->Update();
        for (int step = 1; step <= 4; ++step) {
            input(press_x + (x(2.5f) - press_x) * (static_cast<float>(step) / 4.0f), false, true);
            env.context->Update();
        }
        EXPECT_EQ(reveal_commits, 0);
        input(x(2.5f), false, false);
        env.context->Update();

        ASSERT_TRUE(controller_.timeline().revealClip().has_value());
        const auto& moved = *controller_.timeline().revealClip();
        EXPECT_EQ(moved.effect, sequencer::RevealEffect::Custom);
        EXPECT_EQ(moved.shader_id, shader_id);
        EXPECT_NEAR(moved.start, 1.0f, 1e-3f);
        EXPECT_NEAR(moved.end, 4.0f, 1e-3f);
        EXPECT_EQ(reveal_commits, 1);

        auto* select = dynamic_cast<Rml::ElementFormControlSelect*>(env.document->GetElementById("reveal-shader"));
        ASSERT_NE(select, nullptr);
        EXPECT_EQ(select->GetNumOptions(), 1);
        EXPECT_EQ(select->GetSelection(), 0);
        EXPECT_EQ(select->GetValue(), shader_id.to_string());
    }

    TEST_P(SequencerKeyframeGestureTest, SelectingDifferentCustomRevealShaderUpdatesBindingOnce) {
        core::Scene scene;
        shaders::ShaderService shader_service(
            scene, [] { return std::make_unique<StubRevealLinker>(); }, [] {});
        controller_.setShaderService(&shader_service);

        const auto shader_a = shader_service.command(
            shaders::SetShaderSource{std::nullopt, kIssue4250ShaderSource, "shader a", std::nullopt});
        const auto shader_b = shader_service.command(
            shaders::SetShaderSource{std::nullopt, kIssue4250ShaderSource, "shader b", std::nullopt});
        ASSERT_TRUE(shader_a.has_value()) << shader_a.error().user_message();
        ASSERT_TRUE(shader_b.has_value()) << shader_b.error().user_message();

        int reveal_commits = 0;
        controller_.setRevealCommitCallback([&](auto, auto, float, float) { ++reveal_commits; });

        const sequencer::RevealClip initial_clip{0.0f, 3.0f, 0.1f, sequencer::RevealEffect::Custom, *shader_a};
        ASSERT_TRUE(controller_.setRevealClip(initial_clip, false, false).has_value());

        RevealSelectTestEnv env(controller_, revealListener(), scale_);
        ASSERT_NE(env.document, nullptr);
        const auto bound_doc = bindPanelDocument(env.document);

        input(x(1.5f), true, true);
        input(x(1.5f), false, false);
        env.context->Update();
        EXPECT_EQ(reveal_commits, 0);

        auto* select = dynamic_cast<Rml::ElementFormControlSelect*>(env.document->GetElementById("reveal-shader"));
        ASSERT_NE(select, nullptr);
        ASSERT_EQ(select->GetNumOptions(), 2);
        EXPECT_EQ(select->GetValue(), shader_a->to_string());

        select->SetValue(shader_b->to_string());
        env.context->Update();

        ASSERT_TRUE(controller_.timeline().revealClip().has_value());
        EXPECT_EQ(controller_.timeline().revealClip()->shader_id, *shader_b);
        EXPECT_EQ(shader_service.boundAsset({shaders::ShaderSlot::Kind::Reveal, {}}), *shader_b);
        EXPECT_EQ(select->GetNumOptions(), 2);
        EXPECT_EQ(select->GetValue(), shader_b->to_string());
        EXPECT_EQ(reveal_commits, 1);
    }

    namespace {
        // Switches the UI to Turkish and restores the language that was active before, also after a failed assertion.
        struct ScopedTurkish {
            lfs::event::LocalizationManager& locale = lfs::event::LocalizationManager::getInstance();
            std::string previous = locale.getCurrentLanguage();
            bool active = locale.initialize(std::string(PROJECT_ROOT_PATH) + "/src/visualizer/gui/resources/locales") &&
                          locale.setLanguage("tr");
            ~ScopedTurkish() { EXPECT_TRUE(locale.setLanguage(previous.empty() ? "en" : previous)); }
        };
    } // namespace

    TEST_P(SequencerKeyframeGestureTest, ClipDurationIgnoresInvalidTextInTurkish) {
        const ScopedTurkish turkish;
        ASSERT_TRUE(turkish.active);
        RevealSelectTestEnv env(controller_, revealListener(), scale_);
        ASSERT_NE(env.document, nullptr);
        auto field = bindDurationField(*env.document);
        ASSERT_NO_THROW(field.type("12,5"));
        EXPECT_FLOAT_EQ(controller_.clipDuration(), 12.5f);
        for (const char* text : {"-0,5", "1,5e99", "1e9", "inf", "nan", "2,5seconds", "1.234,5", ""}) {
            ASSERT_NO_THROW(field.type(text)) << text;
            EXPECT_FLOAT_EQ(controller_.clipDuration(), 12.5f) << text;
        }
    }

    TEST_P(SequencerKeyframeGestureTest, RevealTimesAcceptADecimalCommaInTurkish) {
        const ScopedTurkish turkish;
        ASSERT_TRUE(turkish.active);
        const sequencer::RevealClip initial_clip{0.0f, 3.0f, 0.1f, sequencer::RevealEffect::Magic, std::nullopt};
        ASSERT_TRUE(controller_.setRevealClip(initial_clip, false, false).has_value());

        RevealSelectTestEnv env(controller_, revealListener(), scale_);
        ASSERT_NE(env.document, nullptr);
        const auto bound_doc = bindPanelDocument(env.document);
        input(x(1.5f), true, true);
        input(x(1.5f), false, false);
        env.context->Update();

        const auto type_end = [&](const char* text) {
            auto* field = env.document->GetElementById("reveal-end");
            field->SetAttribute("value", text);
            field->DispatchEvent(Rml::EventId::Blur, {});
            return controller_.timeline().revealClip()->end;
        };
        EXPECT_FLOAT_EQ(type_end("2,5"), 2.5f);
        EXPECT_FLOAT_EQ(type_end("2.25"), 2.25f);
        EXPECT_FLOAT_EQ(type_end("2,5seconds"), 2.25f);
    }

    INSTANTIATE_TEST_SUITE_P(Scale, SequencerKeyframeGestureTest, testing::Values(1.f, 2.f));
} // namespace lfs::vis

namespace {
    class SequencerKeyframeLayoutTest : public testing::TestWithParam<float> {
    protected:
        // RmlUi's default Windows logger opens a modal dialog for assertions.
        class SystemInterface final : public Rml::SystemInterface {
            bool LogMessage(Rml::Log::Type type, const Rml::String& message) override {
                if (type == Rml::Log::LT_ASSERT)
                    ADD_FAILURE() << message;
                return true;
            }
        } system_interface_;
        class Renderer final : public Rml::RenderInterface {
            Rml::CompiledGeometryHandle CompileGeometry(Rml::Span<const Rml::Vertex>, Rml::Span<const int>) override { return 1; }
            void RenderGeometry(Rml::CompiledGeometryHandle, Rml::Vector2f, Rml::TextureHandle) override {}
            void ReleaseGeometry(Rml::CompiledGeometryHandle) override {}
            Rml::TextureHandle LoadTexture(Rml::Vector2i&, const Rml::String&) override { return 0; }
            Rml::TextureHandle GenerateTexture(Rml::Span<const Rml::byte>, Rml::Vector2i) override { return 1; }
            void ReleaseTexture(Rml::TextureHandle) override {}
            void EnableScissorRegion(bool) override {}
            void SetScissorRegion(Rml::Rectanglei) override {}
        } renderer_;
        void SetUp() override {
            Rml::SetSystemInterface(&system_interface_);
            ASSERT_TRUE(Rml::Initialise());
            context_ = Rml::CreateContext("keyframe-layout", {800, 200}, &renderer_);
            ASSERT_NE(context_, nullptr);
            context_->SetDensityIndependentPixelRatio(GetParam());
        }
        void TearDown() override {
            Rml::RemoveContext("keyframe-layout");
            Rml::Shutdown();
            Rml::SetSystemInterface(nullptr);
        }
        Rml::Context* context_ = nullptr;
    };

    TEST_P(SequencerKeyframeLayoutTest, SelectionKeepsTheDiamondSizeAndCenter) {
        // The default RmlUi system interface uses '|' for drive colons in source URLs.
        const auto source = Rml::StringUtilities::Replace(
            std::string(PROJECT_ROOT_PATH) + "/src/visualizer/gui/rmlui/resources/keyframe_layout_test.rml", ':', '|');
        auto* doc = context_->LoadDocumentFromMemory(
            "<rml><head><link type='text/rcss' href='sequencer.rcss'/></head><body>"
            "<div style='position:relative;width:600px;height:100px;'>"
            "<div id='diamond' class='keyframe' style='left:200px;background-color:#6699cc;border-color:#ffffff;'/></div></body></rml>",
            source);
        ASSERT_NE(doc, nullptr);
        doc->Show();
        context_->Update();
        auto* diamond = doc->GetElementById("diamond");
        ASSERT_NE(diamond, nullptr);
        const auto size = diamond->GetBox().GetSize(Rml::BoxArea::Border);
        const auto offset = diamond->GetAbsoluteOffset(Rml::BoxArea::Border);
        const auto center = offset + size * .5f;
        EXPECT_FLOAT_EQ(size.x, 14.f * GetParam());
        for (const bool selected : {true, false, true}) {
            diamond->SetClass("selected", selected);
            context_->Update();
            const auto selected_size = diamond->GetBox().GetSize(Rml::BoxArea::Border);
            const auto selected_center = diamond->GetAbsoluteOffset(Rml::BoxArea::Border) + selected_size * .5f;
            EXPECT_EQ(selected_size, size);
            EXPECT_EQ(selected_center, center);
        }
    }
    INSTANTIATE_TEST_SUITE_P(Scale, SequencerKeyframeLayoutTest, testing::Values(1.f, 2.f));
} // namespace
