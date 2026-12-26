/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/event_bridge/scoped_handler.hpp"
#include "core/events.hpp"
#include "gui/gui_focus_state.hpp"
#include "gui/gui_manager.hpp"
#include "gui/panel_input_utils.hpp"
#include "gui/rml_viewport_overlay.hpp"
#include "gui/rmlui/rml_theme.hpp"
#include "gui/viewport_gizmo_geometry.hpp"
#include "input/frame_input_buffer.hpp"
#include "licht_test_support.hpp"
#include "scene/scene_manager.hpp"
#include "theme/theme.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer/visualizer_impl.hpp"
#include <RmlUi/Core.h>
#include <RmlUi/Core/ElementDocument.h>
#include <RmlUi/Core/ElementText.h>
#include <RmlUi/Core/RenderInterface.h>
#include <SDL3/SDL_scancode.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace lfs::vis::gui {
    class ViewportDepthLayoutTestAccess {
    public:
        static void attach(RmlViewportOverlay& overlay, Rml::ElementDocument* document) {
            overlay.document_ = document;
            overlay.rml_context_ = document->GetContext();
            overlay.vp_size_ = {920, 840};
            overlay.toolbar_position_preference_dirty_ = false;
        }
        static void bindDockControls(RmlViewportOverlay& overlay) {
            for (const char* id : {"left-side-dock-toggle", "right-side-dock-toggle"}) {
                auto* element = overlay.document_->GetElementById(id);
                element->AddEventListener("keydown", &overlay.side_dock_listener_);
                element->AddEventListener("click", &overlay.side_dock_listener_);
            }
        }
        static bool update(RmlViewportOverlay& overlay) { return overlay.updateToolbarRoots(); }
        static void bindStore(RmlViewportOverlay& overlay) { overlay.bindReactiveStore(); }
        static void releaseStore(RmlViewportOverlay& overlay) {
            overlay.gt_metrics_config_subscription_.reset();
            overlay.camera_metrics_subscription_.reset();
            overlay.document_sync_subscriptions_.clear();
        }
        static void setToolbarPosition(RmlViewportOverlay& overlay, std::string position) {
            overlay.viewport_toolbar_position_ = std::move(position);
            overlay.applied_viewport_toolbar_position_.clear();
            overlay.applyToolbarPosition();
        }
        static bool updateOverlayPanels(RmlViewportOverlay& overlay) {
            return overlay.updateViewportOverlayPanelLayout();
        }
    };
} // namespace lfs::vis::gui

namespace {
    // RmlUi parses a document source as a URL, so a Windows drive colon takes its '|' form.
    std::string rmlSourceUrl(const std::filesystem::path& path) {
        return Rml::StringUtilities::Replace(path.generic_string(), ':', '|');
    }

    class DepthLayoutRenderer final : public Rml::RenderInterface {
    public:
        Rml::CompiledGeometryHandle CompileGeometry(Rml::Span<const Rml::Vertex>, Rml::Span<const int>) override { return 1; }
        void RenderGeometry(Rml::CompiledGeometryHandle, Rml::Vector2f, Rml::TextureHandle) override {}
        void ReleaseGeometry(Rml::CompiledGeometryHandle) override {}
        Rml::TextureHandle LoadTexture(Rml::Vector2i&, const Rml::String&) override { return 0; }
        Rml::TextureHandle GenerateTexture(Rml::Span<const Rml::byte>, Rml::Vector2i) override { return 0; }
        void ReleaseTexture(Rml::TextureHandle) override {}
        void EnableScissorRegion(bool) override {}
        void SetScissorRegion(Rml::Rectanglei) override {}
    };

    class ViewportDepthLayoutTest : public ::testing::Test {
    protected:
        static void SetUpTestSuite() {
            ASSERT_TRUE(Rml::Initialise());
            ASSERT_TRUE(Rml::LoadFontFace((std::filesystem::path(PROJECT_ROOT_PATH) /
                                           "src/visualizer/gui/assets/fonts/Inter-Regular.ttf")
                                              .string()));
        }
        static void TearDownTestSuite() { Rml::Shutdown(); }
        void SetUp() override {
            context_ = Rml::CreateContext("viewport_depth_layout", {920, 840}, &renderer_);
            ASSERT_NE(context_, nullptr);
            const auto resources = std::filesystem::path(PROJECT_ROOT_PATH) / "src/visualizer/gui/rmlui/resources";
            std::ifstream components(resources / "components.rcss");
            ASSERT_TRUE(components.is_open());
            std::ostringstream component_css;
            component_css << components.rdbuf();
            std::ifstream input(resources / "viewport_overlay.rcss");
            ASSERT_TRUE(input.is_open());
            std::ostringstream css;
            css << input.rdbuf();
            document_ = context_->LoadDocumentFromMemory(
                "<rml><head><style>" + component_css.str() + css.str() + "</style></head><body>"
                                                                         "<div id='viewport-content'>"
                                                                         "<div id='primary-toolbar-root' class='panel-toolbar-root'>"
                                                                         "<div id='primary-utility-toolbar' class='toolbar-container toolbar-vertical' style='height:400dp; width:44dp;'>"
                                                                         "<button id='toolbar-select' class='icon-btn'></button>"
                                                                         "<button id='toolbar-translate' class='icon-btn'></button>"
                                                                         "<button id='toolbar-rotate' class='icon-btn'></button>"
                                                                         "<button id='toolbar-scale' class='icon-btn'></button>"
                                                                         "</div></div>"
                                                                         "<div id='secondary-toolbar-root' class='panel-toolbar-root hidden'>"
                                                                         "<div id='secondary-utility-toolbar' class='toolbar-container toolbar-vertical' style='height:400dp; width:44dp;'>"
                                                                         "<button id='secondary-toolbar-select' class='icon-btn'></button>"
                                                                         "<button id='secondary-toolbar-translate' class='icon-btn'></button>"
                                                                         "</div></div>"
                                                                         "<div id='depth-view-block' class='viewport-depth-overlay'>"
                                                                         "<div id='depth-panel' style='width:605dp; height:34dp; flex-shrink:0; pointer-events:auto;'></div>"
                                                                         "</div></div></body></rml>");
            ASSERT_NE(document_, nullptr);
            lfs::vis::gui::ViewportDepthLayoutTestAccess::attach(overlay_, document_);
            document_->Show();
        }
        void TearDown() override {
            if (real_context_)
                Rml::RemoveContext("viewport_depth_layout_real");
            if (Rml::GetContext("viewport_empty_state"))
                Rml::RemoveContext("viewport_empty_state");
            Rml::RemoveContext("viewport_depth_layout");
            // renderer_ dies with the fixture, so RmlUi must drop its render manager first.
            Rml::ReleaseRenderManagers();
        }

        void layout(bool split, float scale = 1.0f, float divider = 0.5f, int width = 920, int height = 840) {
            scale_ = scale;
            width_ = width;
            height_ = height;
            divider_ = divider;
            split_ = split;
            context_->SetDensityIndependentPixelRatio(scale);
            context_->SetDimensions({int(width * scale), int(height * scale)});
            const float primary_width = width * scale * (split ? divider : 1.0f);
            overlay_.setToolbarPanels(0, primary_width, 5 * scale, split,
                                      primary_width, width * scale - primary_width);
            context_->Update();
            if (split && lfs::vis::gui::ViewportDepthLayoutTestAccess::updateOverlayPanels(overlay_)) {
                context_->Update();
            }
        }
        // The shipped markup and styles, laid out by the overlay under test.
        Rml::ElementDocument* attachRealDocument() {
            const auto path = std::filesystem::path(PROJECT_ROOT_PATH) /
                              "src/visualizer/gui/rmlui/resources/viewport_overlay.rml";
            std::ifstream input(path);
            std::string markup((std::istreambuf_iterator<char>(input)), {});
            const auto head = markup.find("<head>");
            if (head == std::string::npos)
                return nullptr;
            markup.replace(head, 6, "<head><link type=\"text/rcss\" href=\"components.rcss\"/>");
            real_context_ = Rml::CreateContext("viewport_depth_layout_real", {1280, 720}, &renderer_);
            auto* const doc = real_context_->LoadDocumentFromMemory(markup, rmlSourceUrl(path));
            if (doc) {
                doc->Show();
                lfs::vis::gui::ViewportDepthLayoutTestAccess::attach(overlay_, doc);
            }
            return doc;
        }
        Rml::Element* panel() { return document_->GetElementById("depth-panel"); }
        float top() { return panel()->GetAbsoluteOffset(Rml::BoxArea::Border).y; }
        void expectClearOfGizmo() {
            const auto pos = panel()->GetAbsoluteOffset(Rml::BoxArea::Border);
            const auto size = panel()->GetBox().GetSize(Rml::BoxArea::Border);
            const float clearance = overlay_.splitTopBarClearance();
            const float right = width_ * scale_ * divider_ - 10 * scale_;
            const float left = right - lfs::vis::gui::VIEWPORT_AXIS_WIDGET_SIZE * scale_;
            const float gizmo_top = clearance + 10 * scale_;
            const float gizmo_bottom = gizmo_top + lfs::vis::gui::VIEWPORT_AXIS_WIDGET_SIZE * scale_;
            EXPECT_TRUE(pos.x + size.x <= left || pos.x >= right ||
                        pos.y >= gizmo_bottom || pos.y + size.y <= gizmo_top);
            // The top (+Y) circle of the shifted axis gizmo must fall through to the viewport.
            EXPECT_NE(context_->GetElementAtPoint({right - lfs::vis::gui::VIEWPORT_AXIS_WIDGET_SIZE * 0.5f * scale_,
                                                   clearance + 25 * scale_}),
                      panel());
        }
        DepthLayoutRenderer renderer_;
        lfs::vis::gui::RmlViewportOverlay overlay_;
        Rml::Context* context_ = nullptr;
        Rml::Context* real_context_ = nullptr;
        Rml::ElementDocument* document_ = nullptr;
        float scale_ = 1.0f;
        float divider_ = 0.5f;
        int width_ = 920;
        int height_ = 840;
        bool split_ = false;
    };

    // The thumb is an internal child of the range input, which element queries skip.
    Rml::Element* sliderThumb(Rml::Element* const slider) {
        for (int i = 0; i < slider->GetNumChildren(true); ++i) {
            if (slider->GetChild(i)->GetTagName() == "sliderbar")
                return slider->GetChild(i);
        }
        return nullptr;
    }

    struct OverlayKeyListener : Rml::EventListener {
        int presses = 0;
        void ProcessEvent(Rml::Event& event) override {
            ++presses;
            event.StopPropagation();
        }
    };

    TEST_F(ViewportDepthLayoutTest, LegacyPluginDockThemeTokensStillResolve) {
        using lfs::vis::gui::rml_theme::generateThemeMediaFromTemplate;
        const auto legacy = generateThemeMediaFromTemplate(
            ".tab { @{right_panel.tab_hover_decor}; border-color: @{right_panel.separator}; }"
            ".edge:hover { background-color: @{right_panel.resize_hover}; }"
            ".edge:active { background-color: @{right_panel.resize_active}; }");
        const auto canonical = generateThemeMediaFromTemplate(
            ".tab { @{dock.tab_hover_decor}; border-color: @{dock.tab_separator}; }"
            ".edge:hover { background-color: @{dock.resize_hover}; }"
            ".edge:active { background-color: @{dock.resize_active}; }");
        EXPECT_EQ(legacy, canonical);
        EXPECT_EQ(legacy.find("@{"), std::string::npos);

        const auto active = generateThemeMediaFromTemplate(
            ".tab:active { background-color: @{right_panel.tab_active_bg}; }");
        EXPECT_NE(active.find(lfs::vis::gui::rml_theme::colorToRmlAlpha(
                      lfs::vis::theme().palette.surface_bright, 0.4f)),
                  std::string::npos);
    }

    TEST_F(ViewportDepthLayoutTest, NonTextControlReceivesEscapeAwayFromPointer) {
        layout(false);
        auto* field = panel()->AppendChild(document_->CreateElement("div"));
        context_->Update();
        ASSERT_TRUE(field->Focus());
        OverlayKeyListener listener;
        document_->AddEventListener("keydown", &listener, true);
        lfs::vis::gui::guiFocusState() = {};
        lfs::vis::gui::PanelInputState input{};
        input.mouse_x = 800;
        input.mouse_y = 500;
        input.input_events.push_back({.kind = lfs::vis::FrameInputEventKind::KeyDown,
                                      .scancode = SDL_SCANCODE_ESCAPE});
        overlay_.processInput(input);
        EXPECT_EQ(listener.presses, 1);
        EXPECT_FALSE(lfs::vis::gui::guiFocusState().want_text_input);
        document_->RemoveEventListener("keydown", &listener, true);
    }

    TEST_F(ViewportDepthLayoutTest, TextControlStillReceivesKeysAwayFromPointer) {
        layout(false);
        auto* field = panel()->AppendChild(document_->CreateElement("input"));
        field->SetAttribute("type", "text");
        context_->Update();
        ASSERT_TRUE(field->Focus());
        OverlayKeyListener listener;
        document_->AddEventListener("keydown", &listener, true);
        lfs::vis::gui::guiFocusState() = {};
        lfs::vis::gui::PanelInputState input{};
        input.mouse_x = 800;
        input.mouse_y = 500;
        input.input_events.push_back({.kind = lfs::vis::FrameInputEventKind::KeyDown,
                                      .scancode = SDL_SCANCODE_A});
        overlay_.processInput(input);
        EXPECT_EQ(listener.presses, 1);
        EXPECT_TRUE(lfs::vis::gui::guiFocusState().want_text_input);
        document_->RemoveEventListener("keydown", &listener, true);
    }

    TEST_F(ViewportDepthLayoutTest, SplitDepthBarLeavesAxisMarkersReachable) {
        for (const float scale : {1.0f, 1.5f, 2.0f}) {
            SCOPED_TRACE(scale);
            layout(true, scale);
            expectClearOfGizmo();
        }
    }

    TEST_F(ViewportDepthLayoutTest, SingleViewDepthReservesTheAxisCorner) {
        for (const float scale : {1.0f, 1.5f, 2.0f}) {
            layout(false, scale);
            EXPECT_FLOAT_EQ(top(), 5 * scale);
            const auto pos = panel()->GetAbsoluteOffset(Rml::BoxArea::Border);
            const auto size = panel()->GetBox().GetSize(Rml::BoxArea::Border);
            EXPECT_NEAR(pos.x + size.x * 0.5f, 405.5f * scale, 1.0f);
        }
    }

    TEST_F(ViewportDepthLayoutTest, SelectionAndTransformBarsAlsoLeaveAxisMarkersReachable) {
        auto* bar = document_->GetElementById("depth-view-block");
        for (const auto& [id, classes] :
             std::array<std::pair<const char*, const char*>, 2>{
                 {{"selection-block", "viewport-selection-overlay"},
                  {"transform-block", "viewport-transform-overlay"}}}) {
            bar->SetId(id);
            bar->SetClassNames(classes);
            for (const float scale : {1.0f, 1.5f, 2.0f}) {
                SCOPED_TRACE(classes);
                SCOPED_TRACE(scale);
                layout(true, scale);
                EXPECT_FLOAT_EQ(top(), 5 * scale);
                EXPECT_GT(overlay_.splitTopBarClearance(), 0.0f);
                expectClearOfGizmo();
                layout(false, scale);
                EXPECT_FLOAT_EQ(top(), 5 * scale);
                EXPECT_FLOAT_EQ(overlay_.splitTopBarClearance(), 0.0f);
            }
        }
    }

    TEST_F(ViewportDepthLayoutTest, SharedBarsAvoidCenteredToolRailsAtHighUiScale) {
        auto* bar = document_->GetElementById("depth-view-block");
        for (const auto& [id, classes] :
             std::array<std::pair<const char*, const char*>, 3>{
                 {{"depth-view-block", "viewport-depth-overlay"},
                  {"selection-block", "viewport-selection-overlay"},
                  {"transform-block", "viewport-transform-overlay"}}}) {
            bar->SetId(id);
            bar->SetClassNames(classes);
            layout(true, 1.5f, 0.5f, 800, 668);
            auto* rail = document_->GetElementById("secondary-utility-toolbar");
            const auto rail_pos = rail->GetAbsoluteOffset(Rml::BoxArea::Border);
            const auto rail_size = rail->GetBox().GetSize(Rml::BoxArea::Border);
            const auto bar_pos = panel()->GetAbsoluteOffset(Rml::BoxArea::Border);
            const auto bar_size = panel()->GetBox().GetSize(Rml::BoxArea::Border);
            EXPECT_FLOAT_EQ(bar_pos.y, 5 * 1.5f);
            EXPECT_TRUE(bar_pos.x + bar_size.x <= rail_pos.x || bar_pos.x >= rail_pos.x + rail_size.x ||
                        bar_pos.y + bar_size.y <= rail_pos.y || bar_pos.y >= rail_pos.y + rail_size.y);
            EXPECT_LE(bar_pos.y + bar_size.y, 668 * 1.5f);
            expectClearOfGizmo();
        }
    }

    TEST_F(ViewportDepthLayoutTest, ComparisonAndExportOverlaysKeepExistingPlacement) {
        auto* bar = document_->GetElementById("depth-view-block");
        for (const auto* id : {"gt-compare-mode-block", "viewport-export-block"}) {
            bar->SetId(id);
            layout(true);
            EXPECT_FLOAT_EQ(top(), 5);
        }
    }

    TEST_F(ViewportDepthLayoutTest, AllTopBarsReserveTheAxisCornerAtEveryWidth) {
        auto* bar = document_->GetElementById("depth-view-block");
        for (const char* classes : {"viewport-transform-overlay", "viewport-selection-overlay", "viewport-depth-overlay", "viewport-depth-overlay viewport-export-overlay"}) {
            SCOPED_TRACE(classes);
            bar->SetClassNames(classes);
            for (const float scale : {1.0f, 1.5f, 2.0f}) {
                context_->SetDensityIndependentPixelRatio(scale);
                for (const int width : {920, 1099, 1100, 1101, 1240, 1600, 1920}) {
                    SCOPED_TRACE(std::format("width={} scale={}", width, scale));
                    context_->SetDimensions({width, 840});
                    context_->Update();
                    const auto position = bar->GetAbsoluteOffset(Rml::BoxArea::Border);
                    const auto size = bar->GetBox().GetSize(Rml::BoxArea::Border);
                    const float inset = width - position.x - size.x;
                    EXPECT_NEAR(inset, 121 * scale, 0.1f);
                    EXPECT_GE(inset - (10 + lfs::vis::gui::VIEWPORT_AXIS_WIDGET_SIZE) * scale, 6.9f * scale);
                }
            }
        }
    }

    TEST_F(ViewportDepthLayoutTest, SharedSplitTopBarsKeepSymmetricInset) {
        auto* bar = document_->GetElementById("depth-view-block");
        for (const auto& [id, classes] :
             std::array<std::pair<const char*, const char*>, 3>{
                 {{"transform-block", "viewport-transform-overlay"},
                  {"selection-block", "viewport-selection-overlay"},
                  {"depth-view-block", "viewport-depth-overlay"}}}) {
            bar->SetId(id);
            bar->SetClassNames(classes);
            for (const float scale : {1.0f, 1.5f, 2.0f}) {
                layout(true, scale, 0.5f, 1240);
                const auto position = bar->GetAbsoluteOffset(Rml::BoxArea::Border);
                const auto size = bar->GetBox().GetSize(Rml::BoxArea::Border);
                EXPECT_FLOAT_EQ(top(), 5 * scale);
                EXPECT_NEAR(position.x, 12 * scale, 0.1f);
                EXPECT_NEAR(1240 * scale - position.x - size.x, 12 * scale, 0.1f);
                layout(false, scale, 0.5f, 1240);
                EXPECT_NEAR(1240 * scale - bar->GetAbsoluteOffset(Rml::BoxArea::Border).x - bar->GetBox().GetSize(Rml::BoxArea::Border).x, 121 * scale, 0.1f);
            }
        }
    }

    TEST_F(ViewportDepthLayoutTest, DesktopPinFitsNarrowTitleAndStaysHiddenForInternalPanels) {
        const auto path = std::filesystem::path(PROJECT_ROOT_PATH) / "src/visualizer/gui/rmlui/resources/floating_window.rml";
        std::ifstream input(path);
        ASSERT_TRUE(input.is_open());
        std::string markup((std::istreambuf_iterator<char>(input)), {});
        markup.replace(0, markup.find('>') + 1, "<rml>");
        markup.replace(markup.find("</template>"), 11, "</rml>");
        markup.replace(markup.find("{{panel_label}}"), 15, "A very long translated title for a narrow desktop window");
        real_context_ = Rml::CreateContext("viewport_depth_layout_real", {320, 200}, &renderer_);
        ASSERT_NE(real_context_, nullptr);
        auto* doc = real_context_->LoadDocumentFromMemory(markup, rmlSourceUrl(path));
        ASSERT_NE(doc, nullptr);
        doc->SetClass("window-controls", true);
        doc->Show();
        auto* pin = doc->GetElementById("pin-btn");
        ASSERT_NE(pin, nullptr);
        for (float scale : {1.0f, 1.5f, 2.0f}) {
            real_context_->SetDensityIndependentPixelRatio(scale);
            real_context_->SetDimensions({int(320 * scale), int(200 * scale)});
            pin->SetClass("available", false);
            real_context_->Update();
            EXPECT_EQ(pin->GetDisplay(), Rml::Style::Display::None);
            pin->SetClass("available", true);
            real_context_->Update();
            auto* title = doc->GetElementById("title-text");
            float right = title->GetAbsoluteOffset(Rml::BoxArea::Border).x + title->GetBox().GetSize(Rml::BoxArea::Border).x;
            for (const char* id : {"pin-btn", "minimize-btn", "maximize-btn", "close-btn"}) {
                auto* control = doc->GetElementById(id);
                ASSERT_NE(control, nullptr);
                EXPECT_TRUE(control->IsVisible());
                const auto pos = control->GetAbsoluteOffset(Rml::BoxArea::Border);
                const auto size = control->GetBox().GetSize(Rml::BoxArea::Border);
                EXPECT_GE(pos.x, right);
                EXPECT_LE(pos.x + size.x, 320 * scale);
                EXPECT_GT(size.x, 0);
                right = pos.x + size.x;
            }
        }
        pin->SetClass("pinned", true);
        // Stylesheets only expand the active theme, so each preset is made current and re-applied like the app does.
        const std::string original_theme = lfs::vis::currentThemeId();
        std::vector<std::string> theme_ids;
        lfs::vis::visitThemePresets([&](const std::string_view theme_id, const lfs::vis::Theme&) {
            theme_ids.emplace_back(theme_id);
        });
        for (const auto& theme_id : theme_ids) {
            if (!lfs::vis::setThemeByName(theme_id)) {
                ADD_FAILURE() << "cannot activate " << theme_id;
                continue;
            }
            lfs::vis::gui::rml_theme::applyTheme(
                doc, {}, lfs::vis::gui::rml_theme::loadBaseRCSS("rmlui/panel_host.theme.rcss"));
            real_context_->ActivateTheme(theme_id, true);
            pin->SetPseudoClass("hover", false);
            real_context_->Update();
            const auto normal = pin->GetProperty("background-color")->Get<Rml::Colourb>();
            pin->SetPseudoClass("hover", true);
            real_context_->Update();
            EXPECT_NE(normal, pin->GetProperty("background-color")->Get<Rml::Colourb>()) << theme_id;
            real_context_->ActivateTheme(theme_id, false);
        }
        if (!original_theme.empty()) {
            EXPECT_TRUE(lfs::vis::setThemeByName(original_theme));
        }
    }

    TEST_F(ViewportDepthLayoutTest, TemporalSourceScrubsWhileDraggingTheViewportSlider) {
        lfs::vis::ViewerOptions options;
        options.show_startup_overlay = false;
        options.safe_mode = true;
        lfs::vis::VisualizerImpl viewer(options);
        auto& scene = viewer.getSceneManager()->getScene();
        auto& sequencer = viewer.getGuiManager()->sequencerUI();
        auto model = lfs::test::licht::make_splat(1);
        model->temporal_rows = std::make_shared<const std::vector<lfs::core::TemporalSplatRow>>(1);
        model->temporal_time_range = lfs::core::TemporalSplatTimeRange{0.0, 1.0};
        const auto id = scene.addSplat("temporal source", std::move(model));
        ASSERT_NE(id, lfs::core::NULL_NODE);
        const auto uuid = scene.getNodeById(id)->uuid;

        const auto path = std::filesystem::path(PROJECT_ROOT_PATH) / "src/visualizer/gui/rmlui/resources/viewport_overlay.rml";
        real_context_ = Rml::CreateContext("viewport_depth_layout_real", {920, 840}, &renderer_);
        ASSERT_NE(real_context_, nullptr);
        std::ifstream input(path);
        ASSERT_TRUE(input);
        const std::string markup((std::istreambuf_iterator<char>(input)), {});
        auto* const doc = real_context_->LoadDocumentFromMemory(markup, rmlSourceUrl(path));
        ASSERT_NE(doc, nullptr);
        lfs::vis::gui::ViewportDepthLayoutTestAccess::attach(overlay_, doc);
        doc->Show();
        overlay_.setSourceTransport(sequencer, sequencer.plySourceTransport(uuid));
        real_context_->Update();

        auto* const slider = doc->GetElementById("ply-source-frame");
        ASSERT_TRUE(slider && slider->IsVisible(true));
        Rml::Element* thumb = nullptr;
        for (int child = 0; child < slider->GetNumChildren(true); ++child) {
            auto* element = slider->GetChild(child);
            if (element->GetTagName() == "sliderbar") {
                thumb = element;
                break;
            }
        }
        ASSERT_NE(thumb, nullptr);
        const auto left = thumb->GetAbsoluteOffset(Rml::BoxArea::Border) + thumb->GetBox().GetSize(Rml::BoxArea::Border) * 0.5f;
        const auto travel = slider->GetBox().GetSize(Rml::BoxArea::Border).x * 0.7f;
        ASSERT_GT(travel, 10.0f);
        real_context_->ProcessMouseMove(int(left.x), int(left.y), 0);
        real_context_->ProcessMouseButtonDown(0, 0);
        real_context_->ProcessMouseMove(int(left.x + 5), int(left.y), 0);
        real_context_->ProcessMouseMove(int(left.x + travel), int(left.y), 0);
        const auto during_drag = sequencer.plySourceTransport(uuid);
        ASSERT_TRUE(during_drag);
        EXPECT_GT(during_drag->requested_frame, 0u);
        real_context_->ProcessMouseButtonUp(0, 0);
        EXPECT_EQ(sequencer.plySourceTransport(uuid), during_drag);
    }

    TEST_F(ViewportDepthLayoutTest, SideDockHandlesRemainReachableWhenNarrowAndScaled) {
        const auto path = std::filesystem::path(PROJECT_ROOT_PATH) / "src/visualizer/gui/rmlui/resources/viewport_overlay.rml";
        std::ifstream input(path);
        std::string markup((std::istreambuf_iterator<char>(input)), {});
        markup.replace(markup.find("<head>"), 6, "<head><link type=\"text/rcss\" href=\"components.rcss\"/>");
        real_context_ = Rml::CreateContext("viewport_depth_layout_real", {720, 400}, &renderer_);
        ASSERT_NE(real_context_, nullptr);
        auto* doc = real_context_->LoadDocumentFromMemory(markup, rmlSourceUrl(path));
        ASSERT_NE(doc, nullptr);
        lfs::vis::gui::ViewportDepthLayoutTestAccess::attach(overlay_, doc);
        doc->Show();
        lfs::vis::gui::ViewportDepthLayoutTestAccess::bindDockControls(overlay_);
        int toggles = 0;
        lfs::event::ScopedHandler subscription;
        subscription.subscribe<lfs::core::events::ui::ToggleSideDock>([&](const auto&) { ++toggles; });
        for (float scale : {1.0f, 1.5f, 2.0f}) {
            real_context_->SetDensityIndependentPixelRatio(scale);
            for (int width : {360, 720}) {
                real_context_->SetDimensions({int(width * scale), int(400 * scale)});
                overlay_.setToolbarPanels(0.0f, width * scale, 22.0f * scale);
                for (bool collapsed : {false, true}) {
                    overlay_.setSideDocks(true, collapsed, true, !collapsed);
                    real_context_->Update();
                    for (const char* id : {"left-side-dock-toggle", "right-side-dock-toggle"}) {
                        auto* button = doc->GetElementById(id);
                        ASSERT_NE(button, nullptr);
                        ASSERT_TRUE(button->IsVisible());
                        const auto pos = button->GetAbsoluteOffset(Rml::BoxArea::Border);
                        const auto size = button->GetBox().GetSize(Rml::BoxArea::Border);
                        EXPECT_GT(size.x, 0.0f);
                        EXPECT_GT(pos.x, 4.0f * scale);
                        EXPECT_LT(pos.x + size.x, (width - 4.0f) * scale);
                        if (std::string_view(id) == "left-side-dock-toggle") {
                            auto* tools = doc->GetElementById("primary-utility-toolbar");
                            ASSERT_NE(tools, nullptr);
                            EXPECT_LE(pos.x + size.x, tools->GetAbsoluteOffset(Rml::BoxArea::Border).x);
                        }
                        auto* grip = button->QuerySelector(".side-dock-grip");
                        ASSERT_NE(grip, nullptr);
                        const bool is_collapsed = button->IsClassSet("collapsed");
                        EXPECT_EQ(grip->GetDisplay() == Rml::Style::Display::None, is_collapsed);
                        if (!is_collapsed) {
                            auto* arrow = button->QuerySelector(".dock-collapse-arrow");
                            ASSERT_NE(arrow, nullptr);
                            // Pointer focus persists after clicking; only keyboard focus reveals the arrow.
                            button->SetPseudoClass("focus", true);
                            real_context_->Update();
                            EXPECT_NE(grip->GetDisplay(), Rml::Style::Display::None);
                            EXPECT_EQ(arrow->GetDisplay(), Rml::Style::Display::None);
                            Rml::Dictionary key;
                            key["key_identifier"] = int(Rml::Input::KI_SPACE);
                            const int before = toggles;
                            button->DispatchEvent("keydown", key);
                            EXPECT_EQ(toggles, before);
                            button->SetPseudoClass("focus-visible", true);
                            real_context_->Update();
                            EXPECT_EQ(grip->GetDisplay(), Rml::Style::Display::None);
                            EXPECT_NE(arrow->GetDisplay(), Rml::Style::Display::None);
                            button->DispatchEvent("keydown", key);
                            EXPECT_EQ(toggles, before + 1);
                            button->SetPseudoClass("focus-visible", false);
                            button->SetPseudoClass("focus", false);
                            real_context_->Update();
                        }
                        auto* hit = real_context_->GetElementAtPoint(pos + size * 0.5f);
                        while (hit && hit != button)
                            hit = hit->GetParentNode();
                        EXPECT_EQ(hit, button) << id << " scale=" << scale << " width=" << width;
                    }
                }
            }
        }
    }

    TEST_F(ViewportDepthLayoutTest, LocalizedDepthControlsStayOutsideTheAxisCorner) {
        const auto resources = std::filesystem::path(PROJECT_ROOT_PATH) / "src/visualizer/gui";
        const auto path = resources / "rmlui/resources/viewport_overlay.rml";
        std::ifstream input(path);
        const std::string original((std::istreambuf_iterator<char>(input)), {});
        for (const char* locale : {"en", "de", "pl", "es", "fr", "it", "ja", "ko", "zh", "nl", "tr"}) {
            SCOPED_TRACE(locale);
            std::ifstream translations(resources / "resources/locales" / (std::string(locale) + ".json"));
            ASSERT_TRUE(translations);
            const auto labels = nlohmann::json::parse(translations);
            std::string markup = original;
            markup.replace(markup.find("<head>"), 6, "<head><link type=\"text/rcss\" href=\"components.rcss\"/>");
            for (const auto& [binding, key] : std::array{
                     std::pair{"render_modes_label", "toolbar.render_modes"},
                     std::pair{"ui_color_label", "ui.color"}, std::pair{"ui_gray_label", "ui.gray"},
                     std::pair{"ui_near_label", "ui.near"}, std::pair{"ui_far_label", "ui.far"}}) {
                const std::string full_key(key);
                const auto dot = full_key.find('.');
                const auto text = labels.at(full_key.substr(0, dot)).at(full_key.substr(dot + 1)).get<std::string>();
                const std::string token = "{{" + std::string(binding) + "}}";
                for (size_t pos = 0; (pos = markup.find(token, pos)) != std::string::npos; pos += text.size())
                    markup.replace(pos, token.size(), text);
            }
            real_context_ = Rml::CreateContext("viewport_depth_layout_real", {1240, 900}, &renderer_);
            ASSERT_TRUE(real_context_);
            auto* doc = real_context_->LoadDocumentFromMemory(markup, rmlSourceUrl(path));
            ASSERT_TRUE(doc);
            doc->Show();
            auto* bar = doc->GetElementById("depth-view-block");
            bar->SetClass("hidden", false);
            auto* rail = doc->GetElementById("primary-utility-toolbar");
            ASSERT_TRUE(rail);
            // Default side-panel layout: reserve the actual rail plus its gap.
            rail->GetParentNode()->SetProperty("left", "329dp");
            for (const float scale : {1.0f, 1.5f, 2.0f}) {
                real_context_->SetDensityIndependentPixelRatio(scale);
                for (const int width : {920, 1100, 1240, 1600, 1920}) {
                    SCOPED_TRACE(std::format("width={} scale={}", width, scale));
                    real_context_->SetDimensions({int(width * scale), int(900 * scale)});
                    real_context_->Update();
                    lfs::vis::gui::ViewportDepthLayoutTestAccess::attach(overlay_, doc);
                    (void)lfs::vis::gui::ViewportDepthLayoutTestAccess::updateOverlayPanels(overlay_);
                    real_context_->Update();
                    Rml::ElementList controls;
                    bar->QuerySelectorAll(controls, "button, input, select, .viewport-transform-meta__tool, .viewport-transform-axis-label");
                    ASSERT_FALSE(controls.empty());
                    for (auto* control : controls) {
                        if (!control->IsVisible(true))
                            continue;
                        const auto position = control->GetAbsoluteOffset(Rml::BoxArea::Border);
                        const auto size = control->GetBox().GetSize(Rml::BoxArea::Border);
                        EXPECT_LE(position.x + size.x, (width - 114) * scale) << control->GetTagName();
                        auto* panel = bar->QuerySelector(".viewport-transform-panel");
                        ASSERT_TRUE(panel);
                        const auto pp = panel->GetAbsoluteOffset(Rml::BoxArea::Border);
                        const auto ps = panel->GetBox().GetSize(Rml::BoxArea::Border);
                        EXPECT_GE(position.x, pp.x - 0.1f);
                        EXPECT_LE(position.x + size.x, pp.x + ps.x + 0.1f);
                        EXPECT_GE(position.y, pp.y - 0.1f);
                        EXPECT_LE(position.y + size.y, pp.y + ps.y + 0.1f);
                    }
                }
            }
            lfs::vis::gui::ViewportDepthLayoutTestAccess::attach(overlay_, document_);
            Rml::RemoveContext("viewport_depth_layout_real");
            real_context_ = nullptr;
        }
    }

    TEST_F(ViewportDepthLayoutTest, AlignToolbarReservesTheWholeAxisCornerAtEveryWidth) {
        auto wrapper = document_->CreateElement("div");
        wrapper->SetClassNames("toolbar-hcenter align-active");
        auto bar = document_->CreateElement("div");
        bar->SetClassNames("toolbar-container toolbar-row align-toolbar");
        bar->SetProperty("width", "100%");
        bar->SetProperty("height", "40dp");
        auto* panel = wrapper->AppendChild(std::move(bar));
        document_->GetElementById("viewport-content")->AppendChild(std::move(wrapper));
        for (const float scale : {1.0f, 1.5f, 2.0f}) {
            context_->SetDensityIndependentPixelRatio(scale);
            for (const int width : {720, 920, 1240, 1600}) {
                context_->SetDimensions({int(width * scale), int(840 * scale)});
                context_->Update();
                const auto p = panel->GetAbsoluteOffset(Rml::BoxArea::Border);
                const auto s = panel->GetBox().GetSize(Rml::BoxArea::Border);
                EXPECT_LE(p.x + s.x, (width - 121) * scale + 0.1f);
            }
        }
    }

    TEST_F(ViewportDepthLayoutTest, MainToolbarAndViewportPanelsStayReachableAtUiScale) {
        const auto path = std::filesystem::path(PROJECT_ROOT_PATH) /
                          "src/visualizer/gui/rmlui/resources/viewport_overlay.rml";
        std::ifstream input(path);
        std::string markup((std::istreambuf_iterator<char>(input)), {});
        markup.replace(markup.find("<head>"), 6,
                       "<head><link type=\"text/rcss\" href=\"components.rcss\"/>");
        real_context_ = Rml::CreateContext("viewport_depth_layout_real", {1280, 720}, &renderer_);
        ASSERT_NE(real_context_, nullptr);
        auto* const real_document = real_context_->LoadDocumentFromMemory(
            markup, rmlSourceUrl(path));
        ASSERT_NE(real_document, nullptr);
        real_document->Show();
        for (const char* inactive : {"transform_show_rotate", "transform_show_scale"})
            if (auto* element = real_document->QuerySelector(std::format("[data-if='{}']", inactive)))
                element->SetProperty("display", "none");
        lfs::vis::gui::ViewportDepthLayoutTestAccess::attach(overlay_, real_document);
        struct PanelCase {
            const char* id;
            Rml::Element* block;
            Rml::Element* panel;
            Rml::ElementList controls;
        };
        std::vector<PanelCase> cases;
        for (const char* id : {"transform-block", "selection-block", "depth-view-block",
                               "gt-compare-mode-block", "viewport-export-block"}) {
            auto* block = real_document->GetElementById(id);
            ASSERT_NE(block, nullptr) << id;
            auto* panel = block->QuerySelector(".viewport-transform-panel");
            ASSERT_NE(panel, nullptr) << id;
            PanelCase item{id, block, panel, {}};
            panel->QuerySelectorAll(item.controls, "button, input, select");
            ASSERT_FALSE(item.controls.empty()) << id;
            block->SetClass("hidden", true);
            cases.push_back(std::move(item));
        }
        Rml::ElementList toolbar_controls;
        real_document->QuerySelectorAll(toolbar_controls,
                                        "#primary-utility-toolbar .icon-btn, #primary-utility-toolbar .toolbar-drag-handle, "
                                        "#secondary-utility-toolbar .icon-btn, #secondary-utility-toolbar .toolbar-drag-handle");
        ASSERT_FALSE(toolbar_controls.empty());
        Rml::Element* visible_block = nullptr;
        const auto intersects = [](Rml::Element* a, Rml::Element* b) {
            const auto ap = a->GetAbsoluteOffset(Rml::BoxArea::Border), as = a->GetBox().GetSize(Rml::BoxArea::Border);
            const auto bp = b->GetAbsoluteOffset(Rml::BoxArea::Border), bs = b->GetBox().GetSize(Rml::BoxArea::Border);
            return ap.x < bp.x + bs.x && ap.x + as.x > bp.x && ap.y < bp.y + bs.y && ap.y + as.y > bp.y;
        };
        const auto hit = [&](Rml::Element* element) {
            const auto p = element->GetAbsoluteOffset(Rml::BoxArea::Border), s = element->GetBox().GetSize(Rml::BoxArea::Border);
            // A scrub field's drag handle covers its input and takes the press, so the field is the target.
            auto* target = element;
            if (auto* field = element->GetParentNode(); field && field->IsClassSet("transform-drag-field"))
                target = field;
            auto* found = real_context_->GetElementAtPoint({p.x + s.x * 0.5f, p.y + s.y * 0.5f});
            for (; found && found != target; found = found->GetParentNode()) {}
            EXPECT_EQ(found, target) << element->GetId() << " " << element->GetClassNames()
                                     << " @ " << p.x << "," << p.y << " size " << s.x << "," << s.y;
        };
        auto* const primary = real_document->GetElementById("primary-utility-toolbar");
        auto* const secondary = real_document->GetElementById("secondary-utility-toolbar");
        auto* const content = real_document->GetElementById("viewport-content");
        ASSERT_NE(primary, nullptr);
        ASSERT_NE(secondary, nullptr);
        ASSERT_NE(content, nullptr);
        for (const float scale : {1.0f, 1.25f, 1.5f, 2.0f})
            for (const char* position : {"centered", "top", "free"})
                for (const int width : {1280, 1240, 1600, 720})
                    for (const bool split : {false, true}) {
                        SCOPED_TRACE(std::format("scale={} position={} width={} split={}", scale, position, width, split));
                        real_context_->SetDensityIndependentPixelRatio(scale);
                        real_context_->SetDimensions({int(width * scale), int(720 * scale)});
                        content->SetClass("split-view", split);
                        const float half = width * scale * 0.5f;
                        overlay_.setToolbarPanels(0, split ? half : width * scale, 5 * scale,
                                                  split, half, half);
                        lfs::vis::gui::ViewportDepthLayoutTestAccess::setToolbarPosition(overlay_, position);
                        for (const auto& [id, block, panel, controls] : cases) {
                            if (visible_block)
                                visible_block->SetClass("hidden", true);
                            block->SetClass("hidden", false);
                            visible_block = block;
                            real_context_->Update();
                            if (lfs::vis::gui::ViewportDepthLayoutTestAccess::updateOverlayPanels(overlay_))
                                real_context_->Update();
                            EXPECT_FALSE(intersects(panel, primary)) << id;
                            if (!split && std::string(id) != "gt-compare-mode-block") {
                                const auto p = panel->GetAbsoluteOffset(Rml::BoxArea::Border);
                                const auto s = panel->GetBox().GetSize(Rml::BoxArea::Border);
                                if (p.y < 114 * scale && p.y + s.y > 10 * scale)
                                    EXPECT_LE(p.x + s.x, (width - 114) * scale) << id;
                            }
                            if (split)
                                EXPECT_FALSE(intersects(panel, secondary)) << id;
                            for (auto* control : controls)
                                if (control->IsVisible(true))
                                    hit(control);
                        }
                        for (auto* control : toolbar_controls)
                            if (control->IsVisible(true))
                                hit(control);
                    }
    }

    TEST_F(ViewportDepthLayoutTest, SplitResizeAndExitRestoreLayoutWithoutRepeatedInvalidation) {
        for (const int width : {700, 920, 1400}) {
            for (const float divider : {0.3f, 0.5f, 0.7f}) {
                layout(true, 1.0f, divider, width);
                expectClearOfGizmo();
                EXPECT_FALSE(lfs::vis::gui::ViewportDepthLayoutTestAccess::update(overlay_));
                layout(false, 1.0f, divider, width);
                EXPECT_FLOAT_EQ(top(), 5);
            }
        }
    }

    TEST_F(ViewportDepthLayoutTest, DISABLED_InputPerUpdateCost) {
        layout(false);
        auto* field = panel()->AppendChild(document_->CreateElement("div"));
        context_->Update();
        ASSERT_TRUE(field->Focus());
        lfs::vis::gui::PanelInputState input{};
        input.mouse_x = 800;
        input.mouse_y = 500;
        for (const bool drag : {false, true}) {
            input.mouse_down[0] = drag;
            std::array<double, 9> timings{};
            for (auto& elapsed : timings) {
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < 20000; ++i) {
                    lfs::vis::gui::guiFocusState() = {};
                    overlay_.processInput(input);
                }
                elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 20000;
            }
            std::sort(timings.begin(), timings.end());
            RecordProperty(drag ? "drag_update_us" : "idle_update_us", std::to_string(timings[4]));
        }
    }

    TEST_F(ViewportDepthLayoutTest, DISABLED_PerUpdateCost) {
        // Run explicitly before/after under the shared benchmark lock.
        constexpr int updates = 200;
        std::array<double, 9> timings{};
        auto* rail = document_->GetElementById("secondary-utility-toolbar");
        rail->GetParentNode()->RemoveChild(rail);
        layout(true);
        for (auto& elapsed : timings) {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < updates; ++i)
                layout(true, 1.0f, i % 2 ? 0.49f : 0.51f);
            elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / updates;
        }
        std::sort(timings.begin(), timings.end());
        RecordProperty("median_update_us", std::to_string(timings[timings.size() / 2]));
        EXPECT_FALSE(lfs::vis::gui::ViewportDepthLayoutTestAccess::update(overlay_));
    }

    std::string elementText(Rml::Element* element) {
        std::string text;
        for (int i = 0; i < element->GetNumChildren(); ++i) {
            auto* const child = element->GetChild(i);
            if (auto* const node = dynamic_cast<Rml::ElementText*>(child))
                text += node->GetText();
            else
                text += elementText(child);
        }
        return text;
    }

    // The hint is in the document before any overlay model exists. Without a
    // model, data-if does not run, so the hint must start hidden. Once a model
    // is bound, only an empty scene reveals it.
    TEST_F(ViewportDepthLayoutTest, UnboundEmptyStateHintStaysHidden) {
        const auto path = std::filesystem::path(PROJECT_ROOT_PATH) /
                          "src/visualizer/gui/rmlui/resources/viewport_overlay.rml";
        auto* const empty_context = Rml::CreateContext("viewport_empty_state", {1280, 720}, &renderer_);
        ASSERT_NE(empty_context, nullptr);
        auto* const loaded = empty_context->LoadDocument(path.string());
        ASSERT_NE(loaded, nullptr);
        loaded->Show();
        empty_context->Update();
        auto* const hint = loaded->GetElementById("empty-state-hint");
        ASSERT_NE(hint, nullptr);
        EXPECT_EQ(hint->GetDisplay(), Rml::Style::Display::None);
        EXPECT_FALSE(hint->IsVisible(true));

        bool show_empty_state = true;
        std::string title = "Drop files here";
        std::string subtitle = "A splat file";
        std::string import_hint = "Or use File > Import";
        auto constructor = empty_context->CreateDataModel("test_empty");
        ASSERT_TRUE(static_cast<bool>(constructor));
        ASSERT_TRUE(constructor.Bind("show_empty_state", &show_empty_state));
        ASSERT_TRUE(constructor.Bind("empty_state_title", &title));
        ASSERT_TRUE(constructor.Bind("empty_state_subtitle", &subtitle));
        ASSERT_TRUE(constructor.Bind("empty_state_import_hint", &import_hint));
        std::ifstream input(path);
        std::string markup((std::istreambuf_iterator<char>(input)), {});
        const std::string opener = "<body id=\"overlay-body\">";
        const auto body = markup.find(opener);
        ASSERT_NE(body, std::string::npos);
        markup.replace(body, opener.size(), "<body id=\"overlay-body\" data-model=\"test_empty\">");
        auto* const bound = empty_context->LoadDocumentFromMemory(markup, rmlSourceUrl(path));
        ASSERT_NE(bound, nullptr);
        bound->Show();
        empty_context->Update();
        auto* const bound_hint = bound->GetElementById("empty-state-hint");
        ASSERT_NE(bound_hint, nullptr);
        EXPECT_NE(bound_hint->GetDisplay(), Rml::Style::Display::None);
        EXPECT_NE(elementText(bound_hint).find("Drop files here"), std::string::npos);
        EXPECT_EQ(elementText(bound_hint).find("{{"), std::string::npos);

        show_empty_state = false;
        constructor.GetModelHandle().DirtyVariable("show_empty_state");
        empty_context->Update();
        EXPECT_EQ(bound_hint->GetDisplay(), Rml::Style::Display::None);
    }

    TEST_F(ViewportDepthLayoutTest, WrappedEmptyStateSubtitleDoesNotOverlapImportHint) {
        const auto path = std::filesystem::path(PROJECT_ROOT_PATH) /
                          "src/visualizer/gui/rmlui/resources/viewport_overlay.rml";
        std::ifstream input(path);
        std::string markup((std::istreambuf_iterator<char>(input)), {});
        const std::string opener = "<body id=\"overlay-body\">";
        const auto body = markup.find(opener);
        ASSERT_NE(body, std::string::npos);
        markup.replace(body, opener.size(), "<body id=\"overlay-body\" data-model=\"test_empty_wrap\">");

        for (const Rml::Vector2i vp_size : {Rml::Vector2i{1280, 720}, Rml::Vector2i{640, 480}}) {
            const std::string ctx_name =
                "viewport_empty_wrap_" + std::to_string(vp_size.x) + "x" + std::to_string(vp_size.y);
            auto* const ctx = Rml::CreateContext(ctx_name, vp_size, &renderer_);
            ASSERT_NE(ctx, nullptr);

            bool show_empty_state = true;
            std::string title = "Drop files here to get started";
            std::string subtitle =
                "PLY, SOG, SSOG, SPZ, GLB, RAD, USD, COLMAP dataset, video (.mp4, .insv, .osv), .mcap, or Project file";
            std::string import_hint = "Or use File > Import";
            auto constructor = ctx->CreateDataModel("test_empty_wrap");
            ASSERT_TRUE(static_cast<bool>(constructor));
            ASSERT_TRUE(constructor.Bind("show_empty_state", &show_empty_state));
            ASSERT_TRUE(constructor.Bind("empty_state_title", &title));
            ASSERT_TRUE(constructor.Bind("empty_state_subtitle", &subtitle));
            ASSERT_TRUE(constructor.Bind("empty_state_import_hint", &import_hint));

            auto* const doc = ctx->LoadDocumentFromMemory(markup, rmlSourceUrl(path));
            ASSERT_NE(doc, nullptr);
            doc->Show();
            ctx->Update();

            auto* const hint = doc->GetElementById("empty-state-hint");
            ASSERT_NE(hint, nullptr);
            Rml::ElementList titles, subtitles, imports;
            hint->GetElementsByClassName(titles, "empty-state-title");
            hint->GetElementsByClassName(subtitles, "empty-state-subtitle");
            hint->GetElementsByClassName(imports, "empty-state-import");
            ASSERT_EQ(titles.size(), 1u);
            ASSERT_EQ(subtitles.size(), 1u);
            ASSERT_EQ(imports.size(), 1u);

            const float title_bottom = titles[0]->GetAbsoluteTop() + titles[0]->GetOffsetHeight();
            const float subtitle_top = subtitles[0]->GetAbsoluteTop();
            const float subtitle_height = subtitles[0]->GetOffsetHeight();
            const float subtitle_bottom = subtitle_top + subtitle_height;
            const float import_top = imports[0]->GetAbsoluteTop();

            EXPECT_GT(subtitle_height, titles[0]->GetOffsetHeight() * 1.35f)
                << "Subtitle must wrap and measure its full multi-line height at "
                << vp_size.x << "x" << vp_size.y;
            EXPECT_GE(subtitle_top, title_bottom + 6.0f);
            EXPECT_GE(import_top, subtitle_bottom + 8.0f)
                << "Wrapped subtitle overlapped import hint at " << vp_size.x << "x" << vp_size.y
                << " (subtitle_bottom=" << subtitle_bottom << ", import_top=" << import_top << ")";
            Rml::RemoveContext(ctx_name);
        }
    }

    std::string viewportGtMetricsMarkup() {
        const auto path = std::filesystem::path(PROJECT_ROOT_PATH) /
                          "src/visualizer/gui/rmlui/resources/viewport_overlay.rml";
        std::ifstream input(path);
        if (!input.is_open())
            return {};
        const std::string file((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        const std::string opener = "<div id=\"gt-metrics-overlay\"";
        const auto start = file.find(opener);
        if (start == std::string::npos)
            return {};
        int depth = 0;
        for (std::size_t i = start; i < file.size();) {
            const bool div_open = file.compare(i, 4, "<div") == 0 &&
                                  (i + 4 >= file.size() || file[i + 4] == ' ' || file[i + 4] == '>' ||
                                   file[i + 4] == '\n' || file[i + 4] == '\r' || file[i + 4] == '\t');
            if (div_open) {
                ++depth;
                i += 4;
                continue;
            }
            if (file.compare(i, 6, "</div>") == 0) {
                --depth;
                i += 6;
                if (depth == 0)
                    return file.substr(start, i - start);
                continue;
            }
            ++i;
        }
        return {};
    }

    TEST_F(ViewportDepthLayoutTest, PublishedUnavailableCameraMetricsShowsReason) {
        const auto markup = viewportGtMetricsMarkup();
        ASSERT_NE(markup.find("id=\"gt-metrics-training-required\""), std::string::npos);
        ASSERT_NE(markup.find("gt_metrics_training_required"), std::string::npos);
        auto* const metrics_document = context_->LoadDocumentFromMemory(
            "<rml><head></head><body>" + markup + "</body></rml>");
        ASSERT_NE(metrics_document, nullptr);
        metrics_document->Show();
        lfs::vis::gui::ViewportDepthLayoutTestAccess::attach(overlay_, metrics_document);

        struct StoreGuard {
            lfs::vis::gui::RmlViewportOverlay* overlay = nullptr;
            ~StoreGuard() {
                if (overlay)
                    lfs::vis::gui::ViewportDepthLayoutTestAccess::releaseStore(*overlay);
                lfs::vis::app_store().camera_metrics.set(std::nullopt);
                lfs::vis::app_store().gt_metrics_overlay_config.set({});
            }
        } store_guard{&overlay_};

        lfs::vis::app_store().camera_metrics.set(std::nullopt);
        lfs::vis::app_store().gt_metrics_overlay_config.set({});
        (void)lfs::vis::app_store().store().drain_dirty_into_frame();
        lfs::vis::gui::ViewportDepthLayoutTestAccess::bindStore(overlay_);

        lfs::vis::AppStore::GTMetricsOverlayConfig config;
        config.visible = true;
        config.show_ssim = true;
        config.current_camera_id = 17;
        config.x = 24.0f;
        config.y = 32.0f;
        ASSERT_TRUE(lfs::vis::app_store().gt_metrics_overlay_config.set(config));
        ASSERT_TRUE(lfs::vis::app_store().camera_metrics.set(
            lfs::vis::AppStore::CameraMetrics::unavailable(17, 7000, false)));
        ASSERT_TRUE(lfs::vis::app_store().store().drain_dirty_into_frame());

        auto* const training_reason = metrics_document->GetElementById("gt-metrics-training-required");
        auto* const failed_reason = metrics_document->GetElementById("gt-metrics-calculation-failed");
        auto* const psnr = metrics_document->GetElementById("gt-metrics-psnr");
        auto* const overlay = metrics_document->GetElementById("gt-metrics-overlay");
        ASSERT_NE(training_reason, nullptr);
        ASSERT_NE(failed_reason, nullptr);
        ASSERT_NE(psnr, nullptr);
        ASSERT_NE(overlay, nullptr);
        EXPECT_FALSE(overlay->IsClassSet("hidden"));
        EXPECT_FALSE(training_reason->IsClassSet("hidden"));
        EXPECT_TRUE(failed_reason->IsClassSet("hidden"));
        EXPECT_NE(std::string(training_reason->GetInnerRML()).find("gt_metrics_training_required"), std::string::npos);
        EXPECT_EQ(std::string(psnr->GetInnerRML()), "--");

        lfs::vis::AppStore::CameraMetrics available;
        available.camera_id = 17;
        available.iteration = 7000;
        available.psnr = 28.5f;
        available.ssim = 0.91f;
        ASSERT_TRUE(lfs::vis::app_store().camera_metrics.set(available));
        ASSERT_TRUE(lfs::vis::app_store().store().drain_dirty_into_frame());
        EXPECT_TRUE(training_reason->IsClassSet("hidden"));
        EXPECT_TRUE(failed_reason->IsClassSet("hidden"));
        EXPECT_EQ(std::string(psnr->GetInnerRML()), "28.50");
        auto* const ssim = metrics_document->GetElementById("gt-metrics-ssim");
        auto* const ssim_row = metrics_document->GetElementById("gt-metrics-ssim-row");
        ASSERT_NE(ssim, nullptr);
        ASSERT_NE(ssim_row, nullptr);
        EXPECT_FALSE(ssim_row->IsClassSet("hidden"));
        EXPECT_EQ(std::string(ssim->GetInnerRML()), "0.9100");

        ASSERT_TRUE(lfs::vis::app_store().camera_metrics.set(
            lfs::vis::AppStore::CameraMetrics::unavailable(17, 7000, true)));
        ASSERT_TRUE(lfs::vis::app_store().store().drain_dirty_into_frame());
        EXPECT_TRUE(training_reason->IsClassSet("hidden"));
        EXPECT_FALSE(failed_reason->IsClassSet("hidden"));
        EXPECT_NE(std::string(failed_reason->GetInnerRML()).find("gt_metrics_calculation_failed"), std::string::npos);
        EXPECT_EQ(std::string(psnr->GetInnerRML()), "--");
    }

    // Physical window widths at each display scale, so the bar gets as little as 360dp.
    TEST_F(ViewportDepthLayoutTest, SelectionToolbarStaysHorizontalAndInsideItsSpan) {
        using Access = lfs::vis::gui::ViewportDepthLayoutTestAccess;
        auto* const doc = attachRealDocument();
        ASSERT_NE(doc, nullptr);
        auto* const block = doc->GetElementById("selection-block");
        block->SetClass("hidden", false);
        auto* const panel = block->QuerySelector(".viewport-selection-panel");
        auto* const tools = block->QuerySelector(".viewport-selection-tool-group");
        auto* const actions = block->QuerySelector(".viewport-selection-actions");
        auto* const fields = block->QuerySelector(".viewport-selection-depth-fields");
        auto* const near_label = block->QuerySelector(".viewport-selection-depth-near > .viewport-transform-axis-label");
        auto* const far_label = block->QuerySelector(".viewport-selection-depth-far > .viewport-transform-axis-label");
        Rml::String buttons;
        for (int i = 0; i < 9; ++i)
            buttons += "<button class='icon-btn viewport-transform-option viewport-selection-tool'></button>";
        tools->SetInnerRML(buttons);
        doc->GetElementById("primary-utility-toolbar")->SetProperty("width", "56dp");

        const auto left = [](Rml::Element* e) { return e->GetAbsoluteOffset(Rml::BoxArea::Border).x; };
        const auto right = [&](Rml::Element* e) { return left(e) + e->GetBox().GetSize(Rml::BoxArea::Border).x; };
        const auto center_y = [](Rml::Element* e) {
            return e->GetAbsoluteOffset(Rml::BoxArea::Border).y + 0.5f * e->GetBox().GetSize(Rml::BoxArea::Border).y;
        };

        for (const auto& [near_text, far_text] : {std::pair{"Near", "Far"}, std::pair{"Proche", "Éloigné"}}) {
            near_label->SetInnerRML(near_text);
            far_label->SetInnerRML(far_text);
            for (const float scale : {1.0f, 1.5f, 2.0f}) {
                for (const int width : {720, 920, 1280}) {
                    for (const bool split : {false, true}) {
                        SCOPED_TRACE(std::format("{} scale={} width={} split={}", near_text, scale, width, split));
                        fields->SetProperty("display", "flex");
                        real_context_->SetDensityIndependentPixelRatio(scale);
                        real_context_->SetDimensions({width, 720});
                        doc->GetElementById("viewport-content")->SetClass("split-view", split);
                        const float pane = split ? width * 0.5f : width;
                        overlay_.setToolbarPanels(0, pane, 5 * scale, split, pane, pane);
                        real_context_->Update();
                        if (Access::updateOverlayPanels(overlay_))
                            real_context_->Update();
                        EXPECT_FALSE(Access::updateOverlayPanels(overlay_)) << "unchanged geometry moved again";

                        for (auto* const part : {panel, tools, actions, fields}) {
                            EXPECT_GE(left(part), left(block) - 1.0f);
                            EXPECT_LE(right(part), right(block) + 1.0f);
                        }
                        for (auto* const group : {tools, actions}) {
                            for (int i = 1; i < group->GetNumChildren(); ++i) {
                                EXPECT_NEAR(center_y(group->GetChild(i)), center_y(group->GetChild(0)), 1.0f);
                                EXPECT_GE(left(group->GetChild(i)), right(group->GetChild(i - 1)) - 1.0f);
                            }
                            EXPECT_LE(right(group->GetLastChild()), right(group) + 1.0f);
                        }
                        for (const char* const plane : {"near", "far"}) {
                            auto* const slider = doc->GetElementById(std::format("selection-depth-{}-slider", plane));
                            auto* const field = doc->GetElementById(std::format("selection-depth-{}", plane));
                            auto* const label = slider->GetPreviousSibling();
                            float text_width = 0.0f;
                            for (const auto& line : static_cast<Rml::ElementText*>(label->GetFirstChild())->GetLines())
                                text_width = std::max(text_width, float(Rml::ElementUtilities::GetStringWidth(label, line.text)));
                            EXPECT_GE(label->GetBox().GetSize().x, text_width - 1.0f);
                            EXPECT_GE(left(slider), right(label));
                            EXPECT_GE(left(field), right(slider));
                            EXPECT_LE(right(field), right(block) + 1.0f);
                            EXPECT_NEAR(center_y(sliderThumb(slider)), center_y(field), 1.5f * scale);
                        }
                        // One row of buttons and one of depth fields wherever both fit.
                        if (width / scale >= 853.0f) {
                            EXPECT_NEAR(center_y(actions), center_y(tools), 1.0f);
                            EXPECT_FALSE(block->IsClassSet("narrow"));
                        }
                    }
                }
            }
        }
    }

    // Leaving the split view gives the bar less room, which has to count in the same frame.
    TEST_F(ViewportDepthLayoutTest, SelectionBarSettlesInOnePassWhenItsRoomChanges) {
        using Access = lfs::vis::gui::ViewportDepthLayoutTestAccess;
        auto* const doc = attachRealDocument();
        ASSERT_NE(doc, nullptr);
        auto* const block = doc->GetElementById("selection-block");
        block->SetClass("hidden", false);
        block->QuerySelector(".viewport-selection-depth-fields")->SetProperty("display", "flex");
        block->QuerySelector(".viewport-selection-depth-near > .viewport-transform-axis-label")->SetInnerRML("Near");
        block->QuerySelector(".viewport-selection-depth-far > .viewport-transform-axis-label")->SetInnerRML("Far");
        doc->GetElementById("primary-utility-toolbar")->SetProperty("width", "56dp");
        real_context_->SetDimensions({560, 720});
        for (const bool split : {true, false, true}) {
            SCOPED_TRACE(split);
            doc->GetElementById("viewport-content")->SetClass("split-view", split);
            const float pane = split ? 280.0f : 560.0f;
            overlay_.setToolbarPanels(0, pane, 5, split, pane, pane);
            real_context_->Update();
            EXPECT_TRUE(Access::updateOverlayPanels(overlay_));
            real_context_->Update();
            EXPECT_EQ(block->IsClassSet("narrow"), !split);
            EXPECT_FALSE(Access::updateOverlayPanels(overlay_));
        }
    }

    TEST_F(ViewportDepthLayoutTest, SelectionBarStacksBelowTheCompareBar) {
        auto* const doc = attachRealDocument();
        ASSERT_NE(doc, nullptr);
        auto* const block = doc->GetElementById("selection-block");
        auto* const compare = doc->GetElementById("gt-compare-mode-block");
        ASSERT_NE(block, nullptr);
        ASSERT_NE(compare, nullptr);
        block->SetClass("hidden", false);
        const auto update = [&] {
            real_context_->Update();
            if (lfs::vis::gui::ViewportDepthLayoutTestAccess::updateOverlayPanels(overlay_))
                real_context_->Update();
            EXPECT_FALSE(lfs::vis::gui::ViewportDepthLayoutTestAccess::updateOverlayPanels(overlay_));
            return block->GetAbsoluteOffset(Rml::BoxArea::Border).y;
        };

        for (const float scale : {1.0f, 1.5f, 2.0f}) {
            SCOPED_TRACE(scale);
            real_context_->SetDensityIndependentPixelRatio(scale);
            real_context_->SetDimensions({int(1280 * scale), int(720 * scale)});
            overlay_.setToolbarPanels(0, 1280 * scale, 5 * scale);
            EXPECT_FLOAT_EQ(update(), 5 * scale);

            compare->SetClass("hidden", false);
            const float stacked = update();
            EXPECT_GE(stacked, compare->GetAbsoluteOffset(Rml::BoxArea::Border).y +
                                   compare->GetBox().GetSize(Rml::BoxArea::Border).y);
            EXPECT_LT(stacked, 120 * scale);

            compare->SetClass("hidden", true);
            EXPECT_FLOAT_EQ(update(), 5 * scale);
        }
    }

    TEST_F(ViewportDepthLayoutTest, SliderReleaseOutsideOverlayStillDispatchesMouseUp) {
        layout(false);
        auto* const body = document_->GetElementById("viewport-content")->GetParentNode();
        ASSERT_NE(body, nullptr);
        OverlayKeyListener up_listener;
        body->AddEventListener("mouseup", &up_listener, true);

        const auto p = panel()->GetAbsoluteOffset(Rml::BoxArea::Border);
        const auto s = panel()->GetBox().GetSize(Rml::BoxArea::Border);

        lfs::vis::gui::PanelInputState press{};
        press.mouse_x = p.x + s.x * 0.5f;
        press.mouse_y = p.y + s.y * 0.5f;
        press.mouse_down[0] = true;
        press.mouse_clicked[0] = true;
        press.mouse_button_events.push_back({.button = 0, .down = true, .x = press.mouse_x, .y = press.mouse_y});
        overlay_.processInput(press);

        // Move into empty viewport space and release the primary button.
        lfs::vis::gui::PanelInputState release{};
        release.mouse_x = 800.0f;
        release.mouse_y = 600.0f;
        release.mouse_released[0] = true;
        release.mouse_button_events.push_back({.button = 0, .down = false, .x = release.mouse_x, .y = release.mouse_y});
        overlay_.processInput(release);

        EXPECT_EQ(up_listener.presses, 1);
        body->RemoveEventListener("mouseup", &up_listener, true);
    }
} // namespace
