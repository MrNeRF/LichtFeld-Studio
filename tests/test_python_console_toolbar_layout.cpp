/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include <RmlUi/Core.h>
#include <RmlUi/Core/ElementDocument.h>
#include <RmlUi/Core/RenderInterface.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <string>
#include <utility>

namespace {
    // RmlUi parses a document source as a URL, so a Windows drive colon takes its '|' form.
    std::string rmlSourceUrl(const std::filesystem::path& path) {
        return Rml::StringUtilities::Replace(path.generic_string(), ':', '|');
    }

    class StubRenderInterface final : public Rml::RenderInterface {
    public:
        Rml::CompiledGeometryHandle CompileGeometry(Rml::Span<const Rml::Vertex>, Rml::Span<const int>) override {
            return 1;
        }
        void RenderGeometry(Rml::CompiledGeometryHandle, Rml::Vector2f, Rml::TextureHandle) override {}
        void ReleaseGeometry(Rml::CompiledGeometryHandle) override {}
        Rml::TextureHandle LoadTexture(Rml::Vector2i& dimensions, const Rml::String&) override {
            dimensions = {16, 16};
            return 1;
        }
        Rml::TextureHandle GenerateTexture(Rml::Span<const Rml::byte>, Rml::Vector2i) override { return 1; }
        void ReleaseTexture(Rml::TextureHandle) override {}
        void EnableScissorRegion(bool) override {}
        void SetScissorRegion(Rml::Rectanglei) override {}
    };

    class PythonConsoleToolbarLayoutTest : public ::testing::Test {
    protected:
        static std::filesystem::path root() { return PROJECT_ROOT_PATH; }

        static void SetUpTestSuite() {
            ASSERT_TRUE(Rml::Initialise());
            ASSERT_TRUE(Rml::LoadFontFace((root() / "src/visualizer/gui/assets/fonts/Inter-Regular.ttf").string(), true));
        }

        static void TearDownTestSuite() { Rml::Shutdown(); }

        void SetUp() override {
            context_ = Rml::CreateContext("python_console_toolbar_layout", {1280, 720}, &renderer_);
            ASSERT_NE(context_, nullptr);
            const auto path = root() / "src/visualizer/gui/rmlui/resources/python_console_panel.rml";
            std::ifstream file(path);
            ASSERT_TRUE(file.is_open());
            const std::string markup{std::istreambuf_iterator<char>(file), {}};
            document_ = context_->LoadDocumentFromMemory(markup, rmlSourceUrl(path));
            ASSERT_NE(document_, nullptr);
            document_->Show();
        }

        void TearDown() override { Rml::RemoveContext("python_console_toolbar_layout"); }

        // The visible height of an element, clipped by every ancestor that hides overflow.
        float visibleHeight(Rml::Element* element) {
            float top = element->GetAbsoluteOffset(Rml::BoxArea::Border).y;
            float bottom = top + element->GetBox().GetSize(Rml::BoxArea::Border).y;
            for (auto* parent = element->GetParentNode(); parent; parent = parent->GetParentNode()) {
                if (parent->GetProperty<int>("overflow-y") == static_cast<int>(Rml::Style::Overflow::Visible))
                    continue;
                const float clip_top = parent->GetAbsoluteOffset(Rml::BoxArea::Padding).y;
                top = std::max(top, clip_top);
                bottom = std::min(bottom, clip_top + parent->GetClientHeight());
            }
            return std::max(0.0f, bottom - top);
        }

        void expectToolbarVisible() {
            for (const auto* id : {"new-button", "load-button", "save-button", "kind-button", "run-button"}) {
                SCOPED_TRACE(id);
                auto* button = document_->GetElementById(id);
                ASSERT_NE(button, nullptr);
                EXPECT_GE(visibleHeight(button), button->GetBox().GetSize(Rml::BoxArea::Border).y - 0.5f);
                EXPECT_GT(button->GetBox().GetSize(Rml::BoxArea::Border).y, 0.0f);
            }
        }

        inline static StubRenderInterface renderer_;
        Rml::Context* context_ = nullptr;
        Rml::ElementDocument* document_ = nullptr;
    };

    TEST_F(PythonConsoleToolbarLayoutTest, ToolbarIsVisibleInPythonMode) {
        for (const int width : {1280, 420}) {
            SCOPED_TRACE(width);
            context_->SetDimensions({width, 720});
            context_->Update();
            expectToolbarVisible();
        }
    }

    // Shader mode shows the shader controls under the toolbar. The toolbar row,
    // including the button that switches back to Python, must stay visible.
    TEST_F(PythonConsoleToolbarLayoutTest, ToolbarStaysVisibleInShaderMode) {
        auto* shader_controls = document_->GetElementById("shader-controls");
        ASSERT_NE(shader_controls, nullptr);
        shader_controls->SetProperty("display", "block");
        for (const int width : {1280, 420}) {
            for (const float scale : {1.0f, 2.0f}) {
                SCOPED_TRACE(width);
                SCOPED_TRACE(scale);
                context_->SetDimensions({width, 720});
                context_->SetDensityIndependentPixelRatio(scale);
                context_->Update();
                ASSERT_GT(shader_controls->GetBox().GetSize(Rml::BoxArea::Border).y, 0.0f);
                expectToolbarVisible();
            }
        }
    }

    // The run button and the run status take their text from the locale and the
    // console mode, e.g. "Compile and Apply" and "No shader asset" in shader mode.
    // Neither may cut its text off.
    TEST_F(PythonConsoleToolbarLayoutTest, RunLabelsAreNotCutOff) {
        auto* run_button = document_->GetElementById("run-button");
        auto* run_status = document_->GetElementById("run-status");
        ASSERT_NE(run_button, nullptr);
        ASSERT_NE(run_status, nullptr);
        const std::pair<const char*, const char*> labels[] = {
            {"Run", "Python"},
            {"Ausführen", "Wird ausgeführt..."},
            {"Compile and Apply", "No shader asset"},
            {"Kompilieren und anwenden", "Sin recurso de sombreador"},
        };
        for (const auto& [run, status] : labels) {
            run_button->SetInnerRML(run);
            run_status->SetInnerRML(status);
            for (const int width : {1280, 420}) {
                SCOPED_TRACE(run);
                SCOPED_TRACE(width);
                context_->SetDimensions({width, 720});
                context_->Update();
                for (auto* element : {run_button, run_status})
                    EXPECT_LE(element->GetScrollWidth(), element->GetClientWidth() + 0.5f) << element->GetId();
            }
        }
    }
} // namespace
