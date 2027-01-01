/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/panels/python_console_panel.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "gui/editor/python_editor.hpp"
#include "gui/gui_focus_state.hpp"
#include "gui/gui_manager.hpp"
#include "gui/panel_layout.hpp"
#include "gui/rmlui/elements/python_editor_element.hpp"
#include "gui/rmlui/elements/terminal_element.hpp"
#include "gui/rmlui/rml_panel_host.hpp"
#include "gui/rmlui/rmlui_manager.hpp"
#include "gui/string_keys.hpp"
#include "gui/terminal/terminal_input.hpp"
#include "gui/terminal/terminal_widget.hpp"
#include "gui/utils/native_file_dialog.hpp"
#include "input/input_controller.hpp"
#include "input/sdl_key_mapping.hpp"
#include "python/python_runtime.hpp"
#include "visualizer_impl.hpp"
#include <algorithm>

#include <RmlUi/Core.h>
#include <RmlUi/Core/ElementDocument.h>
#include <RmlUi/Core/Elements/ElementFormControlInput.h>
#include <RmlUi/Core/Elements/ElementFormControlSelect.h>
#include <RmlUi/Core/Event.h>
#include <RmlUi/Core/EventListener.h>
#include <RmlUi/Core/StringUtilities.h>
#include <SDL3/SDL_clipboard.h>
#include <SDL3/SDL_scancode.h>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string_view>
#include <thread>
#include <utility>

#include "python/python_compat.hpp"
#include <filesystem>
#include <mutex>

#include "python/gil.hpp"

#include "core/executable_path.hpp"
#include "core/number_format.hpp"
#include "core/services.hpp"
#include "python/package_manager.hpp"
#include "python/python_runtime.hpp"
#include "python/runner.hpp"
#include "scene/scene_manager.hpp"

namespace {
    std::once_flag g_console_init_once;
    std::once_flag g_syspath_init_once;
    lfs::vis::gui::panels::PythonConsoleState* g_python_console_state = nullptr;

    bool should_block_editor_input(const lfs::vis::editor::PythonEditor* editor,
                                   lfs::vis::gui::panels::PythonConsoleState& state) {
        bool block_editor_input = false;

        if (const auto* terminal = state.getTerminal()) {
            block_editor_input |= terminal->isFocused();
        }

        // Ignore the editor's own capture state; only external text widgets should lock it out.
        if (!editor || !editor->isFocused()) {
            block_editor_input |= lfs::vis::gui::guiFocusState().want_text_input;
        }

        return block_editor_input;
    }

    void format_editor_script(lfs::vis::gui::panels::PythonConsoleState& state) {
        auto* editor = state.getEditor();
        if (!editor || editor->document().kind != lfs::vis::editor::DocumentKind::Python) {
            return;
        }

        const std::string original = editor->getText();
        const auto result = lfs::python::format_python_code(original);
        if (!result.success) {
            editor->refreshSyntaxDiagnostics();
            if (!result.error.empty()) {
                state.addError(LOCF(lichtfeld::Strings::PythonConsole::FORMAT_ERROR, result.error));
            }
            return;
        }

        if (result.code != original) {
            editor->setText(result.code);
            state.setModified(true);
        }

        editor->focus();
    }

    void clean_editor_script(lfs::vis::gui::panels::PythonConsoleState& state) {
        auto* editor = state.getEditor();
        if (!editor || editor->document().kind != lfs::vis::editor::DocumentKind::Python) {
            return;
        }

        const std::string original = editor->getText();
        const auto result = lfs::python::clean_python_code(original);
        if (!result.success) {
            editor->refreshSyntaxDiagnostics();
            if (!result.error.empty()) {
                state.addError(LOCF(lichtfeld::Strings::PythonConsole::CLEANUP_ERROR, result.error));
            }
            return;
        }

        if (result.code != original) {
            editor->setText(result.code);
            state.setModified(true);
        }

        editor->focus();
    }

    void execute_python_code(const std::string& code,
                             lfs::vis::gui::panels::PythonConsoleState& state);
    void reset_python_state(lfs::vis::gui::panels::PythonConsoleState& state);
    bool load_script(const std::filesystem::path& path,
                     lfs::vis::gui::panels::PythonConsoleState& state);
    void open_script_dialog(lfs::vis::gui::panels::PythonConsoleState& state);
    void save_script_dialog(lfs::vis::gui::panels::PythonConsoleState& state);
    void save_current_script(lfs::vis::gui::panels::PythonConsoleState& state);

    struct RmlPythonConsolePane;

    void handle_console_event(RmlPythonConsolePane& pane, Rml::Event& event);

    struct ConsolePaneListener : Rml::EventListener {
        RmlPythonConsolePane* owner = nullptr;
        void ProcessEvent(Rml::Event& event) override {
            if (owner)
                handle_console_event(*owner, event);
        }
    };

    enum class ConsolePopover {
        None,
        Outline,
        Breadcrumbs,
        Folds,
    };

    struct ElementBounds {
        float x = 0.0f;
        float y = 0.0f;
        float width = 0.0f;
        float height = 0.0f;
    };

    struct PackageRefreshState {
        std::atomic<bool> ready{false};
        std::mutex mutex;
        std::vector<lfs::python::PackageInfo> packages;
        std::string error;
    };

    struct PendingConsoleAction {
        std::string action;
        int data_index = -1;
    };

    struct RmlPythonConsolePane {
        RmlPythonConsolePane() { listener.owner = this; }

        std::unique_ptr<lfs::vis::gui::RmlPanelHost> host;
        lfs::vis::gui::RmlUIManager* manager = nullptr;
        Rml::ElementDocument* document = nullptr;
        lfs::vis::gui::PythonEditorElement* editor_view = nullptr;
        lfs::vis::gui::TerminalElement* output_view = nullptr;
        lfs::vis::gui::TerminalElement* repl_view = nullptr;

        Rml::Element* toolbar_el = nullptr;
        Rml::Element* script_label_el = nullptr;
        Rml::Element* reload_button_el = nullptr;
        Rml::Element* vim_button_el = nullptr;
        Rml::Element* stop_button_el = nullptr;
        Rml::Element* clear_button_el = nullptr;
        Rml::Element* run_status_el = nullptr;
        Rml::Element* syntax_status_el = nullptr;
        Rml::Element* outline_button_el = nullptr;
        Rml::Element* breadcrumb_button_el = nullptr;
        Rml::Element* fold_button_el = nullptr;
        Rml::Element* font_status_el = nullptr;
        Rml::Element* editor_panel_el = nullptr;
        Rml::Element* splitter_el = nullptr;
        Rml::Element* bottom_panel_el = nullptr;
        Rml::Element* output_panel_el = nullptr;
        Rml::Element* repl_panel_el = nullptr;
        Rml::Element* packages_panel_el = nullptr;
        Rml::Element* output_tab_el = nullptr;
        Rml::Element* repl_tab_el = nullptr;
        Rml::Element* packages_tab_el = nullptr;
        Rml::Element* outline_menu_el = nullptr;
        Rml::Element* breadcrumb_menu_el = nullptr;
        Rml::Element* fold_menu_el = nullptr;

        Rml::Element* packages_refresh_button = nullptr;
        Rml::ElementFormControlInput* packages_search_input = nullptr;
        Rml::Element* packages_status_label = nullptr;
        Rml::Element* packages_table_el = nullptr;
        Rml::Element* packages_body_el = nullptr;
        Rml::Element* packages_empty_el = nullptr;

        ConsolePaneListener listener;
        bool listeners_attached = false;
        bool splitter_dragging = false;
        ConsolePopover active_popover = ConsolePopover::None;
        std::vector<PendingConsoleAction> pending_actions;
        std::string shader_assets_rml;
        std::string shader_parameters_rml;
        std::string shader_name_identity;
        std::uint64_t shader_generation = 0, shader_locale = 0;
        lfs::core::Uuid shader_document;
        bool can_stop_shader = false;
        std::uint64_t binding_generation = 0;
        lfs::core::Uuid binding_document;
        float panel_x = 0.0f;
        float panel_y = 0.0f;
        float panel_w = 0.0f;
        float panel_h = 0.0f;
        float last_editor_h = -1.0f;
        float last_bottom_h = -1.0f;
        float last_font_size = -1.0f;

        std::vector<lfs::python::PackageInfo> packages;
        std::shared_ptr<PackageRefreshState> pending_packages_refresh;
        bool packages_loading = false;
        bool packages_loaded_once = false;
        bool packages_view_dirty = true;
        std::size_t packages_visible_count = 0;
        std::string packages_search_filter;
        std::string rendered_packages_filter;
        std::string packages_error;
        std::string last_packages_body_rml;
        std::string last_outline_rml;
        std::string last_breadcrumb_rml;
        std::string last_fold_rml;
    };

    RmlPythonConsolePane g_console_pane;

    constexpr float MIN_PANE_HEIGHT = 100.0f;
    constexpr float SPLITTER_THICKNESS = 6.0f;
    float g_splitter_ratio = 0.6f;

    void clear_console_document_cache(RmlPythonConsolePane& pane) {
        pane.document = nullptr;
        pane.shader_assets_rml.clear();
        pane.shader_parameters_rml.clear();
        pane.shader_name_identity.clear();
        pane.shader_generation = 0;
        pane.editor_view = nullptr;
        pane.output_view = nullptr;
        pane.repl_view = nullptr;
        pane.toolbar_el = nullptr;
        pane.script_label_el = nullptr;
        pane.reload_button_el = nullptr;
        pane.vim_button_el = nullptr;
        pane.stop_button_el = nullptr;
        pane.clear_button_el = nullptr;
        pane.run_status_el = nullptr;
        pane.syntax_status_el = nullptr;
        pane.outline_button_el = nullptr;
        pane.breadcrumb_button_el = nullptr;
        pane.fold_button_el = nullptr;
        pane.font_status_el = nullptr;
        pane.editor_panel_el = nullptr;
        pane.splitter_el = nullptr;
        pane.bottom_panel_el = nullptr;
        pane.output_panel_el = nullptr;
        pane.repl_panel_el = nullptr;
        pane.packages_panel_el = nullptr;
        pane.output_tab_el = nullptr;
        pane.repl_tab_el = nullptr;
        pane.packages_tab_el = nullptr;
        pane.outline_menu_el = nullptr;
        pane.breadcrumb_menu_el = nullptr;
        pane.fold_menu_el = nullptr;
        pane.packages_refresh_button = nullptr;
        pane.packages_search_input = nullptr;
        pane.packages_status_label = nullptr;
        pane.packages_table_el = nullptr;
        pane.packages_body_el = nullptr;
        pane.packages_empty_el = nullptr;
        pane.listeners_attached = false;
        pane.splitter_dragging = false;
        pane.active_popover = ConsolePopover::None;
        pane.pending_actions.clear();
        pane.last_editor_h = -1.0f;
        pane.last_bottom_h = -1.0f;
        pane.last_font_size = -1.0f;
        pane.packages_view_dirty = true;
        pane.packages_visible_count = 0;
        pane.rendered_packages_filter.clear();
        pane.last_packages_body_rml.clear();
        pane.last_outline_rml.clear();
        pane.last_breadcrumb_rml.clear();
        pane.last_fold_rml.clear();
    }

    void reset_rml_python_console_pane(RmlPythonConsolePane& pane) {
        clear_console_document_cache(pane);
        pane.host.reset();
        pane.manager = nullptr;
    }

    float console_font_size(const lfs::vis::gui::panels::PythonConsoleState& state) {
        return std::round(std::clamp(14.0f * state.getFontScale(), 12.0f, 34.0f));
    }

    void mark_dirty(RmlPythonConsolePane& pane) {
        if (pane.host)
            pane.host->markContentDirty();
    }

    void set_class(RmlPythonConsolePane& pane,
                   Rml::Element* el,
                   const char* class_name,
                   const bool enabled) {
        if (!el || el->IsClassSet(class_name) == enabled)
            return;
        el->SetClass(class_name, enabled);
        mark_dirty(pane);
    }

    void set_disabled(RmlPythonConsolePane& pane, Rml::Element* el, const bool disabled) {
        if (!el)
            return;

        bool changed = false;
        if (el->IsClassSet("disabled") != disabled) {
            el->SetClass("disabled", disabled);
            changed = true;
        }

        if (el->HasAttribute("disabled") != disabled) {
            if (disabled)
                el->SetAttribute("disabled", "disabled");
            else
                el->RemoveAttribute("disabled");
            changed = true;
        }

        if (changed)
            mark_dirty(pane);
    }

    bool set_cached_property(RmlPythonConsolePane& pane,
                             Rml::Element* el,
                             const char* property,
                             const std::string& value,
                             const char* cache_attr) {
        if (!el || el->GetAttribute<Rml::String>(cache_attr, "") == value)
            return false;
        el->SetProperty(property, value);
        el->SetAttribute(cache_attr, value);
        mark_dirty(pane);
        return true;
    }

    void set_display(RmlPythonConsolePane& pane,
                     Rml::Element* el,
                     const bool visible,
                     const char* display = "block") {
        set_cached_property(pane, el, "display", visible ? display : "none", "data-lfs-display");
    }

    void set_text(RmlPythonConsolePane& pane, Rml::Element* el, const std::string& text) {
        if (!el || el->GetAttribute<Rml::String>("data-lfs-text", "") == text)
            return;
        el->SetInnerRML(Rml::StringUtilities::EncodeRml(text));
        el->SetAttribute("data-lfs-text", text);
        mark_dirty(pane);
    }

    std::string get_clipboard_text() {
        char* text = SDL_GetClipboardText();
        std::string result = text ? text : "";
        SDL_free(text);
        return result;
    }

    void set_clipboard_text(const std::string& text) {
        SDL_SetClipboardText(text.c_str());
    }

    void show_terminal_context_menu(lfs::vis::terminal::TerminalWidget& terminal,
                                    const float screen_x,
                                    const float screen_y) {
        auto* gui = lfs::vis::services().guiOrNull();
        if (!gui)
            return;

        const std::string selection = terminal.getSelection();
        const bool has_selection = !selection.empty();
        const bool read_only = terminal.isReadOnly();

        std::vector<lfs::vis::gui::ContextMenuItem> items;
        if (has_selection) {
            items.push_back(lfs::vis::gui::ContextMenuItem{
                .label = lfs::event::LocalizationManager::getInstance().get("common.copy"),
                .action = "copy"});
        }
        items.push_back(lfs::vis::gui::ContextMenuItem{
            .label = lfs::event::LocalizationManager::getInstance().get("common.copy_all"),
            .action = "copy-all",
            .separator_before = has_selection,
        });
        if (!read_only) {
            items.push_back(lfs::vis::gui::ContextMenuItem{
                .label = lfs::event::LocalizationManager::getInstance().get("common.paste"),
                .action = "paste",
                .separator_before = !items.empty(),
            });
        }

        auto* terminal_ptr = &terminal;
        gui->globalContextMenu().request(
            std::move(items),
            screen_x,
            screen_y,
            [terminal_ptr](const std::string_view action) {
                if (action == "copy") {
                    const std::string current_selection = terminal_ptr->getSelection();
                    if (!current_selection.empty())
                        set_clipboard_text(current_selection);
                } else if (action == "copy-all") {
                    const std::string text = terminal_ptr->getAllText();
                    if (!text.empty())
                        set_clipboard_text(text);
                } else if (action == "paste" && !terminal_ptr->isReadOnly()) {
                    terminal_ptr->paste(get_clipboard_text());
                }
            });
    }

    bool can_stop_python_work(lfs::vis::gui::panels::PythonConsoleState& state) {
        return lfs::python::has_frame_callback() ||
               lfs::python::has_scene_time_callback() ||
               state.isScriptRunning() ||
               (state.getOutputTerminal() && state.getOutputTerminal()->is_running()) ||
               lfs::python::PackageManager::instance().has_running_operation();
    }

    void stop_python_work(lfs::vis::gui::panels::PythonConsoleState& state) {
        if (lfs::python::has_frame_callback())
            lfs::python::clear_frame_callback();
        if (lfs::python::has_scene_time_callback())
            lfs::python::clear_scene_time_callback();
        if (state.isScriptRunning())
            state.interruptScript();
        if (lfs::python::PackageManager::instance().has_running_operation())
            lfs::python::PackageManager::instance().cancel_async();
        if (auto* output = state.getOutputTerminal())
            output->interrupt();
    }

    void new_script(lfs::vis::gui::panels::PythonConsoleState& state) {
        if (auto* editor = state.getEditor()) {
            editor->newDocument("", editor->document().kind);
        }
        state.setScriptPath({});
        state.setModified(false);
    }

    bool package_matches_filter(const lfs::python::PackageInfo& pkg, const std::string& filter) {
        if (filter.empty())
            return true;
        return pkg.name.find(filter) != std::string::npos ||
               pkg.version.find(filter) != std::string::npos ||
               pkg.path.find(filter) != std::string::npos;
    }

    Rml::Element* find_action_target(Rml::Element* target) {
        while (target) {
            if (!target->GetAttribute<Rml::String>("data-action", "").empty())
                return target;
            target = target->GetParentNode();
        }
        return nullptr;
    }

    int data_index(Rml::Element* el) {
        return el ? el->GetAttribute<int>("data-index", -1) : -1;
    }

    void attach_action_listeners(RmlPythonConsolePane& pane, Rml::Element* root) {
        if (!root)
            return;

        if (!root->GetAttribute<Rml::String>("data-action", "").empty())
            root->AddEventListener(Rml::EventId::Click, &pane.listener);

        const int child_count = root->GetNumChildren();
        for (int i = 0; i < child_count; ++i)
            attach_action_listeners(pane, root->GetChild(i));
    }

    void request_packages_refresh(RmlPythonConsolePane& pane) {
        if (pane.packages_loading)
            return;
        auto refresh = std::make_shared<PackageRefreshState>();
        pane.packages_loading = true;
        pane.packages_loaded_once = true;
        pane.packages_error.clear();
        pane.pending_packages_refresh = refresh;
        std::thread([refresh] {
            std::vector<lfs::python::PackageInfo> packages;
            std::string error;
            try {
                packages = lfs::python::PackageManager::instance().list_installed();
            } catch (const std::exception& e) {
                error = e.what();
            } catch (...) {
                error = "Unknown package refresh error";
            }

            {
                std::lock_guard lock(refresh->mutex);
                refresh->packages = std::move(packages);
                refresh->error = std::move(error);
            }
            refresh->ready.store(true);
        }).detach();
        mark_dirty(pane);
    }

    void cache_console_elements(RmlPythonConsolePane& pane) {
        auto* doc = pane.document;
        if (!doc)
            return;

        pane.toolbar_el = doc->GetElementById("python-console-toolbar");
        pane.script_label_el = doc->GetElementById("script-label");
        pane.reload_button_el = doc->GetElementById("reload-button");
        pane.vim_button_el = doc->GetElementById("vim-button");
        pane.stop_button_el = doc->GetElementById("stop-button");
        pane.clear_button_el = doc->GetElementById("clear-button");
        pane.run_status_el = doc->GetElementById("run-status");
        pane.syntax_status_el = doc->GetElementById("syntax-status");
        pane.outline_button_el = doc->GetElementById("outline-button");
        pane.breadcrumb_button_el = doc->GetElementById("breadcrumb-button");
        pane.fold_button_el = doc->GetElementById("fold-button");
        pane.font_status_el = doc->GetElementById("font-status");
        pane.editor_panel_el = doc->GetElementById("editor-panel");
        pane.splitter_el = doc->GetElementById("python-splitter");
        pane.bottom_panel_el = doc->GetElementById("bottom-panel");
        pane.output_panel_el = doc->GetElementById("output-panel");
        pane.repl_panel_el = doc->GetElementById("terminal-panel");
        pane.packages_panel_el = doc->GetElementById("packages-panel");
        pane.output_tab_el = doc->GetElementById("tab-output");
        pane.repl_tab_el = doc->GetElementById("tab-terminal");
        pane.packages_tab_el = doc->GetElementById("tab-packages");
        pane.outline_menu_el = doc->GetElementById("outline-menu");
        pane.breadcrumb_menu_el = doc->GetElementById("breadcrumb-menu");
        pane.fold_menu_el = doc->GetElementById("fold-menu");
        pane.editor_view = dynamic_cast<lfs::vis::gui::PythonEditorElement*>(
            doc->GetElementById("python-editor-view"));
        pane.output_view = dynamic_cast<lfs::vis::gui::TerminalElement*>(
            doc->GetElementById("python-output-terminal"));
        pane.repl_view = dynamic_cast<lfs::vis::gui::TerminalElement*>(
            doc->GetElementById("python-repl-terminal"));

        pane.packages_refresh_button = doc->GetElementById("packages-refresh");
        pane.packages_search_input = dynamic_cast<Rml::ElementFormControlInput*>(
            doc->GetElementById("packages-search"));
        pane.packages_status_label = doc->GetElementById("packages-status");
        pane.packages_table_el = doc->GetElementById("packages-table");
        pane.packages_body_el = doc->GetElementById("packages-body");
        pane.packages_empty_el = doc->GetElementById("packages-empty");
    }

    bool ensure_console_pane(RmlPythonConsolePane& pane, lfs::vis::gui::RmlUIManager* manager) {
        if (!manager || !manager->isInitialized())
            return false;

        if (pane.manager != manager) {
            reset_rml_python_console_pane(pane);
            pane.manager = manager;
        }

        if (!pane.host) {
            pane.host = std::make_unique<lfs::vis::gui::RmlPanelHost>(
                manager, "python_console_panel", "rmlui/python_console_panel.rml");
        }

        if (!pane.host->ensureDocumentLoaded())
            return false;

        auto* doc = pane.host->getDocument();
        if (pane.document != doc) {
            clear_console_document_cache(pane);
            pane.document = doc;
            cache_console_elements(pane);
        }

        if (!pane.document)
            return false;

        if (!pane.listeners_attached) {
            pane.document->AddEventListener(Rml::EventId::Click, &pane.listener);
            pane.document->AddEventListener(Rml::EventId::Change, &pane.listener);
            attach_action_listeners(pane, pane.document);
            if (pane.packages_search_input) {
                pane.packages_search_input->AddEventListener("input", &pane.listener);
                pane.packages_search_input->AddEventListener("change", &pane.listener);
            }
            pane.listeners_attached = true;
        }

        return pane.editor_view && pane.output_view && pane.repl_view;
    }

    lfs::vis::shaders::ShaderService* shader_service() {
        auto* viewer = dynamic_cast<lfs::vis::VisualizerImpl*>(lfs::python::get_visualizer());
        return viewer ? viewer->getShaderService() : nullptr;
    }

    std::string shader_status_text(const lfs::vis::shaders::ShaderStatus& status) {
        using lfs::vis::shaders::ShaderState;
        std::string text = status.state == ShaderState::Unbound ? LOC("shader.unbound") : LOC("shader.bound");
        if (status.compiling)
            text += std::string(" · ") + LOC("shader.compiling");
        else if (!status.pending.empty())
            text += std::string(" · ") + LOC("shader.queued");
        else if (status.state == ShaderState::Applied)
            text += std::string(" · ") + LOC("shader.applied");
        else if (status.state == ShaderState::Failed || status.state == ShaderState::Blocked)
            text += std::string(" · ") + LOC("shader.failed");
        if (status.displayed_revision && status.displayed_revision != status.revision)
            text += std::string(" · ") + LOCF("shader.last_good", status.displayed_revision);
        return text;
    }

    void handle_shader_action(RmlPythonConsolePane& pane,
                              lfs::vis::gui::panels::PythonConsoleState& state,
                              const PendingConsoleAction& pending) {
        using namespace lfs::vis;
        auto* service = shader_service();
        auto* editor = state.getEditor();
        if (!service || !editor) {
            state.addError(LOC("shader.unavailable"));
            return;
        }
        const auto report = [&](const auto& result) {
            if (!result)
                state.addError(LOCF("shader.operation_failed", std::string(result.error().user_message())));
        };
        const auto doc = editor->document();
        const auto& action = pending.action;
        if (action == "shader-global") {
            editor->setShaderTarget({});
        } else if (action == "shader-reveal") {
            report(editor->setDocumentTarget(editor->document().id, {shaders::ShaderSlot::Kind::Reveal, {}}, *service));
        } else if (action == "shader-node") {
            auto* viewer = dynamic_cast<VisualizerImpl*>(lfs::python::get_visualizer());
            auto* scene_manager = viewer ? viewer->getSceneManager() : nullptr;
            const auto ids = scene_manager ? scene_manager->getSelectedNodeIds() : std::vector<lfs::core::NodeId>{};
            const auto* node = ids.size() == 1 ? scene_manager->getScene().getNodeById(ids.front()) : nullptr;
            if (!node || node->type != lfs::core::NodeType::SPLAT) {
                state.addError(LOC("shader.select_splat"));
                return;
            }
            editor->setShaderTarget({shaders::ShaderSlot::Kind::Node, node->uuid});
        } else if (action == "shader-open") {
            auto* select = dynamic_cast<Rml::ElementFormControlSelect*>(pane.document->GetElementById("shader-assets"));
            const auto id = select ? lfs::core::Uuid::from_string(select->GetValue()) : std::nullopt;
            if (id) {
                for (const auto& asset : service->assets())
                    if (asset.id == *id)
                        editor->openShaderAsset(asset);
            }
        } else if (doc.shader_asset) {
            if (action == "shader-rename") {
                auto* name = dynamic_cast<Rml::ElementFormControlInput*>(pane.document->GetElementById("shader-name"));
                if (name)
                    report(service->command(shaders::RenameShader{*doc.shader_asset, name->GetValue()}));
            } else if (action == "shader-bind") {
                report(service->command(shaders::BindShader{doc.target, *doc.shader_asset}));
            } else if (action == "shader-unbind") {
                if (service->boundAsset(doc.target) == doc.shader_asset)
                    report(service->command(shaders::UnbindShader{doc.target, doc.shader_asset}));
            } else if (action == "shader-remove") {
                report(editor->removeShaderAsset(*service));
            } else if (action == "shader-param") {
                const auto status = service->status(*doc.shader_asset);
                if (!status || pending.data_index < 0 ||
                    static_cast<std::size_t>(pending.data_index) >= status->parameters.size())
                    return;
                const auto& param = status->parameters[pending.data_index];
                std::array<float, 4> values{};
                for (std::uint32_t component = 0; component < param.components; ++component) {
                    auto* input = dynamic_cast<Rml::ElementFormControlInput*>(pane.document->GetElementById(
                        std::format("shader-param-{}-{}", pending.data_index, component)));
                    if (!input)
                        return;
                    const auto value = input->GetValue();
                    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), values[component]);
                    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
                        state.addError(LOC("shader.invalid_value"));
                        return;
                    }
                }
                report(service->command(
                    shaders::SetShaderParameter{*doc.shader_asset,
                                                param.name,
                                                std::vector<float>(values.begin(), values.begin() + param.components),
                                                {}}));
            }
        }
        mark_dirty(pane);
    }

    void sync_shader_dom(RmlPythonConsolePane& pane, lfs::vis::gui::panels::PythonConsoleState& state) {
        using namespace lfs::vis;
        auto* editor = state.getEditor();
        if (!editor || !pane.document)
            return;
        const auto doc = editor->document();
        const bool shader = doc.kind == editor::DocumentKind::Shader;
        set_text(pane, pane.document->GetElementById("kind-button"), shader ? LOC("editor.shader") : LOC("editor.python"));
        const auto label = [&](const char* id, const char* text) { set_text(pane, pane.document->GetElementById(id), text); };
        label("run-button", shader ? LOC("shader.compile_apply") : LOC(lichtfeld::Strings::PythonConsole::RUN));
        set_display(pane, pane.document->GetElementById("shader-controls"), shader);
        set_display(pane, pane.document->GetElementById("stop-python-button"), shader && can_stop_python_work(state));
        for (const auto* id : {"format-button", "outline-button", "breadcrumb-button", "fold-button"}) {
            auto* control = pane.document->GetElementById(id);
            set_disabled(pane, control, shader);
            if (control)
                control->SetAttribute("title", shader ? LOC("editor.python_only") : "");
        }
        auto* service = shader_service();
        const auto generation = service ? service->generation() : 0;
        const auto locale = lfs::event::LocalizationManager::getInstance().getCurrentLanguageGeneration();
        const bool shader_changed = pane.shader_generation != generation || pane.shader_document != doc.id || pane.shader_locale != locale;
        if (pane.binding_generation != generation || pane.binding_document != doc.id) {
            pane.can_stop_shader = service && editor->hasShaderBinding(*service);
            pane.binding_generation = generation;
            pane.binding_document = doc.id;
        }
        const bool can_stop_shader = pane.can_stop_shader;
        set_disabled(pane, pane.stop_button_el, !(can_stop_shader || (!shader && can_stop_python_work(state))));
        if (auto* viewer = dynamic_cast<VisualizerImpl*>(lfs::python::get_visualizer()); viewer && viewer->getInputController()) {
            const auto& bindings = viewer->getInputController()->getBindings();
            for (const auto& [id, action] : {std::pair{"kind-button", input::Action::EDITOR_TOGGLE_KIND},
                                             {"run-button", input::Action::EDITOR_RUN},
                                             {"stop-button", input::Action::EDITOR_STOP}}) {
                if (auto* element = pane.document->GetElementById(id))
                    element->SetAttribute("title", bindings.getLocalizedTriggerDescription(action, input::ToolMode::EDITOR));
            }
        }
        if (service) {
            for (const auto& update : editor->pollShaders(*service)) {
                state.addInfo(shader_status_text(update.status));
                if (update.diagnostics_changed) {
                    if (!update.status.diagnostics.raw.empty())
                        state.addInfo(update.status.diagnostics.raw);
                    const auto errors = std::ranges::count(update.status.diagnostics.entries, shaders::DiagnosticSeverity::Error,
                                                           &shaders::Diagnostic::severity);
                    state.addInfo(LOCF("shader.error_count", errors));
                }
            }
        }
        if (!shader)
            return;
        std::string target = doc.target.kind == shaders::ShaderSlot::Kind::Reveal
                                 ? LOC("sequencer.reveal_effect_custom")
                                 : LOC("shader.global");
        if (doc.target.kind == shaders::ShaderSlot::Kind::Node) {
            target = doc.target.node.to_string();
            if (auto* viewer = dynamic_cast<VisualizerImpl*>(lfs::python::get_visualizer()); viewer && viewer->getSceneManager())
                if (const auto* node = viewer->getSceneManager()->getScene().getNodeByUuid(doc.target.node))
                    target = node->name;
        }
        set_text(pane, pane.document->GetElementById("shader-target"), target);
        if (!service) {
            label("run-status", LOC("shader.unavailable"));
            return;
        }
        auto* parameters_element = pane.document->GetElementById("shader-parameters");
        for (auto* focus = pane.host->getContext()->GetFocusElement(); focus; focus = focus->GetParentNode())
            if (focus == parameters_element)
                return;
        if (!shader_changed)
            return;
        pane.shader_generation = generation;
        pane.shader_locale = locale;
        pane.shader_document = doc.id;
        std::string options;
        for (const auto& asset : service->assets(false)) {
            options += std::format("<option value=\"{}\">{}</option>", asset.id.to_string(), Rml::StringUtilities::EncodeRml(asset.name));
            if (doc.shader_asset == asset.id) {
                auto* name = dynamic_cast<Rml::ElementFormControlInput*>(pane.document->GetElementById("shader-name"));
                const auto identity = asset.id.to_string() + asset.name;
                if (name && pane.shader_name_identity != identity) {
                    name->SetValue(asset.name);
                    pane.shader_name_identity = identity;
                }
            }
        }
        auto* assets = dynamic_cast<Rml::ElementFormControlSelect*>(pane.document->GetElementById("shader-assets"));
        if (assets && pane.shader_assets_rml != options) {
            const auto selected = assets->GetValue();
            pane.shader_assets_rml = options;
            assets->SetInnerRML(options);
            assets->SetValue(selected);
        }
        const auto status = doc.shader_asset ? service->status(*doc.shader_asset) : lfs::Result<shaders::ShaderStatus>{shaders::ShaderStatus{}};
        const bool exists = doc.shader_asset && status.has_value();
        for (const auto* id : {"shader-rename", "shader-bind"})
            set_disabled(pane, pane.document->GetElementById(id), !exists);
        set_disabled(pane, pane.document->GetElementById("shader-unbind"), !exists || service->boundAsset(doc.target) != doc.shader_asset);
        set_disabled(pane, pane.document->GetElementById("shader-remove"), !exists || status->state != shaders::ShaderState::Unbound);
        set_text(pane, pane.run_status_el, exists ? shader_status_text(*status) : LOC("shader.no_asset"));
        std::string parameters;
        if (exists) {
            for (std::size_t index = 0; index < status->parameters.size(); ++index) {
                const auto& parameter = status->parameters[index];
                parameters += std::format("<div class=\"shader-parameter\"><span>{} [{}, {}]</span>",
                                          Rml::StringUtilities::EncodeRml(parameter.name), parameter.minimum, parameter.maximum);
                const double step = (static_cast<double>(parameter.maximum) - parameter.minimum) / 100.0;
                for (std::uint32_t component = 0; component < parameter.components; ++component)
                    parameters += std::format(
                        R"(<input id="shader-param-{}-{}" type="text" data-action="shader-param" data-index="{}" value="{}" min="{}" max="{}" step="{}"/>)",
                        index, component, index, status->values[index][component],
                        parameter.minimum, parameter.maximum, step);
                parameters += "</div>";
            }
        }
        auto* container = pane.document->GetElementById("shader-parameters");
        auto* focused = pane.host->getContext()->GetFocusElement();
        bool editing = false;
        for (auto* element = focused; element; element = element->GetParentNode())
            editing |= element == container;
        if (container && !editing && pane.shader_parameters_rml != parameters) {
            pane.shader_parameters_rml = parameters;
            container->SetInnerRML(parameters);
            mark_dirty(pane);
        }
    }

    void handle_console_action(RmlPythonConsolePane& pane,
                               lfs::vis::gui::panels::PythonConsoleState& state,
                               const PendingConsoleAction& pending) {
        const std::string& action = pending.action;
        if (action.empty())
            return;

        auto* editor = state.getEditor();
        const auto close_popover = [&] {
            pane.active_popover = ConsolePopover::None;
            mark_dirty(pane);
        };

        if (action.starts_with("shader-")) {
            handle_shader_action(pane, state, pending);
        } else if (action == "new") {
            new_script(state);
        } else if (action == "load") {
            open_script_dialog(state);
        } else if (action == "reload") {
            if (!state.getScriptPath().empty())
                load_script(state.getScriptPath(), state);
        } else if (action == "save") {
            save_current_script(state);
        } else if (action == "save-as") {
            save_script_dialog(state);
        } else if (action == "format") {
            state.formatDocument();
        } else if (action == "clean") {
            state.formatDocument(true);
        } else if (action == "toggle-vim") {
            if (editor) {
                editor->setVimModeEnabled(!editor->isVimModeEnabled());
                editor->focus();
            }
        } else if (action == "toggle-kind") {
            state.documentCommand(lfs::vis::input::Action::EDITOR_TOGGLE_KIND);
        } else if (action == "run") {
            state.documentCommand(lfs::vis::input::Action::EDITOR_RUN);
        } else if (action == "stop") {
            state.documentCommand(lfs::vis::input::Action::EDITOR_STOP);
        } else if (action == "stop-python") {
            stop_python_work(state);
        } else if (action == "reset") {
            reset_python_state(state);
        } else if (action == "clear") {
            state.clear();
        } else if (action == "tab-output") {
            state.setActiveTab(0);
            if (auto* terminal = state.getTerminal())
                terminal->setFocused(false);
        } else if (action == "tab-terminal") {
            state.setActiveTab(1);
        } else if (action == "tab-packages") {
            state.setActiveTab(2);
            if (auto* terminal = state.getTerminal())
                terminal->setFocused(false);
        } else if (action == "font-inc") {
            state.increaseFontScale();
        } else if (action == "font-dec") {
            state.decreaseFontScale();
        } else if (action == "font-reset") {
            state.resetFontScale();
        } else if (action == "toggle-outline") {
            pane.active_popover = pane.active_popover == ConsolePopover::Outline
                                      ? ConsolePopover::None
                                      : ConsolePopover::Outline;
        } else if (action == "toggle-breadcrumbs") {
            pane.active_popover = pane.active_popover == ConsolePopover::Breadcrumbs
                                      ? ConsolePopover::None
                                      : ConsolePopover::Breadcrumbs;
        } else if (action == "toggle-folds") {
            pane.active_popover = pane.active_popover == ConsolePopover::Folds
                                      ? ConsolePopover::None
                                      : ConsolePopover::Folds;
        } else if (action == "jump-symbol") {
            if (editor) {
                const int index = pending.data_index;
                if (index >= 0)
                    editor->jumpToSyntaxSymbol(static_cast<std::size_t>(index));
            }
            close_popover();
        } else if (action == "jump-breadcrumb") {
            if (editor) {
                const int index = pending.data_index;
                if (index >= 0)
                    editor->jumpToSyntaxBreadcrumb(static_cast<std::size_t>(index));
            }
            close_popover();
        } else if (action == "toggle-fold") {
            if (editor) {
                const int index = pending.data_index;
                if (index >= 0)
                    editor->toggleSyntaxFold(static_cast<std::size_t>(index));
            }
            close_popover();
        } else if (action == "fold-all") {
            if (editor)
                editor->foldAllSyntaxBlocks();
            close_popover();
        } else if (action == "unfold-all") {
            if (editor)
                editor->unfoldAllSyntaxBlocks();
            close_popover();
        } else if (action == "packages-refresh") {
            request_packages_refresh(pane);
        } else if (action == "close-panel") {
            auto close_event = lfs::core::events::cmd::ShowWindow{
                .window_name = "python_console",
                .show = false,
            };
            close_event.emit();
        }

        mark_dirty(pane);
    }

    void process_pending_console_actions(RmlPythonConsolePane& pane,
                                         lfs::vis::gui::panels::PythonConsoleState& state) {
        if (pane.pending_actions.empty())
            return;

        auto actions = std::move(pane.pending_actions);
        pane.pending_actions.clear();
        for (const auto& action : actions)
            handle_console_action(pane, state, action);
    }

    void handle_console_event(RmlPythonConsolePane& pane, Rml::Event& event) {
        const std::string type = event.GetType();
        if ((type == "input" || type == "change") && event.GetCurrentElement() == pane.packages_search_input) {
            if (pane.packages_search_input)
                pane.packages_search_filter = pane.packages_search_input->GetValue();
            mark_dirty(pane);
            event.StopPropagation();
            return;
        }

        if (type == "change") {
            if (auto* element = find_action_target(event.GetTargetElement()); element &&
                                                                              element->GetAttribute<Rml::String>("data-action", "") == "shader-param") {
                pane.pending_actions.push_back({"shader-param", data_index(element)});
                event.StopPropagation();
            }
            return;
        }
        if (type != "click")
            return;

        if (auto* action_el = find_action_target(event.GetTargetElement())) {
            if (!action_el->HasAttribute("disabled") &&
                action_el->GetAttribute<Rml::String>("data-action", "") != "shader-param") {
                pane.pending_actions.push_back({
                    .action = action_el->GetAttribute<Rml::String>("data-action", ""),
                    .data_index = data_index(action_el),
                });
                mark_dirty(pane);
            }
            event.StopPropagation();
            return;
        }

        if (pane.active_popover != ConsolePopover::None) {
            pane.active_popover = ConsolePopover::None;
            mark_dirty(pane);
        }
    }

    bool measure_element_screen_bounds(RmlPythonConsolePane& pane,
                                       Rml::Element* el,
                                       ElementBounds& out) {
        if (!pane.document || !el)
            return false;
        const auto document_offset = pane.document->GetAbsoluteOffset(Rml::BoxArea::Border);
        const auto offset = el->GetAbsoluteOffset(Rml::BoxArea::Border);
        const auto size = el->GetBox().GetSize(Rml::BoxArea::Border);
        if (size.x <= 0.0f || size.y <= 0.0f)
            return false;
        out.x = pane.panel_x + offset.x - document_offset.x;
        out.y = pane.panel_y + offset.y - document_offset.y;
        out.width = size.x;
        out.height = size.y;
        return true;
    }

    void process_rml_terminal_input(lfs::vis::terminal::TerminalWidget& terminal,
                                    const lfs::vis::gui::PanelInputState* input,
                                    const ElementBounds& bounds,
                                    float char_w,
                                    float char_h) {
        if (!input || bounds.width <= 0.0f || bounds.height <= 0.0f ||
            char_w <= 0.0f || char_h <= 0.0f)
            return;

        const bool hovered =
            input->mouse_x >= bounds.x && input->mouse_x < bounds.x + bounds.width &&
            input->mouse_y >= bounds.y && input->mouse_y < bounds.y + bounds.height;

        const auto mouse_cell = [&]() {
            const int col = static_cast<int>((input->mouse_x - bounds.x) / char_w);
            const int row = static_cast<int>((input->mouse_y - bounds.y) / char_h);
            return std::pair<int, int>{row, col};
        };

        if (input->mouse_clicked[0]) {
            terminal.setFocused(hovered);
            if (hovered) {
                const auto [row, col] = mouse_cell();
                terminal.beginSelection(row, col);
            }
        }

        if (hovered && input->mouse_clicked[1]) {
            terminal.setFocused(true);
            show_terminal_context_menu(terminal, input->mouse_x, input->mouse_y);
            return;
        }

        if (terminal.isFocused() && input->mouse_down[0]) {
            const auto [row, col] = mouse_cell();
            terminal.updateSelection(row, col);
        }

        if (input->mouse_released[0]) {
            terminal.endSelection();
            if (terminal.hasSelection()) {
                const std::string selection = terminal.getSelection();
                if (!selection.empty())
                    set_clipboard_text(selection);
            }
        }

        if (hovered && input->mouse_wheel != 0.0f) {
            if (input->mouse_wheel > 0.0f)
                terminal.scrollUp(3);
            else
                terminal.scrollDown(3);
        }

        if (!terminal.isFocused() || terminal.isReadOnly())
            return;

        auto& focus = lfs::vis::gui::guiFocusState();
        focus.want_capture_keyboard = true;
        focus.want_text_input = true;
    }

    void sync_terminal_view(RmlPythonConsolePane& pane,
                            lfs::vis::terminal::TerminalWidget& terminal,
                            lfs::vis::gui::TerminalElement* view,
                            Rml::Element* view_el,
                            const lfs::vis::gui::PanelInputState* input,
                            const float font_size,
                            const bool process_input) {
        terminal.update();
        if (!view || !view_el)
            return;

        ElementBounds bounds;
        if (!measure_element_screen_bounds(pane, view_el, bounds))
            return;

        const float char_h = std::max(1.0f, font_size);
        const float char_w = std::max(1.0f, font_size * 0.62f);
        const int cols = std::max(1, static_cast<int>(bounds.width / char_w));
        const int rows = std::max(1, static_cast<int>(bounds.height / char_h));

        terminal.resize(cols, rows);
        terminal.update();
        if (process_input)
            process_rml_terminal_input(terminal, input, bounds, char_w, char_h);

        const bool dirty = terminal.needsRedraw();
        const uint64_t redraw_generation = terminal.redrawGeneration();
        set_cached_property(pane, view, "font-size", std::format("{:.0f}px", font_size),
                            "data-lfs-font-size");
        set_cached_property(pane, view, "line-height", std::format("{:.0f}px", char_h),
                            "data-lfs-line-height");
        if (dirty) {
            view->setSnapshot(terminal.snapshot());
            mark_dirty(pane);
            terminal.markRendered(redraw_generation);
        }
    }

    std::string menu_item_rml(const std::string& action,
                              const std::size_t index,
                              const std::string& label,
                              const std::string& detail = {}) {
        std::string row = std::format(
            R"(<button class="menu-item" data-action="{}" data-index="{}"><span class="menu-label">{}</span>)",
            action,
            index,
            Rml::StringUtilities::EncodeRml(label));
        if (!detail.empty()) {
            row += std::format(R"(<span class="menu-detail">{}</span>)",
                               Rml::StringUtilities::EncodeRml(detail));
        }
        row += "</button>";
        return row;
    }

    void sync_syntax_menus(RmlPythonConsolePane& pane,
                           lfs::vis::gui::panels::PythonConsoleState& state) {
        auto* editor = state.getEditor();
        const auto symbols = editor ? editor->syntaxSymbols()
                                    : std::vector<lfs::vis::editor::PythonEditorSymbol>{};
        const auto breadcrumbs = editor ? editor->syntaxBreadcrumbs()
                                        : std::vector<lfs::vis::editor::PythonEditorSymbol>{};
        const auto folds = editor ? editor->syntaxFolds()
                                  : std::vector<lfs::vis::editor::PythonEditorFold>{};

        std::string outline_rml;
        if (symbols.empty()) {
            outline_rml = R"(<div class="menu-empty">No symbols</div>)";
        } else {
            for (std::size_t i = 0; i < symbols.size(); ++i)
                outline_rml += menu_item_rml("jump-symbol", i, symbols[i].label, symbols[i].detail);
        }
        if (outline_rml != pane.last_outline_rml && pane.outline_menu_el) {
            pane.outline_menu_el->SetInnerRML(outline_rml);
            pane.last_outline_rml = std::move(outline_rml);
            mark_dirty(pane);
        }

        std::string breadcrumb_rml;
        if (breadcrumbs.empty()) {
            breadcrumb_rml = R"(<div class="menu-empty">No scope</div>)";
        } else {
            for (std::size_t i = 0; i < breadcrumbs.size(); ++i)
                breadcrumb_rml += menu_item_rml("jump-breadcrumb", i, breadcrumbs[i].label, breadcrumbs[i].detail);
        }
        if (breadcrumb_rml != pane.last_breadcrumb_rml && pane.breadcrumb_menu_el) {
            pane.breadcrumb_menu_el->SetInnerRML(breadcrumb_rml);
            pane.last_breadcrumb_rml = std::move(breadcrumb_rml);
            mark_dirty(pane);
        }

        std::string fold_rml;
        if (folds.empty()) {
            fold_rml = R"(<div class="menu-empty">No blocks</div>)";
        } else {
            for (std::size_t i = 0; i < folds.size(); ++i) {
                const std::string label = folds[i].collapsed ? ("+ " + folds[i].label)
                                                             : ("- " + folds[i].label);
                fold_rml += menu_item_rml("toggle-fold", i, label, folds[i].detail);
            }
            fold_rml += R"(<div class="menu-separator"></div>)";
            fold_rml += R"(<button class="menu-item" data-action="fold-all"><span class="menu-label">Fold all</span></button>)";
            fold_rml += R"(<button class="menu-item" data-action="unfold-all"><span class="menu-label">Unfold all</span></button>)";
        }
        if (fold_rml != pane.last_fold_rml && pane.fold_menu_el) {
            pane.fold_menu_el->SetInnerRML(fold_rml);
            pane.last_fold_rml = std::move(fold_rml);
            mark_dirty(pane);
        }

        set_disabled(pane, pane.outline_button_el, symbols.empty());
        set_disabled(pane, pane.breadcrumb_button_el, breadcrumbs.empty());
        set_disabled(pane, pane.fold_button_el, folds.empty());
        set_display(pane, pane.outline_menu_el, pane.active_popover == ConsolePopover::Outline);
        set_display(pane, pane.breadcrumb_menu_el, pane.active_popover == ConsolePopover::Breadcrumbs);
        set_display(pane, pane.fold_menu_el, pane.active_popover == ConsolePopover::Folds);
    }

    void sync_packages(RmlPythonConsolePane& pane) {
        if (pane.packages_loading && pane.pending_packages_refresh &&
            pane.pending_packages_refresh->ready.load()) {
            {
                std::lock_guard lock(pane.pending_packages_refresh->mutex);
                pane.packages = std::move(pane.pending_packages_refresh->packages);
                pane.packages_error = std::move(pane.pending_packages_refresh->error);
            }
            pane.pending_packages_refresh.reset();
            pane.packages_loading = false;
            pane.packages_view_dirty = true;
            mark_dirty(pane);
        }

        if (pane.packages_search_input) {
            const std::string next_filter = pane.packages_search_input->GetValue();
            if (next_filter != pane.packages_search_filter) {
                pane.packages_search_filter = next_filter;
                pane.packages_view_dirty = true;
            }
        }

        if (pane.packages_view_dirty ||
            pane.rendered_packages_filter != pane.packages_search_filter) {
            std::string rows;
            rows.reserve(pane.packages.size() * 192);
            std::size_t visible_count = 0;
            if (pane.packages_error.empty()) {
                for (const auto& pkg : pane.packages) {
                    if (!package_matches_filter(pkg, pane.packages_search_filter))
                        continue;
                    ++visible_count;
                    rows += std::format(
                        R"(<div class="pkg-row"><span class="pkg-name">{}</span><span class="pkg-version">{}</span><span class="pkg-path">{}</span></div>)",
                        Rml::StringUtilities::EncodeRml(pkg.name),
                        Rml::StringUtilities::EncodeRml(pkg.version),
                        Rml::StringUtilities::EncodeRml(pkg.path));
                }
            }

            pane.packages_visible_count = visible_count;
            pane.rendered_packages_filter = pane.packages_search_filter;
            pane.packages_view_dirty = false;
            if (pane.packages_body_el && rows != pane.last_packages_body_rml) {
                pane.packages_body_el->SetInnerRML(rows);
                pane.last_packages_body_rml = std::move(rows);
                mark_dirty(pane);
            }
        }

        std::string status;
        if (pane.packages_loading)
            status = LOC("status.loading");
        else if (!pane.packages_error.empty())
            status = LOC("status.error");
        else if (pane.packages_search_filter.empty())
            status = std::format("({})", lfs::core::format_count(pane.packages.size()));
        else
            status = std::format("({} / {})", lfs::core::format_count(pane.packages_visible_count), lfs::core::format_count(pane.packages.size()));
        set_text(pane, pane.packages_status_label, status);

        set_text(pane,
                 pane.packages_empty_el,
                 pane.packages_error.empty() ? "No packages installed" : pane.packages_error);

        const bool empty_visible = !pane.packages_loading &&
                                   (!pane.packages_error.empty() || pane.packages_visible_count == 0);
        set_display(pane, pane.packages_empty_el, empty_visible);
        set_display(pane, pane.packages_table_el, !empty_visible);
    }

    void sync_console_dom(RmlPythonConsolePane& pane,
                          lfs::vis::gui::panels::PythonConsoleState& state,
                          const float panel_h) {
        if (pane.document) {
            const auto set_label = [&](const char* id, const char* key) {
                set_text(pane, pane.document->GetElementById(id), LOC(key));
            };
            set_label("new-button", lichtfeld::Strings::PythonConsole::NEW);
            set_label("load-button", lichtfeld::Strings::PythonConsole::LOAD);
            set_label("reload-button", lichtfeld::Strings::PythonConsole::RELOAD);
            set_label("save-button", lichtfeld::Strings::PythonConsole::SAVE);
            set_label("save-as-button", lichtfeld::Strings::PythonConsole::SAVE_AS);
            set_label("format-button", lichtfeld::Strings::PythonConsole::FORMAT);
            set_label("vim-button", lichtfeld::Strings::PythonConsole::VIM);
            set_label("stop-button", lichtfeld::Strings::PythonConsole::STOP);
            set_label("reset-button", lichtfeld::Strings::Common::RESET);
            set_label("clear-button", lichtfeld::Strings::Training::Button::CLEAR);
            set_label("syntax-status", lichtfeld::Strings::PythonConsole::SYNTAX);
            set_label("outline-button", lichtfeld::Strings::PythonConsole::OUTLINE);
            set_label("breadcrumb-button", lichtfeld::Strings::PythonConsole::SCOPE);
            set_label("fold-button", lichtfeld::Strings::PythonConsole::BLOCKS);
            set_label("script-label", lichtfeld::Strings::PythonConsole::UNTITLED);
            set_label("tab-output", lichtfeld::Strings::PythonConsole::OUTPUT);
            set_label("tab-terminal", lichtfeld::Strings::PythonConsole::TERMINAL);
            set_label("tab-packages", lichtfeld::Strings::PythonConsole::PACKAGES);
            set_label("packages-refresh", lichtfeld::Strings::PythonConsole::REFRESH);
            set_label("packages-name", lichtfeld::Strings::PythonConsole::NAME);
            set_label("packages-version", lichtfeld::Strings::PythonConsole::VERSION);
            set_label("packages-path", lichtfeld::Strings::PythonConsole::PATH);
            if (auto* const search = pane.document->GetElementById("packages-search"))
                search->SetAttribute("placeholder", LOC(lichtfeld::Strings::PythonConsole::SEARCH_PACKAGES));
            set_label("packages-empty", lichtfeld::Strings::PythonConsole::NO_PACKAGES);
        }
        auto* editor = state.getEditor();
        const bool has_script = !state.getScriptPath().empty();
        const bool can_stop = can_stop_python_work(state);
        const int active_tab = std::clamp(state.getActiveTab(), 0, 2);

        set_disabled(pane, pane.reload_button_el, !has_script);
        set_disabled(pane, pane.clear_button_el, active_tab == 2);
        if (!editor || editor->document().kind == lfs::vis::editor::DocumentKind::Python)
            set_text(pane, pane.run_status_el,
                     can_stop ? LOC(lichtfeld::Strings::PythonConsole::RUNNING)
                              : LOC(lichtfeld::Strings::PythonConsole::PYTHON));
        set_class(pane, pane.run_status_el, "running", can_stop);

        sync_shader_dom(pane, state);
        const bool vim_enabled = editor && editor->isVimModeEnabled();
        set_class(pane, pane.vim_button_el, "active", vim_enabled);

        set_display(pane, pane.output_panel_el, active_tab == 0);
        set_display(pane, pane.repl_panel_el, active_tab == 1);
        set_display(pane, pane.packages_panel_el, active_tab == 2);
        set_class(pane, pane.output_tab_el, "active", active_tab == 0);
        set_class(pane, pane.repl_tab_el, "active", active_tab == 1);
        set_class(pane, pane.packages_tab_el, "active", active_tab == 2);

        if (active_tab == 2 && !pane.packages_loaded_once)
            request_packages_refresh(pane);
        if (pane.active_popover != ConsolePopover::None)
            sync_syntax_menus(pane, state);
        if (active_tab == 2 || pane.packages_loading)
            sync_packages(pane);

        const float toolbar_h = pane.toolbar_el
                                    ? std::max(34.0f, pane.toolbar_el->GetBox().GetSize(Rml::BoxArea::Border).y)
                                    : 38.0f;
        const float available_h = std::max(0.0f, panel_h - toolbar_h - SPLITTER_THICKNESS);
        const float min_h = std::min(MIN_PANE_HEIGHT, available_h * 0.45f);
        const float bottom_h = available_h > 0.0f
                                   ? std::clamp(available_h * (1.0f - g_splitter_ratio),
                                                min_h, std::max(min_h, available_h - min_h))
                                   : 0.0f;
        const float editor_h = std::max(0.0f, available_h - bottom_h);
        if (std::abs(editor_h - pane.last_editor_h) > 0.5f && pane.editor_panel_el) {
            set_cached_property(pane, pane.editor_panel_el, "height", std::format("{:.0f}px", editor_h),
                                "data-lfs-height");
            pane.last_editor_h = editor_h;
        }
        if (std::abs(bottom_h - pane.last_bottom_h) > 0.5f && pane.bottom_panel_el) {
            set_cached_property(pane, pane.bottom_panel_el, "height", std::format("{:.0f}px", bottom_h),
                                "data-lfs-height");
            pane.last_bottom_h = bottom_h;
        }
    }

    bool process_splitter(RmlPythonConsolePane& pane,
                          const lfs::vis::gui::PanelInputState* input) {
        if (!input || !pane.splitter_el)
            return false;

        ElementBounds bounds;
        if (!measure_element_screen_bounds(pane, pane.splitter_el, bounds))
            return false;

        const bool hovered =
            input->mouse_x >= bounds.x && input->mouse_x < bounds.x + bounds.width &&
            input->mouse_y >= bounds.y && input->mouse_y < bounds.y + bounds.height;
        if (input->mouse_clicked[0] && hovered)
            pane.splitter_dragging = true;
        if (!input->mouse_down[0] && pane.splitter_dragging) {
            pane.splitter_dragging = false;
            if (auto* const viewer = lfs::python::get_visualizer()) {
                viewer->projectMarkSessionChapterCommitted("GUIL");
            }
        }

        if (!pane.splitter_dragging)
            return false;

        const float toolbar_h = pane.toolbar_el
                                    ? std::max(34.0f, pane.toolbar_el->GetBox().GetSize(Rml::BoxArea::Border).y)
                                    : 38.0f;
        const float available_h = std::max(1.0f, pane.panel_h - toolbar_h - SPLITTER_THICKNESS);
        const float local_y = std::clamp(input->mouse_y - pane.panel_y - toolbar_h,
                                         0.0f, available_h);
        const float next_ratio = std::clamp(local_y / available_h, 0.2f, 0.8f);
        if (std::abs(next_ratio - g_splitter_ratio) < 0.001f)
            return false;
        g_splitter_ratio = next_ratio;
        mark_dirty(pane);
        return true;
    }

    bool process_console_shortcut(lfs::vis::gui::panels::PythonConsoleState& state,
                                  const lfs::vis::FrameInputEvent& event,
                                  const lfs::vis::input::InputBindings& bindings,
                                  lfs::vis::shaders::ShaderService* service) {
        if (event.kind != lfs::vis::FrameInputEventKind::KeyDown || event.repeat)
            return false;
        const bool ctrl = event.modifiers & SDL_KMOD_CTRL;
        const bool shift = event.modifiers & SDL_KMOD_SHIFT;

        const bool terminal_focused =
            (state.getTerminal() && state.getTerminal()->isFocused()) ||
            (state.getOutputTerminal() && state.getOutputTerminal()->isFocused());
        auto* editor = state.getEditor();

        if (!terminal_focused && editor) {
            using namespace lfs::vis::input;
            const auto action = bindings.getActionForShortcut(
                ToolMode::EDITOR, sdlScancodeToAppKey(event.scancode),
                sdlShortcutKeyToAppKey(event.scancode, event.keycode),
                sdlModsToAppMods(event.modifiers), sdlPrintedPunctuationToAppKey(event.keycode));
            if (state.documentCommand(action, service, true))
                return true;
        }

        if (!ctrl || terminal_focused)
            return false;

        if (shift && (event.scancode == SDL_SCANCODE_O)) {
            if (!state.getScriptPath().empty())
                load_script(state.getScriptPath(), state);
            return true;
        }
        if (event.scancode == SDL_SCANCODE_L) {
            state.clear();
        } else if (event.scancode == SDL_SCANCODE_R) {
            reset_python_state(state);
        } else if (event.scancode == SDL_SCANCODE_N) {
            new_script(state);
        } else if (event.scancode == SDL_SCANCODE_O) {
            open_script_dialog(state);
        } else if (shift && (event.scancode == SDL_SCANCODE_F)) {
            format_editor_script(state);
        } else if (shift && (event.scancode == SDL_SCANCODE_I)) {
            clean_editor_script(state);
        } else if ((event.scancode == SDL_SCANCODE_EQUALS) ||
                   (event.scancode == SDL_SCANCODE_KP_PLUS)) {
            state.increaseFontScale();
        } else if ((event.scancode == SDL_SCANCODE_MINUS) ||
                   (event.scancode == SDL_SCANCODE_KP_MINUS)) {
            state.decreaseFontScale();
        } else if ((event.scancode == SDL_SCANCODE_0) ||
                   (event.scancode == SDL_SCANCODE_KP_0)) {
            state.resetFontScale();
        } else {
            return false;
        }
        return true;
    }

    void setup_sys_path() {
        std::call_once(g_syspath_init_once, [] {
            const lfs::python::GilAcquire gil;

            const auto python_module_dir = lfs::core::getPythonModuleDir();
            if (!python_module_dir.empty()) {
                PyObject* sys_path = PySys_GetObject("path");
                if (sys_path) {
                    const auto python_module_dir_utf8 =
                        lfs::core::path_to_utf8(python_module_dir);
                    PyObject* py_path = PyUnicode_FromString(python_module_dir_utf8.c_str());
                    if (py_path) {
                        PyList_Insert(sys_path, 0, py_path);
                        Py_DECREF(py_path);
                    }
                }
            }
        });
    }

    // Replace Braille (U+2800-28FF) with cycling block elements
    std::string replace_braille_with_blocks(const std::string& text) {
        static constexpr const char* BLOCKS[] = {"░", "▒", "▓", "█", "▓", "▒"};
        static constexpr size_t BLOCK_COUNT = 6;
        static constexpr uint8_t UTF8_BRAILLE_LEAD = 0xE2;
        static int cycle = 0;

        std::string result;
        result.reserve(text.size());

        for (size_t i = 0; i < text.size(); ++i) {
            const auto c = static_cast<uint8_t>(text[i]);
            if (c == UTF8_BRAILLE_LEAD && i + 2 < text.size()) {
                const auto b1 = static_cast<uint8_t>(text[i + 1]);
                const auto b2 = static_cast<uint8_t>(text[i + 2]);
                if (b1 >= 0xA0 && b1 <= 0xA3 && (b2 & 0xC0) == 0x80) {
                    result += BLOCKS[cycle++ % BLOCK_COUNT];
                    i += 2;
                    continue;
                }
            }
            result += text[i];
        }
        return result;
    }

    void setup_console_output_capture() {
        std::call_once(g_console_init_once, [] {
            lfs::python::set_output_callback([](const std::string& text, const bool is_error) {
                auto& state = lfs::vis::gui::panels::PythonConsoleState::getInstance();
                auto* output = state.getOutputTerminal();
                if (!output)
                    return;

                const std::string filtered = replace_braille_with_blocks(text);
                if (is_error) {
                    output->write("\033[31m");
                    output->write(filtered);
                    output->write("\033[0m");
                } else {
                    output->write(filtered);
                }
                state.notifyShaderObservers();
                if (state.outputVisible())
                    lfs::python::request_redraw();
            });
        });
    }

    void execute_python_code(const std::string& code, lfs::vis::gui::panels::PythonConsoleState& state) {
        std::string cmd = code;

        while (!cmd.empty() && (cmd.back() == '\n' || cmd.back() == '\r' || cmd.back() == ' '))
            cmd.pop_back();

        const size_t start = cmd.find_first_not_of(" \t");
        if (start == std::string::npos)
            return;
        if (start > 0)
            cmd = cmd.substr(start);

        state.runScriptAsync(cmd);
    }

    void reset_python_state(lfs::vis::gui::panels::PythonConsoleState& state) {
        // Clear output terminal
        auto* output = state.getOutputTerminal();
        if (output) {
            output->clear();
        }
    }

    bool load_script(const std::filesystem::path& path, lfs::vis::gui::panels::PythonConsoleState& state) {
        std::ifstream file;
        if (!lfs::core::open_file_for_read(path, std::ios::in | std::ios::binary, file)) {
            state.addError(LOCF(lichtfeld::Strings::PythonConsole::OPEN_FAILED, lfs::core::path_to_utf8(path)));
            return false;
        }

        std::string content((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());

        if (auto* editor = state.getEditor()) {
            if (editor->activeSessionLocator() == lfs::core::path_to_utf8(path)) {
                editor->setText(content);
            } else {
                auto suffix = lfs::core::path_to_utf8(path.extension());
                std::ranges::transform(suffix, suffix.begin(), [](unsigned char ch) { return std::tolower(ch); });
                editor->newDocument(content, suffix == ".slang" ? lfs::vis::editor::DocumentKind::Shader : lfs::vis::editor::DocumentKind::Python,
                                    lfs::core::path_to_utf8(path));
            }
            if (auto* const viewer = lfs::python::get_visualizer()) {
                viewer->projectMarkSessionChapterCommitted("EDTR");
            }
        }

        state.setScriptPath(path);
        state.setModified(false);
        state.addInfo(LOCF("editor.loaded", lfs::core::path_to_utf8(path.filename())));
        return true;
    }

    bool save_script(const std::filesystem::path& path, lfs::vis::gui::panels::PythonConsoleState& state) {
        auto* editor = state.getEditor();
        if (!editor) {
            return false;
        }

        std::ofstream file;
        if (!lfs::core::open_file_for_write(path, std::ios::out | std::ios::binary, file)) {
            state.addError(LOCF(lichtfeld::Strings::PythonConsole::SAVE_FAILED, lfs::core::path_to_utf8(path)));
            return false;
        }

        const auto source = editor->document().kind == lfs::vis::editor::DocumentKind::Shader
                                ? editor->getText()
                                : editor->getTextStripped();
        file.write(source.data(), static_cast<std::streamsize>(source.size()));
        file.close();
        if (!file) {
            state.addError(LOCF(lichtfeld::Strings::PythonConsole::SAVE_FAILED, lfs::core::path_to_utf8(path)));
            return false;
        }

        state.setScriptPath(path);
        editor->setActiveSessionLocator(
            lfs::core::path_to_utf8(path));
        if (auto* const viewer = lfs::python::get_visualizer()) {
            viewer->projectMarkSessionChapterCommitted("EDTR");
        }
        state.setModified(false);
        state.addInfo(LOCF("editor.saved", lfs::core::path_to_utf8(path.filename())));
        return true;
    }

    void open_script_dialog(lfs::vis::gui::panels::PythonConsoleState& state) {
        const auto& current = state.getScriptPath();
        const auto start_dir = current.empty() ? std::filesystem::path{} : current.parent_path();
        const auto path = lfs::vis::gui::OpenPythonFileDialog(start_dir, state.getEditor()->document().kind);
        if (!path.empty()) {
            load_script(path, state);
        }
    }

    void save_script_dialog(lfs::vis::gui::panels::PythonConsoleState& state) {
        const auto& current = state.getScriptPath();
        const std::string default_name = current.empty() ? "script" : lfs::core::path_to_utf8(current.stem());
        const auto path = lfs::vis::gui::SavePythonFileDialog(default_name, current.parent_path(), state.getEditor()->document().kind);
        if (!path.empty()) {
            save_script(path, state);
        }
    }

    void save_current_script(lfs::vis::gui::panels::PythonConsoleState& state) {
        const auto& current = state.getScriptPath();
        if (current.empty()) {
            save_script_dialog(state);
        } else {
            save_script(current, state);
        }
    }

} // namespace

namespace lfs::vis::gui::panels {

    PythonConsoleState::PythonConsoleState()
        : terminal_(std::make_unique<terminal::TerminalWidget>(80, 24)),
          output_terminal_(std::make_unique<terminal::TerminalWidget>(80, 24)),
          editor_(std::make_unique<editor::PythonEditor>()) {
        // Read-only from the start: scripts can print before the panel first draws, and only
        // read-only terminals turn bare newlines into line ends.
        output_terminal_->setReadOnly(true);
        g_python_console_state = this;
    }

    PythonConsoleState::~PythonConsoleState() {
        interruptScript();
        if (script_thread_.joinable()) {
            script_thread_.join();
        }
        g_python_console_state = nullptr;
    }

    PythonConsoleState& PythonConsoleState::getInstance() {
        static PythonConsoleState instance;
        return instance;
    }

    PythonConsoleState* PythonConsoleState::tryGetInstance() {
        return g_python_console_state;
    }

    void PythonConsoleState::setShaderChanges(std::shared_ptr<shaders::ShaderChanges> changes) {
        shader_changes_ = std::move(changes);
        if (editor_)
            editor_->setShaderChanges(shader_changes_);
    }

    void PythonConsoleState::addError(const std::string& text) {
        std::lock_guard lock(mutex_);
        if (output_terminal_) {
            output_terminal_->write("\033[31m"); // Red
            output_terminal_->write(text);
            output_terminal_->write("\033[0m\n"); // Reset + newline
        }
        notifyShaderObservers();
    }

    void PythonConsoleState::addInfo(const std::string& text) {
        std::lock_guard lock(mutex_);
        if (output_terminal_) {
            output_terminal_->write("\033[36m"); // Cyan
            output_terminal_->write(text);
            output_terminal_->write("\033[0m\n"); // Reset + newline
        }
        notifyShaderObservers();
    }

    bool PythonConsoleState::handleShortcut(const FrameInputEvent& event, const input::InputBindings* bindings,
                                            shaders::ShaderService* service) {
        if (event.dispatch && event.dispatch->consumed)
            return false;
        if (!bindings) {
            if (auto* viewer = dynamic_cast<VisualizerImpl*>(python::get_visualizer()); viewer && viewer->getInputController())
                bindings = &viewer->getInputController()->getBindings();
        }
        if (!bindings) {
            static const input::InputBindings defaults;
            bindings = &defaults;
        }
        const bool handled = process_console_shortcut(*this, event, *bindings, service);
        if (handled && event.dispatch)
            event.dispatch->consumed = true;
        return handled;
    }

    bool PythonConsoleState::documentCommand(const input::Action action, shaders::ShaderService* service, const bool in_flight_only) {
        if (!editor_)
            return false;
        if (action == input::Action::EDITOR_TOGGLE_KIND) {
            editor_->setDocumentKind(editor_->document().kind == editor::DocumentKind::Python
                                         ? editor::DocumentKind::Shader
                                         : editor::DocumentKind::Python);
            return true;
        }
        if (action != input::Action::EDITOR_RUN && action != input::Action::EDITOR_STOP)
            return false;
        if (action == input::Action::EDITOR_STOP) {
            if (!service) {
                if (auto* viewer = dynamic_cast<VisualizerImpl*>(python::get_visualizer()))
                    service = viewer->getShaderService();
            }
            const bool has_shader = service && editor_->hasShaderBinding(*service);
            if (in_flight_only) {
                if (editor_->document().kind == editor::DocumentKind::Python) {
                    if (!isScriptRunning())
                        return false;
                } else {
                    if (!has_shader)
                        return false;
                    const auto status = service->status(*editor_->document().shader_asset);
                    if (!status || (!status->compiling && status->pending.empty() && status->state != shaders::ShaderState::Pending))
                        return false;
                }
            }
            if (has_shader)
                editor_->stopShader(*service);
            if (editor_->document().kind == editor::DocumentKind::Python && can_stop_python_work(*this)) {
                stop_python_work(*this);
                return true;
            }
            return has_shader;
        }
        if (editor_->document().kind == editor::DocumentKind::Python) {
            execute_python_code(editor_->getTextStripped(), *this);
            return true;
        }
        if (!service) {
            if (auto* viewer = dynamic_cast<VisualizerImpl*>(python::get_visualizer()))
                service = viewer->getShaderService();
        }
        if (!service) {
            addError(LOC("shader.unavailable"));
            return true;
        }
        if (auto result = editor_->runShader(*service); !result)
            addError(LOCF("shader.operation_failed", std::string(result.error().user_message())));
        else
            addInfo(LOC("shader.queued"));
        return true;
    }

    bool PythonConsoleState::formatDocument(const bool cleanup) {
        if (!editor_ || editor_->document().kind != editor::DocumentKind::Python)
            return false;
        if (cleanup)
            clean_editor_script(*this);
        else
            format_editor_script(*this);
        return true;
    }

    bool PythonConsoleState::loadDocument(const std::filesystem::path& path) { return load_script(path, *this); }
    bool PythonConsoleState::saveDocument(const std::filesystem::path& path) { return save_script(path, *this); }
    void PythonConsoleState::setScriptPath(const std::filesystem::path& path) {
        if (editor_)
            editor_->setActiveSessionLocator(core::path_to_utf8(path));
    }
    std::filesystem::path PythonConsoleState::getScriptPath() const {
        const auto locator = editor_ ? editor_->activeSessionLocator() : std::string{};
        return locator.contains("://") ? std::filesystem::path{} : core::utf8_to_path(locator);
    }
    void PythonConsoleState::setModified(const bool modified) {
        if (editor_)
            editor_->setModified(modified);
    }
    bool PythonConsoleState::isModified() const { return editor_ && editor_->isModified(); }

    void PythonConsoleState::clear() {
        std::lock_guard lock(mutex_);
        if (active_tab_ == 0 && output_terminal_) {
            output_terminal_->clear();
        } else if (active_tab_ == 1 && terminal_) {
            terminal_->clear();
        }
        notifyShaderObservers();
    }

    void PythonConsoleState::interruptScript() {
        const unsigned long tid = script_thread_id_.load();
        if (tid != 0 && script_running_.load()) {
            const python::GilAcquire gil;
            PyThreadState_SetAsyncExc(tid, PyExc_KeyboardInterrupt);
        }
    }

    void PythonConsoleState::runScriptAsync(const std::string& code, const std::optional<core::Uuid> document) {
        if (!editor_) {
            addError(LOC("editor.python_only"));
            return;
        }
        const auto state = editor_->inspectDocument(document.value_or(editor_->document().id));
        if (!state || state->document.kind != editor::DocumentKind::Python) {
            addError(LOC("editor.python_only"));
            return;
        }
        if (script_running_.load()) {
            addError(LOC("python_console.already_running"));
            return;
        }

        if (script_thread_.joinable()) {
            script_thread_.join();
        }

        setup_console_output_capture();

        addToHistory(code);
        setActiveTab(0);
        clear();

        const auto script_path =
            state->locator.contains("://") ? std::filesystem::path{} : core::utf8_to_path(state->locator);
        ++script_run_;
        script_document_ = state->document.id;
        const auto code_chars = code.size();

        script_running_ = true;
        notifyShaderObservers();
        script_thread_id_ = 0;
        core::events::state::EditorScriptStarted{
            .path = script_path,
            .code_chars = code_chars,
        }
            .emit();

        script_thread_ = std::thread([this, code, script_path, code_chars]() {
            bool success = true;
            bool interrupted = false;

            {
                const python::GilAcquire gil;

                lfs::python::install_output_redirect();

                script_thread_id_ = PyThreadState_Get()->thread_id;

                lfs::core::Scene* scene = nullptr;
                if (auto* sm = lfs::vis::services().sceneOrNull()) {
                    scene = &sm->getScene();
                }

                lfs::python::SceneContextGuard ctx(scene);
                PyObject* const main_module = PyImport_AddModule("__main__");
                PyObject* const globals = main_module ? PyModule_GetDict(main_module) : nullptr;
                PyObject* const result = globals
                                             ? PyRun_StringFlags(code.c_str(), Py_file_input, globals, globals, nullptr)
                                             : nullptr;
                Py_XDECREF(result);
                if (!result) {
                    success = false;
                    interrupted = PyErr_ExceptionMatches(PyExc_KeyboardInterrupt);
                    if (PyErr_ExceptionMatches(PyExc_SystemExit)) {
                        PyErr_Clear();
                        addError(LOC(lichtfeld::Strings::PythonConsole::SYSTEM_EXIT));
                    } else {
                        PyErr_Print();
                    }
                }

                script_thread_id_ = 0;
            }
            script_running_ = false;
            notifyShaderObservers();

            core::events::state::EditorScriptCompleted{
                .path = script_path,
                .code_chars = code_chars,
                .output_chars = getOutputText().size(),
                .success = success,
                .interrupted = interrupted,
            }
                .emit();
        });
    }

    void PythonConsoleState::increaseFontScale() {
        for (int i = 0; i < FONT_STEP_COUNT; ++i) {
            if (FONT_STEPS[i] > font_scale_ + 0.01f) {
                font_scale_ = FONT_STEPS[i];
                return;
            }
        }
    }

    void PythonConsoleState::decreaseFontScale() {
        for (int i = FONT_STEP_COUNT - 1; i >= 0; --i) {
            if (FONT_STEPS[i] < font_scale_ - 0.01f) {
                font_scale_ = FONT_STEPS[i];
                return;
            }
        }
    }

    void PythonConsoleState::setFontScale(const float scale) {
        const auto nearest = std::min_element(
            std::begin(FONT_STEPS), std::end(FONT_STEPS),
            [scale](const float lhs, const float rhs) {
                return std::abs(lhs - scale) <
                       std::abs(rhs - scale);
            });
        font_scale_ =
            nearest == std::end(FONT_STEPS)
                ? 1.0f
                : *nearest;
    }

    float PythonConsoleState::splitterRatio() {
        return g_splitter_ratio;
    }

    void PythonConsoleState::setSplitterRatio(const float ratio) {
        g_splitter_ratio = std::clamp(ratio, 0.2f, 0.8f);
    }

    void PythonConsoleState::addToHistory(const std::string& cmd) {
        std::lock_guard lock(mutex_);
        if (!cmd.empty() && (command_history_.empty() || command_history_.back() != cmd)) {
            command_history_.push_back(cmd);
        }
        history_index_ = -1;
    }

    terminal::TerminalWidget* PythonConsoleState::getTerminal() {
        return terminal_.get();
    }

    terminal::TerminalWidget* PythonConsoleState::getOutputTerminal() {
        return output_terminal_.get();
    }

    editor::PythonEditor* PythonConsoleState::getEditor() {
        return editor_.get();
    }

    const editor::PythonEditor*
    PythonConsoleState::getEditor() const {
        return editor_.get();
    }

    void PythonConsoleState::setEditorText(const std::string& text) {
        if (editor_) {
            editor_->setText(text);
        }
    }

    void PythonConsoleState::focusEditor() {
        if (editor_) {
            editor_->focus();
        }
    }

    std::string PythonConsoleState::getEditorText() const {
        if (!editor_) {
            return {};
        }
        return editor_->getText();
    }

    std::string PythonConsoleState::getEditorTextStripped() const {
        if (!editor_) {
            return {};
        }
        return editor_->getTextStripped();
    }

    std::string PythonConsoleState::getOutputText() const {
        if (!output_terminal_) {
            return {};
        }
        return output_terminal_->getAllText();
    }

    void ShutdownPythonConsoleRml() {
        reset_rml_python_console_pane(g_console_pane);
    }

    void DrawDockedPythonConsole(const UIContext& ctx, float x, float y, float w, float h,
                                 const PanelInputState* input) {
        (void)lfs::python::ensure_initialized();
        lfs::python::install_output_redirect();
        setup_sys_path();
        setup_console_output_capture();

        auto& state = PythonConsoleState::getInstance();
        auto& pane = g_console_pane;
        if (!ensure_console_pane(pane, ctx.rml_manager))
            return;

        pane.panel_x = x;
        pane.panel_y = y;
        pane.panel_w = w;
        pane.panel_h = h;

        const float font_size = console_font_size(state);
        if (auto* editor = state.getEditor()) {
            editor->setReadOnly(should_block_editor_input(editor, state));
            pane.editor_view->setEditor(editor);
            pane.editor_view->setFontSizePx(font_size);
            set_cached_property(pane, pane.editor_view, "font-size",
                                std::format("{:.0f}px", font_size),
                                "data-lfs-font-size");
        }

        sync_console_dom(pane, state, h);
        pane.host->syncDirectLayout(w, h);
        if (process_splitter(pane, input)) {
            sync_console_dom(pane, state, h);
            pane.host->syncDirectLayout(w, h);
        }

        state.setVisible(true);
        const int active_tab = std::clamp(state.getActiveTab(), 0, 2);
        if (auto* output = state.getOutputTerminal()) {
            if (active_tab == 0) {
                sync_terminal_view(pane, *output, pane.output_view, pane.output_view, input,
                                   font_size, true);
            } else {
                output->update();
            }
        }

        if (auto* terminal = state.getTerminal()) {
            terminal->setReadOnly(false);
            if (active_tab == 1) {
                if (!terminal->is_running()) {
                    const auto fds = terminal->spawnEmbedded();
                    if (fds.valid())
                        lfs::python::start_embedded_repl(fds.read_fd, fds.write_fd);
                }
                sync_terminal_view(pane, *terminal, pane.repl_view, pane.repl_view, input,
                                   font_size, true);
            } else {
                terminal->update();
                terminal->setFocused(false);
            }
            state.setTerminalFocused(active_tab == 1 && terminal->isFocused());
        }

        pane.host->setKeyboardHandler([&pane, &state](const lfs::vis::FrameInputEvent& event) {
            auto* focused = pane.host->getContext()->GetFocusElement();
            auto* terminal = state.getTerminal();
            auto* output = state.getOutputTerminal();
            terminal->setFocused(focused == pane.repl_view);
            output->setFocused(focused == pane.output_view);
            if (terminal->isFocused()) {
                if (std::getenv("LFS_TRACE_INPUT") && event.kind == lfs::vis::FrameInputEventKind::Text)
                    LOG_INFO("INPUT consumer terminal text={}", event.text);
                lfs::vis::terminal::processInputEvent(*terminal, event);
                return true;
            }
            if (output->isFocused())
                return true;
            if (focused != pane.editor_view)
                return false;
            return state.handleShortcut(event);
        });

        if (auto* editor = state.getEditor(); editor && editor->needsRmlFrame())
            mark_dirty(pane);

        pane.host->setInput(input);
        if (input)
            pane.host->drawDirect(x, y, w, h);
        else
            pane.host->prepareDirect(w, h);
        pane.host->setInput(nullptr);

        process_pending_console_actions(pane, state);

        if (auto* editor = state.getEditor()) {
            if (editor->consumeTextChanged()) {
                state.setModified(true);
                if (auto* const viewer = lfs::python::get_visualizer()) {
                    viewer->projectMarkSessionChapterCommitted("EDTR");
                }
            }
        }
    }

} // namespace lfs::vis::gui::panels
