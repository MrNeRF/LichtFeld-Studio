/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "py_ui.hpp"
#include "core/camera_views.hpp"
#include "core/environment.hpp"
#include "core/event_bridge/command_api.hpp"
#include "core/event_bridge/command_center_bridge.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/gpu_device_info.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/property_registry.hpp"
#include "core/provenance.hpp"
#include "core/scene.hpp"
#include "core/splat_data_transform.hpp"
#include "core/user_paths.hpp"
#include "gui/assisted_masking.hpp"
#include "gui/async_task_manager.hpp"
#include "gui/global_context_menu.hpp"
#include "gui/gui_focus_state.hpp"
#include "gui/rml_menu_bar.hpp"
#include "gui/ui_texture.hpp"
#include "gui/utils/file_association.hpp"
#include "gui/utils/native_file_dialog.hpp"
#include "input/input_controller.hpp"
#include "internal/resource_paths.hpp"
#include "io/exporter.hpp"
#include "io/video/video_export_options.hpp"
#include "mcp/mcp_http_server.hpp"
#include "media/media_options.hpp"
#include "operator/ops/model_alignment_ops.hpp"
#include "preferences.hpp"
#include "preprocessing/preprocess.hpp"
#include "py_command.hpp"
#include "py_gizmo.hpp"
#include "py_keymap.hpp"
#include "py_params.hpp"
#include "py_prop_registry.hpp"
#include "py_rml.hpp"
#include "py_screen.hpp"
#include "py_signals.hpp"
#include "py_store.hpp"
#include "py_tensor.hpp"
#include "py_uilist.hpp"
#include "py_viewer_dispatch.hpp"
#include "py_viewport.hpp"
#include "python/gil.hpp"
#include "python/python_runtime.hpp"
#include "python/ui_hooks.hpp"
#include "rendering/render_constants.hpp"
#include "rendering/scene_upscaler_registry.hpp"
#include "rendering/screen_overlay_renderer.hpp"
#include "rml_python_panel_adapter.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer/core/editor_context.hpp"
#include "visualizer/core/parameter_manager.hpp"
#include "visualizer/core/services.hpp"
#include "visualizer/core/training_manager.hpp"
#include "visualizer/gui/gizmo_manager.hpp"
#include "visualizer/gui/gui_manager.hpp"
#include "visualizer/gui/panel_registry.hpp"
#include "visualizer/gui/sequencer_ui_state.hpp"
#include "visualizer/gui_capabilities.hpp"
#include "visualizer/input/sdl_coordinate_utils.hpp"
#include "visualizer/ipc/view_context.hpp"
#include "visualizer/operation/undo_history.hpp"
#include "visualizer/operator/operator_context.hpp"
#include "visualizer/operator/operator_registry.hpp"
#include "visualizer/operator/ops/align_ops.hpp"
#include "visualizer/post_work_utils.hpp"
#include "visualizer/rendering/rendering_manager.hpp"
#include "visualizer/scene/scene_manager.hpp"
#include "visualizer/theme/theme.hpp"
#include "visualizer/tools/unified_tool_registry.hpp"
#include "visualizer/visualizer.hpp"
#include "visualizer/visualizer_impl.hpp"
#include "vr/openxr_runtimes.hpp"
#include "window/window_manager.hpp"
#include <RmlUi/Core/Core.h>
#include <RmlUi/Core/ElementDocument.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>
#include <stdexcept>
#include <typeinfo>

#include "config.h"
#include "git_version.h"

#include "visualizer/input/key_codes.hpp"

#include <SDL3/SDL_clipboard.h>
#include <SDL3/SDL_keyboard.h>
#include <SDL3/SDL_mouse.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <glm/glm.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <stack>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#ifdef _WIN32
#include <shellapi.h>
#include <windows.h>
#else
#include <spawn.h>
#include <sys/wait.h>

extern char** environ;
#endif

namespace lfs::python {

    namespace {
        std::optional<vis::op::OperatorResult> dispatchPointPickUiAction(
            const vis::op::BuiltinOp id, vis::PointPickState& state,
            const vis::PointPickState::UiAction action, const float value = 0.0f) {
            if (vis::op::operators().activeModalId() != vis::op::to_string(id))
                return std::nullopt;
            state.requestUiAction(action, value);
            vis::op::ModalEvent event{};
            event.type = vis::op::ModalEvent::Type::NONE;
            return vis::op::operators().dispatchModalEvent(event);
        }

    } // namespace

    using lfs::training::CommandCenter;

    namespace {

        std::optional<vis::op::OperatorResult> dispatchModelAlignmentUiAction(vis::PointPickState::UiAction action) {
            return invoke_on_viewer([action]() -> std::optional<vis::op::OperatorResult> {
                auto* alignment = vis::op::ModelAlignmentOperator::active();
                if (!alignment)
                    return std::nullopt;
                return dispatchPointPickUiAction(vis::op::BuiltinOp::ModelAlignment, alignment->pointState(), action);
            },
                                    std::nullopt);
        }

        std::string get_class_id(nb::object cls) {
            auto mod = nb::cast<std::string>(cls.attr("__module__"));
            auto name = nb::cast<std::string>(cls.attr("__qualname__"));
            return mod + "." + name;
        }

        bool set_video_reconstruction_selection(const io::video::VideoReconstructionSelection& selection) {
            return invoke_on_viewer(
                [selection = selection]() mutable {
                    auto* const viewer = get_visualizer();
                    auto* const gui = get_gui_manager();
                    if (!viewer || !viewer->acceptsPostedWork() || !gui)
                        return false;
                    gui->getSequencerUIState().reconstruction = std::move(selection);
                    return true;
                },
                false);
        }

        constexpr size_t INPUT_TEXT_BUFFER_SIZE = 1024;
        constexpr float GRID_AUTO_COLUMN_WIDTH = 100.0f;
        constexpr float ALERT_BG_ALPHA = 0.15f;
        constexpr int PROP_ENUM_COLOR_COUNT = 3;
        constexpr float BOX_BORDER_SIZE = 1.0f;

        // Icon cache for Python toolbar
        std::unordered_map<std::string, uint64_t> g_icon_cache;
        std::mutex g_icon_cache_mutex;

        // Plugin icon ownership tracking
        std::unordered_map<std::string, std::vector<std::string>> g_plugin_icons;
        std::mutex g_plugin_icons_mutex;

        // Dynamic texture tracking
        std::atomic<bool> g_texture_service_alive{true};
        std::atomic<uint64_t> g_next_dynamic_texture_id{1};
        std::mutex g_dynamic_textures_mutex;

        class PyDynamicTexture;
        std::unordered_set<PyDynamicTexture*> g_all_dynamic_textures;
        std::unordered_map<std::string, std::vector<PyDynamicTexture*>> g_plugin_textures;
        std::unordered_map<std::string, std::unique_ptr<PyDynamicTexture>> g_tensor_cache;

        class PyDynamicTexture {
        public:
            PyDynamicTexture() {
                std::lock_guard lock(g_dynamic_textures_mutex);
                g_all_dynamic_textures.insert(this);
            }

            explicit PyDynamicTexture(const std::string& plugin_name)
                : plugin_name_(plugin_name) {
                std::lock_guard lock(g_dynamic_textures_mutex);
                g_all_dynamic_textures.insert(this);
                if (!plugin_name_.empty())
                    g_plugin_textures[plugin_name_].push_back(this);
            }

            ~PyDynamicTexture() {
                destroy();
                std::lock_guard lock(g_dynamic_textures_mutex);
                g_all_dynamic_textures.erase(this);
                if (!plugin_name_.empty()) {
                    auto it = g_plugin_textures.find(plugin_name_);
                    if (it != g_plugin_textures.end()) {
                        auto& vec = it->second;
                        vec.erase(std::remove(vec.begin(), vec.end(), this), vec.end());
                        if (vec.empty())
                            g_plugin_textures.erase(it);
                    }
                }
            }

            PyDynamicTexture(const PyDynamicTexture&) = delete;
            PyDynamicTexture& operator=(const PyDynamicTexture&) = delete;
            PyDynamicTexture(PyDynamicTexture&&) = delete;
            PyDynamicTexture& operator=(PyDynamicTexture&&) = delete;

            void update(const PyTensor& py_tensor) {
                lfs::python::require_ui_texture_creation_thread();
                const auto t = py_tensor.tensor();
                if (t.ndim() != 3)
                    throw std::invalid_argument("DynamicTexture requires 3D tensor [H, W, C]");
                if (t.size(2) != 3 && t.size(2) != 4)
                    throw std::invalid_argument("DynamicTexture channels must be 3 (RGB) or 4 (RGBA)");

                if (t.device() == core::Device::CPU && t.dtype() == core::DataType::UInt8) {
                    const auto bytes = t.contiguous();
                    if (!texture_)
                        texture_ = std::make_unique<lfs::vis::gui::UiTexture>();
                    if (!texture_->upload(bytes.ptr<uint8_t>(), t.size(1), t.size(0), t.size(2)) || !texture_->valid())
                        throw std::runtime_error("Failed to update UI texture");
                    width_ = t.size(1);
                    height_ = t.size(0);
                    return;
                }

                const auto orig_dtype = t.dtype();
                const auto device_tensor = t.device() == core::Device::CPU ? t.gpu() : t;
                const auto float_tensor = orig_dtype == core::DataType::Float32
                                              ? device_tensor
                                              : device_tensor.to(core::DataType::Float32);
                const auto normalized = orig_dtype == core::DataType::UInt8
                                            ? float_tensor / 255.0f
                                            : float_tensor;

                const int w = t.size(1);
                const int h = t.size(0);
                // This API is HWC. Resolve short images before the renderer's
                // CHW-first inference mistakes their height for a channel axis.
                const auto upload_tensor = (h == 1 || h == 3 || h == 4)
                                               ? normalized.permute({2, 0, 1}).contiguous()
                                               : normalized;

                if (!texture_) {
                    texture_ = std::make_unique<lfs::vis::gui::UiTexture>();
                }

                if (!texture_->upload(upload_tensor, w, h) || !texture_->valid())
                    throw std::runtime_error("Failed to update UI texture");
                width_ = w;
                height_ = h;
            }

            void destroy() {
                if (!texture_)
                    return;
                if (!g_texture_service_alive) {
                    texture_.release();
                } else if (lfs::python::on_graphics_thread()) {
                    texture_.reset();
                } else {
                    auto* raw = texture_.release();
                    lfs::python::schedule_graphics_callback([raw]() { delete raw; });
                }
                width_ = height_ = 0;
            }

            std::unique_ptr<lfs::vis::gui::UiTexture> release_texture() {
                width_ = height_ = 0;
                return std::move(texture_);
            }

            uint64_t texture_id() const {
                // RmlUI resolves this token through the live texture registry.
                // CUDA interop textures do not have an overlay descriptor set.
                return valid() ? registry_id_ : 0;
            }

            std::string rml_src_url(const int width, const int height) const {
                if (!valid())
                    return {};
                const int resolved_width = width > 0 ? width : width_;
                const int resolved_height = height > 0 ? height : height_;
                return texture_->rmlSrcUrl(resolved_width, resolved_height);
            }

            int width() const { return width_; }
            int height() const { return height_; }
            bool valid() const { return texture_ != nullptr && texture_->valid() && width_ > 0 && height_ > 0; }

            std::tuple<float, float> uv1() const {
                if (!texture_)
                    return {1.0f, 1.0f};
                return {1.0f, 1.0f};
            }

        private:
            const uint64_t registry_id_ =
                g_next_dynamic_texture_id.fetch_add(1, std::memory_order_relaxed);
            std::unique_ptr<lfs::vis::gui::UiTexture> texture_;
            std::string plugin_name_;
            int width_ = 0;
            int height_ = 0;
        };

        // Operator cancel callback (Python callable)
        nb::callable g_cancel_operator_py_callback;

        // Modal event callback (Python callable)
        nb::callable g_modal_event_py_callback;

        // Python event callbacks
        nb::object g_popup_draw_callback;
        nb::object g_show_new_project_callback;
        nb::object g_show_resume_popup_callback;
        nb::object g_request_exit_callback;
        lfs::event::HandlerId g_request_exit_handler_id = 0;
        nb::object
            g_project_switch_confirmation_callback;
        nb::object
            g_show_load_file_confirmation_callback;
        lfs::event::HandlerId g_show_load_file_confirmation_handler_id = 0;
        bool g_show_load_file_confirmation_with_batch = false;

        void register_load_file_confirmation(nb::object callback, bool with_batch) {
            using lfs::core::events::cmd::ShowLoadFileConfirmation;
            if (g_show_load_file_confirmation_handler_id != 0) {
                lfs::event::EventBridge::instance().unsubscribe(
                    typeid(ShowLoadFileConfirmation), g_show_load_file_confirmation_handler_id);
                g_show_load_file_confirmation_handler_id = 0;
            }
            g_show_load_file_confirmation_callback = std::move(callback);
            g_show_load_file_confirmation_with_batch = with_batch;
            if (!g_show_load_file_confirmation_callback || g_show_load_file_confirmation_callback.is_none())
                return;
            g_show_load_file_confirmation_handler_id = ShowLoadFileConfirmation::when([](const auto& event) {
                nb::gil_scoped_acquire guard;
                if (!g_show_load_file_confirmation_callback || g_show_load_file_confirmation_callback.is_none())
                    return;
                try {
                    nb::list paths;
                    for (const auto& path : event.paths)
                        paths.append(lfs::core::path_to_utf8(path));
                    if (event.continue_load) {
                        // Preserve the public callback arity for both registration APIs.
                        auto file_menu = nb::module_::import_("lfs_plugins.file_menu");
                        file_menu.attr("_show_load_file_confirmation")(
                            paths, event.is_dataset, event.replace, event.user_batch,
                            nb::cpp_function([resume = event.continue_load](bool stop_training) {
                                resume(stop_training);
                            }));
                    } else if (g_show_load_file_confirmation_with_batch) {
                        g_show_load_file_confirmation_callback(paths, event.is_dataset, event.replace, event.user_batch);
                    } else {
                        g_show_load_file_confirmation_callback(paths, event.is_dataset, event.replace);
                    }
                } catch (const std::exception& error) {
                    LOG_ERROR("Load-file confirmation callback error: {}", error.what());
                }
            });
        }

        nb::object
            g_stop_training_confirmation_callback;
        nb::object g_open_camera_preview_callback;
        bool g_open_camera_preview_accepts_view_index = false;
        nb::object g_open_image_preview_callback;
        bool g_open_image_preview_with_sequence = false;
        lfs::event::HandlerId g_open_camera_preview_handler_id = 0;
        lfs::event::HandlerId g_open_image_preview_handler_id = 0;
        constexpr std::string_view LEGACY_POPUP_PANEL = "__legacy_popup__";
        constexpr std::string_view LEGACY_POPUP_SECTION = "draw";
        const std::string LEGACY_POPUP_PANEL_STR{LEGACY_POPUP_PANEL};
        const std::string LEGACY_POPUP_SECTION_STR{LEGACY_POPUP_SECTION};

        void warnLegacyPopupDrawCallbackOnce() {
            static std::once_flag once;
            std::call_once(once, [] {
                LOG_WARN("Rml transition: 'register_popup_draw_callback' is a legacy immediate-mode "
                         "compatibility path. Keep existing plugins working, but prefer retained "
                         "Rml panels or UI hooks for new UI.");
            });
        }

        // Speed overlay state for status bar
        struct SpeedOverlayState {
            float wasd_speed = 0.0f;
            float zoom_speed = 0.0f;
            std::chrono::steady_clock::time_point wasd_start;
            std::chrono::steady_clock::time_point zoom_start;
            bool wasd_visible = false;
            bool zoom_visible = false;
            static constexpr auto DURATION = std::chrono::milliseconds(3000);
            static constexpr float FADE_MS = 500.0f;

            void show_wasd(float speed) {
                wasd_speed = speed;
                wasd_visible = true;
                wasd_start = std::chrono::steady_clock::now();
            }

            void show_zoom(float speed) {
                zoom_speed = speed;
                zoom_visible = true;
                zoom_start = std::chrono::steady_clock::now();
            }

            std::tuple<float, float> get_wasd() const {
                if (!wasd_visible)
                    return {0.0f, 0.0f};
                const auto now = std::chrono::steady_clock::now();
                if (now - wasd_start >= DURATION)
                    return {0.0f, 0.0f};
                const auto remaining = DURATION - std::chrono::duration_cast<std::chrono::milliseconds>(now - wasd_start);
                const float alpha = (remaining.count() < FADE_MS) ? remaining.count() / FADE_MS : 1.0f;
                return {wasd_speed, alpha};
            }

            std::tuple<float, float> get_zoom() const {
                if (!zoom_visible)
                    return {0.0f, 0.0f};
                const auto now = std::chrono::steady_clock::now();
                if (now - zoom_start >= DURATION)
                    return {0.0f, 0.0f};
                const auto remaining = DURATION - std::chrono::duration_cast<std::chrono::milliseconds>(now - zoom_start);
                const float alpha = (remaining.count() < FADE_MS) ? remaining.count() / FADE_MS : 1.0f;
                return {zoom_speed, alpha};
            }
        };
        SpeedOverlayState g_speed_overlay_state;

        // Python operator instance registry - stores instances for property setting
        std::unordered_map<std::string, nb::object> g_python_operator_instances;
        std::mutex g_python_operator_mutex;

        nb::object get_python_operator_instance(const std::string& id) {
            std::lock_guard lock(g_python_operator_mutex);
            auto it = g_python_operator_instances.find(id);
            if (it != g_python_operator_instances.end()) {
                return it->second;
            }
            return nb::none();
        }

        void store_python_operator_instance(const std::string& id, nb::object instance) {
            std::lock_guard lock(g_python_operator_mutex);
            g_python_operator_instances[id] = std::move(instance);
        }

        void remove_python_operator_instance(const std::string& id) {
            std::lock_guard lock(g_python_operator_mutex);
            g_python_operator_instances.erase(id);
        }

    } // namespace

    std::string rml_src_for_dynamic_texture(const uint64_t texture_id, const int width, const int height) {
        if (texture_id == 0)
            return {};

        std::lock_guard lock(g_dynamic_textures_mutex);
        for (const auto* texture : g_all_dynamic_textures) {
            if (texture && texture->texture_id() == texture_id)
                return texture->rml_src_url(width, height);
        }
        return {};
    }

    namespace {

        void push_python_operator_undo_entry(const std::string& label, nb::object instance) {
            if (!instance.is_valid() || instance.is_none()) {
                return;
            }
            if (!nb::hasattr(instance, "undo") || !nb::hasattr(instance, "redo")) {
                return;
            }

            auto entry = std::make_unique<lfs::python::PyUndoEntry>(
                label,
                instance.attr("undo"),
                instance.attr("redo"),
                "python.operator",
                "python",
                "operator");
            vis::op::undoHistory().push(std::move(entry));
        }

        uint64_t load_icon_from_path(const std::filesystem::path& path, const std::string& cache_key) {
            const auto [data, width, height, channels] = lfs::core::load_image_with_alpha(path);

            const auto result = lfs::python::create_ui_texture(data, width, height, channels);
            lfs::core::free_image(data);
            const auto texture_id = result.texture_id;

            {
                std::lock_guard lock(g_icon_cache_mutex);
                g_icon_cache[cache_key] = texture_id;
            }

            return texture_id;
        }

        constexpr const char* DEFAULT_ICON = "default.png";

        uint64_t load_default_icon() {
            {
                std::lock_guard lock(g_icon_cache_mutex);
                auto it = g_icon_cache.find(DEFAULT_ICON);
                if (it != g_icon_cache.end()) {
                    return it->second;
                }
            }
            lfs::python::require_ui_texture_creation_thread();
            try {
                return load_icon_from_path(lfs::vis::getAssetPath("icon/" + std::string(DEFAULT_ICON)), DEFAULT_ICON);
            } catch (const std::exception& e) {
                LOG_WARN("Failed to load default icon: {}", e.what());
                return 0;
            }
        }

        uint64_t load_icon_texture(const std::string& icon_name) {
            {
                std::lock_guard lock(g_icon_cache_mutex);
                auto it = g_icon_cache.find(icon_name);
                if (it != g_icon_cache.end()) {
                    return it->second;
                }
            }

            lfs::python::require_ui_texture_creation_thread();

            try {
                return load_icon_from_path(lfs::vis::getAssetPath("icon/" + icon_name), icon_name);
            } catch (const std::exception& e) {
                LOG_WARN("Failed to load icon {}: {}", icon_name, e.what());
                return load_default_icon();
            }
        }

        uint64_t load_scene_icon(const std::string& icon_name) {
            const std::string cache_key = "scene/" + icon_name + ".png";
            {
                std::lock_guard lock(g_icon_cache_mutex);
                auto it = g_icon_cache.find(cache_key);
                if (it != g_icon_cache.end()) {
                    return it->second;
                }
            }

            lfs::python::require_ui_texture_creation_thread();

            try {
                return load_icon_from_path(lfs::vis::getAssetPath("icon/scene/" + icon_name + ".png"), cache_key);
            } catch (const std::exception& e) {
                LOG_WARN("Failed to load scene icon {}: {}", icon_name, e.what());
                return load_default_icon();
            }
        }

        uint64_t load_plugin_icon(const std::string& icon_name,
                                  const std::string& plugin_path,
                                  const std::string& plugin_name) {
            const std::string cache_key = "plugin:" + plugin_name + ":" + icon_name;

            {
                std::lock_guard lock(g_icon_cache_mutex);
                auto it = g_icon_cache.find(cache_key);
                if (it != g_icon_cache.end()) {
                    return it->second;
                }
            }

            lfs::python::require_ui_texture_creation_thread();

            std::filesystem::path icon_path = lfs::core::utf8_to_path(plugin_path) / "icons" / (icon_name + ".png");

            if (!lfs::core::native_fs::exists(icon_path)) {
                icon_path = lfs::vis::getAssetPath("icon/" + icon_name + ".png");
            }

            try {
                const auto tex = load_icon_from_path(icon_path, cache_key);

                {
                    std::lock_guard lock(g_plugin_icons_mutex);
                    g_plugin_icons[plugin_name].push_back(cache_key);
                }

                return tex;
            } catch (const std::exception& e) {
                LOG_WARN("Failed to load plugin icon {}: {}", icon_name, e.what());
                return load_default_icon();
            }
        }

        void free_plugin_icons(const std::string& plugin_name) {
            std::vector<std::string> keys_to_free;
            {
                std::lock_guard lock(g_plugin_icons_mutex);
                auto it = g_plugin_icons.find(plugin_name);
                if (it != g_plugin_icons.end()) {
                    keys_to_free = std::move(it->second);
                    g_plugin_icons.erase(it);
                }
            }

            std::vector<uint64_t> tex_ids;
            {
                std::lock_guard lock(g_icon_cache_mutex);
                for (const auto& key : keys_to_free) {
                    auto it = g_icon_cache.find(key);
                    if (it != g_icon_cache.end()) {
                        tex_ids.push_back(it->second);
                        g_icon_cache.erase(it);
                    }
                }
            }

            if (tex_ids.empty())
                return;

            if (lfs::python::on_graphics_thread()) {
                for (auto id : tex_ids)
                    lfs::python::delete_ui_texture(id);
            } else {
                lfs::python::schedule_graphics_callback([ids = std::move(tex_ids)]() {
                    for (auto id : ids)
                        lfs::python::delete_ui_texture(id);
                });
            }
        }

        void free_plugin_textures(const std::string& plugin_name) {
            const bool graphics_thread = lfs::python::on_graphics_thread();
            std::vector<lfs::vis::gui::UiTexture*> deferred;
            {
                std::lock_guard lock(g_dynamic_textures_mutex);
                auto it = g_plugin_textures.find(plugin_name);
                if (it == g_plugin_textures.end())
                    return;
                for (auto* tex : it->second) {
                    if (graphics_thread) {
                        tex->destroy();
                    } else {
                        auto texture = tex->release_texture();
                        if (texture)
                            deferred.push_back(texture.release());
                    }
                    g_all_dynamic_textures.erase(tex);
                }
                g_plugin_textures.erase(it);
            }
            if (!deferred.empty()) {
                lfs::python::schedule_graphics_callback([ptrs = std::move(deferred)]() {
                    for (auto* p : ptrs)
                        delete p;
                });
            }
        }

        // Thread-local layout stack for hierarchical layouts
        thread_local std::stack<LayoutContext> g_layout_stack;

        constexpr float kOverlayTextSize = 14.0f;
        constexpr float kPi = 3.14159265358979323846f;

        lfs::rendering::OverlayColor overlayColor(const nb::object& color) {
            const auto length = nb::len(color);
            assert(length == 3 || length == 4);
            if (length == 3) {
                const auto rgb =
                    nb::cast<std::tuple<float, float, float>>(color);
                return {
                    std::get<0>(rgb),
                    std::get<1>(rgb),
                    std::get<2>(rgb),
                    1.0f,
                };
            }
            if (length != 4)
                throw std::invalid_argument("overlay color must have 3 or 4 components");
            const auto rgba =
                nb::cast<std::tuple<float, float, float, float>>(color);
            return {
                std::get<0>(rgba),
                std::get<1>(rgba),
                std::get<2>(rgba),
                std::get<3>(rgba),
            };
        }

        lfs::rendering::ScreenOverlayRenderer* activeOverlayRenderer() {
            auto* const renderer = get_overlay_draw_context().renderer;
            return renderer && renderer->isFrameActive() ? renderer : nullptr;
        }

        const std::vector<glm::vec2>& roundedRectPoints(
            const float x0, const float y0, const float x1, const float y1,
            const float requested_radius) {
            static thread_local std::vector<glm::vec2> points;
            points.clear();

            const glm::vec2 min = glm::min(glm::vec2{x0, y0}, glm::vec2{x1, y1});
            const glm::vec2 max = glm::max(glm::vec2{x0, y0}, glm::vec2{x1, y1});
            const float radius =
                std::clamp(requested_radius, 0.0f,
                           0.5f * std::min(max.x - min.x, max.y - min.y));
            if (radius <= 0.0f) {
                points.emplace_back(min.x, min.y);
                points.emplace_back(max.x, min.y);
                points.emplace_back(max.x, max.y);
                points.emplace_back(min.x, max.y);
                return points;
            }

            const int segments = std::clamp(
                static_cast<int>(std::ceil(radius * 0.35f)), 3, 24);
            const std::array<glm::vec2, 4> centers = {
                glm::vec2{max.x - radius, min.y + radius},
                glm::vec2{max.x - radius, max.y - radius},
                glm::vec2{min.x + radius, max.y - radius},
                glm::vec2{min.x + radius, min.y + radius},
            };
            const std::array<float, 4> starts = {
                -0.5f * kPi,
                0.0f,
                0.5f * kPi,
                kPi,
            };

            points.reserve(static_cast<std::size_t>(segments + 1) * centers.size());
            for (std::size_t corner = 0; corner < centers.size(); ++corner) {
                for (int segment = 0; segment <= segments; ++segment) {
                    const float angle =
                        starts[corner] +
                        0.5f * kPi * static_cast<float>(segment) /
                            static_cast<float>(segments);
                    points.push_back(
                        centers[corner] +
                        radius * glm::vec2{std::cos(angle), std::sin(angle)});
                }
            }
            return points;
        }

        std::vector<glm::vec2> overlayPoints(
            const std::vector<std::tuple<float, float>>& points) {
            std::vector<glm::vec2> result;
            result.reserve(points.size());
            for (const auto& [x, y] : points)
                result.emplace_back(x, y);
            return result;
        }

        // Window flags for Python bindings
        struct PyWindowFlags {
            static constexpr int NONE = 0;
            static constexpr int NoScrollbar = 1 << 0;
            static constexpr int NoScrollWithMouse = 1 << 1;
            static constexpr int MenuBar = 1 << 2;
            static constexpr int NoResize = 1 << 3;
            static constexpr int NoMove = 1 << 4;
            static constexpr int NoCollapse = 1 << 5;
            static constexpr int AlwaysAutoResize = 1 << 6;
            static constexpr int NoTitleBar = 1 << 7;
            static constexpr int NoNavFocus = 1 << 8;
            static constexpr int NoInputs = 1 << 9;
            static constexpr int NoBackground = 1 << 10;
            static constexpr int NoFocusOnAppearing = 1 << 11;
            static constexpr int NoBringToFrontOnFocus = 1 << 12;
        };

        enum class PyKey {
            ESCAPE = 526,
            ENTER = 525,
            TAB = 512,
            BACKSPACE = 523,
            DELETE_KEY = 522,
            SPACE = 524,
            LEFT = 513,
            RIGHT = 514,
            UP = 515,
            DOWN = 516,
            HOME = 519,
            END = 520,
            F = 551,
            B = 547,
            E = 550,
            I = 554,
            M = 558,
            O = 560,
            R = 563,
            T = 565,
            X = 569,
            KEY_1 = 537,
            MINUS = 598,
            EQUAL = 602,
            F2 = 573,
        };

        struct KeyboardFrameState {
            std::array<bool, SDL_SCANCODE_COUNT> previous{};
            std::array<bool, SDL_SCANCODE_COUNT> current{};
            std::thread::id ui_thread;
            bool initialized = false;
        };

        KeyboardFrameState g_keyboard_frame;

        [[nodiscard]] SDL_Scancode to_sdl_scancode(const PyKey key) {
            switch (key) {
            case PyKey::ESCAPE: return SDL_SCANCODE_ESCAPE;
            case PyKey::ENTER: return SDL_SCANCODE_RETURN;
            case PyKey::TAB: return SDL_SCANCODE_TAB;
            case PyKey::BACKSPACE: return SDL_SCANCODE_BACKSPACE;
            case PyKey::DELETE_KEY: return SDL_SCANCODE_DELETE;
            case PyKey::SPACE: return SDL_SCANCODE_SPACE;
            case PyKey::LEFT: return SDL_SCANCODE_LEFT;
            case PyKey::RIGHT: return SDL_SCANCODE_RIGHT;
            case PyKey::UP: return SDL_SCANCODE_UP;
            case PyKey::DOWN: return SDL_SCANCODE_DOWN;
            case PyKey::HOME: return SDL_SCANCODE_HOME;
            case PyKey::END: return SDL_SCANCODE_END;
            case PyKey::B: return SDL_SCANCODE_B;
            case PyKey::E: return SDL_SCANCODE_E;
            case PyKey::F: return SDL_SCANCODE_F;
            case PyKey::I: return SDL_SCANCODE_I;
            case PyKey::M: return SDL_SCANCODE_M;
            case PyKey::O: return SDL_SCANCODE_O;
            case PyKey::R: return SDL_SCANCODE_R;
            case PyKey::T: return SDL_SCANCODE_T;
            case PyKey::X: return SDL_SCANCODE_X;
            case PyKey::KEY_1: return SDL_SCANCODE_1;
            case PyKey::MINUS: return SDL_SCANCODE_MINUS;
            case PyKey::EQUAL: return SDL_SCANCODE_EQUALS;
            case PyKey::F2: return SDL_SCANCODE_F2;
            }
            return SDL_SCANCODE_UNKNOWN;
        }

        void begin_keyboard_ui_frame() {
            g_keyboard_frame.previous = g_keyboard_frame.current;
            g_keyboard_frame.current.fill(false);

            int key_count = 0;
            const bool* const state = SDL_GetKeyboardState(&key_count);
            if (state) {
                const auto count = std::min(
                    static_cast<size_t>(std::max(key_count, 0)),
                    g_keyboard_frame.current.size());
                std::copy_n(state, count, g_keyboard_frame.current.begin());
            }
            g_keyboard_frame.ui_thread = std::this_thread::get_id();
            g_keyboard_frame.initialized = true;
        }

        [[nodiscard]] bool is_key_down(const PyKey key) {
            const auto scancode = to_sdl_scancode(key);
            if (scancode == SDL_SCANCODE_UNKNOWN)
                return false;

            int key_count = 0;
            const bool* const state = SDL_GetKeyboardState(&key_count);
            const auto index = static_cast<int>(scancode);
            return state && index >= 0 && index < key_count && state[index];
        }

        [[nodiscard]] bool is_key_pressed(const PyKey key) {
            if (!g_keyboard_frame.initialized)
                return false;
            assert(g_keyboard_frame.ui_thread == std::this_thread::get_id() &&
                   "is_key_pressed must be queried on the UI thread");

            const auto scancode = to_sdl_scancode(key);
            if (scancode == SDL_SCANCODE_UNKNOWN)
                return false;
            const auto index = static_cast<size_t>(scancode);
            return g_keyboard_frame.current[index] &&
                   !g_keyboard_frame.previous[index];
        }

        // Image texture preload cache for Python image preview
        struct PreloadEntry {
            std::future<std::tuple<unsigned char*, int, int, int>> future;
            std::atomic<bool> ready{false};
        };
        std::unordered_map<std::string, std::unique_ptr<PreloadEntry>> g_preload_cache;
        std::mutex g_preload_mutex;

        int g_max_texture_size = 0;

        void ensure_max_texture_size() {
            if (g_max_texture_size == 0)
                g_max_texture_size = lfs::python::get_max_texture_size();
        }

        std::tuple<uint64_t, int, int> create_ui_texture_from_data(unsigned char* data, const int width, const int height, const int channels) {
            if (!data || width <= 0 || height <= 0)
                return {0, 0, 0};

            lfs::python::require_ui_texture_creation_thread();
            ensure_max_texture_size();

            const auto result = lfs::python::create_ui_texture(data, width, height, channels);
            return {static_cast<uint64_t>(result.texture_id), result.width, result.height};
        }

        // SDL returns clipboard payloads keyed by MIME type, chosen by the source app
        // (browsers use image/png, native copies may use image/bmp, etc.), so scan every
        // advertised image/* type rather than guessing a fixed set.
        bool clipboard_has_image() {
            size_t count = 0;
            char** mimes = SDL_GetClipboardMimeTypes(&count);
            if (!mimes)
                return false;
            bool found = false;
            for (size_t i = 0; i < count; ++i) {
                if (mimes[i] && std::string_view(mimes[i]).starts_with("image/")) {
                    found = true;
                    break;
                }
            }
            SDL_free(mimes);
            return found;
        }

        // Returns an owning RGB buffer (caller frees with lfs::core::free_image), or
        // {nullptr, 0, 0, 0} when the clipboard holds no decodable image.
        std::tuple<unsigned char*, int, int, int> decode_clipboard_image() {
            size_t count = 0;
            char** mimes = SDL_GetClipboardMimeTypes(&count);
            if (!mimes)
                return {nullptr, 0, 0, 0};

            std::tuple<unsigned char*, int, int, int> image{nullptr, 0, 0, 0};
            for (size_t i = 0; i < count; ++i) {
                if (!mimes[i] || !std::string_view(mimes[i]).starts_with("image/"))
                    continue;

                size_t size = 0;
                void* raw = SDL_GetClipboardData(mimes[i], &size);
                if (!raw)
                    continue;
                if (size == 0) {
                    SDL_free(raw);
                    continue;
                }

                try {
                    image = lfs::core::load_image_from_memory(
                        static_cast<const uint8_t*>(raw), size);
                } catch (const std::exception& e) {
                    LOG_WARN("Clipboard image decode failed ({}): {}", mimes[i], e.what());
                }
                SDL_free(raw);
                if (std::get<0>(image))
                    break;
            }
            SDL_free(mimes);
            return image;
        }

        vis::op::OperatorResult parse_operator_result(nb::object result, nb::object instance = nb::none()) {
            if (nb::isinstance<nb::set>(result)) {
                nb::set result_set = nb::cast<nb::set>(result);
                for (auto item : result_set) {
                    std::string s = nb::cast<std::string>(item);
                    if (s == "FINISHED")
                        return vis::op::OperatorResult::FINISHED;
                    if (s == "RUNNING_MODAL")
                        return vis::op::OperatorResult::RUNNING_MODAL;
                    if (s == "CANCELLED")
                        return vis::op::OperatorResult::CANCELLED;
                    if (s == "PASS_THROUGH")
                        return vis::op::OperatorResult::PASS_THROUGH;
                }
            } else if (nb::isinstance<nb::str>(result)) {
                std::string s = nb::cast<std::string>(result);
                if (s == "FINISHED")
                    return vis::op::OperatorResult::FINISHED;
                if (s == "RUNNING_MODAL")
                    return vis::op::OperatorResult::RUNNING_MODAL;
                if (s == "CANCELLED")
                    return vis::op::OperatorResult::CANCELLED;
                if (s == "PASS_THROUGH")
                    return vis::op::OperatorResult::PASS_THROUGH;
            } else if (nb::isinstance<nb::dict>(result)) {
                nb::dict result_dict = nb::cast<nb::dict>(result);
                vis::op::OperatorResult status = vis::op::OperatorResult::CANCELLED;
                nb::dict data;

                for (auto [key, value] : result_dict) {
                    std::string key_str = nb::cast<std::string>(key);
                    if (key_str == "status") {
                        std::string status_str = nb::cast<std::string>(value);
                        if (status_str == "FINISHED")
                            status = vis::op::OperatorResult::FINISHED;
                        else if (status_str == "RUNNING_MODAL")
                            status = vis::op::OperatorResult::RUNNING_MODAL;
                        else if (status_str == "CANCELLED")
                            status = vis::op::OperatorResult::CANCELLED;
                        else if (status_str == "PASS_THROUGH")
                            status = vis::op::OperatorResult::PASS_THROUGH;
                    } else {
                        data[key] = value;
                    }
                }

                if (instance.is_valid() && !instance.is_none()) {
                    nb::setattr(instance, "_return_data", data);
                }

                return status;
            }
            return vis::op::OperatorResult::CANCELLED;
        }

        void apply_operator_props_to_python_instance(const std::string& operator_id,
                                                     const vis::op::OperatorProperties& props,
                                                     nb::object instance) {
            const auto group = core::prop::PropertyRegistry::instance().get_group_snapshot(
                "operator." + operator_id);
            if (!group || !instance.is_valid() || instance.is_none()) {
                return;
            }

            for (const auto& property : group->properties) {
                if (!property.has_flag(core::prop::PROP_OPERATOR_ARG) || !props.has(property.id)) {
                    continue;
                }

                try {
                    switch (property.type) {
                    case core::prop::PropType::Bool:
                        if (const auto value = props.get<bool>(property.id)) {
                            nb::setattr(instance, property.id.c_str(), nb::bool_(*value));
                        }
                        break;
                    case core::prop::PropType::Int:
                    case core::prop::PropType::SizeT:
                        if (const auto value = props.get<int>(property.id)) {
                            nb::setattr(instance, property.id.c_str(), nb::int_(*value));
                        }
                        break;
                    case core::prop::PropType::Float:
                        if (const auto value = props.get<float>(property.id)) {
                            nb::setattr(instance, property.id.c_str(), nb::float_(*value));
                        }
                        break;
                    case core::prop::PropType::String:
                    case core::prop::PropType::Enum:
                        if (const auto value = props.get<std::string>(property.id)) {
                            nb::setattr(instance, property.id.c_str(), nb::str(value->c_str()));
                        }
                        break;
                    case core::prop::PropType::Vec3:
                    case core::prop::PropType::Color3: {
                        nb::list values;
                        if (const auto value = props.get<glm::vec3>(property.id)) {
                            values.append(nb::float_(value->x));
                            values.append(nb::float_(value->y));
                            values.append(nb::float_(value->z));
                            nb::setattr(instance, property.id.c_str(), values);
                        }
                        break;
                    }
                    case core::prop::PropType::FloatVector: {
                        nb::list values;
                        if (property.vector_size == 3) {
                            if (const auto value = props.get<glm::vec3>(property.id)) {
                                values.append(nb::float_(value->x));
                                values.append(nb::float_(value->y));
                                values.append(nb::float_(value->z));
                                nb::setattr(instance, property.id.c_str(), values);
                            }
                        } else if (const auto value = props.get<std::vector<float>>(property.id)) {
                            for (float item : *value) {
                                values.append(nb::float_(item));
                            }
                            nb::setattr(instance, property.id.c_str(), values);
                        }
                        break;
                    }
                    case core::prop::PropType::Vec2:
                    case core::prop::PropType::Vec4:
                    case core::prop::PropType::Quat:
                    case core::prop::PropType::Mat4:
                    case core::prop::PropType::Color4: {
                        if (const auto value = props.get<std::vector<float>>(property.id)) {
                            nb::list values;
                            for (float item : *value) {
                                values.append(nb::float_(item));
                            }
                            nb::setattr(instance, property.id.c_str(), values);
                        }
                        break;
                    }
                    case core::prop::PropType::IntVector: {
                        if (const auto value = props.get<std::vector<int>>(property.id)) {
                            nb::list values;
                            for (int item : *value) {
                                values.append(nb::int_(item));
                            }
                            nb::setattr(instance, property.id.c_str(), values);
                        }
                        break;
                    }
                    case core::prop::PropType::Tensor:
                        LOG_DEBUG("Skipping tensor property '{}' for Python operator '{}'",
                                  property.id, operator_id);
                        break;
                    }
                } catch (const std::exception& e) {
                    LOG_ERROR("Failed to assign Python operator property '{}.{}': {}",
                              operator_id, property.id, e.what());
                }
            }
        }

        bool register_python_operator_to_cpp(nb::object cls) {
            std::string id = get_class_id(cls);
            std::string label;
            std::string description;

            if (nb::hasattr(cls, "label")) {
                label = nb::cast<std::string>(cls.attr("label"));
            }
            if (nb::hasattr(cls, "description")) {
                description = nb::cast<std::string>(cls.attr("description"));
            }

            nb::object instance;
            try {
                instance = cls();
            } catch (const std::exception& e) {
                LOG_ERROR("register_python_operator: failed to create instance for '{}': {}", id, e.what());
                return false;
            }

            bool has_poll = nb::hasattr(cls, "poll");
            bool has_invoke = nb::hasattr(instance, "invoke");
            bool has_execute = nb::hasattr(instance, "execute");
            bool has_modal = nb::hasattr(instance, "modal");
            bool has_cancel = nb::hasattr(instance, "cancel");
            bool has_undo = nb::hasattr(instance, "undo") && nb::hasattr(instance, "redo");

            vis::op::OperatorDescriptor desc;
            desc.python_class_id = id;
            desc.label = label.empty() ? id : label;
            desc.description = description;
            desc.source = vis::op::OperatorSource::PYTHON;
            desc.flags = vis::op::OperatorFlags::REGISTER;
            if (has_undo) {
                desc.flags = desc.flags | vis::op::OperatorFlags::UNDO;
            }
            if (has_modal) {
                desc.flags = desc.flags | vis::op::OperatorFlags::MODAL;
            }

            vis::op::CallbackOperator callbacks;

            if (has_poll) {
                callbacks.poll = [class_id = id]() -> bool {
                    nb::gil_scoped_acquire gil;
                    nb::object instance = get_python_operator_instance(class_id);
                    if (!instance.is_valid() || instance.is_none()) {
                        LOG_ERROR("Python operator '{}' not found during poll", class_id);
                        return false;
                    }
                    try {
                        nb::object cls = nb::borrow(instance.type());
                        return nb::cast<bool>(cls.attr("poll")(nb::none()));
                    } catch (const std::exception& e) {
                        LOG_ERROR("Operator poll error: {}", e.what());
                        return false;
                    }
                };
            }

            if (has_invoke || has_execute) {
                callbacks.invoke = [class_id = id, label = desc.label, has_invoke, has_undo](vis::op::OperatorProperties& props) -> vis::op::OperatorResult {
                    nb::gil_scoped_acquire gil;
                    nb::object instance = get_python_operator_instance(class_id);
                    if (!instance.is_valid() || instance.is_none()) {
                        LOG_ERROR("Python operator '{}' not found during invoke", class_id);
                        return vis::op::OperatorResult::CANCELLED;
                    }
                    try {
                        apply_operator_props_to_python_instance(class_id, props, instance);
                        nb::object result;
                        if (has_invoke) {
                            PyEvent py_event;
                            py_event.type = "INVOKE";
                            py_event.value = "NOTHING";
                            result = instance.attr("invoke")(nb::none(), py_event);
                        } else {
                            result = instance.attr("execute")(nb::none());
                        }
                        const auto status = parse_operator_result(result, instance);
                        if (has_undo && status == vis::op::OperatorResult::FINISHED) {
                            push_python_operator_undo_entry(label.empty() ? class_id : label, instance);
                        }
                        return status;
                    } catch (const std::exception& e) {
                        LOG_ERROR("Operator invoke error: {}", e.what());
                        return vis::op::OperatorResult::CANCELLED;
                    }
                };
            }

            if (has_modal) {
                callbacks.modal = [class_id = id, label = desc.label, has_undo](const vis::op::ModalEvent& event,
                                                                                vis::op::OperatorProperties& /*props*/) -> vis::op::OperatorResult {
                    nb::gil_scoped_acquire gil;
                    nb::object instance = get_python_operator_instance(class_id);
                    if (!instance.is_valid() || instance.is_none()) {
                        LOG_ERROR("Python operator '{}' not found during modal", class_id);
                        return vis::op::OperatorResult::CANCELLED;
                    }
                    try {
                        PyEvent py_event = convert_modal_event(event);
                        const auto redraw_generation_before = lfs::python::redraw_request_generation();
                        nb::object result = instance.attr("modal")(nb::none(), py_event);
                        if (lfs::python::redraw_request_generation() != redraw_generation_before)
                            lfs::python::request_pre_scene_panel_sync();
                        const auto status = parse_operator_result(result, instance);
                        if (has_undo && status == vis::op::OperatorResult::FINISHED) {
                            push_python_operator_undo_entry(label.empty() ? class_id : label, instance);
                        }
                        return status;
                    } catch (const std::exception& e) {
                        LOG_ERROR("Operator modal error: {}", e.what());
                        return vis::op::OperatorResult::CANCELLED;
                    }
                };
            }

            if (has_cancel) {
                callbacks.cancel = [class_id = id]() {
                    nb::gil_scoped_acquire gil;
                    nb::object instance = get_python_operator_instance(class_id);
                    if (!instance.is_valid() || instance.is_none()) {
                        LOG_ERROR("Python operator '{}' not found during cancel", class_id);
                        return;
                    }
                    try {
                        instance.attr("cancel")(nb::none());
                    } catch (const std::exception& e) {
                        LOG_ERROR("Operator cancel error: {}", e.what());
                    }
                };
            }

            try {
                store_python_operator_instance(id, instance);
                vis::op::operators().registerCallbackOperator(std::move(desc), std::move(callbacks));
            } catch (const std::exception& e) {
                remove_python_operator_instance(id);
                LOG_ERROR("register_python_operator: failed to publish '{}': {}", id, e.what());
                return false;
            }

            LOG_DEBUG("Operator '{}' registered", id);
            return true;
        }
    } // namespace

    namespace {
        std::string key_to_type_string(int key) {
            if (key >= lfs::vis::input::KEY_A && key <= lfs::vis::input::KEY_Z) {
                return std::string("KEY_") + static_cast<char>('A' + (key - lfs::vis::input::KEY_A));
            }
            if (key >= lfs::vis::input::KEY_0 && key <= lfs::vis::input::KEY_9) {
                return std::string("KEY_") + static_cast<char>('0' + (key - lfs::vis::input::KEY_0));
            }
            if (key >= lfs::vis::input::KEY_KP_0 && key <= lfs::vis::input::KEY_KP_9) {
                return std::string("KEY_") + static_cast<char>('0' + (key - lfs::vis::input::KEY_KP_0));
            }
            switch (key) {
            case lfs::vis::input::KEY_SPACE: return "SPACE";
            case lfs::vis::input::KEY_ESCAPE: return "ESC";
            case lfs::vis::input::KEY_ENTER: return "RET";
            case lfs::vis::input::KEY_KP_ENTER: return "RET";
            case lfs::vis::input::KEY_TAB: return "TAB";
            case lfs::vis::input::KEY_BACKSPACE: return "BACK_SPACE";
            case lfs::vis::input::KEY_DELETE: return "DEL";
            case lfs::vis::input::KEY_LEFT: return "LEFT_ARROW";
            case lfs::vis::input::KEY_RIGHT: return "RIGHT_ARROW";
            case lfs::vis::input::KEY_UP: return "UP_ARROW";
            case lfs::vis::input::KEY_DOWN: return "DOWN_ARROW";
            case lfs::vis::input::KEY_HOME: return "HOME";
            case lfs::vis::input::KEY_END: return "END";
            case lfs::vis::input::KEY_PAGE_UP: return "PAGE_UP";
            case lfs::vis::input::KEY_PAGE_DOWN: return "PAGE_DOWN";
            case lfs::vis::input::KEY_LEFT_SHIFT:
            case lfs::vis::input::KEY_RIGHT_SHIFT: return "LEFT_SHIFT";
            case lfs::vis::input::KEY_LEFT_CONTROL:
            case lfs::vis::input::KEY_RIGHT_CONTROL: return "LEFT_CTRL";
            case lfs::vis::input::KEY_LEFT_ALT:
            case lfs::vis::input::KEY_RIGHT_ALT: return "LEFT_ALT";
            case lfs::vis::input::KEY_F1: return "F1";
            case lfs::vis::input::KEY_F2: return "F2";
            case lfs::vis::input::KEY_F3: return "F3";
            case lfs::vis::input::KEY_F4: return "F4";
            case lfs::vis::input::KEY_F5: return "F5";
            case lfs::vis::input::KEY_F6: return "F6";
            case lfs::vis::input::KEY_F7: return "F7";
            case lfs::vis::input::KEY_F8: return "F8";
            case lfs::vis::input::KEY_F9: return "F9";
            case lfs::vis::input::KEY_F10: return "F10";
            case lfs::vis::input::KEY_F11: return "F11";
            case lfs::vis::input::KEY_F12: return "F12";
            default: return "NONE";
            }
        }

        std::string button_to_type_string(int button) {
            switch (button) {
            case static_cast<int>(lfs::vis::input::AppMouseButton::LEFT): return "LEFTMOUSE";
            case static_cast<int>(lfs::vis::input::AppMouseButton::RIGHT): return "RIGHTMOUSE";
            case static_cast<int>(lfs::vis::input::AppMouseButton::MIDDLE): return "MIDDLEMOUSE";
            default: return "MOUSE";
            }
        }

        std::string action_to_value_string(int action) {
            switch (action) {
            case lfs::vis::input::ACTION_PRESS: return "PRESS";
            case lfs::vis::input::ACTION_RELEASE: return "RELEASE";
            default: return "NOTHING";
            }
        }
    } // namespace

    PyEvent convert_modal_event(const vis::op::ModalEvent& event) {
        PyEvent py_event;

        if (const auto* mouse_btn = event.as<vis::MouseButtonEvent>()) {
            py_event.type = button_to_type_string(mouse_btn->button);
            py_event.value = action_to_value_string(mouse_btn->action);
            py_event.mouse_x = mouse_btn->position.x;
            py_event.mouse_y = mouse_btn->position.y;
            py_event.mouse_region_x = mouse_btn->position.x;
            py_event.mouse_region_y = mouse_btn->position.y;
            py_event.shift = (mouse_btn->mods & lfs::vis::input::KEYMOD_SHIFT) != 0;
            py_event.ctrl = (mouse_btn->mods & lfs::vis::input::KEYMOD_CTRL) != 0;
            py_event.alt = (mouse_btn->mods & lfs::vis::input::KEYMOD_ALT) != 0;
        } else if (const auto* mouse_move = event.as<vis::MouseMoveEvent>()) {
            py_event.type = "MOUSEMOVE";
            py_event.value = "NOTHING";
            py_event.mouse_x = mouse_move->position.x;
            py_event.mouse_y = mouse_move->position.y;
            py_event.mouse_region_x = mouse_move->position.x;
            py_event.mouse_region_y = mouse_move->position.y;
            py_event.delta_x = mouse_move->delta.x;
            py_event.delta_y = mouse_move->delta.y;
        } else if (const auto* scroll = event.as<vis::MouseScrollEvent>()) {
            py_event.type = scroll->yoffset > 0 ? "WHEELUPMOUSE" : "WHEELDOWNMOUSE";
            py_event.value = "PRESS";
            py_event.scroll_x = scroll->xoffset;
            py_event.scroll_y = scroll->yoffset;
        } else if (const auto* key = event.as<vis::KeyEvent>()) {
            py_event.type = key_to_type_string(key->key);
            py_event.value = action_to_value_string(key->action);
            py_event.key_code = key->key;
            py_event.shift = (key->mods & lfs::vis::input::KEYMOD_SHIFT) != 0;
            py_event.ctrl = (key->mods & lfs::vis::input::KEYMOD_CTRL) != 0;
            py_event.alt = (key->mods & lfs::vis::input::KEYMOD_ALT) != 0;
        } else {
            py_event.type = "NONE";
            py_event.value = "NOTHING";
        }

        return py_event;
    }

    nb::object get_python_operator_instance(const std::string& id) {
        std::lock_guard lock(g_python_operator_mutex);
        auto it = g_python_operator_instances.find(id);
        if (it != g_python_operator_instances.end()) {
            return it->second;
        }
        return nb::none();
    }

    // --- PySubLayout ---

    PySubLayout::PySubLayout(PyUILayout* parent, LayoutType type, float split_factor,
                             int grid_columns)
        : parent_(parent),
          type_(type),
          split_factor_(split_factor),
          grid_columns_(grid_columns) {
        assert(parent_);
    }

    PySubLayout::PySubLayout(PySubLayout* parent_sub, LayoutType type, float split_factor,
                             int grid_columns)
        : parent_(parent_sub->parent_),
          type_(type),
          split_factor_(split_factor),
          grid_columns_(grid_columns) {
        assert(parent_);
        inherited_state_ = parent_sub->effective_state();
    }

    PySubLayout::~PySubLayout() {
        if (entered_)
            exit();
    }

    PySubLayout& PySubLayout::enter() {
        entered_ = true;

        LayoutContext ctx;
        ctx.type = type_;
        ctx.split_factor = split_factor_;
        ctx.child_index = 0;
        ctx.is_first_child = true;
        ctx.available_width = std::get<0>(parent_->get_content_region_avail());
        ctx.cursor_start_x = 0.0f;
        ctx.grid_columns = grid_columns_;

        switch (type_) {
        case LayoutType::GridFlow: {
            int cols = grid_columns_;
            if (cols <= 0) {
                const float avail = ctx.available_width;
                cols = std::max(1, static_cast<int>(avail / GRID_AUTO_COLUMN_WIDTH));
            }
            ctx.grid_actual_columns = cols;
            ctx.table_active = cols > 0;
            break;
        }
        default:
            break;
        }

        g_layout_stack.push(ctx);
        return *this;
    }

    void PySubLayout::exit() {
        if (!entered_ || g_layout_stack.empty())
            return;

        entered_ = false;
        const auto ctx = g_layout_stack.top();
        g_layout_stack.pop();

        switch (ctx.type) {
        case LayoutType::Row:
        case LayoutType::Box:
        case LayoutType::GridFlow:
        case LayoutType::Split:
        default:
            break;
        }
    }

    void PySubLayout::advance_child() {
        assert(!g_layout_stack.empty() && "advance_child() called outside layout context");
        if (g_layout_stack.empty())
            return;
        auto& ctx = g_layout_stack.top();
        switch (ctx.type) {
        case LayoutType::Row:
            ctx.is_first_child = false;
            break;
        case LayoutType::Column:
            ctx.is_first_child = false;
            break;
        case LayoutType::Split:
            if (ctx.child_index == 2) {
                LOG_WARN("Split layout received more than 2 children");
            }
            ctx.child_index++;
            break;
        case LayoutType::GridFlow:
            ctx.child_index++;
            break;
        case LayoutType::Box:
        case LayoutType::Root:
            break;
        }
    }

    LayoutState PySubLayout::effective_state() const {
        LayoutState eff;
        eff.enabled = own_state_.enabled && inherited_state_.enabled;
        eff.active = own_state_.active && inherited_state_.active;
        eff.alert = own_state_.alert || inherited_state_.alert;
        eff.scale_x = own_state_.scale_x * inherited_state_.scale_x;
        eff.scale_y = own_state_.scale_y * inherited_state_.scale_y;
        return eff;
    }

    void PySubLayout::apply_state() {
        const auto eff = effective_state();
        disabled_pushed_ = !eff.enabled;
        color_push_count_ = eff.alert ? 1 : 0;
        font_scale_pushed_ = std::max(eff.scale_x, eff.scale_y) != 1.0f;
    }

    void PySubLayout::pop_per_item_state() {
        font_scale_pushed_ = false;
        color_push_count_ = 0;
        disabled_pushed_ = false;
        if (own_state_.alert)
            own_state_.alert = false;
    }

    // Sub-layout creation
    PySubLayout PySubLayout::row() { return PySubLayout(this, LayoutType::Row); }
    PySubLayout PySubLayout::column() { return PySubLayout(this, LayoutType::Column); }
    PySubLayout PySubLayout::split(float factor) { return PySubLayout(this, LayoutType::Split, factor); }
    PySubLayout PySubLayout::box() { return PySubLayout(this, LayoutType::Box); }
    PySubLayout PySubLayout::grid_flow(int columns, bool, bool) {
        return PySubLayout(this, LayoutType::GridFlow, 0.5f, columns);
    }

    // Delegated widget methods
    void PySubLayout::label(const std::string& text) {
        advance_child();
        apply_state();
        parent_->label(text);
        pop_per_item_state();
    }
    bool PySubLayout::button(const std::string& l, std::tuple<float, float> size) {
        advance_child();
        apply_state();
        auto r = parent_->button(l, size);
        pop_per_item_state();
        return r;
    }
    bool PySubLayout::button_styled(const std::string& l, const std::string& style,
                                    std::tuple<float, float> size) {
        advance_child();
        apply_state();
        auto r = parent_->button_styled(l, style, size);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, nb::object> PySubLayout::prop(nb::object data, const std::string& prop_id,
                                                   std::optional<std::string> text) {
        advance_child();
        apply_state();
        auto r = parent_->prop(data, prop_id, text);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, bool> PySubLayout::checkbox(const std::string& l, bool v) {
        advance_child();
        apply_state();
        auto r = parent_->checkbox(l, v);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, float> PySubLayout::slider_float(const std::string& l, float v, float mn, float mx) {
        advance_child();
        apply_state();
        auto r = parent_->slider_float(l, v, mn, mx);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, int> PySubLayout::slider_int(const std::string& l, int v, int mn, int mx) {
        advance_child();
        apply_state();
        auto r = parent_->slider_int(l, v, mn, mx);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, float> PySubLayout::drag_float(const std::string& l, float v, float speed, float mn, float mx) {
        advance_child();
        apply_state();
        auto r = parent_->drag_float(l, v, speed, mn, mx);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, int> PySubLayout::drag_int(const std::string& l, int v, float speed, int mn, int mx) {
        advance_child();
        apply_state();
        auto r = parent_->drag_int(l, v, speed, mn, mx);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, std::string> PySubLayout::input_text(const std::string& l, const std::string& v) {
        advance_child();
        apply_state();
        auto r = parent_->input_text(l, v);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, int> PySubLayout::combo(const std::string& l, int idx,
                                             const std::vector<std::string>& items) {
        advance_child();
        apply_state();
        auto r = parent_->combo(l, idx, items);
        pop_per_item_state();
        return r;
    }
    void PySubLayout::separator() {
        advance_child();
        parent_->separator();
    }
    void PySubLayout::spacing() {
        advance_child();
        parent_->spacing();
    }
    void PySubLayout::heading(const std::string& text) {
        advance_child();
        apply_state();
        parent_->heading(text);
        pop_per_item_state();
    }
    bool PySubLayout::collapsing_header(const std::string& l, bool default_open) {
        advance_child();
        apply_state();
        auto r = parent_->collapsing_header(l, default_open);
        pop_per_item_state();
        return r;
    }
    bool PySubLayout::tree_node(const std::string& l) {
        advance_child();
        apply_state();
        auto r = parent_->tree_node(l);
        pop_per_item_state();
        return r;
    }
    void PySubLayout::tree_pop() {
        parent_->tree_pop();
    }
    void PySubLayout::progress_bar(float fraction, const std::string& overlay, float width,
                                   float height) {
        advance_child();
        apply_state();
        parent_->progress_bar(fraction, overlay, width, height);
        pop_per_item_state();
    }
    void PySubLayout::text_colored(const std::string& text, nb::object color) {
        advance_child();
        parent_->text_colored(text, color);
    }
    void PySubLayout::text_wrapped(const std::string& text) {
        advance_child();
        apply_state();
        parent_->text_wrapped(text);
        pop_per_item_state();
    }

    bool PySubLayout::prop_enum(nb::object data, const std::string& prop_id,
                                const std::string& value, const std::string& text) {
        advance_child();
        apply_state();
        const bool changed = parent_->prop_enum(data, prop_id, value, text);
        pop_per_item_state();
        return changed;
    }

    bool PySubLayout::begin_table(const std::string& id, int columns) {
        advance_child();
        apply_state();
        auto r = parent_->begin_table(id, columns);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, float> PySubLayout::input_float(const std::string& label, float value,
                                                     float step, float step_fast,
                                                     const std::string& format) {
        advance_child();
        apply_state();
        auto r = parent_->input_float(label, value, step, step_fast, format);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, int> PySubLayout::input_int(const std::string& label, int value,
                                                 int step, int step_fast) {
        advance_child();
        apply_state();
        auto r = parent_->input_int(label, value, step, step_fast);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, int> PySubLayout::input_int_formatted(const std::string& label, int value,
                                                           int step, int step_fast) {
        advance_child();
        apply_state();
        auto r = parent_->input_int_formatted(label, value, step, step_fast);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, float> PySubLayout::stepper_float(const std::string& label, float value,
                                                       const std::vector<float>& steps) {
        advance_child();
        apply_state();
        auto r = parent_->stepper_float(label, value, steps);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, int> PySubLayout::radio_button(const std::string& label, int current, int value) {
        advance_child();
        apply_state();
        auto r = parent_->radio_button(label, current, value);
        pop_per_item_state();
        return r;
    }
    bool PySubLayout::small_button(const std::string& label) {
        advance_child();
        apply_state();
        auto r = parent_->small_button(label);
        pop_per_item_state();
        return r;
    }
    bool PySubLayout::selectable(const std::string& label, bool selected, float height) {
        advance_child();
        apply_state();
        auto r = parent_->selectable(label, selected, height);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, std::tuple<float, float, float>> PySubLayout::color_edit3(
        const std::string& label, std::tuple<float, float, float> color) {
        advance_child();
        apply_state();
        auto r = parent_->color_edit3(label, color);
        pop_per_item_state();
        return r;
    }
    void PySubLayout::text_disabled(const std::string& text) {
        advance_child();
        apply_state();
        parent_->text_disabled(text);
        pop_per_item_state();
    }
    std::tuple<bool, int> PySubLayout::listbox(const std::string& label, int current_idx,
                                               const std::vector<std::string>& items, int height_items) {
        advance_child();
        apply_state();
        auto r = parent_->listbox(label, current_idx, items, height_items);
        pop_per_item_state();
        return r;
    }
    void PySubLayout::image(uint64_t texture_id, std::tuple<float, float> size,
                            nb::object tint) {
        advance_child();
        apply_state();
        parent_->image(texture_id, size, tint);
        pop_per_item_state();
    }
    bool PySubLayout::image_button(const std::string& id, uint64_t texture_id,
                                   std::tuple<float, float> size,
                                   nb::object tint) {
        advance_child();
        apply_state();
        auto r = parent_->image_button(id, texture_id, size, tint);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, std::string> PySubLayout::input_text_with_hint(const std::string& label,
                                                                    const std::string& hint,
                                                                    const std::string& value) {
        advance_child();
        apply_state();
        auto r = parent_->input_text_with_hint(label, hint, value);
        pop_per_item_state();
        return r;
    }
    std::tuple<bool, std::string> PySubLayout::input_text_enter(const std::string& label,
                                                                const std::string& value) {
        advance_child();
        apply_state();
        auto r = parent_->input_text_enter(label, value);
        pop_per_item_state();
        return r;
    }

    void PySubLayout::table_setup_column(const std::string& label, float width) const {
        parent_->table_setup_column(label, width);
    }
    void PySubLayout::table_next_row() const {
        parent_->table_next_row();
    }
    void PySubLayout::table_next_column() const {
        parent_->table_next_column();
    }
    void PySubLayout::table_headers_row() const {
        parent_->table_headers_row();
    }
    void PySubLayout::end_table() const {
        parent_->end_table();
    }

    void PySubLayout::push_item_width(float width) const {
        parent_->push_item_width(width);
    }
    void PySubLayout::pop_item_width() const {
        parent_->pop_item_width();
    }
    void PySubLayout::set_tooltip(const std::string& text) const {
        parent_->set_tooltip(text);
    }
    bool PySubLayout::is_item_hovered() const {
        return parent_->is_item_hovered();
    }
    bool PySubLayout::is_item_clicked(int button) const {
        return parent_->is_item_clicked(button);
    }
    void PySubLayout::begin_disabled(bool disabled) const {
        parent_->begin_disabled(disabled);
    }
    void PySubLayout::end_disabled() const {
        parent_->end_disabled();
    }
    void PySubLayout::same_line(float offset, float spacing) const {
        parent_->same_line(offset, spacing);
    }
    void PySubLayout::push_id(const std::string& id) const {
        parent_->push_id(id);
    }
    void PySubLayout::pop_id() const {
        parent_->pop_id();
    }
    bool PySubLayout::begin_child(const std::string& id, std::tuple<float, float> size, bool border) const {
        return parent_->begin_child(id, size, border);
    }
    void PySubLayout::end_child() const {
        parent_->end_child();
    }
    bool PySubLayout::begin_context_menu(const std::string& id) const {
        return parent_->begin_context_menu(id);
    }
    void PySubLayout::end_context_menu() const {
        parent_->end_context_menu();
    }
    bool PySubLayout::menu_item(const std::string& label, bool enabled, bool selected) const {
        return parent_->menu_item(label, enabled, selected);
    }
    bool PySubLayout::begin_menu(const std::string& label) const {
        return parent_->begin_menu(label);
    }
    void PySubLayout::end_menu() const {
        parent_->end_menu();
    }
    std::tuple<float, float> PySubLayout::get_content_region_avail() const {
        return parent_->get_content_region_avail();
    }

    void PyUILayout::warnUnsupportedInDrawHook(const char* method) const {
        if (!isDrawHook())
            return;

        // All call sites pass static method-name literals, so pointer storage is stable.
        static std::array<std::atomic<const char*>, 256> warned_methods{};
        size_t hash = 1469598103934665603ULL;
        for (const unsigned char c : std::string_view(method)) {
            hash ^= c;
            hash *= 1099511628211ULL;
        }

        for (size_t probe = 0; probe < warned_methods.size(); ++probe) {
            auto& entry = warned_methods[(hash + probe) % warned_methods.size()];
            const char* existing = entry.load(std::memory_order_acquire);
            if (existing && std::strcmp(existing, method) == 0)
                return;
            if (!existing) {
                const char* expected = nullptr;
                if (entry.compare_exchange_strong(
                        expected, method, std::memory_order_acq_rel)) {
                    LOG_WARN("UILayout::{} unsupported in draw hooks; use a panel or document hook",
                             method);
                    return;
                }
                if (expected && std::strcmp(expected, method) == 0)
                    return;
            }
        }
        assert(false && "draw-hook warning registry exhausted");
    }

    namespace {
        void warnRetainedCustomElementOnce(const char* method, const char* element) {
            static std::mutex mutex;
            static std::unordered_set<std::string> warned_methods;
            std::lock_guard lock(mutex);
            if (warned_methods.emplace(method).second) {
                LOG_WARN("UILayout::{} is unavailable in layout APIs; use the retained RmlUi {} element",
                         method, element);
            }
        }
    } // namespace

    // PyUILayout layout methods
    PySubLayout PyUILayout::row() { return PySubLayout(this, LayoutType::Row); }
    PySubLayout PyUILayout::column() { return PySubLayout(this, LayoutType::Column); }
    PySubLayout PyUILayout::split(float factor) { return PySubLayout(this, LayoutType::Split, factor); }
    PySubLayout PyUILayout::box() { return PySubLayout(this, LayoutType::Box); }
    PySubLayout PyUILayout::grid_flow(int columns, bool, bool) {
        return PySubLayout(this, LayoutType::GridFlow, 0.5f, columns);
    }

    bool PyUILayout::prop_enum(nb::object, const std::string&,
                               const std::string&, const std::string&) {
        if (isDrawHook()) {
            warnUnsupportedInDrawHook("prop_enum");
            return false;
        }
        throw std::runtime_error("prop_enum requires an active RmlUILayout backend");
    }

    nb::object PyUILayout::operator_(const std::string& operator_id, const std::string& text,
                                     const std::string& /*icon*/) {
        warnUnsupportedInDrawHook("operator_");
        const auto* desc = vis::op::operators().getDescriptor(operator_id);
        const std::string label = text.empty() ? (desc ? desc->label : operator_id) : text;
        const std::string btn_text = LOC(label.c_str());
        const bool can_execute = vis::op::operators().poll(operator_id);

        if (collecting_ && collect_target_) {
            vis::gui::MenuItemDesc item;
            item.type = vis::gui::MenuItemDesc::Type::Operator;
            item.label = btn_text;
            item.operator_id = operator_id;
            item.enabled = can_execute;
            collect_target_->items.push_back(std::move(item));
        }

        return nb::cast(PyOperatorProperties(operator_id));
    }

    std::tuple<bool, int> PyUILayout::prop_search(nb::object /*data*/, const std::string& prop_id,
                                                  nb::object search_data, const std::string& search_prop,
                                                  const std::string& /*text*/) {
        warnUnsupportedInDrawHook("prop_search");
        int current_idx = 0;
        try {
            if (nb::hasattr(search_data, search_prop.c_str())) {
                nb::object collection = search_data.attr(search_prop.c_str());
                if (nb::hasattr(collection, "__iter__")) {
                    for (auto item : collection) {
                        if (nb::hasattr(item, "selected") && nb::cast<bool>(item.attr("selected"))) {
                            break;
                        }
                        ++current_idx;
                    }
                }
            }
        } catch (...) {
            LOG_WARN("prop_search: failed to enumerate items for '{}'", prop_id);
            current_idx = 0;
        }
        return {false, current_idx};
    }

    std::tuple<int, int> PyUILayout::template_list(const std::string& /*list_type_id*/,
                                                   const std::string& /*list_id*/,
                                                   nb::object, const std::string&,
                                                   nb::object, const std::string&,
                                                   int /*rows*/) {
        if (isDrawHook()) {
            warnUnsupportedInDrawHook("template_list");
            return {0, 0};
        }
        throw nb::type_error(
            "UILayout.template_list is unsupported; use the live "
            "RmlUILayout.template_list API from a Python panel draw callback");
    }

    void PyUILayout::menu(const std::string&, const std::string&, const std::string&) {
        warnUnsupportedInDrawHook("menu");
    }
    void PyUILayout::popover(const std::string&, const std::string&, const std::string&) {
        warnUnsupportedInDrawHook("popover");
    }

    void PyUILayout::draw_circle(const float x, const float y, const float radius,
                                 nb::object color, const int segments,
                                 const float thickness) {
        if (auto* const renderer = activeOverlayRenderer())
            renderer->addCircle({x, y}, radius, overlayColor(color), segments, thickness);
    }

    void PyUILayout::draw_circle_filled(const float x, const float y,
                                        const float radius, nb::object color,
                                        const int segments) {
        if (auto* const renderer = activeOverlayRenderer())
            renderer->addCircleFilled({x, y}, radius, overlayColor(color), segments);
    }

    void PyUILayout::draw_rect(const float x0, const float y0, const float x1,
                               const float y1, nb::object color,
                               const float thickness) {
        if (auto* const renderer = activeOverlayRenderer())
            renderer->addRect({x0, y0}, {x1, y1}, overlayColor(color), thickness);
    }

    void PyUILayout::draw_rect_filled(const float x0, const float y0,
                                      const float x1, const float y1,
                                      nb::object color, bool) {
        if (auto* const renderer = activeOverlayRenderer())
            renderer->addRectFilled({x0, y0}, {x1, y1}, overlayColor(color));
    }

    void PyUILayout::draw_rect_rounded(const float x0, const float y0,
                                       const float x1, const float y1,
                                       nb::object color, const float rounding,
                                       const float thickness, bool) {
        if (auto* const renderer = activeOverlayRenderer()) {
            const auto& points = roundedRectPoints(x0, y0, x1, y1, rounding);
            renderer->addPolyline(points, overlayColor(color), true, thickness);
        }
    }

    void PyUILayout::draw_rect_rounded_filled(
        const float x0, const float y0, const float x1, const float y1,
        nb::object color, const float rounding, bool) {
        if (auto* const renderer = activeOverlayRenderer()) {
            const auto& points = roundedRectPoints(x0, y0, x1, y1, rounding);
            renderer->addConvexPolyFilled(points, overlayColor(color));
        }
    }

    void PyUILayout::draw_triangle_filled(
        const float x0, const float y0, const float x1, const float y1,
        const float x2, const float y2, nb::object color, bool) {
        if (auto* const renderer = activeOverlayRenderer()) {
            renderer->addTriangleFilled(
                {x0, y0}, {x1, y1}, {x2, y2}, overlayColor(color));
        }
    }

    void PyUILayout::draw_line(const float x0, const float y0, const float x1,
                               const float y1, nb::object color,
                               const float thickness) {
        if (auto* const renderer = activeOverlayRenderer())
            renderer->addLine({x0, y0}, {x1, y1}, overlayColor(color), thickness);
    }

    void PyUILayout::draw_polyline(
        const std::vector<std::tuple<float, float>>& points, nb::object color,
        const bool closed, const float thickness) {
        if (auto* const renderer = activeOverlayRenderer()) {
            const auto converted = overlayPoints(points);
            renderer->addPolyline(converted, overlayColor(color), closed, thickness);
        }
    }

    void PyUILayout::draw_poly_filled(
        const std::vector<std::tuple<float, float>>& points, nb::object color) {
        if (auto* const renderer = activeOverlayRenderer()) {
            const auto converted = overlayPoints(points);
            renderer->addConvexPolyFilled(converted, overlayColor(color));
        }
    }

    void PyUILayout::draw_text(const float x, const float y,
                               const std::string& text, nb::object color, bool) {
        if (auto* const renderer = activeOverlayRenderer()) {
            renderer->addText({x, y}, text, overlayColor(color),
                              kOverlayTextSize * python::get_shared_dpi_scale());
        }
    }

    void PyUILayout::draw_window_rect_filled(
        const float x0, const float y0, const float x1, const float y1,
        nb::object color) {
        draw_rect_filled(x0, y0, x1, y1, std::move(color), false);
    }

    void PyUILayout::draw_window_rect(
        const float x0, const float y0, const float x1, const float y1,
        nb::object color, const float thickness) {
        draw_rect(x0, y0, x1, y1, std::move(color), thickness);
    }

    void PyUILayout::draw_window_rect_rounded(
        const float x0, const float y0, const float x1, const float y1,
        nb::object color, const float rounding, const float thickness) {
        draw_rect_rounded(x0, y0, x1, y1, std::move(color), rounding,
                          thickness, false);
    }

    void PyUILayout::draw_window_rect_rounded_filled(
        const float x0, const float y0, const float x1, const float y1,
        nb::object color, const float rounding) {
        draw_rect_rounded_filled(x0, y0, x1, y1, std::move(color), rounding,
                                 false);
    }

    void PyUILayout::draw_window_line(
        const float x0, const float y0, const float x1, const float y1,
        nb::object color, const float thickness) {
        draw_line(x0, y0, x1, y1, std::move(color), thickness);
    }

    void PyUILayout::draw_window_text(const float x, const float y,
                                      const std::string& text,
                                      nb::object color) {
        draw_text(x, y, text, std::move(color), false);
    }

    void PyUILayout::draw_window_triangle_filled(
        const float x0, const float y0, const float x1, const float y1,
        const float x2, const float y2, nb::object color) {
        draw_triangle_filled(x0, y0, x1, y1, x2, y2, std::move(color), false);
    }
    void PyUILayout::crf_curve_preview(const std::string&, float, float, float, float, float, float) {
        warnRetainedCustomElementOnce("crf_curve_preview", "<crf-curve>");
    }

    std::tuple<bool, std::vector<float>> PyUILayout::chromaticity_diagram(
        const std::string&,
        float red_x, float red_y, float green_x, float green_y,
        float blue_x, float blue_y, float neutral_x, float neutral_y,
        float) {
        warnRetainedCustomElementOnce(
            "chromaticity_diagram", "<chromaticity-diagram>");
        return {false, {red_x, red_y, green_x, green_y, blue_x, blue_y, neutral_x, neutral_y}};
    }

    void PyUILayout::label(const std::string&) { warnUnsupportedInDrawHook("label"); }
    void PyUILayout::label_centered(const std::string&) {
        warnUnsupportedInDrawHook("label_centered");
    }
    void PyUILayout::heading(const std::string&) { warnUnsupportedInDrawHook("heading"); }
    void PyUILayout::text_colored(const std::string&, nb::object) {
        warnUnsupportedInDrawHook("text_colored");
    }
    void PyUILayout::text_colored_centered(const std::string&, nb::object) {
        warnUnsupportedInDrawHook("text_colored_centered");
    }
    void PyUILayout::text_selectable(const std::string&, float) {
        warnUnsupportedInDrawHook("text_selectable");
    }
    void PyUILayout::bullet_text(const std::string&) {
        warnUnsupportedInDrawHook("bullet_text");
    }
    void PyUILayout::text_wrapped(const std::string&) {
        warnUnsupportedInDrawHook("text_wrapped");
    }
    void PyUILayout::text_disabled(const std::string&) {
        warnUnsupportedInDrawHook("text_disabled");
    }

    bool PyUILayout::button(const std::string&, std::tuple<float, float>) {
        warnUnsupportedInDrawHook("button");
        return false;
    }
    bool PyUILayout::button_callback(const std::string&, nb::object,
                                     std::tuple<float, float>) {
        warnUnsupportedInDrawHook("button_callback");
        return false;
    }
    bool PyUILayout::small_button(const std::string&) {
        warnUnsupportedInDrawHook("small_button");
        return false;
    }
    std::tuple<bool, bool> PyUILayout::checkbox(const std::string&, bool value) {
        warnUnsupportedInDrawHook("checkbox");
        return {false, value};
    }
    std::tuple<bool, int> PyUILayout::radio_button(const std::string&, int current, int) {
        warnUnsupportedInDrawHook("radio_button");
        return {false, current};
    }
    std::tuple<bool, float> PyUILayout::slider_float(const std::string&, float value,
                                                     float, float) {
        warnUnsupportedInDrawHook("slider_float");
        return {false, value};
    }
    std::tuple<bool, int> PyUILayout::slider_int(const std::string&, int value, int, int) {
        warnUnsupportedInDrawHook("slider_int");
        return {false, value};
    }
    std::tuple<bool, std::tuple<float, float>> PyUILayout::slider_float2(
        const std::string&, std::tuple<float, float> value, float, float) {
        warnUnsupportedInDrawHook("slider_float2");
        return {false, value};
    }
    std::tuple<bool, std::tuple<float, float, float>> PyUILayout::slider_float3(
        const std::string&, std::tuple<float, float, float> value, float, float) {
        warnUnsupportedInDrawHook("slider_float3");
        return {false, value};
    }
    std::tuple<bool, float> PyUILayout::drag_float(const std::string&, float value,
                                                   float, float, float) {
        warnUnsupportedInDrawHook("drag_float");
        return {false, value};
    }
    std::tuple<bool, int> PyUILayout::drag_int(const std::string&, int value,
                                               float, int, int) {
        warnUnsupportedInDrawHook("drag_int");
        return {false, value};
    }
    std::tuple<bool, std::string> PyUILayout::input_text(const std::string&,
                                                         const std::string& value) {
        warnUnsupportedInDrawHook("input_text");
        return {false, value};
    }
    std::tuple<bool, std::string> PyUILayout::input_text_with_hint(
        const std::string&, const std::string&, const std::string& value) {
        warnUnsupportedInDrawHook("input_text_with_hint");
        return {false, value};
    }
    std::tuple<bool, float> PyUILayout::input_float(
        const std::string&, float value, float, float, const std::string&) {
        warnUnsupportedInDrawHook("input_float");
        return {false, value};
    }
    std::tuple<bool, int> PyUILayout::input_int(const std::string&, int value, int, int) {
        warnUnsupportedInDrawHook("input_int");
        return {false, value};
    }
    std::tuple<bool, int> PyUILayout::input_int_formatted(const std::string&, int value,
                                                          int, int) {
        warnUnsupportedInDrawHook("input_int_formatted");
        return {false, value};
    }
    std::tuple<bool, float> PyUILayout::stepper_float(
        const std::string&, float value, const std::vector<float>&) {
        warnUnsupportedInDrawHook("stepper_float");
        return {false, value};
    }
    std::tuple<bool, std::string> PyUILayout::path_input(
        const std::string&, const std::string& value, bool, const std::string&) {
        warnUnsupportedInDrawHook("path_input");
        return {false, value};
    }
    std::tuple<bool, std::tuple<float, float, float>> PyUILayout::color_edit3(
        const std::string&, std::tuple<float, float, float> color) {
        warnUnsupportedInDrawHook("color_edit3");
        return {false, color};
    }
    std::tuple<bool, std::tuple<float, float, float, float>> PyUILayout::color_edit4(
        const std::string&, std::tuple<float, float, float, float> color) {
        warnUnsupportedInDrawHook("color_edit4");
        return {false, color};
    }
    std::tuple<bool, std::tuple<float, float, float>> PyUILayout::color_picker3(
        const std::string&, std::tuple<float, float, float> color) {
        warnUnsupportedInDrawHook("color_picker3");
        return {false, color};
    }
    bool PyUILayout::color_button(const std::string&, nb::object,
                                  std::tuple<float, float>) {
        warnUnsupportedInDrawHook("color_button");
        return false;
    }
    std::tuple<bool, int> PyUILayout::combo(const std::string&, int current_idx, const std::vector<std::string>&) {
        warnUnsupportedInDrawHook("combo");
        return {false, current_idx};
    }
    std::tuple<bool, int> PyUILayout::listbox(const std::string&, int current_idx, const std::vector<std::string>&, int) {
        warnUnsupportedInDrawHook("listbox");
        return {false, current_idx};
    }

    void PyUILayout::separator() {
        if (collecting_ && collect_target_) {
            vis::gui::MenuItemDesc item;
            item.type = vis::gui::MenuItemDesc::Type::Separator;
            collect_target_->items.push_back(std::move(item));
            return;
        }
        warnUnsupportedInDrawHook("separator");
    }
    void PyUILayout::spacing() { warnUnsupportedInDrawHook("spacing"); }
    void PyUILayout::same_line(float, float) { warnUnsupportedInDrawHook("same_line"); }
    void PyUILayout::new_line() { warnUnsupportedInDrawHook("new_line"); }
    void PyUILayout::indent(float) { warnUnsupportedInDrawHook("indent"); }
    void PyUILayout::unindent(float) { warnUnsupportedInDrawHook("unindent"); }
    void PyUILayout::set_next_item_width(float) {
        warnUnsupportedInDrawHook("set_next_item_width");
    }
    void PyUILayout::begin_group() { warnUnsupportedInDrawHook("begin_group"); }
    void PyUILayout::end_group() { warnUnsupportedInDrawHook("end_group"); }
    bool PyUILayout::collapsing_header(const std::string&, bool) {
        if (isDrawHook()) {
            warnUnsupportedInDrawHook("collapsing_header");
            return false;
        }
        return true;
    }
    bool PyUILayout::tree_node(const std::string&) {
        if (isDrawHook()) {
            warnUnsupportedInDrawHook("tree_node");
            return false;
        }
        return true;
    }
    bool PyUILayout::tree_node_ex(const std::string&, const std::string&) {
        if (isDrawHook()) {
            warnUnsupportedInDrawHook("tree_node_ex");
            return false;
        }
        return true;
    }
    void PyUILayout::set_next_item_open(bool) {
        warnUnsupportedInDrawHook("set_next_item_open");
    }
    void PyUILayout::tree_pop() { warnUnsupportedInDrawHook("tree_pop"); }
    bool PyUILayout::begin_table(const std::string&, int) {
        if (isDrawHook()) {
            warnUnsupportedInDrawHook("begin_table");
            return false;
        }
        return true;
    }
    void PyUILayout::end_table() { warnUnsupportedInDrawHook("end_table"); }
    void PyUILayout::table_next_row() { warnUnsupportedInDrawHook("table_next_row"); }
    void PyUILayout::table_next_column() {
        warnUnsupportedInDrawHook("table_next_column");
    }
    bool PyUILayout::table_set_column_index(int) {
        if (isDrawHook()) {
            warnUnsupportedInDrawHook("table_set_column_index");
            return false;
        }
        return true;
    }
    void PyUILayout::table_headers_row() {
        warnUnsupportedInDrawHook("table_headers_row");
    }
    void PyUILayout::table_set_bg_color(int, nb::object) {
        warnUnsupportedInDrawHook("table_set_bg_color");
    }
    void PyUILayout::table_setup_column(const std::string&, float) {
        warnUnsupportedInDrawHook("table_setup_column");
    }
    bool PyUILayout::button_styled(const std::string&, const std::string&,
                                   std::tuple<float, float>) {
        warnUnsupportedInDrawHook("button_styled");
        return false;
    }
    void PyUILayout::push_item_width(float) {
        warnUnsupportedInDrawHook("push_item_width");
    }
    void PyUILayout::pop_item_width() { warnUnsupportedInDrawHook("pop_item_width"); }
    void PyUILayout::plot_lines(const std::string&, const std::vector<float>&,
                                float, float, std::tuple<float, float>) {
        warnUnsupportedInDrawHook("plot_lines");
    }
    bool PyUILayout::selectable(const std::string&, bool, float) {
        warnUnsupportedInDrawHook("selectable");
        return false;
    }
    bool PyUILayout::begin_context_menu(const std::string&) {
        warnUnsupportedInDrawHook("begin_context_menu");
        return false;
    }
    void PyUILayout::end_context_menu() {
        warnUnsupportedInDrawHook("end_context_menu");
    }
    bool PyUILayout::begin_popup(const std::string&) {
        warnUnsupportedInDrawHook("begin_popup");
        return false;
    }
    void PyUILayout::open_popup(const std::string&) {
        warnUnsupportedInDrawHook("open_popup");
    }
    void PyUILayout::end_popup() { warnUnsupportedInDrawHook("end_popup"); }

    bool PyUILayout::menu_item(const std::string& label, bool enabled, bool selected) {
        if (collecting_ && collect_target_) {
            vis::gui::MenuItemDesc item;
            item.type = vis::gui::MenuItemDesc::Type::Item;
            item.label = label;
            item.enabled = enabled;
            item.selected = selected;
            const int idx = collect_callback_index_++;
            item.callback_index = idx;
            collect_target_->items.push_back(std::move(item));
            return execute_at_index_ == idx;
        }
        warnUnsupportedInDrawHook("menu_item");
        return false;
    }

    bool PyUILayout::begin_menu(const std::string& label) {
        if (collecting_ && collect_target_) {
            vis::gui::MenuItemDesc item;
            item.type = vis::gui::MenuItemDesc::Type::SubMenuBegin;
            item.label = label;
            collect_target_->items.push_back(std::move(item));
            ++menu_depth_;
            return true;
        }
        warnUnsupportedInDrawHook("begin_menu");
        return false;
    }

    void PyUILayout::end_menu() {
        if (menu_depth_ > 0) {
            --menu_depth_;
        }
        if (collecting_ && collect_target_) {
            vis::gui::MenuItemDesc item;
            item.type = vis::gui::MenuItemDesc::Type::SubMenuEnd;
            collect_target_->items.push_back(std::move(item));
            return;
        }
        warnUnsupportedInDrawHook("end_menu");
    }

    std::tuple<bool, std::string> PyUILayout::input_text_enter(
        const std::string&, const std::string& value) {
        warnUnsupportedInDrawHook("input_text_enter");
        return {false, value};
    }
    void PyUILayout::set_keyboard_focus_here() {
        warnUnsupportedInDrawHook("set_keyboard_focus_here");
    }
    bool PyUILayout::is_window_focused() const { return false; }
    bool PyUILayout::is_window_hovered() const { return false; }
    void PyUILayout::capture_keyboard_from_app(bool capture) { vis::gui::guiFocusState().want_capture_keyboard = capture; }
    void PyUILayout::capture_mouse_from_app(bool capture) { vis::gui::guiFocusState().want_capture_mouse = capture; }
    void PyUILayout::set_scroll_here_y(float) {
        warnUnsupportedInDrawHook("set_scroll_here_y");
    }
    std::tuple<float, float> PyUILayout::get_cursor_screen_pos() const { return {0.0f, 0.0f}; }
    std::tuple<float, float> PyUILayout::get_mouse_pos() const {
        float x = 0.0f;
        float y = 0.0f;
        lfs::vis::input::mouseStateInPixels(SDL_GetMouseFocus(), &x, &y);
        return {x, y};
    }
    std::tuple<float, float> PyUILayout::get_window_pos() const {
        return isDrawHook() ? window_pos_ : std::tuple<float, float>{0.0f, 0.0f};
    }
    float PyUILayout::get_window_width() const {
        return isDrawHook() ? std::get<0>(window_size_) : 0.0f;
    }
    float PyUILayout::get_text_line_height() const { return 16.0f * python::get_shared_dpi_scale(); }
    bool PyUILayout::begin_popup_modal(const std::string&) {
        warnUnsupportedInDrawHook("begin_popup_modal");
        return false;
    }
    void PyUILayout::end_popup_modal() {
        warnUnsupportedInDrawHook("end_popup_modal");
    }
    void PyUILayout::close_current_popup() {
        warnUnsupportedInDrawHook("close_current_popup");
    }
    void PyUILayout::set_next_window_pos_center() {
        warnUnsupportedInDrawHook("set_next_window_pos_center");
    }
    void PyUILayout::set_next_window_pos_viewport_center(bool) {
        warnUnsupportedInDrawHook("set_next_window_pos_viewport_center");
    }
    void PyUILayout::set_next_window_focus() {
        warnUnsupportedInDrawHook("set_next_window_focus");
    }
    void PyUILayout::push_modal_style() { lfs::vis::theme().pushModalStyle(); }
    void PyUILayout::pop_modal_style() { lfs::vis::theme().popModalStyle(); }
    std::tuple<float, float> PyUILayout::get_content_region_avail() { return get_viewport_size(); }
    std::tuple<float, float> PyUILayout::get_cursor_pos() { return {0.0f, 0.0f}; }
    void PyUILayout::set_cursor_pos_x(float) {
        warnUnsupportedInDrawHook("set_cursor_pos_x");
    }
    std::tuple<float, float> PyUILayout::calc_text_size(const std::string& text) {
        const float scale = python::get_shared_dpi_scale();
        if (auto* const renderer = activeOverlayRenderer()) {
            const glm::vec2 measured =
                renderer->measureText(text, kOverlayTextSize * scale);
            return {measured.x, measured.y};
        }
        return {static_cast<float>(text.size()) * 7.0f * scale, 16.0f * scale};
    }
    void PyUILayout::begin_disabled(bool) {
        warnUnsupportedInDrawHook("begin_disabled");
    }
    void PyUILayout::end_disabled() { warnUnsupportedInDrawHook("end_disabled"); }
    void PyUILayout::image(uint64_t, std::tuple<float, float>, nb::object) {
        warnUnsupportedInDrawHook("image");
    }
    void PyUILayout::image_uv(uint64_t, std::tuple<float, float>,
                              std::tuple<float, float>, std::tuple<float, float>,
                              nb::object) {
        warnUnsupportedInDrawHook("image_uv");
    }
    bool PyUILayout::image_button(const std::string&, uint64_t,
                                  std::tuple<float, float>, nb::object) {
        warnUnsupportedInDrawHook("image_button");
        return false;
    }
    bool PyUILayout::toolbar_button(const std::string&, uint64_t, std::tuple<float, float>, bool, bool, const std::string&) {
        warnUnsupportedInDrawHook("toolbar_button");
        return false;
    }
    bool PyUILayout::begin_drag_drop_source() {
        warnUnsupportedInDrawHook("begin_drag_drop_source");
        return false;
    }
    void PyUILayout::set_drag_drop_payload(const std::string&, const std::string&) {
        warnUnsupportedInDrawHook("set_drag_drop_payload");
    }
    void PyUILayout::end_drag_drop_source() {
        warnUnsupportedInDrawHook("end_drag_drop_source");
    }
    bool PyUILayout::begin_drag_drop_target() {
        warnUnsupportedInDrawHook("begin_drag_drop_target");
        return false;
    }
    std::optional<std::string> PyUILayout::accept_drag_drop_payload(const std::string&) {
        warnUnsupportedInDrawHook("accept_drag_drop_payload");
        return std::nullopt;
    }
    void PyUILayout::end_drag_drop_target() {
        warnUnsupportedInDrawHook("end_drag_drop_target");
    }
    void PyUILayout::progress_bar(float, const std::string&, float, float) {
        warnUnsupportedInDrawHook("progress_bar");
    }
    void PyUILayout::set_tooltip(const std::string&) {
        warnUnsupportedInDrawHook("set_tooltip");
    }
    bool PyUILayout::is_item_hovered() { return false; }
    bool PyUILayout::is_item_clicked(int) { return false; }
    bool PyUILayout::is_mouse_double_clicked(int) { return false; }
    bool PyUILayout::is_mouse_dragging(int) { return false; }
    float PyUILayout::get_mouse_wheel() { return 0.0f; }
    std::tuple<float, float> PyUILayout::get_mouse_delta() { return {0.0f, 0.0f}; }
    bool PyUILayout::invisible_button(const std::string&, std::tuple<float, float>) {
        warnUnsupportedInDrawHook("invisible_button");
        return false;
    }
    bool PyUILayout::is_item_active() { return false; }
    void PyUILayout::set_cursor_pos(std::tuple<float, float>) {
        warnUnsupportedInDrawHook("set_cursor_pos");
    }
    bool PyUILayout::begin_child(const std::string&, std::tuple<float, float>, bool) {
        if (isDrawHook()) {
            warnUnsupportedInDrawHook("begin_child");
            return false;
        }
        return true;
    }
    void PyUILayout::end_child() { warnUnsupportedInDrawHook("end_child"); }
    bool PyUILayout::begin_menu_bar() {
        if (isDrawHook()) {
            warnUnsupportedInDrawHook("begin_menu_bar");
            return false;
        }
        return true;
    }
    void PyUILayout::end_menu_bar() { warnUnsupportedInDrawHook("end_menu_bar"); }

    bool PyUILayout::menu_item_toggle(const std::string& label, const std::string& shortcut, bool selected) {
        if (collecting_ && collect_target_) {
            vis::gui::MenuItemDesc item;
            item.type = vis::gui::MenuItemDesc::Type::Toggle;
            item.label = label;
            item.shortcut = shortcut;
            item.selected = selected;
            const int idx = collect_callback_index_++;
            item.callback_index = idx;
            collect_target_->items.push_back(std::move(item));
            return execute_at_index_ == idx;
        }
        warnUnsupportedInDrawHook("menu_item_toggle");
        return false;
    }

    bool PyUILayout::menu_item_shortcut(const std::string& label, const std::string& shortcut, bool enabled) {
        if (collecting_ && collect_target_) {
            vis::gui::MenuItemDesc item;
            item.type = vis::gui::MenuItemDesc::Type::ShortcutItem;
            item.label = label;
            item.shortcut = shortcut;
            item.enabled = enabled;
            const int idx = collect_callback_index_++;
            item.callback_index = idx;
            collect_target_->items.push_back(std::move(item));
            return execute_at_index_ == idx;
        }
        warnUnsupportedInDrawHook("menu_item_shortcut");
        return false;
    }

    void PyUILayout::push_id(const std::string&) { warnUnsupportedInDrawHook("push_id"); }
    void PyUILayout::push_id_int(int) { warnUnsupportedInDrawHook("push_id_int"); }
    void PyUILayout::pop_id() { warnUnsupportedInDrawHook("pop_id"); }
    bool PyUILayout::begin_window(const std::string&, int) {
        if (isDrawHook()) {
            if (next_window_pos_set_)
                window_pos_ = next_window_pos_;
            if (next_window_size_set_)
                window_size_ = next_window_size_;
            next_window_pos_ = {0.0f, 0.0f};
            next_window_size_ = {0.0f, 0.0f};
            next_window_pos_set_ = false;
            next_window_size_set_ = false;
        }
        return true;
    }
    std::tuple<bool, bool> PyUILayout::begin_window_closable(const std::string&, int) {
        if (isDrawHook()) {
            warnUnsupportedInDrawHook("begin_window_closable");
            return {false, true};
        }
        return {true, true};
    }
    void PyUILayout::end_window() {}
    void PyUILayout::push_window_style() {
        warnUnsupportedInDrawHook("push_window_style");
    }
    void PyUILayout::pop_window_style() {
        warnUnsupportedInDrawHook("pop_window_style");
    }
    void PyUILayout::set_next_window_pos(std::tuple<float, float> pos, bool) {
        next_window_pos_ = pos;
        next_window_pos_set_ = true;
    }
    void PyUILayout::set_next_window_size(std::tuple<float, float> size, bool) {
        next_window_size_ = size;
        next_window_size_set_ = true;
    }
    void PyUILayout::set_next_window_pos_centered(bool) {
        const auto [viewport_x, viewport_y] = get_viewport_pos();
        const auto [viewport_w, viewport_h] = get_viewport_size();
        next_window_pos_ = {
            viewport_x + (viewport_w - std::get<0>(next_window_size_)) * 0.5f,
            viewport_y + (viewport_h - std::get<1>(next_window_size_)) * 0.5f,
        };
        next_window_pos_set_ = true;
    }
    void PyUILayout::set_next_window_bg_alpha(float) {
        warnUnsupportedInDrawHook("set_next_window_bg_alpha");
    }

    std::tuple<float, float> PyUILayout::get_viewport_pos() {
        if (has_viewport_bounds()) {
            float x, y, w, h;
            get_viewport_bounds(x, y, w, h);
            return {x, y};
        }
        return {0.0f, 0.0f};
    }

    std::tuple<float, float> PyUILayout::get_viewport_size() {
        if (has_viewport_bounds()) {
            float x, y, w, h;
            get_viewport_bounds(x, y, w, h);
            return {w, h};
        }
        return {0.0f, 0.0f};
    }

    float PyUILayout::get_dpi_scale() { return python::get_shared_dpi_scale(); }
    void PyUILayout::set_mouse_cursor_hand() {
        warnUnsupportedInDrawHook("set_mouse_cursor_hand");
    }
    void PyUILayout::push_style_var_float(const std::string&, float) {
        warnUnsupportedInDrawHook("push_style_var");
    }
    void PyUILayout::push_style_var_vec2(const std::string&, std::tuple<float, float>) {
        warnUnsupportedInDrawHook("push_style_var_vec2");
    }
    void PyUILayout::pop_style_var(int) {
        warnUnsupportedInDrawHook("pop_style_var");
    }
    void PyUILayout::push_style_color(const std::string&, nb::object) {
        warnUnsupportedInDrawHook("push_style_color");
    }
    void PyUILayout::pop_style_color(int) {
        warnUnsupportedInDrawHook("pop_style_color");
    }

    std::tuple<bool, nb::object> PyUILayout::prop(nb::object data,
                                                  const std::string& prop_id,
                                                  std::optional<std::string>) {
        warnUnsupportedInDrawHook("prop");
        if (isDrawHook()) {
            if (nb::hasattr(data, prop_id.c_str()))
                return {false, data.attr(prop_id.c_str())};
            return {false, nb::none()};
        }

        if (!nb::hasattr(data, "get_all_properties")) {
            throw std::runtime_error("prop() requires object with get_all_properties() method");
        }

        nb::object method = data.attr("get_all_properties");
        if (!PyCallable_Check(method.ptr())) {
            throw std::runtime_error("get_all_properties must be callable");
        }

        nb::dict all_props = nb::cast<nb::dict>(method());
        nb::str prop_key(prop_id.c_str());
        if (!all_props.contains(prop_key)) {
            throw std::runtime_error("Unknown property '" + prop_id + "'");
        }

        const bool has_get = nb::hasattr(data, "get") && PyCallable_Check(data.attr("get").ptr());
        nb::object current_value = has_get
                                       ? data.attr("get")(nb::cast(prop_id))
                                       : data.attr(prop_id.c_str());
        return {false, current_value};
    }

    void shutdown_dynamic_textures() {
        assert(lfs::python::on_graphics_thread());
        lfs::python::flush_graphics_callbacks();
        decltype(g_tensor_cache) cache_to_destroy;
        {
            std::lock_guard lock(g_dynamic_textures_mutex);
            for (auto* tex : g_all_dynamic_textures) {
                tex->destroy();
            }
            g_all_dynamic_textures.clear();
            g_plugin_textures.clear();
            g_texture_service_alive = false;
            cache_to_destroy = std::move(g_tensor_cache);
        }
        // ~PyDynamicTexture destructors run here without holding the mutex
    }

    void register_ui_context_menu(nb::module_& m) {
        const auto make_python_context_menu_callback =
            [](nb::object callback) -> lfs::vis::gui::GlobalContextMenu::ActionCallback {
            if (callback.is_none())
                return {};
            if (!PyCallable_Check(callback.ptr()))
                throw nb::type_error("show_context_menu on_action must be callable or None");

            PyObject* const callable = callback.ptr();
            Py_INCREF(callable);
            const auto callable_ref = std::shared_ptr<PyObject>(callable, [](PyObject* obj) {
                if (!obj || !lfs::python::can_acquire_gil())
                    return;
                const lfs::python::GilAcquire gil;
                Py_DECREF(obj);
            });

            return [callable_ref](const std::string_view action) {
                if (!lfs::python::can_acquire_gil()) {
                    LOG_ERROR("Unable to run Python context menu callback: Python GIL is unavailable");
                    return;
                }

                const lfs::python::GilAcquire gil;
                PyObject* const py_action = PyUnicode_FromStringAndSize(action.data(), action.size());
                if (!py_action) {
                    LOG_ERROR("Python context menu callback argument creation failed: {}",
                              lfs::python::extract_python_error());
                    return;
                }

                PyObject* const result = PyObject_CallFunctionObjArgs(callable_ref.get(), py_action, nullptr);
                Py_DECREF(py_action);
                if (result) {
                    Py_DECREF(result);
                } else {
                    LOG_ERROR("Python context menu callback failed: {}", lfs::python::extract_python_error());
                }
            };
        };

        m.def(
            "show_context_menu",
            [make_python_context_menu_callback](nb::list items, float sx, float sy, nb::object on_action) {
                auto* cm = get_global_context_menu();
                if (!cm)
                    return;

                std::vector<lfs::vis::gui::ContextMenuItem> vec;
                vec.reserve(nb::len(items));

                for (auto item_handle : items) {
                    auto d = nb::cast<nb::dict>(item_handle);
                    lfs::vis::gui::ContextMenuItem ci;
                    ci.label = nb::cast<std::string>(d["label"]);
                    ci.action = nb::cast<std::string>(d["action"]);
                    if (d.contains("separator_before"))
                        ci.separator_before = nb::cast<bool>(d["separator_before"]);
                    if (d.contains("is_label"))
                        ci.is_label = nb::cast<bool>(d["is_label"]);
                    if (d.contains("is_submenu_item"))
                        ci.is_submenu_item = nb::cast<bool>(d["is_submenu_item"]);
                    if (d.contains("is_active"))
                        ci.is_active = nb::cast<bool>(d["is_active"]);
                    if (d.contains("icon"))
                        ci.icon = nb::cast<std::string>(d["icon"]);
                    vec.push_back(std::move(ci));
                }

                cm->request(std::move(vec), sx, sy, make_python_context_menu_callback(std::move(on_action)));
            },
            nb::arg("items"), nb::arg("screen_x"), nb::arg("screen_y"), nb::arg("on_action") = nb::none());

        m.def("poll_context_menu", []() -> std::string {
            auto* cm = get_global_context_menu();
            if (!cm)
                return "";
            return cm->pollResult();
        });

        m.def("get_mouse_screen_pos", []() -> nb::tuple {
            float x = 0.0f;
            float y = 0.0f;
            lfs::vis::input::mouseStateInPixels(SDL_GetMouseFocus(), &x, &y);
            return nb::make_tuple(x, y);
        });

        m.def(
            "get_display_size", []() -> nb::tuple {
                if (has_viewport_bounds()) {
                    float x, y, w, h;
                    get_viewport_bounds(x, y, w, h);
                    return nb::make_tuple(w, h);
                }
                return nb::make_tuple(0.0f, 0.0f);
            },
            "Get display work area size as (width, height)");
    }

    static void register_ui_core_and_layout(nb::module_& m) {
        m.def("model_cache_snapshot", [] {
            require_ui_texture_creation_thread();
            nb::dict result;
            nb::list models;
            auto* gui = get_gui_manager();
            if (gui)
                for (const auto& entry : gui->asyncTasks().modelCacheEntries()) {
                    const auto& descriptor = entry.descriptor;
                    nb::dict row;
                    row["id"] = static_cast<int>(descriptor.id);
                    row["name"] = std::string(descriptor.name);
                    row["category_key"] = std::string(descriptor.category_key);
                    row["source"] = std::string(descriptor.url);
                    row["sha256"] = std::string(descriptor.sha256);
                    row["path"] = core::path_to_utf8(entry.cache.path);
                    row["bytes"] = entry.cache.bytes;
                    row["present"] = entry.cache.present;
                    row["busy"] = entry.cache.busy;
                    row["status"] = entry.status;
                    row["message"] = entry.message;
                    row["error"] = entry.error;
                    row["error_code"] = entry.error_code;
                    row["running"] = entry.running;
                    row["canceling"] = entry.canceling;
                    row["show_progress"] = entry.show_progress;
                    row["progress"] = entry.progress;
                    row["can_download"] = entry.can_download;
                    row["can_verify"] = entry.can_verify;
                    row["can_remove"] = entry.can_remove;
                    models.append(row);
                }
            result["models"] = models;
            nb::dict job;
            if (auto* gui = get_gui_manager()) {
                auto& tasks = gui->asyncTasks();
                if (const auto state = tasks.modelCacheJob()) {
                    job["id"] = state->handle.id;
                    job["model"] = static_cast<int>(tasks.modelCacheModel());
                    job["action"] = std::string(tasks.modelCacheActionName());
                    job["stage"] = state->stage;
                    job["progress"] = state->progress;
                    job["running"] = state->running();
                    job["cancel_requested"] = state->cancel_requested;
                    job["canceled"] = state->status == vis::JobStatus::Canceled;
                    job["completed"] = state->status == vis::JobStatus::Completed;
                    job["error"] = state->error;
                    job["error_code"] = state->error_code ? lfs::to_string(*state->error_code) : "";
                }
            }
            result["job"] = job;
            return result; }, "UI thread: inspect managed model files and the current Preferences operation; no hashing or downloads.");
        m.def("model_cache_start", [](const int model, const std::string& action) {
            require_ui_texture_creation_thread();
            if (model < 0 || static_cast<size_t>(model) >= preprocessing::model_catalog().size())
                throw nb::value_error("Unknown cached model");
            using Action = vis::gui::AsyncTaskManager::ModelCacheAction;
            Action operation;
            if (action == "download")
                operation = Action::Download;
            else if (action == "verify")
                operation = Action::Verify;
            else if (action == "remove")
                operation = Action::Remove;
            else
                throw nb::value_error("Unknown model cache action");
            auto* gui = get_gui_manager();
            return gui && gui->asyncTasks().startModelCache(static_cast<preprocessing::CachedModel>(model), operation); }, nb::arg("model"), nb::arg("action"), "UI thread: queue download, verification or removal through the shared model cache.");
        m.def("model_cache_cancel", [](const uint64_t job) {
            require_ui_texture_creation_thread();
            if (auto* gui = get_gui_manager())
                gui->asyncTasks().cancelModelCache(job); }, nb::arg("job"), "UI thread: cancel only the matching Preferences model operation; on-demand callers keep their own cancellation.");
        lfs::python::set_graphics_thread_id(std::this_thread::get_id());
        g_texture_service_alive = true;

        // Call sub-registration functions
        register_ui_context(m);
        register_ui_theme(m);
        register_ui_panels(m);
        register_ui_screen(m);
        register_rml_im_mode_layout(m);
        register_ui_hooks(m);
        register_ui_menus(m);
        register_ui_context_menu(m);
        register_ui_operators(m);
        register_ui_modals(m);
        register_rml_bindings(m);

        m.def(
            "get_panel_object",
            [](const std::string& panel_id) {
                const auto retained_panel = invoke_on_viewer(
                    [panel_id]() {
                        const auto panel = vis::gui::PanelRegistry::instance().get_panel_instance(panel_id);
                        return std::dynamic_pointer_cast<vis::gui::RmlPythonPanelAdapter>(panel);
                    },
                    std::shared_ptr<vis::gui::RmlPythonPanelAdapter>{});
                return retained_panel ? retained_panel->panelInstance() : nb::object(nb::none());
            },
            nb::arg("panel_id"),
            "Get the Python object for a retained Python panel, or None if unavailable");

        m.def(
            "begin_drag_payload",
            [](std::string type, std::string data, std::string label) {
                auto* const manager = static_cast<lfs::vis::gui::RmlUIManager*>(
                    lfs::python::get_rml_manager());
                if (!manager)
                    throw std::runtime_error("RmlUI drag payloads require an initialized UI");
                const auto token = manager->beginDragPayload(
                    std::move(type), std::move(data), std::move(label));
                if (token == 0)
                    throw nb::value_error("drag payload type and data must not be empty");
                lfs::python::request_redraw();
                return token;
            },
            nb::arg("type"), nb::arg("data"), nb::arg("label") = "",
            "Begin one typed cross-context RmlUI drag payload and return its source token");
        m.def(
            "end_drag_payload",
            [](const std::uint64_t token) {
                auto* const manager = static_cast<lfs::vis::gui::RmlUIManager*>(
                    lfs::python::get_rml_manager());
                if (manager && manager->endDragPayload(token))
                    lfs::python::request_redraw();
            },
            nb::arg("token"),
            "Mark a cross-context RmlUI drag payload released for target resolution");
        m.def(
            "cancel_drag_payload",
            [](const std::uint64_t token) {
                auto* const manager = static_cast<lfs::vis::gui::RmlUIManager*>(
                    lfs::python::get_rml_manager());
                if (manager && manager->cancelDragPayload(token))
                    lfs::python::request_redraw();
            },
            nb::arg("token"), "Cancel a cross-context RmlUI drag payload");

        // Hot-reload redraw request functions
        m.def(
            "request_redraw",
            [](double delay) {
                if (delay <= 0.0)
                    lfs::python::request_redraw();
                else
                    lfs::python::request_redraw_after(delay);
            },
            nb::arg("delay") = 0.0,
            "Request a UI redraw; with delay > 0, schedule it no later than that many seconds from now.");
        m.def(
            "consume_redraw_request", []() {
                return lfs::python::consume_redraw_request();
            },
            "Consume and return pending redraw request flag");
        const auto schedule_on_ui_thread = [](nb::callable callback) {
            if (!callback.is_valid())
                throw nb::type_error("schedule_on_ui_thread requires a callable");

            PyObject* const callable = callback.ptr();
            Py_INCREF(callable);
            const auto callable_ref = std::shared_ptr<PyObject>(callable, [](PyObject* obj) {
                if (!obj || !lfs::python::can_acquire_gil())
                    return;
                const lfs::python::GilAcquire gil;
                Py_DECREF(obj);
            });

            lfs::python::schedule_graphics_callback([callable_ref]() {
                if (!lfs::python::can_acquire_gil()) {
                    LOG_ERROR("Unable to run scheduled Python UI callback: Python GIL is unavailable");
                    return;
                }

                const lfs::python::GilAcquire gil;
                PyObject* const result = PyObject_CallNoArgs(callable_ref.get());
                if (result) {
                    Py_DECREF(result);
                } else {
                    LOG_ERROR("Scheduled Python UI callback failed: {}", lfs::python::extract_python_error());
                }
            });
            lfs::python::request_redraw();
        };
        m.def(
            "schedule_on_ui_thread",
            schedule_on_ui_thread,
            nb::arg("callback"),
            "Schedule a Python callable on the UI thread");
        m.def(
            "_run_on_ui_thread",
            schedule_on_ui_thread,
            nb::arg("callback"),
            "Schedule a Python callable on the UI thread");

        nb::class_<PyEvent>(m, "Event")
            .def(nb::init<>(), "Create a default Event")
            .def_rw("type", &PyEvent::type, "Event type ('MOUSEMOVE', 'LEFTMOUSE', 'KEY_A', etc.)")
            .def_rw("value", &PyEvent::value, "Event value ('PRESS', 'RELEASE', 'NOTHING')")
            .def_rw("mouse_x", &PyEvent::mouse_x, "Mouse X position")
            .def_rw("mouse_y", &PyEvent::mouse_y, "Mouse Y position")
            .def_rw("mouse_region_x", &PyEvent::mouse_region_x, "Mouse X position relative to region")
            .def_rw("mouse_region_y", &PyEvent::mouse_region_y, "Mouse Y position relative to region")
            .def_rw("delta_x", &PyEvent::delta_x, "Mouse delta X (for drag operations)")
            .def_rw("delta_y", &PyEvent::delta_y, "Mouse delta Y (for drag operations)")
            .def_rw("scroll_x", &PyEvent::scroll_x, "Scroll X offset")
            .def_rw("scroll_y", &PyEvent::scroll_y, "Scroll Y offset")
            .def_rw("shift", &PyEvent::shift, "Shift modifier is held")
            .def_rw("ctrl", &PyEvent::ctrl, "Ctrl modifier is held")
            .def_rw("alt", &PyEvent::alt, "Alt modifier is held")
            .def_rw("pressure", &PyEvent::pressure, "Tablet pressure (1.0 for mouse)")
            .def_rw("over_gui", &PyEvent::over_gui, "Mouse is over GUI element")
            .def_rw("key_code", &PyEvent::key_code, "Raw key code for KEY events")
            .def(
                "__repr__", [](const PyEvent& e) {
                    return "<Event type='" + e.type + "' value='" + e.value + "'>";
                },
                "Return string representation of the event");

        nb::class_<PySubLayout>(m, "SubLayout")
            .def("__enter__", &PySubLayout::enter, nb::rv_policy::reference)
            .def("__exit__", [](PySubLayout& s, nb::args) {
                s.exit();
                return false;
            })
            .def_prop_rw("enabled", &PySubLayout::get_enabled, &PySubLayout::set_enabled)
            .def_prop_rw("active", &PySubLayout::get_active, &PySubLayout::set_active)
            .def_prop_rw("alert", &PySubLayout::get_alert, &PySubLayout::set_alert)
            .def_prop_rw("scale_x", &PySubLayout::get_scale_x, &PySubLayout::set_scale_x)
            .def_prop_rw("scale_y", &PySubLayout::get_scale_y, &PySubLayout::set_scale_y)
            .def("row", &PySubLayout::row)
            .def("column", &PySubLayout::column)
            .def("split", &PySubLayout::split, nb::arg("factor") = 0.5f)
            .def("box", &PySubLayout::box)
            .def("grid_flow", &PySubLayout::grid_flow, nb::arg("columns") = 0, nb::arg("even_columns") = true, nb::arg("even_rows") = true)
            .def("prop_enum", &PySubLayout::prop_enum, nb::arg("data"), nb::arg("prop_id"), nb::arg("value"), nb::arg("text") = "")
            .def("label", &PySubLayout::label, nb::arg("text"))
            .def("button", &PySubLayout::button, nb::arg("label"), nb::arg("size") = std::make_tuple(0.0f, 0.0f))
            .def("button_styled", &PySubLayout::button_styled, nb::arg("label"), nb::arg("style"), nb::arg("size") = std::make_tuple(0.0f, 0.0f))
            .def("prop", &PySubLayout::prop, nb::arg("data"), nb::arg("prop_id"), nb::arg("text") = nb::none())
            .def("checkbox", &PySubLayout::checkbox, nb::arg("label"), nb::arg("value"))
            .def("slider_float", &PySubLayout::slider_float, nb::arg("label"), nb::arg("value"), nb::arg("min"), nb::arg("max"))
            .def("slider_int", &PySubLayout::slider_int, nb::arg("label"), nb::arg("value"), nb::arg("min"), nb::arg("max"))
            .def("drag_float", &PySubLayout::drag_float, nb::arg("label"), nb::arg("value"), nb::arg("speed") = 1.0f, nb::arg("min") = 0.0f, nb::arg("max") = 0.0f)
            .def("drag_int", &PySubLayout::drag_int, nb::arg("label"), nb::arg("value"), nb::arg("speed") = 1.0f, nb::arg("min") = 0, nb::arg("max") = 0)
            .def("input_text", &PySubLayout::input_text, nb::arg("label"), nb::arg("value"))
            .def("combo", &PySubLayout::combo, nb::arg("label"), nb::arg("current_idx"), nb::arg("items"))
            .def("separator", &PySubLayout::separator)
            .def("spacing", &PySubLayout::spacing)
            .def("heading", &PySubLayout::heading, nb::arg("text"))
            .def("collapsing_header", &PySubLayout::collapsing_header, nb::arg("label"), nb::arg("default_open") = false)
            .def("tree_node", &PySubLayout::tree_node, nb::arg("label"))
            .def("tree_pop", &PySubLayout::tree_pop)
            .def("progress_bar", &PySubLayout::progress_bar, nb::arg("fraction"), nb::arg("overlay") = "", nb::arg("width") = 0.0f, nb::arg("height") = 0.0f)
            .def("text_colored", &PySubLayout::text_colored, nb::arg("text"), nb::arg("color"))
            .def("text_wrapped", &PySubLayout::text_wrapped, nb::arg("text"))
            .def("begin_table", &PySubLayout::begin_table, nb::arg("id"), nb::arg("columns"))
            .def("input_float", &PySubLayout::input_float, nb::arg("label"), nb::arg("value"), nb::arg("step") = 0.0f, nb::arg("step_fast") = 0.0f, nb::arg("format") = "%.3f")
            .def("input_int", &PySubLayout::input_int, nb::arg("label"), nb::arg("value"), nb::arg("step") = 1, nb::arg("step_fast") = 100)
            .def("input_int_formatted", &PySubLayout::input_int_formatted, nb::arg("label"), nb::arg("value"), nb::arg("step") = 0, nb::arg("step_fast") = 0)
            .def("stepper_float", &PySubLayout::stepper_float, nb::arg("label"), nb::arg("value"), nb::arg("steps") = std::vector<float>{1.0f, 0.1f, 0.01f}, "Float input with increment/decrement buttons, returns (changed, value)")
            .def("radio_button", &PySubLayout::radio_button, nb::arg("label"), nb::arg("current"), nb::arg("value"))
            .def("small_button", &PySubLayout::small_button, nb::arg("label"))
            .def("selectable", &PySubLayout::selectable, nb::arg("label"), nb::arg("selected") = false, nb::arg("height") = 0.0f)
            .def("color_edit3", &PySubLayout::color_edit3, nb::arg("label"), nb::arg("color"))
            .def("text_disabled", &PySubLayout::text_disabled, nb::arg("text"))
            .def("listbox", &PySubLayout::listbox, nb::arg("label"), nb::arg("current_idx"), nb::arg("items"), nb::arg("height_items") = -1)
            .def("image", &PySubLayout::image, nb::arg("texture_id"), nb::arg("size"), nb::arg("tint") = nb::none())
            .def("image_button", &PySubLayout::image_button, nb::arg("id"), nb::arg("texture_id"), nb::arg("size"), nb::arg("tint") = nb::none())
            .def("input_text_with_hint", &PySubLayout::input_text_with_hint, nb::arg("label"), nb::arg("hint"), nb::arg("value"))
            .def("input_text_enter", &PySubLayout::input_text_enter, nb::arg("label"), nb::arg("value"))
            .def("table_setup_column", &PySubLayout::table_setup_column, nb::arg("label"), nb::arg("width") = 0.0f)
            .def("table_next_row", &PySubLayout::table_next_row)
            .def("table_next_column", &PySubLayout::table_next_column)
            .def("table_headers_row", &PySubLayout::table_headers_row)
            .def("end_table", &PySubLayout::end_table)
            .def("push_item_width", &PySubLayout::push_item_width, nb::arg("width"))
            .def("pop_item_width", &PySubLayout::pop_item_width)
            .def("set_tooltip", &PySubLayout::set_tooltip, nb::arg("text"))
            .def("is_item_hovered", &PySubLayout::is_item_hovered)
            .def("is_item_clicked", &PySubLayout::is_item_clicked, nb::arg("button") = 0)
            .def("begin_disabled", &PySubLayout::begin_disabled, nb::arg("disabled") = true)
            .def("end_disabled", &PySubLayout::end_disabled)
            .def("same_line", &PySubLayout::same_line, nb::arg("offset") = 0.0f, nb::arg("spacing") = -1.0f)
            .def("push_id", &PySubLayout::push_id, nb::arg("id"))
            .def("pop_id", &PySubLayout::pop_id)
            .def("begin_child", &PySubLayout::begin_child, nb::arg("id"), nb::arg("size"), nb::arg("border") = false)
            .def("end_child", &PySubLayout::end_child)
            .def("begin_context_menu", &PySubLayout::begin_context_menu, nb::arg("id") = "")
            .def("end_context_menu", &PySubLayout::end_context_menu)
            .def("menu_item", &PySubLayout::menu_item, nb::arg("label"), nb::arg("enabled") = true, nb::arg("selected") = false)
            .def("begin_menu", &PySubLayout::begin_menu, nb::arg("label"))
            .def("end_menu", &PySubLayout::end_menu)
            .def("get_content_region_avail", &PySubLayout::get_content_region_avail)
            .def("__getattr__", [](PySubLayout& self, const std::string& name) -> nb::object {
                nb::object parent_obj = nb::cast(self.parent(), nb::rv_policy::reference);
                if (!nb::hasattr(parent_obj, name.c_str()))
                    throw nb::attribute_error(name.c_str());
                nb::object method = parent_obj.attr(name.c_str());
                PySubLayout* self_ptr = &self;
                return nb::cpp_function([self_ptr, method](nb::args args, nb::kwargs kwargs) {
                    self_ptr->advance_child();
                    self_ptr->apply_state();
                    try {
                        nb::object result = method(*args, **kwargs);
                        self_ptr->pop_per_item_state();
                        return result;
                    } catch (...) {
                        self_ptr->pop_per_item_state();
                        throw;
                    }
                });
            });

        // PyUILayout - Window flags enum
        nb::class_<PyWindowFlags>(m, "WindowFlags")
            .def_ro_static("NONE", &PyWindowFlags::NONE, "No flags set")
            .def_ro_static("NoScrollbar", &PyWindowFlags::NoScrollbar, "Disable scrollbar")
            .def_ro_static("NoScrollWithMouse", &PyWindowFlags::NoScrollWithMouse, "Disable mouse wheel scrolling")
            .def_ro_static("MenuBar", &PyWindowFlags::MenuBar, "Enable menu bar")
            .def_ro_static("NoResize", &PyWindowFlags::NoResize, "Disable window resizing")
            .def_ro_static("NoMove", &PyWindowFlags::NoMove, "Disable window moving")
            .def_ro_static("NoCollapse", &PyWindowFlags::NoCollapse, "Disable window collapsing")
            .def_ro_static("AlwaysAutoResize", &PyWindowFlags::AlwaysAutoResize, "Auto-resize window to fit content")
            .def_ro_static("NoTitleBar", &PyWindowFlags::NoTitleBar, "Hide window title bar")
            .def_ro_static("NoNavFocus", &PyWindowFlags::NoNavFocus, "Disable navigation focus")
            .def_ro_static("NoInputs", &PyWindowFlags::NoInputs, "Disable all input capture")
            .def_ro_static("NoBackground", &PyWindowFlags::NoBackground, "Disable window background")
            .def_ro_static("NoFocusOnAppearing", &PyWindowFlags::NoFocusOnAppearing, "Disable focus when window appears")
            .def_ro_static("NoBringToFrontOnFocus", &PyWindowFlags::NoBringToFrontOnFocus, "Disable bringing window to front on focus");

        auto layout_class = nb::class_<PyUILayout>(m, "UILayout");
        layout_class.def(nb::init<>(), "Create a UILayout for drawing UI elements")
            .def_prop_ro_static(
                "WindowFlags", [](nb::handle) { return PyWindowFlags{}; }, "Window flags constants")
            // Text
            .def("label", &PyUILayout::label, nb::arg("text"), "Draw a text label")
            .def("label_centered", &PyUILayout::label_centered, nb::arg("text"), "Draw a horizontally centered text label")
            .def("heading", &PyUILayout::heading, nb::arg("text"), "Draw a bold heading text")
            .def("text_colored", &PyUILayout::text_colored, nb::arg("text"), nb::arg("color"), "Draw text with RGB or RGBA color tuple")
            .def("text_colored_centered", &PyUILayout::text_colored_centered, nb::arg("text"), nb::arg("color"), "Draw centered text with RGB or RGBA color tuple")
            .def("text_selectable", &PyUILayout::text_selectable, nb::arg("text"), nb::arg("height") = 0.0f, "Draw selectable read-only text area")
            .def("text_wrapped", &PyUILayout::text_wrapped, nb::arg("text"), "Draw word-wrapped text")
            .def("text_disabled", &PyUILayout::text_disabled, nb::arg("text"), "Draw greyed-out disabled text")
            .def("bullet_text", &PyUILayout::bullet_text, nb::arg("text"), "Draw text with a bullet point prefix")
            // Buttons
            .def("button", &PyUILayout::button, nb::arg("label"), nb::arg("size") = std::make_tuple(0.0f, 0.0f), "Draw a button, returns True if clicked")
            .def("button_callback", &PyUILayout::button_callback, nb::arg("label"),
                 nb::arg("callback") = nb::none(), nb::arg("size") = std::make_tuple(0.0f, 0.0f), "Draw a button that invokes callback on click")
            .def("small_button", &PyUILayout::small_button, nb::arg("label"), "Draw a small inline button, returns True if clicked")
            .def("checkbox", &PyUILayout::checkbox, nb::arg("label"), nb::arg("value"), "Draw a checkbox, returns (changed, value)")
            .def("radio_button", &PyUILayout::radio_button, nb::arg("label"), nb::arg("current"), nb::arg("value"), "Draw a radio button, returns (clicked, selected_value)")
            // Sliders
            .def("slider_float", &PyUILayout::slider_float, nb::arg("label"), nb::arg("value"), nb::arg("min"), nb::arg("max"), "Draw a float slider, returns (changed, value)")
            .def("slider_int", &PyUILayout::slider_int, nb::arg("label"), nb::arg("value"), nb::arg("min"), nb::arg("max"), "Draw an int slider, returns (changed, value)")
            .def("slider_float2", &PyUILayout::slider_float2, nb::arg("label"), nb::arg("value"), nb::arg("min"), nb::arg("max"), "Draw a 2-component float slider, returns (changed, value)")
            .def("slider_float3", &PyUILayout::slider_float3, nb::arg("label"), nb::arg("value"), nb::arg("min"), nb::arg("max"), "Draw a 3-component float slider, returns (changed, value)")
            // Drags
            .def("drag_float", &PyUILayout::drag_float, nb::arg("label"), nb::arg("value"),
                 nb::arg("speed") = 1.0f, nb::arg("min") = 0.0f, nb::arg("max") = 0.0f, "Draw a draggable float input, returns (changed, value)")
            .def("drag_int", &PyUILayout::drag_int, nb::arg("label"), nb::arg("value"),
                 nb::arg("speed") = 1.0f, nb::arg("min") = 0, nb::arg("max") = 0, "Draw a draggable int input, returns (changed, value)")
            // Input
            .def("input_text", &PyUILayout::input_text, nb::arg("label"), nb::arg("value"), "Draw a text input field, returns (changed, value)")
            .def("input_text_with_hint", &PyUILayout::input_text_with_hint,
                 nb::arg("label"), nb::arg("hint"), nb::arg("value"), "Draw a text input with placeholder hint, returns (changed, value)")
            .def("input_float", &PyUILayout::input_float, nb::arg("label"), nb::arg("value"),
                 nb::arg("step") = 0.0f, nb::arg("step_fast") = 0.0f, nb::arg("format") = "%.3f", "Draw a float input field with step buttons, returns (changed, value)")
            .def("input_int", &PyUILayout::input_int, nb::arg("label"), nb::arg("value"),
                 nb::arg("step") = 1, nb::arg("step_fast") = 100, "Draw an int input field with step buttons, returns (changed, value)")
            .def("input_int_formatted", &PyUILayout::input_int_formatted, nb::arg("label"), nb::arg("value"),
                 nb::arg("step") = 0, nb::arg("step_fast") = 0, "Draw a formatted int input field, returns (changed, value)")
            .def("stepper_float", &PyUILayout::stepper_float, nb::arg("label"), nb::arg("value"),
                 nb::arg("steps") = std::vector<float>{1.0f, 0.1f, 0.01f},
                 "Draw a float input with increment/decrement buttons, returns (changed, value)")
            .def("path_input", &PyUILayout::path_input, nb::arg("label"), nb::arg("value"),
                 nb::arg("folder_mode") = true, nb::arg("dialog_title") = "",
                 "Unsupported on compatibility UILayout. In a draw hook, warns once "
                 "and returns (False, value); use RmlUILayout.path_input in a panel.")
            // Color
            .def("color_edit3", &PyUILayout::color_edit3, nb::arg("label"), nb::arg("color"), "Draw an RGB color editor, returns (changed, color)")
            .def("color_edit4", &PyUILayout::color_edit4, nb::arg("label"), nb::arg("color"), "Draw an RGBA color editor, returns (changed, color)")
            .def("color_picker3", &PyUILayout::color_picker3, nb::arg("label"), nb::arg("color"), "Draw a full RGB color picker widget, returns (changed, color)")
            .def("color_button", &PyUILayout::color_button, nb::arg("label"), nb::arg("color"),
                 nb::arg("size") = std::make_tuple(0.0f, 0.0f), "Draw a color swatch button, returns True if clicked")
            // Selection
            .def("combo", &PyUILayout::combo, nb::arg("label"), nb::arg("current_idx"), nb::arg("items"), "Draw a combo dropdown, returns (changed, index)")
            .def("listbox", &PyUILayout::listbox, nb::arg("label"), nb::arg("current_idx"),
                 nb::arg("items"), nb::arg("height_items") = -1, "Draw a listbox, returns (changed, index)")
            // Layout
            .def("separator", &PyUILayout::separator, "Draw a horizontal separator line")
            .def("spacing", &PyUILayout::spacing, "Add vertical spacing")
            .def("same_line", &PyUILayout::same_line, nb::arg("offset") = 0.0f, nb::arg("spacing") = -1.0f, "Place next element on the same line")
            .def("new_line", &PyUILayout::new_line, "Move cursor to a new line")
            .def("indent", &PyUILayout::indent, nb::arg("width") = 0.0f, "Increase indentation level")
            .def("unindent", &PyUILayout::unindent, nb::arg("width") = 0.0f, "Decrease indentation level")
            .def("set_next_item_width", &PyUILayout::set_next_item_width, nb::arg("width"), "Set width of the next UI element")
            // Grouping
            .def("begin_group", &PyUILayout::begin_group, "Begin a layout group")
            .def("end_group", &PyUILayout::end_group, "End a layout group")
            .def("collapsing_header", &PyUILayout::collapsing_header, nb::arg("label"), nb::arg("default_open") = false, "Draw a collapsible header, returns True if open")
            .def("tree_node", &PyUILayout::tree_node, nb::arg("label"), "Draw a tree node, returns True if open")
            .def("tree_node_ex", &PyUILayout::tree_node_ex, nb::arg("label"), nb::arg("flags") = "", "Draw a tree node with flags string, returns True if open")
            .def("set_next_item_open", &PyUILayout::set_next_item_open, nb::arg("is_open"), "Force the next tree node or collapsing header open/closed")
            .def("tree_pop", &PyUILayout::tree_pop, "Pop a tree node level")
            // Tables
            .def("begin_table", &PyUILayout::begin_table, nb::arg("id"), nb::arg("columns"), "Begin a table with given column count, returns True if visible")
            .def("table_setup_column", &PyUILayout::table_setup_column, nb::arg("label"), nb::arg("width") = 0.0f, "Set up a table column with optional fixed width")
            .def("end_table", &PyUILayout::end_table, "End the current table")
            .def("table_next_row", &PyUILayout::table_next_row, "Advance to the next table row")
            .def("table_next_column", &PyUILayout::table_next_column, "Advance to the next table column")
            .def("table_set_column_index", &PyUILayout::table_set_column_index, nb::arg("column"), "Set active column by index, returns True if visible")
            .def("table_headers_row", &PyUILayout::table_headers_row, "Draw the table header row")
            .def("table_set_bg_color", &PyUILayout::table_set_bg_color, nb::arg("target"), nb::arg("color"), "Set table background color for target region")
            // Styled buttons
            .def("button_styled", &PyUILayout::button_styled, nb::arg("label"), nb::arg("style"),
                 nb::arg("size") = std::make_tuple(0.0f, 0.0f), "Draw a themed button (primary, success, warning, error, secondary)")
            // Item width
            .def("push_item_width", &PyUILayout::push_item_width, nb::arg("width"), "Push item width onto the stack")
            .def("pop_item_width", &PyUILayout::pop_item_width, "Pop item width from the stack")
            // Plots
            .def("plot_lines", &PyUILayout::plot_lines, nb::arg("label"), nb::arg("values"),
                 nb::arg("scale_min") = FLT_MAX, nb::arg("scale_max") = FLT_MAX,
                 nb::arg("size") = std::make_tuple(0.0f, 0.0f), "Draw a line plot from float values")
            // Selectable
            .def("selectable", &PyUILayout::selectable, nb::arg("label"),
                 nb::arg("selected") = false, nb::arg("height") = 0.0f, "Draw a selectable item, returns True if clicked")
            // Context menus
            .def("begin_context_menu", &PyUILayout::begin_context_menu, nb::arg("id") = "", "Begin a styled right-click context menu")
            .def("end_context_menu", &PyUILayout::end_context_menu, "End context menu")
            .def("begin_popup", &PyUILayout::begin_popup, nb::arg("id"), "Begin a popup by id, returns True if open")
            .def("open_popup", &PyUILayout::open_popup, nb::arg("id"), "Open a popup by id")
            .def("end_popup", &PyUILayout::end_popup, "End the current popup")
            .def("menu_item", &PyUILayout::menu_item, nb::arg("label"), nb::arg("enabled") = true, nb::arg("selected") = false, "Draw a menu item, returns True if clicked")
            .def("begin_menu", &PyUILayout::begin_menu, nb::arg("label"), "Begin a sub-menu, returns True if open")
            .def("end_menu", &PyUILayout::end_menu, "End the current sub-menu")
            // Rename input with auto-select and enter-to-confirm
            .def("input_text_enter", &PyUILayout::input_text_enter, nb::arg("label"), nb::arg("value"), "Draw a text input that confirms on Enter, returns (entered, value)")
            // Focus control
            .def("set_keyboard_focus_here", &PyUILayout::set_keyboard_focus_here, "Set keyboard focus to the next widget")
            .def("is_window_focused", &PyUILayout::is_window_focused, "Check if current window is focused")
            .def("is_window_hovered", &PyUILayout::is_window_hovered, "Check if current window is hovered")
            .def("capture_keyboard_from_app", &PyUILayout::capture_keyboard_from_app, nb::arg("capture") = true, "Set keyboard capture flag for the application")
            .def("capture_mouse_from_app", &PyUILayout::capture_mouse_from_app, nb::arg("capture") = true, "Set mouse capture flag for the application")
            // Scrolling
            .def("set_scroll_here_y", &PyUILayout::set_scroll_here_y, nb::arg("center_y_ratio") = 0.5f, "Scroll to current cursor Y position")
            // Custom row backgrounds
            .def("get_cursor_screen_pos", &PyUILayout::get_cursor_screen_pos, "Get cursor position in screen coordinates as (x, y)")
            .def("get_mouse_pos", &PyUILayout::get_mouse_pos, "Get mouse position in screen coordinates as (x, y)")
            .def("get_window_pos", &PyUILayout::get_window_pos, "Get window position in screen coordinates as (x, y)")
            .def("get_window_width", &PyUILayout::get_window_width, "Get current window width in pixels")
            .def("get_text_line_height", &PyUILayout::get_text_line_height, "Get height of a single text line in pixels")
            // Modal popups
            .def("begin_popup_modal", &PyUILayout::begin_popup_modal, nb::arg("title"), "Begin a modal popup, returns True if visible")
            .def("end_popup_modal", &PyUILayout::end_popup_modal, "End the current modal popup")
            .def("close_current_popup", &PyUILayout::close_current_popup, "Close the currently open popup")
            .def("set_next_window_pos_center", &PyUILayout::set_next_window_pos_center, "Center the next window on the main viewport")
            .def("set_next_window_pos_viewport_center", &PyUILayout::set_next_window_pos_viewport_center, nb::arg("always") = false, "Center the next window on the 3D viewport")
            .def("set_next_window_focus", &PyUILayout::set_next_window_focus, "Set focus to the next window")
            .def("push_modal_style", &PyUILayout::push_modal_style, "Push modal dialog style onto the style stack")
            .def("pop_modal_style", &PyUILayout::pop_modal_style, "Pop modal dialog style from the style stack")
            // Cursor and content region
            .def("get_content_region_avail", &PyUILayout::get_content_region_avail, "Get available content region as (width, height)")
            .def("get_cursor_pos", &PyUILayout::get_cursor_pos, "Get cursor position within the window as (x, y)")
            .def("set_cursor_pos_x", &PyUILayout::set_cursor_pos_x, nb::arg("x"), "Set horizontal cursor position within the window")
            .def("calc_text_size", &PyUILayout::calc_text_size, nb::arg("text"), "Calculate text dimensions as (width, height)")
            // Disabled state
            .def("begin_disabled", &PyUILayout::begin_disabled, nb::arg("disabled") = true, "Begin a disabled UI region")
            .def("end_disabled", &PyUILayout::end_disabled, "End a disabled UI region")
            // Images
            .def("image", &PyUILayout::image, nb::arg("texture_id"), nb::arg("size"),
                 nb::arg("tint") = nb::none(), "Draw an image from a UI texture ID")
            .def("image_uv", &PyUILayout::image_uv, nb::arg("texture_id"), nb::arg("size"),
                 nb::arg("uv0"), nb::arg("uv1"),
                 nb::arg("tint") = nb::none(), "Draw an image with custom UV coordinates")
            .def("image_button", &PyUILayout::image_button, nb::arg("id"), nb::arg("texture_id"),
                 nb::arg("size"), nb::arg("tint") = nb::none(), "Draw an image button, returns True if clicked")
            .def("toolbar_button", &PyUILayout::toolbar_button, nb::arg("id"), nb::arg("texture_id"),
                 nb::arg("size"), nb::arg("selected") = false, nb::arg("disabled") = false,
                 nb::arg("tooltip") = "", "Draw a toolbar-style icon button with selection state")
            .def(
                "image_texture", [](PyUILayout& self, PyDynamicTexture& tex, std::tuple<float, float> size, nb::object tint) {
                    if (!tex.valid())
                        return;
                    self.image_uv(tex.texture_id(), size, {0.0f, 0.0f}, tex.uv1(), std::move(tint));
                },
                nb::arg("texture"), nb::arg("size"), nb::arg("tint") = nb::none(), "Draw a DynamicTexture with automatic UV scaling")
            .def("image_tensor", [](PyUILayout& self, const std::string& label, PyTensor& tensor, std::tuple<float, float> size, nb::object tint) {
                    PyDynamicTexture* tex_ptr = nullptr;
                    {
                        std::lock_guard lock(g_dynamic_textures_mutex);
                        auto it = g_tensor_cache.find(label);
                        if (it != g_tensor_cache.end())
                            tex_ptr = it->second.get();
                    }
                    if (!tex_ptr) {
                        auto new_tex = std::make_unique<PyDynamicTexture>();
                        tex_ptr = new_tex.get();
                        std::lock_guard lock(g_dynamic_textures_mutex);
                        g_tensor_cache.try_emplace(label, std::move(new_tex));
                    }
                    tex_ptr->update(tensor);
                    auto& tex = *tex_ptr;
                    self.image_uv(tex.texture_id(), size, {0.0f, 0.0f}, tex.uv1(), std::move(tint)); }, nb::arg("label"), nb::arg("tensor"), nb::arg("size"), nb::arg("tint") = nb::none(), "Draw a tensor as an image, caching the UI texture by label")
            // Drag-drop
            .def("begin_drag_drop_source", &PyUILayout::begin_drag_drop_source, "Begin a drag-drop source on the last item, returns True if dragging")
            .def("set_drag_drop_payload", &PyUILayout::set_drag_drop_payload, nb::arg("type"), nb::arg("data"), "Set the drag-drop payload type and data string")
            .def("end_drag_drop_source", &PyUILayout::end_drag_drop_source, "End the drag-drop source")
            .def("begin_drag_drop_target", &PyUILayout::begin_drag_drop_target, "Begin a drag-drop target on the last item, returns True if active")
            .def("accept_drag_drop_payload", &PyUILayout::accept_drag_drop_payload, nb::arg("type"), "Accept a drag-drop payload by type, returns data string or None")
            .def("end_drag_drop_target", &PyUILayout::end_drag_drop_target, "End the drag-drop target")
            // Misc
            .def("progress_bar", &PyUILayout::progress_bar, nb::arg("fraction"), nb::arg("overlay") = "", nb::arg("width") = 0.0f, nb::arg("height") = 0.0f, "Draw a progress bar with fraction 0.0-1.0")
            .def("set_tooltip", &PyUILayout::set_tooltip, nb::arg("text"), "Show tooltip on hover of the previous item")
            .def("is_item_hovered", &PyUILayout::is_item_hovered, "Check if the previous item is hovered")
            .def("is_item_clicked", &PyUILayout::is_item_clicked, nb::arg("button") = 0, "Check if the previous item was clicked")
            .def("is_item_active", &PyUILayout::is_item_active, "Check if the previous item is active")
            .def("is_mouse_double_clicked", &PyUILayout::is_mouse_double_clicked, nb::arg("button") = 0, "Check if mouse button was double-clicked this frame")
            .def("is_mouse_dragging", &PyUILayout::is_mouse_dragging, nb::arg("button") = 0, "Check if mouse button is being dragged")
            .def("get_mouse_wheel", &PyUILayout::get_mouse_wheel, "Get mouse wheel delta for this frame")
            .def("get_mouse_delta", &PyUILayout::get_mouse_delta, "Get mouse movement delta as (dx, dy)")
            .def("invisible_button", &PyUILayout::invisible_button, nb::arg("id"), nb::arg("size"), "Draw an invisible button region, returns True if clicked")
            .def("set_cursor_pos", &PyUILayout::set_cursor_pos, nb::arg("pos"), "Set cursor position within the window as (x, y)")
            // Child windows
            .def("begin_child", &PyUILayout::begin_child, nb::arg("id"), nb::arg("size"), nb::arg("border") = false, "Begin a child window region, returns True if visible")
            .def("end_child", &PyUILayout::end_child, "End the child window region")
            // Menu bar
            .def("begin_menu_bar", &PyUILayout::begin_menu_bar, "Begin the window menu bar, returns True if visible")
            .def("end_menu_bar", &PyUILayout::end_menu_bar, "End the window menu bar")
            .def("menu_item_toggle", &PyUILayout::menu_item_toggle, nb::arg("label"), nb::arg("shortcut"), nb::arg("selected"), "Draw a toggleable menu item with shortcut text")
            .def("menu_item_shortcut", &PyUILayout::menu_item_shortcut, nb::arg("label"), nb::arg("shortcut"), nb::arg("enabled") = true, "Draw a menu item with shortcut text")
            .def("push_id", &PyUILayout::push_id, nb::arg("id"), "Push a string ID onto the ID stack")
            .def("push_id_int", &PyUILayout::push_id_int, nb::arg("id"), "Push an integer ID onto the ID stack")
            .def("pop_id", &PyUILayout::pop_id, "Pop the last ID from the ID stack")
            // Window
            .def("begin_window", &PyUILayout::begin_window, nb::arg("title"), nb::arg("flags") = 0, "Begin a window, returns True if not collapsed")
            .def("begin_window_closable", &PyUILayout::begin_window_closable, nb::arg("title"), nb::arg("flags") = 0, "Begin a closable window, returns (visible, open)")
            .def("end_window", &PyUILayout::end_window, "End the current window")
            .def("push_window_style", &PyUILayout::push_window_style, "Push themed window rounding and padding styles")
            .def("pop_window_style", &PyUILayout::pop_window_style, "Pop window styles pushed by push_window_style")
            // Window positioning
            .def("set_next_window_pos", &PyUILayout::set_next_window_pos, nb::arg("pos"), nb::arg("first_use") = false, "Set position of the next window as (x, y)")
            .def("set_next_window_size", &PyUILayout::set_next_window_size, nb::arg("size"), nb::arg("first_use") = false, "Set size of the next window as (width, height)")
            .def("set_next_window_pos_centered", &PyUILayout::set_next_window_pos_centered, nb::arg("first_use") = false, "Center the next window on the main viewport")
            .def("set_next_window_bg_alpha", &PyUILayout::set_next_window_bg_alpha, nb::arg("alpha"), "Set background alpha of the next window")
            .def("get_viewport_pos", &PyUILayout::get_viewport_pos, "Get 3D viewport position as (x, y)")
            .def("get_viewport_size", &PyUILayout::get_viewport_size, "Get 3D viewport size as (width, height)")
            .def("get_dpi_scale", &PyUILayout::get_dpi_scale, "Get current DPI scale factor")
            .def("set_mouse_cursor_hand", &PyUILayout::set_mouse_cursor_hand, "Set mouse cursor to hand pointer")
            // Style control
            .def("push_style_var", &PyUILayout::push_style_var_float, nb::arg("var"), nb::arg("value"), "Push a float style variable by name")
            .def("push_style_var_vec2", &PyUILayout::push_style_var_vec2, nb::arg("var"), nb::arg("value"), "Push a vec2 style variable by name")
            .def("pop_style_var", &PyUILayout::pop_style_var, nb::arg("count") = 1, "Pop style variables from the stack")
            .def("push_style_color", &PyUILayout::push_style_color, nb::arg("col"), nb::arg("color"), "Push a style color override by name")
            .def("pop_style_color", &PyUILayout::pop_style_color, nb::arg("count") = 1, "Pop style colors from the stack")
            // RNA-style property widget
            .def("prop", &PyUILayout::prop, nb::arg("data"), nb::arg("prop_id"), nb::arg("text") = nb::none(), "Draw a property widget based on metadata (auto-selects widget type)")
            .def("row", &PyUILayout::row, "Create a horizontal row sub-layout")
            .def("column", &PyUILayout::column, "Create a vertical column sub-layout")
            .def("split", &PyUILayout::split, nb::arg("factor") = 0.5f, "Create a split sub-layout with given factor")
            .def("box", &PyUILayout::box, "Create a bordered box sub-layout")
            .def("grid_flow", &PyUILayout::grid_flow, nb::arg("columns") = 0, nb::arg("even_columns") = true, nb::arg("even_rows") = true, "Create a responsive grid sub-layout")
            .def("prop_enum", &PyUILayout::prop_enum, nb::arg("data"), nb::arg("prop_id"), nb::arg("value"), nb::arg("text") = "", "Draw an enum toggle button for a property value")
            .def("operator_", &PyUILayout::operator_, nb::arg("operator_id"), nb::arg("text") = "", nb::arg("icon") = "", "Draw a button that invokes a registered operator")
            .def("prop_search", &PyUILayout::prop_search, nb::arg("data"), nb::arg("prop_id"), nb::arg("search_data"), nb::arg("search_prop"), nb::arg("text") = "", "Searchable dropdown for selecting from a collection")
            .def("template_list", &PyUILayout::template_list, nb::arg("list_type_id"), nb::arg("list_id"), nb::arg("data"), nb::arg("prop_id"), nb::arg("active_data"), nb::arg("active_prop"), nb::arg("rows") = 5, "Unsupported on UILayout; use RmlUILayout.template_list.")
            .def("menu", &PyUILayout::menu, nb::arg("menu_id"), nb::arg("text") = "", nb::arg("icon") = "", "Inline menu reference")
            .def("popover", &PyUILayout::popover, nb::arg("panel_id"), nb::arg("text") = "", nb::arg("icon") = "", "Panel popover")
            // Drawing functions for viewport overlays
            .def("draw_circle", &PyUILayout::draw_circle, nb::arg("x"), nb::arg("y"), nb::arg("radius"), nb::arg("color"), nb::arg("segments") = 32, nb::arg("thickness") = 1.0f, "Enqueue a circle in the active viewport ScreenOverlayRenderer using absolute screen coordinates. Emits nothing outside an overlay frame.")
            .def("draw_circle_filled", &PyUILayout::draw_circle_filled, nb::arg("x"), nb::arg("y"), nb::arg("radius"), nb::arg("color"), nb::arg("segments") = 32, "Draw a filled circle at (x, y) with given radius and color")
            .def("draw_rect", &PyUILayout::draw_rect, nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"), nb::arg("color"), nb::arg("thickness") = 1.0f, "Draw a rectangle outline from (x0,y0) to (x1,y1)")
            .def("draw_rect_filled", &PyUILayout::draw_rect_filled, nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"), nb::arg("color"), nb::arg("background") = false, "Enqueue a filled overlay rectangle; background is compatibility-only.")
            .def("draw_rect_rounded", &PyUILayout::draw_rect_rounded, nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"), nb::arg("color"), nb::arg("rounding"), nb::arg("thickness") = 1.0f, nb::arg("background") = false, "Enqueue a tessellated rounded outline; background is compatibility-only.")
            .def("draw_rect_rounded_filled", &PyUILayout::draw_rect_rounded_filled, nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"), nb::arg("color"), nb::arg("rounding"), nb::arg("background") = false, "Enqueue a tessellated rounded fill; background is compatibility-only.")
            .def("draw_triangle_filled", &PyUILayout::draw_triangle_filled, nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"), nb::arg("x2"), nb::arg("y2"), nb::arg("color"), nb::arg("background") = false, "Enqueue a filled overlay triangle; background is compatibility-only.")
            .def("draw_line", &PyUILayout::draw_line, nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"), nb::arg("color"), nb::arg("thickness") = 1.0f, "Draw a line from (x0,y0) to (x1,y1)")
            .def("draw_polyline", &PyUILayout::draw_polyline, nb::arg("points"), nb::arg("color"), nb::arg("closed") = false, nb::arg("thickness") = 1.0f, "Draw a polyline through the given points")
            .def("draw_poly_filled", &PyUILayout::draw_poly_filled, nb::arg("points"), nb::arg("color"), "Draw a filled convex polygon")
            .def("draw_text", &PyUILayout::draw_text, nb::arg("x"), nb::arg("y"), nb::arg("text"), nb::arg("color"), nb::arg("background") = false, "Enqueue overlay text at absolute screen coordinates; background is ignored.")
            // Window-prefixed compatibility aliases use the same absolute screen space.
            .def("draw_window_rect_filled", &PyUILayout::draw_window_rect_filled, nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"), nb::arg("color"), "Enqueue a filled rectangle in the viewport ScreenOverlayRenderer.")
            .def("draw_window_rect", &PyUILayout::draw_window_rect, nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"), nb::arg("color"), nb::arg("thickness") = 1.0f, "Enqueue a rectangle outline in the viewport ScreenOverlayRenderer.")
            .def("draw_window_rect_rounded", &PyUILayout::draw_window_rect_rounded, nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"), nb::arg("color"), nb::arg("rounding"), nb::arg("thickness") = 1.0f, "Enqueue a tessellated rounded outline in the viewport overlay.")
            .def("draw_window_rect_rounded_filled", &PyUILayout::draw_window_rect_rounded_filled, nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"), nb::arg("color"), nb::arg("rounding"), "Enqueue a tessellated rounded fill in the viewport overlay.")
            .def("draw_window_line", &PyUILayout::draw_window_line, nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"), nb::arg("color"), nb::arg("thickness") = 1.0f, "Enqueue a line in the viewport ScreenOverlayRenderer.")
            .def("draw_window_text", &PyUILayout::draw_window_text, nb::arg("x"), nb::arg("y"), nb::arg("text"), nb::arg("color"), "Enqueue text in the viewport ScreenOverlayRenderer.")
            .def("draw_window_triangle_filled", &PyUILayout::draw_window_triangle_filled, nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"), nb::arg("x2"), nb::arg("y2"), nb::arg("color"), "Enqueue a filled triangle in the viewport ScreenOverlayRenderer. Like every draw_window_* alias, coordinates are absolute screen space.")
            .def("crf_curve_preview", &PyUILayout::crf_curve_preview, nb::arg("label"), nb::arg("gamma"), nb::arg("toe"), nb::arg("shoulder"), nb::arg("gamma_r") = 0.0f, nb::arg("gamma_g") = 0.0f, nb::arg("gamma_b") = 0.0f, "Unsupported in layout APIs; use the retained RmlUi <crf-curve> custom element.")
            .def("chromaticity_diagram", &PyUILayout::chromaticity_diagram, nb::arg("label"), nb::arg("red_x"), nb::arg("red_y"), nb::arg("green_x"), nb::arg("green_y"), nb::arg("blue_x"), nb::arg("blue_y"), nb::arg("neutral_x"), nb::arg("neutral_y"), nb::arg("range") = 0.5f, "Unsupported in layout APIs; use the retained RmlUi <chromaticity-diagram> custom element.");
        add_template_methods_to_uilayout(layout_class);
    }

    static void register_ui_dialogs_and_input(nb::module_& m) {
        const auto run_native_dialog = []<typename Fn>(Fn&& fn) {
            nb::gil_scoped_release release;
            return std::forward<Fn>(fn)();
        };

        // File dialogs
        m.def(
            "open_image_dialog",
            [run_native_dialog](const std::string& start_dir) -> std::string {
                std::filesystem::path start_path;
                if (!start_dir.empty()) {
                    start_path = lfs::core::utf8_to_path(start_dir);
                }
                auto result = run_native_dialog([&] { return lfs::vis::gui::OpenImageFileDialog(start_path); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("start_dir") = "",
            "Open a file dialog to select an image file. Returns empty string if cancelled.");

        m.def(
            "open_environment_map_dialog",
            [run_native_dialog](const std::string& start_dir) -> std::string {
                std::filesystem::path start_path;
                if (!start_dir.empty()) {
                    start_path = lfs::core::utf8_to_path(start_dir);
                }
                auto result = run_native_dialog([&] { return lfs::vis::gui::OpenEnvironmentMapFileDialog(start_path); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("start_dir") = "",
            "Open a file dialog to select an environment map (.hdr, .exr). Returns empty string if cancelled.");

        m.def(
            "open_folder_dialog",
            [run_native_dialog](const std::string& title, const std::string& start_dir) -> std::string {
                std::filesystem::path start_path;
                if (!start_dir.empty()) {
                    start_path = lfs::core::utf8_to_path(start_dir);
                }
                const std::string custom_title = (title == "Select Folder") ? std::string{} : title;
                auto result = run_native_dialog([&] { return lfs::vis::gui::PickFolderDialog(start_path, custom_title); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("title") = "Select Folder", nb::arg("start_dir") = "",
            "Open a folder selection dialog. Returns empty string if cancelled.");

        m.def(
            "open_file_dialog",
            [run_native_dialog](const std::string& start_dir) {
                const auto start_path = core::utf8_to_path(start_dir);
                const auto path = run_native_dialog([&] { return vis::gui::OpenFileDialog(start_path); });
                return path.empty() ? std::string{} : core::path_to_utf8(path);
            },
            nb::arg("start_dir") = "", "Open a native file picker. Returns an empty string on cancellation.");

        m.def(
            "open_project_file_dialog",
            [run_native_dialog](const std::string& start_dir) -> std::string {
                std::filesystem::path start_path;
                if (!start_dir.empty()) {
                    start_path = lfs::core::utf8_to_path(start_dir);
                }
                auto result = run_native_dialog([&] { return lfs::vis::gui::OpenProjectFileDialog(start_path); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("start_dir") = "",
            "Open a file dialog to select a LichtFeld project (.licht). Returns empty string if cancelled.");

        m.def(
            "save_project_file_dialog",
            [run_native_dialog](const std::string& default_name, const std::string& start_dir) -> std::string {
                const auto start_path = lfs::core::utf8_to_path(start_dir);
                const auto result = run_native_dialog([&] {
                    return lfs::vis::gui::SaveProjectFileDialog(default_name, start_path);
                });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "project.licht", nb::arg("start_dir") = "",
            "Choose a destination for a new LichtFeld project. Returns empty string if cancelled.");

        m.def("open_image_file_dialog", [](const std::string& start_dir) {
            const auto path = lfs::vis::gui::OpenReframePhotoFileDialog(lfs::core::utf8_to_path(start_dir));
            return path.empty() ? std::string{} : lfs::core::path_to_utf8(path); }, nb::arg("start_dir") = "", "Select a still photo; returns empty if cancelled");

        m.def(
            "open_ply_file_dialog",
            [run_native_dialog](const std::string& start_dir) -> std::string {
                std::filesystem::path start_path;
                if (!start_dir.empty()) {
                    start_path = lfs::core::utf8_to_path(start_dir);
                }
                auto result = run_native_dialog([&] { return lfs::vis::gui::OpenPointCloudFileDialog(start_path); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("start_dir") = "",
            "Open a file dialog to select a splat file (.ply, .sog, .spz, .rad, .usd, .usda, .usdc, .usdz). Returns empty string if cancelled.");

        m.def(
            "open_mesh_file_dialog",
            [run_native_dialog](const std::string& start_dir) -> std::string {
                std::filesystem::path start_path;
                if (!start_dir.empty()) {
                    start_path = lfs::core::utf8_to_path(start_dir);
                }
                auto result = run_native_dialog([&] { return lfs::vis::gui::OpenMeshFileDialog(start_path); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("start_dir") = "",
            "Open a file dialog to select a mesh file. Returns empty string if cancelled.");

        m.def(
            "open_init_file_dialog",
            [run_native_dialog](const std::string& start_dir) -> std::string {
                std::filesystem::path start_path;
                if (!start_dir.empty()) {
                    start_path = lfs::core::utf8_to_path(start_dir);
                }
                auto result = run_native_dialog([&] { return lfs::vis::gui::OpenInitFileDialog(start_path); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("start_dir") = "",
            "Open a file dialog to select a training initialization file: a splat, point cloud or mesh. Returns empty string if cancelled.");

        m.def(
            "open_checkpoint_file_dialog",
            [run_native_dialog]() -> std::string {
                auto result = run_native_dialog([] { return lfs::vis::gui::OpenCheckpointFileDialog(); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            "Open a file dialog to select a checkpoint file. Returns empty string if cancelled.");

        m.def(
            "open_ppisp_file_dialog",
            [run_native_dialog](const std::string& start_dir) -> std::string {
                std::filesystem::path start_path;
                if (!start_dir.empty()) {
                    start_path = lfs::core::utf8_to_path(start_dir);
                }
                auto result = run_native_dialog([&] { return lfs::vis::gui::OpenPPISPFileDialog(start_path); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("start_dir") = "",
            "Open a file dialog to select a PPISP sidecar file. Returns empty string if cancelled.");

        m.def(
            "open_json_file_dialog",
            [run_native_dialog]() -> std::string {
                auto result = run_native_dialog([] { return lfs::vis::gui::OpenJsonFileDialog(); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            "Open a file dialog to select a JSON config file. Returns empty string if cancelled.");

        m.def(
            "open_cube_file_dialog",
            [run_native_dialog]() -> std::string {
                auto result = run_native_dialog([] { return lfs::vis::gui::OpenCubeFileDialog(); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            "Open a file dialog to select a .cube 3D LUT file. Returns empty string if cancelled.");

        m.def(
            "open_csv_file_dialog",
            [run_native_dialog]() -> std::string {
                auto result = run_native_dialog([] { return lfs::vis::gui::OpenCsvFileDialog(); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            "Open a file dialog to select a CSV file. Returns empty string if cancelled.");

        m.def(
            "open_xml_file_dialog",
            [run_native_dialog]() -> std::string {
                auto result = run_native_dialog([] { return lfs::vis::gui::OpenXmlFileDialog(); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            "Open a file dialog to select a Metashape XML file. Returns empty string if cancelled.");

        m.def(
            "open_las_file_dialog",
            [run_native_dialog]() -> std::string {
                auto result = run_native_dialog([] { return lfs::vis::gui::OpenLasFileDialog(); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            "Open a file dialog to select a LAS or LAZ point cloud file. Returns empty string if cancelled.");

        m.def(
            "save_las_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                auto result = run_native_dialog([&] { return lfs::vis::gui::SaveLasFileDialog(default_name); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "export",
            "Open a save file dialog for LAS files. Returns empty string if cancelled.");

        m.def(
            "save_laz_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                auto result = run_native_dialog([&] { return lfs::vis::gui::SaveLazFileDialog(default_name); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "export",
            "Open a save file dialog for LAZ compressed files. Returns empty string if cancelled.");

        m.def(
            "save_text_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                const auto result = run_native_dialog([&] { return lfs::vis::gui::SaveTextFileDialog(default_name); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "lichtfeld_logs",
            "Choose a text log export path. Returns empty string if cancelled.");

        m.def(
            "save_json_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                const auto result = run_native_dialog([&] { return lfs::vis::gui::SaveJsonFileDialog(default_name); });
                return lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "config.json",
            "Choose a JSON path. Returns empty string if cancelled.");

        m.def(
            "save_json_file_dialog_with_confirmation",
            [run_native_dialog](const std::string& default_name) -> std::tuple<std::string, bool> {
                const auto [path, confirmed] = run_native_dialog([&] {
                    return lfs::vis::gui::SaveJsonFileDialogWithConfirmation(default_name);
                });
                return {lfs::core::path_to_utf8(path), confirmed};
            },
            nb::arg("default_name") = "config.json",
            "Return (JSON path, overwrite_confirmed); empty path on cancellation.");

        m.def(
            "save_obj_file_dialog_with_confirmation",
            [run_native_dialog](const std::string& default_name) -> std::tuple<std::string, bool> {
                const auto [path, confirmed] = run_native_dialog([&] {
                    return lfs::vis::gui::SaveObjFileDialogWithConfirmation(default_name);
                });
                return {lfs::core::path_to_utf8(path), confirmed};
            },
            nb::arg("default_name") = "collision.obj",
            "Return (OBJ path, overwrite_confirmed); empty path on cancellation.");

        m.def(
            "save_png_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                auto result = run_native_dialog([&] { return lfs::vis::gui::SavePngFileDialog(default_name); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "export.png",
            "Open a save file dialog for PNG images. Returns empty string if cancelled.");

        m.def(
            "save_jpg_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                auto result = run_native_dialog([&] { return lfs::vis::gui::SaveJpgFileDialog(default_name); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "export.jpg",
            "Open a save file dialog for JPEG images. Returns empty string if cancelled.");

        m.def(
            "save_ply_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                auto result = run_native_dialog([&] { return lfs::vis::gui::SavePlyFileDialog(default_name); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "export",
            "Open a save file dialog for PLY files. Returns empty string if cancelled.");

        m.def(
            "save_sog_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                auto result = run_native_dialog([&] { return lfs::vis::gui::SaveSogFileDialog(default_name); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "export",
            "Open a save file dialog for SOG files. Returns empty string if cancelled.");

        m.def(
            "save_ssog_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                auto result = run_native_dialog([&] { return lfs::vis::gui::SaveSsogFileDialog(default_name); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "export",
            "Open a save file dialog for SSOG files. Returns empty string if cancelled.");

        m.def(
            "save_spz_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                auto result = run_native_dialog([&] { return lfs::vis::gui::SaveSpzFileDialog(default_name); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "export",
            "Open a save file dialog for SPZ files. Returns empty string if cancelled.");

        m.def(
            "save_schematic_file_dialog",
            [run_native_dialog](const std::string& default_name) {
                const auto result = run_native_dialog([&] { return lfs::vis::gui::SaveSchematicFileDialog(default_name); });
                return lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "scene.schem",
            "Choose a Voxel Schematic path. Returns empty string if cancelled.");

        m.def(
            "save_asog_file_dialog",
            [run_native_dialog](const std::string& default_name) {
                const auto result = run_native_dialog([&] { return lfs::vis::gui::SaveAsogFileDialog(default_name); });
                return lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "export",
            "Open a save file dialog for an ASOG file. Returns empty string if cancelled.");

        m.def(
            "save_trigsbin_file_dialog",
            [run_native_dialog](const std::string& default_name) {
                const auto result = run_native_dialog([&] { return lfs::vis::gui::SaveTrigsbinFileDialog(default_name); });
                return lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "export",
            "Open a save file dialog for a TRiGS file. Returns empty string if cancelled.");

        m.def(
            "save_glb_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                auto result = run_native_dialog([&] { return lfs::vis::gui::SaveGlbFileDialog(default_name); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "export",
            "Open a save file dialog for GLB (SPZ glTF) files. Returns empty string if cancelled.");

        m.def(
            "save_usd_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                auto result = run_native_dialog([&] { return lfs::vis::gui::SaveUsdFileDialog(default_name); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "export",
            "Open a save file dialog for USD files. Returns empty string if cancelled.");

        m.def(
            "save_usdz_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                auto result = run_native_dialog([&] { return lfs::vis::gui::SaveUsdzFileDialog(default_name); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "export",
            "Open a save file dialog for USDZ files. Returns empty string if cancelled.");

        m.def(
            "save_html_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                auto result = run_native_dialog([&] { return lfs::vis::gui::SaveHtmlFileDialog(default_name); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "viewer",
            "Open a save file dialog for HTML viewer files. Returns empty string if cancelled.");

        m.def(
            "save_rad_file_dialog",
            [run_native_dialog](const std::string& default_name) -> std::string {
                auto result = run_native_dialog([&] { return lfs::vis::gui::SaveRadFileDialog(default_name); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_name") = "export",
            "Open a save file dialog for RAD files. Returns empty string if cancelled.");

        m.def(
            "open_dataset_folder_dialog",
            [run_native_dialog](const std::string& default_path) -> std::string {
                const auto default_fs_path = default_path.empty()
                                                 ? std::filesystem::path{}
                                                 : lfs::core::utf8_to_path(default_path);
                auto result = run_native_dialog([&] { return lfs::vis::gui::OpenDatasetFolderDialog(default_fs_path); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_path") = "",
            "Open a folder dialog to select a dataset. Returns empty string if cancelled.");

        m.def(
            "select_colmap_sparse_folder_dialog",
            [run_native_dialog](const std::string& default_path) -> std::string {
                const auto default_fs_path = default_path.empty()
                                                 ? std::filesystem::path{}
                                                 : lfs::core::utf8_to_path(default_path);
                auto result = run_native_dialog([&] { return lfs::vis::gui::PickColmapSparseFolderDialog(default_fs_path); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("default_path") = "",
            "Open a folder dialog to select the COLMAP sparse export folder. Returns empty string if cancelled.");

        m.def(
            "open_video_file_dialog",
            [run_native_dialog]() -> std::string {
                auto result = run_native_dialog([] { return lfs::vis::gui::OpenVideoFileDialog(); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            "Open a file dialog to select a video file. Returns empty string if cancelled.");

        m.def(
            "open_slam_capture_file_dialog",
            [run_native_dialog]() -> std::string {
                auto result = run_native_dialog([] { return lfs::vis::gui::OpenSlamCaptureFileDialog(); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            "Open a file dialog to select a video or MCAP SLAM capture. Returns empty string if cancelled.");

        m.def(
            "open_slam_capture_files_dialog",
            [run_native_dialog]() -> std::vector<std::string> {
                const auto results = run_native_dialog([] { return lfs::vis::gui::OpenSlamCaptureFilesDialog(); });
                std::vector<std::string> out;
                out.reserve(results.size());
                for (const auto& p : results) {
                    if (!p.empty())
                        out.push_back(lfs::core::path_to_utf8(p));
                }
                return out;
            },
            "Open a multi-file dialog to select one or more videos or an MCAP SLAM capture. Returns empty list if cancelled.");

        m.def(
            "open_new_project_file_dialog",
            [run_native_dialog](const std::string& start_dir) -> std::string {
                const auto start_path = start_dir.empty() ? std::filesystem::path{} : lfs::core::utf8_to_path(start_dir);
                auto result = run_native_dialog([&] { return lfs::vis::gui::OpenNewProjectFileDialog(start_path); });
                return result.empty() ? "" : lfs::core::path_to_utf8(result);
            },
            nb::arg("start_dir") = "",
            "Open a file dialog to select a splat file, video (.mp4, .mov, .insv, .osv), or .mcap capture.");

        m.def(
            "open_url",
            [](const std::string& url) {
#ifdef _WIN32
                const auto wide_url = core::utf8_to_wstring(url);
                ShellExecuteW(nullptr, L"open", wide_url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#else
                std::thread([url] {
                    pid_t child = -1;
                    std::array<char*, 3> arguments{
                        const_cast<char*>("xdg-open"),
                        const_cast<char*>(url.c_str()),
                        nullptr,
                    };
                    if (posix_spawnp(&child, "xdg-open", nullptr, nullptr,
                                     arguments.data(), environ) == 0) {
                        int status = 0;
                        static_cast<void>(waitpid(child, &status, 0));
                    }
                }).detach();
#endif
            },
            nb::arg("url"), "Open a URL in the default browser.");

        m.def(
            "set_tool",
            [](const std::string& tool_name) {
                using lfs::vis::ToolType;

                static const std::unordered_map<std::string, ToolType> TOOL_MAP = {
                    {"none", ToolType::None},
                    {"selection", ToolType::Selection},
                    {"translate", ToolType::Translate},
                    {"rotate", ToolType::Rotate},
                    {"scale", ToolType::Scale},
                    {"mirror", ToolType::Mirror},
                    {"align", ToolType::Align},
                    {"scale_distance", ToolType::ScaleDistance},
                };

                std::string lower_name = tool_name;
                std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(),
                               [](const unsigned char c) { return std::tolower(c); });

                const auto it = TOOL_MAP.find(lower_name);
                if (it == TOOL_MAP.end()) {
                    throw std::invalid_argument("Unknown tool: " + tool_name);
                }

                lfs::core::events::tools::SetToolbarTool{.tool_mode = static_cast<int>(it->second)}.emit();
                markProjectSessionChapterCommitted("VIEW");
            },
            nb::arg("tool"), "Switch to a toolbar tool (none, selection, translate, rotate, scale, mirror, align, cropbox)");

        // Key enum (subset of commonly used keys)
        nb::enum_<PyKey>(m, "Key")
            .value("ESCAPE", PyKey::ESCAPE)
            .value("ENTER", PyKey::ENTER)
            .value("TAB", PyKey::TAB)
            .value("BACKSPACE", PyKey::BACKSPACE)
            .value("DELETE", PyKey::DELETE_KEY)
            .value("SPACE", PyKey::SPACE)
            .value("LEFT", PyKey::LEFT)
            .value("RIGHT", PyKey::RIGHT)
            .value("UP", PyKey::UP)
            .value("DOWN", PyKey::DOWN)
            .value("HOME", PyKey::HOME)
            .value("END", PyKey::END)
            .value("B", PyKey::B)
            .value("E", PyKey::E)
            .value("F", PyKey::F)
            .value("I", PyKey::I)
            .value("M", PyKey::M)
            .value("O", PyKey::O)
            .value("R", PyKey::R)
            .value("T", PyKey::T)
            .value("X", PyKey::X)
            .value("_1", PyKey::KEY_1)
            .value("MINUS", PyKey::MINUS)
            .value("EQUAL", PyKey::EQUAL)
            .value("F2", PyKey::F2);

        // Key input functions
        m.def(
            "is_key_pressed",
            [](const PyKey key, bool repeat) {
                (void)repeat;
                return is_key_pressed(key);
            },
            nb::arg("key"), nb::arg("repeat") = false,
            "Return the SDL-backed rising edge for the current UI frame. Must be "
            "queried on the UI thread; returns False before frame initialization. "
            "The repeat argument is retained only for call compatibility; key "
            "repeat is not emitted.");

        m.def(
            "is_key_down",
            [](const PyKey key) { return is_key_down(key); },
            nb::arg("key"), "Return the current SDL keyboard level for the key.");

        m.def(
            "is_ctrl_down",
            []() { return (SDL_GetModState() & SDL_KMOD_CTRL) != 0; },
            "Check if Ctrl is currently held");

        m.def(
            "is_shift_down",
            []() { return (SDL_GetModState() & SDL_KMOD_SHIFT) != 0; },
            "Check if Shift is currently held");

        m.def(
            "is_mouse_button_down",
            [](const int button) {
                constexpr std::array<int, 3> sdl_buttons{SDL_BUTTON_LEFT, SDL_BUTTON_RIGHT, SDL_BUTTON_MIDDLE};
                if (button < 0 || button >= static_cast<int>(sdl_buttons.size()))
                    throw nb::value_error("button must be 0 (left), 1 (right) or 2 (middle)");
                return (SDL_GetMouseState(nullptr, nullptr) & SDL_BUTTON_MASK(sdl_buttons[button])) != 0;
            },
            nb::arg("button") = 0, "Check if a mouse button is held: 0 left, 1 right, 2 middle");

        m.def(
            "begin_value_drag",
            []() {
                auto* const controller = vis::InputController::instance();
                return controller && controller->beginValueDrag();
            },
            "Hide and lock the pointer for a value drag from a UI event handler. Motion keeps "
            "accumulating past the window edge; returns False when the pointer cannot be locked.");

        m.def(
            "take_value_drag_delta",
            []() {
                auto* const controller = vis::InputController::instance();
                return controller ? controller->takeValueDragDelta() : 0.0f;
            },
            "Horizontal pointer motion in window points since the previous call during a value drag.");

        m.def(
            "value_drag_state",
            []() -> std::string {
                const auto* const controller = vis::InputController::instance();
                if (controller && controller->isValueDragActive())
                    return "active";
                return controller && controller->isValueDragCancelled() ? "cancelled" : "idle";
            },
            "'active' while the value drag holds the pointer, 'cancelled' after Escape, the right "
            "button or focus loss ended it, otherwise 'idle'.");

        m.def(
            "request_viewport_overlay_sync",
            []() {
                if (auto* const gui = lfs::python::get_gui_manager())
                    gui->requestViewportOverlaySync();
            },
            "Run the viewport overlay's document sync on the next frame. It does not wake the "
            "frame loop; pair it with request_redraw when no input will arrive.");

        m.def(
            "end_value_drag",
            []() {
                if (auto* const controller = vis::InputController::instance())
                    controller->endValueDrag();
            },
            "Release the value drag pointer lock and return the pointer to where the drag started.");
    }

    static void register_ui_localization_and_view_tools(nb::module_& m) {
        // Localization
        m.def(
            "tr",
            [](const std::string& key) { return lfs::event::LocalizationManager::getInstance().get(key); },
            nb::arg("key"), "Get localized string by key");

        m.def(
            "loc_set",
            [](const std::string& key, const std::string& value) {
                lfs::event::LocalizationManager::getInstance().setOverride(key, value);
            },
            nb::arg("key"), nb::arg("value"), "Override a localization string at runtime");

        m.def(
            "loc_clear",
            [](const std::string& key) {
                lfs::event::LocalizationManager::getInstance().clearOverride(key);
            },
            nb::arg("key"), "Clear a localization override");

        m.def(
            "loc_clear_all", []() {
                lfs::event::LocalizationManager::getInstance().clearAllOverrides();
            },
            "Clear all localization overrides");

        m.def(
            "_loc_register_catalog",
            [](const std::string& owner_id,
               const std::string& language_code,
               const nb::dict& translations) {
                lfs::event::LocalizationManager::TranslationMap entries;
                entries.reserve(translations.size());
                for (const auto& item : translations) {
                    if (!nb::isinstance<nb::str>(item.first) ||
                        !nb::isinstance<nb::str>(item.second))
                        throw nb::type_error("translations must be a dict[str, str]");
                    entries.emplace(nb::cast<std::string>(item.first),
                                    nb::cast<std::string>(item.second));
                }

                std::string error;
                const auto token =
                    lfs::event::LocalizationManager::getInstance().registerPluginCatalog(
                        owner_id, language_code, entries, &error);
                if (token == 0)
                    throw nb::value_error(error.c_str());

                lfs::vis::publish_language_generation();
                return token;
            },
            nb::arg("owner_id"), nb::arg("language_code"), nb::arg("translations"),
            "Register one validated, owner-scoped plugin localization catalog");

        m.def(
            "_loc_unregister_catalog",
            [](const std::uint64_t token) {
                const bool removed =
                    lfs::event::LocalizationManager::getInstance().unregisterPluginCatalog(token);
                if (removed)
                    lfs::vis::publish_language_generation();
                return removed;
            },
            nb::arg("token"), "Unregister one plugin localization catalog by ownership token");

        m.def(
            "register_popup_draw_callback",
            [](nb::object callback) {
                warnLegacyPopupDrawCallbackOnce();
                auto& hooks = PyUIHookRegistry::instance();
                if (g_popup_draw_callback && !g_popup_draw_callback.is_none()) {
                    hooks.remove_hook(LEGACY_POPUP_PANEL_STR,
                                      LEGACY_POPUP_SECTION_STR,
                                      g_popup_draw_callback);
                }
                g_popup_draw_callback = callback;
                if (g_popup_draw_callback && !g_popup_draw_callback.is_none()) {
                    hooks.add_hook(LEGACY_POPUP_PANEL_STR,
                                   LEGACY_POPUP_SECTION_STR,
                                   g_popup_draw_callback,
                                   PyHookPosition::Append);
                }
            },
            nb::arg("callback"), "Register a legacy immediate-mode callback for drawing popup content");

        m.def(
            "unregister_popup_draw_callback",
            [](nb::object callback) {
                PyUIHookRegistry::instance().remove_hook(LEGACY_POPUP_PANEL_STR,
                                                         LEGACY_POPUP_SECTION_STR,
                                                         callback);
                if (g_popup_draw_callback.is_valid() && g_popup_draw_callback.is(callback)) {
                    g_popup_draw_callback = nb::none();
                }
            },
            nb::arg("callback"), "Unregister a legacy popup draw callback");

        m.def(
            "on_show_new_project_dialog",
            [](nb::object callback) {
                g_show_new_project_callback = callback;
                lfs::core::events::cmd::ShowNewProjectDialog::when([](const auto& e) {
                    if (g_show_new_project_callback && !g_show_new_project_callback.is_none()) {
                        nb::gil_scoped_acquire guard;
                        try {
                            g_show_new_project_callback(lfs::core::path_to_utf8(e.source_path));
                        } catch (const std::exception& ex) {
                            LOG_ERROR("ShowNewProjectDialog callback error: {}", ex.what());
                        }
                    }
                });
            },
            nb::arg("callback"),
            "Register callback for ShowNewProjectDialog event");

        m.def(
            "on_show_resume_checkpoint_popup",
            [](nb::object callback) {
                g_show_resume_popup_callback = callback;
                lfs::core::events::cmd::ShowResumeCheckpointPopup::when([](const auto& e) {
                    if (g_show_resume_popup_callback && !g_show_resume_popup_callback.is_none()) {
                        nb::gil_scoped_acquire guard;
                        try {
                            g_show_resume_popup_callback(lfs::core::path_to_utf8(e.checkpoint_path));
                        } catch (const std::exception& ex) {
                            LOG_ERROR("ShowResumeCheckpointPopup callback error: {}", ex.what());
                        }
                    }
                });
            },
            nb::arg("callback"),
            "Register callback for ShowResumeCheckpointPopup event");

        m.def(
            "on_request_exit",
            [](nb::object callback) {
                g_request_exit_callback = callback;
                if (g_request_exit_handler_id != 0) {
                    lfs::event::EventBridge::instance()
                        .unsubscribe(
                            typeid(lfs::core::events::cmd::
                                       ShowExitConfirmation),
                            g_request_exit_handler_id);
                    g_request_exit_handler_id = 0;
                }
                g_request_exit_handler_id =
                    lfs::core::events::cmd::
                        ShowExitConfirmation::when(
                            [](const auto& event) {
                                if (g_request_exit_callback &&
                                    !g_request_exit_callback
                                         .is_none()) {
                                    nb::gil_scoped_acquire
                                        guard;
                                    try {
                                        g_request_exit_callback(
                                            event
                                                .training_in_progress);
                                    } catch (
                                        const std::
                                            exception&
                                                ex) {
                                        LOG_ERROR(
                                            "RequestExit callback error: {}",
                                            ex.what());
                                    }
                                }
                            });
            },
            nb::arg("callback"),
            "Register callback for the close-decision prompt "
            "(receives training_in_progress: bool)");

        m.def(
            "on_project_switch_confirmation",
            [](nb::object callback) {
                g_project_switch_confirmation_callback =
                    callback;
                lfs::core::events::cmd::
                    ShowProjectSwitchConfirmation::
                        when([](const auto& event) {
                            if (g_project_switch_confirmation_callback &&
                                !g_project_switch_confirmation_callback
                                     .is_none()) {
                                nb::gil_scoped_acquire
                                    guard;
                                try {
                                    g_project_switch_confirmation_callback(
                                        event.new_project,
                                        lfs::core::
                                            path_to_utf8(
                                                event.path),
                                        event.keep_asset_manager_open,
                                        lfs::core::path_to_utf8(event.create_path),
                                        event.allow_existing_destination_replacement,
                                        event.stop_training);
                                } catch (
                                    const std::
                                        exception& error) {
                                    LOG_ERROR(
                                        "Project switch confirmation callback error: {}",
                                        error.what());
                                }
                            }
                        });
            },
            nb::arg("callback"),
            "Register callback for a dirty project-switch decision");

        m.def(
            "on_show_load_file_confirmation",
            [](nb::object callback) { register_load_file_confirmation(std::move(callback), false); },
            nb::arg("callback"),
            "Register callback for a load-file wipe confirmation "
            "(receives paths: list[str], is_dataset: bool, replace: bool)");

        m.def(
            "on_show_load_file_confirmation_with_batch",
            [](nb::object callback) { register_load_file_confirmation(std::move(callback), true); },
            nb::arg("callback"),
            "Register a load-file confirmation callback with batch provenance "
            "(receives paths: list[str], is_dataset: bool, replace: bool, user_batch: bool). "
            "Replaces the callback registered through either load-file confirmation API.");

        m.def(
            "on_stop_training_confirmation",
            [](nb::object callback) {
                g_stop_training_confirmation_callback =
                    callback;
                lfs::core::events::cmd::
                    ShowStopTrainingConfirmation::
                        when([](const auto& event) {
                            if (g_stop_training_confirmation_callback &&
                                !g_stop_training_confirmation_callback
                                     .is_none()) {
                                nb::gil_scoped_acquire
                                    guard;
                                try {
                                    g_stop_training_confirmation_callback(
                                        event.new_project,
                                        lfs::core::
                                            path_to_utf8(
                                                event.path),
                                        event.discard_changes,
                                        event.keep_asset_manager_open,
                                        lfs::core::path_to_utf8(event.create_path),
                                        event.allow_existing_destination_replacement);
                                } catch (
                                    const std::
                                        exception& error) {
                                    LOG_ERROR(
                                        "Stop-training confirmation callback error: {}",
                                        error.what());
                                }
                            }
                        });
            },
            nb::arg("callback"),
            "Register callback for a stop-training project-switch decision");

        m.def(
            "on_open_camera_preview",
            [](nb::object callback) {
                g_open_camera_preview_callback = callback;
                g_open_camera_preview_accepts_view_index = false;
                if (g_open_camera_preview_handler_id != 0) {
                    lfs::event::EventBridge::instance().unsubscribe(typeid(core::events::cmd::OpenCameraPreview), g_open_camera_preview_handler_id);
                    g_open_camera_preview_handler_id = 0;
                }
                if (!callback || callback.is_none())
                    return;
                try {
                    auto inspect = nb::module_::import_("inspect");
                    auto params = inspect.attr("signature")(callback).attr("parameters").attr("values")();
                    size_t positional_capacity = 0;
                    for (auto param : params) {
                        const int kind = nb::cast<int>(param.attr("kind"));
                        if (kind == 2) {
                            positional_capacity = 2;
                            break;
                        }
                        if (kind == 0 || kind == 1) {
                            ++positional_capacity;
                        }
                    }
                    g_open_camera_preview_accepts_view_index = positional_capacity >= 2;
                } catch (const std::exception& ex) {
                    LOG_DEBUG("OpenCameraPreview callback signature inspection fallback: {}", ex.what());
                    g_open_camera_preview_accepts_view_index = false;
                }
                g_open_camera_preview_handler_id = lfs::core::events::cmd::OpenCameraPreview::when([](const auto& e) {
                    const auto open = [cam_id = e.cam_id, view_index = e.view_index] {
                        if (!lfs::python::can_acquire_gil())
                            return;
                        nb::gil_scoped_acquire guard;
                        if (g_open_camera_preview_callback && !g_open_camera_preview_callback.is_none()) {
                            try {
                                if (g_open_camera_preview_accepts_view_index) {
                                    g_open_camera_preview_callback(cam_id, view_index);
                                } else {
                                    g_open_camera_preview_callback(cam_id);
                                }
                            } catch (const std::exception& ex) {
                                LOG_ERROR("OpenCameraPreview callback error: {}", ex.what());
                            }
                        }
                    };
                    if (lfs::python::on_graphics_thread()) {
                        open();
                    } else {
                        lfs::python::schedule_graphics_callback(open);
                        lfs::python::request_redraw();
                    }
                });
            },
            nb::arg("callback"),
            "Register callback for OpenCameraPreview event");

        m.def(
            "set_exit_popup_open",
            [](bool open) {
                if (auto* gui = get_gui_manager()) {
                    gui->noteExitPopupMirror(open);
                }
            },
            nb::arg("open"),
            "Set exit popup open state (for window close callback)");

        m.def(
            "get_active_tool", []() -> std::string {
                auto* editor = get_editor_context();
                if (!editor)
                    return "";

                const auto& op_id = editor->getActiveOperator();
                if (!op_id.empty())
                    return op_id;

                switch (editor->getActiveTool()) {
                case vis::ToolType::Selection: return "builtin.select";
                case vis::ToolType::Translate: return "builtin.translate";
                case vis::ToolType::Rotate: return "builtin.rotate";
                case vis::ToolType::Scale: return "builtin.scale";
                case vis::ToolType::Mirror: return "builtin.mirror";
                case vis::ToolType::Align: return "builtin.align";
                case vis::ToolType::ScaleDistance: return "builtin.scale_distance";
                default: return "";
                }
            },
            "Get the currently active tool id from C++ EditorContext");

        m.def(
            "consume_tool_restore_guard", []() -> bool {
                auto* editor = get_editor_context();
                return editor &&
                       editor->consumeToolRestoreGuard();
            },
            "Consume the one-shot native tool restore guard");

        m.def(
            "is_tool_available", [](const std::string& id) -> bool {
                static const std::unordered_map<std::string, vis::ToolType> tool_map = {
                    {"builtin.select", vis::ToolType::Selection},
                    {"builtin.translate", vis::ToolType::Translate},
                    {"builtin.rotate", vis::ToolType::Rotate},
                    {"builtin.scale", vis::ToolType::Scale},
                    {"builtin.mirror", vis::ToolType::Mirror},
                    {"builtin.align", vis::ToolType::Align},
                    {"builtin.scale_distance", vis::ToolType::ScaleDistance},
                };
                const auto it = tool_map.find(id);
                if (it == tool_map.end()) {
                    return false;
                }
                const auto* const editor = get_editor_context();
                return editor && editor->isToolAvailable(it->second);
            },
            nb::arg("id"), "Check whether a builtin tool is currently available");

        m.def(
            "set_active_tool", [](const std::string& id) {
                static const std::unordered_map<std::string, vis::ToolType> tool_map = {
                    {"builtin.select", vis::ToolType::Selection},
                    {"builtin.translate", vis::ToolType::Translate},
                    {"builtin.rotate", vis::ToolType::Rotate},
                    {"builtin.scale", vis::ToolType::Scale},
                    {"builtin.mirror", vis::ToolType::Mirror},
                    {"builtin.align", vis::ToolType::Align},
                    {"builtin.scale_distance", vis::ToolType::ScaleDistance},
                };
                auto it = tool_map.find(id);
                if (it != tool_map.end()) {
                    const auto tool = it->second;
                    invoke_on_viewer([tool] {
                        lfs::core::events::tools::SetToolbarTool{.tool_mode = static_cast<int>(tool)}.emit();
                        markProjectSessionChapterCommitted("VIEW");
                    });
                }
            },
            nb::arg("id"), "Set the active tool via C++ event");

        m.def(
            "activate_crop_tool", [](const std::string& role) -> bool {
                if (role != "roi" && role != "crop")
                    return false;
                return invoke_on_viewer([role] {
                    const std::string id = "builtin." + role;
                    auto& registry = vis::UnifiedToolRegistry::instance();
                    auto* gui = get_gui_manager();
                    if (!gui || !registry.poll(id) || !gui->gizmo().activateCropTool(id))
                        return false;
                    markProjectSessionChapterCommitted("VIEW");
                    return true;
                },
                                        false);
            },
            nb::arg("role"), "Activate the pre-training roi or crop tool and select its volume, creating a box when there is none");

        m.def(
            "set_active_operator",
            [](const std::string& id, const std::string& gizmo_type) {
                invoke_on_viewer([id, gizmo_type] {
                    if (auto* const editor = get_editor_context())
                        editor->setActiveOperator(id, gizmo_type);
                    vis::UnifiedToolRegistry::instance().setActiveTool(id);
                    markProjectSessionChapterCommitted("VIEW");
                });
            },
            nb::arg("id"), nb::arg("gizmo_type") = "", "Set active operator with optional gizmo type");

        m.def(
            "get_active_operator", []() -> std::string {
                auto* editor = get_editor_context();
                return editor ? editor->getActiveOperator() : "";
            },
            "Get the currently active operator id");

        m.def(
            "get_gizmo_type", []() -> std::string {
                auto* editor = get_editor_context();
                return editor ? editor->getGizmoType() : "";
            },
            "Get the gizmo type for the current operator");

        m.def(
            "clear_active_operator", []() {
                invoke_on_viewer([] {
                    if (auto* const editor = get_editor_context())
                        editor->clearActiveOperator();
                    vis::UnifiedToolRegistry::instance().clearActiveTool();
                });
            },
            "Clear the active operator");

        m.def(
            "has_active_operator", []() -> bool {
                const auto* editor = get_editor_context();
                return editor && editor->hasActiveOperator();
            },
            "Check if an operator is currently active");

        m.def(
            "can_edit_gaussian_selection", []() -> bool {
                const auto* editor = get_editor_context();
                return editor && editor->canSelectGaussians();
            },
            "Return true when Gaussian selection editing is available");

        m.def(
            "is_splat_editing_blocked", []() -> bool {
                const auto* editor = get_editor_context();
                return editor && editor->isSplatEditingBlocked();
            },
            "Return true while a visible streamed model blocks splat-level selection and edits");

        m.def(
            "is_node_streamed", [](const std::string& name) -> bool {
                const auto* sm = get_scene_manager();
                const auto* node = sm ? sm->getScene().getNode(name) : nullptr;
                return node && node->model_streamed;
            },
            nb::arg("name"), "Return true when the named node shows a streamed, read-only model");

        m.def(
            "has_gaussian_selection", []() -> bool {
                const auto* sm = get_scene_manager();
                return sm && sm->getScene().hasSelection();
            },
            "Return true when any Gaussians are selected");

        m.def(
            "has_gaussian_clipboard", []() -> bool {
                const auto* sm = get_scene_manager();
                return sm && sm->hasGaussianClipboard();
            },
            "Return true when copied Gaussians are available for paste");

        m.def(
            "copy_gaussian_selection", []() {
                auto* editor = get_editor_context();
                auto* sm = get_scene_manager();
                if (!editor || !editor->canSelectGaussians() || !sm || !sm->getScene().hasSelection()) {
                    return;
                }
                sm->copySelectedGaussians();
            },
            "Copy selected Gaussians to the internal Gaussian clipboard");

        m.def(
            "cut_gaussian_selection", []() {
                auto* editor = get_editor_context();
                auto* sm = get_scene_manager();
                if (!editor || !editor->canSelectGaussians() || !sm || !sm->getScene().hasSelection()) {
                    return;
                }
                sm->cutSelectedGaussians();
            },
            "Cut selected Gaussians to the internal Gaussian clipboard");

        m.def(
            "paste_gaussian_selection", []() {
                auto* editor = get_editor_context();
                auto* sm = get_scene_manager();
                if (!editor || !editor->canSelectGaussians() || !sm || !sm->hasGaussianClipboard()) {
                    return;
                }
                sm->pasteSelectionFromClipboard();
            },
            "Paste copied Gaussians from the internal Gaussian clipboard");

        m.def(
            "invert_gaussian_selection", []() {
                const auto* editor = get_editor_context();
                if (!editor || !editor->canSelectGaussians()) {
                    return;
                }
                lfs::core::events::cmd::InvertSelection{}.emit();
            },
            "Invert the current Gaussian selection");

        m.def(
            "select_all_gaussians", []() {
                const auto* editor = get_editor_context();
                if (!editor || !editor->canSelectGaussians()) {
                    return;
                }
                lfs::core::events::cmd::SelectAll{}.emit();
            },
            "Select all editable Gaussians");

        m.def(
            "deselect_all_gaussians", []() {
                const auto* editor = get_editor_context();
                auto* sm = get_scene_manager();
                if (!editor || !editor->canSelectGaussians() || !sm || !sm->getScene().hasSelection()) {
                    return;
                }
                lfs::core::events::cmd::DeselectAll{}.emit();
            },
            "Deselect all selected Gaussians");

        m.def(
            "set_gizmo_type", [](const std::string& type) {
                if (auto* editor = get_editor_context())
                    editor->setGizmoType(type);
                markProjectSessionChapterCommitted("VIEW");
            },
            nb::arg("type"), "Set gizmo type without blocking camera");

        m.def(
            "clear_gizmo", []() {
                if (auto* editor = get_editor_context())
                    editor->clearGizmo();
                markProjectSessionChapterCommitted("VIEW");
            },
            "Clear gizmo type");

        m.def(
            "get_active_submode",
            []() {
                return invoke_on_viewer(
                    [] { return std::string{vis::UnifiedToolRegistry::instance().getActiveSubmode()}; },
                    std::string{});
            },
            "Get active selection submode");

        m.def(
            "set_selection_mode",
            [](const std::string& mode, const bool mark_session_dirty = true) {
                static const std::unordered_map<std::string, int> MODE_MAP = {
                    {"centers", static_cast<int>(lfs::vis::SelectionSubMode::Centers)},
                    {"rectangle", static_cast<int>(lfs::vis::SelectionSubMode::Rectangle)},
                    {"polygon", static_cast<int>(lfs::vis::SelectionSubMode::Polygon)},
                    {"lasso", static_cast<int>(lfs::vis::SelectionSubMode::Lasso)},
                    {"rings", static_cast<int>(lfs::vis::SelectionSubMode::Rings)},
                    {"color", static_cast<int>(lfs::vis::SelectionSubMode::Color)},
                    {"box", static_cast<int>(lfs::vis::SelectionSubMode::Box)},
                    {"sphere", static_cast<int>(lfs::vis::SelectionSubMode::Sphere)}};
                const auto it = MODE_MAP.find(mode);
                const std::optional<int> selection_mode =
                    it == MODE_MAP.end() ? std::nullopt : std::optional{it->second};
                invoke_on_viewer([mode, selection_mode, mark_session_dirty] {
                    vis::UnifiedToolRegistry::instance().setActiveSubmode(mode);
                    if (selection_mode)
                        lfs::core::events::tools::SetSelectionSubMode{.selection_mode = *selection_mode}.emit();
                    if (mark_session_dirty)
                        markProjectSessionChapterCommitted("VIEW");
                });
            },
            nb::arg("mode"), nb::arg("mark_session_dirty") = true, "Set selection mode");

        m.def(
            "execute_mirror",
            [](const std::string& axis) {
                static const std::unordered_map<std::string, int> AXIS_MAP = {{"x", 0}, {"y", 1}, {"z", 2}};
                if (const auto it = AXIS_MAP.find(axis); it != AXIS_MAP.end()) {
                    lfs::core::events::tools::ExecuteMirror{.axis = it->second}.emit();
                }
            },
            nb::arg("axis"), "Execute mirror on axis (x, y, z)");
    }

    static void register_ui_scene_actions(nb::module_& m) {
        // Scene panel context menu actions
        m.def(
            "go_to_camera_view",
            [](int cam_uid, int view_index) {
                invoke_on_viewer([cam_uid, view_index] {
                    lfs::core::events::cmd::GoToCamView{.cam_id = cam_uid, .view_index = view_index}.emit();
                });
            },
            nb::arg("cam_uid"),
            nb::arg("view_index") = lfs::core::events::cmd::kDefaultCameraViewIndex,
            "Go to camera view by UID and optional split view index");

        m.def(
            "open_camera_preview",
            [](int cam_uid, int view_index) {
                lfs::core::events::cmd::OpenCameraPreview{.cam_id = cam_uid, .view_index = view_index}.emit();
            },
            nb::arg("cam_uid"),
            nb::arg("view_index") = lfs::core::events::cmd::kDefaultCameraViewIndex,
            "Open the image preview panel for a camera UID and optional split view index");

        m.def(
            "get_camera_view_label",
            [](int cam_uid, int view_index) -> std::string {
                if (view_index == lfs::core::events::cmd::kRawCameraViewIndex)
                    return "Raw";
                auto* sm = lfs::python::get_scene_manager();
                if (!sm || cam_uid < 0)
                    return {};
                const auto camera = sm->getScene().getCameraByUid(cam_uid);
                if (!camera)
                    return {};
                const auto* params_mgr = vis::services().paramsOrNull();
                const bool undistort_enabled = params_mgr && params_mgr->getActiveParams().undistort;
                if (!undistort_enabled && view_index < 0)
                    return {};
                const auto plan = lfs::core::plan_camera_views_default(*camera);
                if (plan.size() <= 1)
                    return {};
                const int resolved = view_index >= 0 ? view_index : 0;
                if (static_cast<size_t>(resolved) >= plan.size())
                    return {};
                return lfs::core::camera_view_display_label(plan[static_cast<size_t>(resolved)].suffix);
            },
            nb::arg("cam_uid"),
            nb::arg("view_index") = lfs::core::events::cmd::kDefaultCameraViewIndex,
            "Return the display label for a split camera view (empty if the camera does not split).");

        m.def(
            "get_camera_view_dimensions",
            [](int cam_uid, int view_index, bool undistort) -> std::pair<int, int> {
                if (view_index == lfs::core::events::cmd::kRawCameraViewIndex)
                    return {0, 0};
                auto* sm = lfs::python::get_scene_manager();
                if (!sm || cam_uid < 0)
                    return {0, 0};
                const auto camera = sm->getScene().getCameraByUid(cam_uid);
                if (!camera)
                    return {0, 0};
                if (view_index >= 0) {
                    const auto plan = lfs::core::plan_camera_views_default(*camera);
                    if (static_cast<size_t>(view_index) < plan.size()) {
                        const auto& params = plan[static_cast<size_t>(view_index)].params;
                        return {params.dst_width, params.dst_height};
                    }
                    return {0, 0};
                }
                if (undistort) {
                    const auto plan = lfs::core::plan_camera_views_default(*camera);
                    if (!plan.empty()) {
                        return {plan[0].params.dst_width, plan[0].params.dst_height};
                    }
                    if (camera->is_undistort_precomputed()) {
                        const auto& params = camera->undistort_params();
                        return {params.dst_width, params.dst_height};
                    }
                }
                return {0, 0};
            },
            nb::arg("cam_uid"),
            nb::arg("view_index") = lfs::core::events::cmd::kDefaultCameraViewIndex,
            nb::arg("undistort") = false,
            "Return the undistorted output (width, height) for a camera view, or (0, 0) if raw.");

        m.def(
            "get_gt_comparison_views",
            []() -> std::vector<std::pair<int, std::string>> {
                auto* rm = lfs::python::get_rendering_manager();
                auto* sm = lfs::python::get_scene_manager();
                const auto* params_mgr = vis::services().paramsOrNull();
                if (!rm || !sm || !params_mgr || !params_mgr->getActiveParams().undistort)
                    return {};
                const int cam_uid = rm->getCurrentCameraId();
                std::shared_ptr<const lfs::core::Camera> camera;
                if (cam_uid >= 0) {
                    camera = sm->getScene().getCameraByUid(cam_uid);
                } else {
                    const auto cameras = sm->getScene().getAllCamerasCached();
                    if (!cameras->empty())
                        camera = cameras->front();
                }
                if (!camera)
                    return {};
                const auto plan = lfs::core::plan_camera_views_default(*camera);
                if (plan.size() <= 1)
                    return {};
                std::vector<std::pair<int, std::string>> views;
                views.reserve(plan.size() + 1);
                for (size_t i = 0; i < plan.size(); ++i) {
                    views.emplace_back(static_cast<int>(i), lfs::core::camera_view_display_label(plan[i].suffix));
                }
                views.emplace_back(lfs::core::events::cmd::kRawCameraViewIndex, "Raw");
                return views;
            },
            "Get available split pinhole views (index, label) for the current GT comparison camera.");

        m.def(
            "get_gt_comparison_view_index",
            []() -> int {
                auto* rm = lfs::python::get_rendering_manager();
                if (!rm)
                    return lfs::core::events::cmd::kDefaultCameraViewIndex;
                const int idx = rm->getCurrentCameraViewIndex();
                if (idx != lfs::core::events::cmd::kDefaultCameraViewIndex)
                    return idx;
                auto* sm = lfs::python::get_scene_manager();
                const auto* params_mgr = vis::services().paramsOrNull();
                if (!sm || !params_mgr || !params_mgr->getActiveParams().undistort)
                    return idx;
                const int cam_uid = rm->getCurrentCameraId();
                std::shared_ptr<const lfs::core::Camera> camera;
                if (cam_uid >= 0) {
                    camera = sm->getScene().getCameraByUid(cam_uid);
                } else {
                    const auto cameras = sm->getScene().getAllCamerasCached();
                    if (!cameras->empty())
                        camera = cameras->front();
                }
                if (camera && lfs::core::count_camera_views(*camera) > 1)
                    return 0;
                return idx;
            },
            "Get the active split view index for GT comparison.");

        m.def(
            "set_gt_comparison_view_index",
            [](int view_index) {
                auto* rm = lfs::python::get_rendering_manager();
                auto* sm = lfs::python::get_scene_manager();
                if (!rm)
                    return;
                int cam_uid = rm->getCurrentCameraId();
                if (cam_uid < 0 && sm) {
                    const auto cameras = sm->getScene().getAllCamerasCached();
                    if (!cameras->empty() && cameras->front())
                        cam_uid = cameras->front()->uid();
                }
                if (cam_uid < 0)
                    return;
                lfs::core::events::cmd::GoToCamView{.cam_id = cam_uid, .view_index = view_index}.emit();
                markProjectSessionChapterCommitted("VIEW");
            },
            nb::arg("view_index"),
            "Switch the active split pinhole view in GT comparison.");

        m.def(
            "toggle_gt_comparison",
            []() {
                auto* const rendering = lfs::python::get_rendering_manager();
                if (!rendering || (!rendering->isGTComparisonActive() && !rendering->hasGTComparisonAvailable())) {
                    throw std::runtime_error("GT comparison requires a loaded dataset with source images");
                }
                invoke_on_viewer([] { lfs::core::events::cmd::ToggleGTComparison{}.emit(); });
            },
            "Toggle ground-truth comparison split view");

        m.def(
            "is_gt_comparison_active",
            []() {
                auto* rm = lfs::python::get_rendering_manager();
                return rm && rm->isGTComparisonActive();
            },
            "Returns true if ground-truth comparison split view is currently enabled.");

        m.def(
            "get_gt_comparison_mode",
            []() -> const char* {
                auto* rm = lfs::python::get_rendering_manager();
                if (!rm)
                    return "rgb";
                switch (rm->getGTComparisonMode()) {
                case vis::GTComparisonMode::Normal: return "normal";
                case vis::GTComparisonMode::Depth: return "depth";
                case vis::GTComparisonMode::Loss: return "loss";
                case vis::GTComparisonMode::RGB:
                default: return "rgb";
                }
            },
            "Get ground-truth comparison mode: rgb, normal, depth, or loss.");

        m.def(
            "set_gt_comparison_mode",
            [](const std::string& mode) {
                invoke_on_viewer([mode] {
                    auto* rm = lfs::python::get_rendering_manager();
                    if (!rm)
                        return;
                    auto settings = rm->getSettings();
                    if (mode == "rgb" || mode == "color" || mode == "image") {
                        settings.gt_comparison_mode = vis::GTComparisonMode::RGB;
                    } else if (mode == "normal" || mode == "normals") {
                        settings.gt_comparison_mode = vis::GTComparisonMode::Normal;
                    } else if (mode == "depth") {
                        settings.gt_comparison_mode = vis::GTComparisonMode::Depth;
                    } else if (mode == "loss") {
                        settings.gt_comparison_mode = vis::GTComparisonMode::Loss;
                    } else {
                        throw nb::value_error("GT comparison mode must be 'rgb', 'normal', 'depth', or 'loss'");
                    }
                    rm->updateSettings(settings, vis::DirtyFlag::ALL);
                });
            },
            nb::arg("mode"), "Set ground-truth comparison mode.");

        m.def(
            "get_gt_comparison_actual_size",
            []() {
                auto* rm = lfs::python::get_rendering_manager();
                return rm && rm->getSettings().gt_comparison_actual_size;
            },
            "Return whether GT comparison 1:1 pixel mode is requested.");

        m.def(
            "set_gt_comparison_actual_size",
            [](const bool enabled) {
                invoke_on_viewer([enabled] {
                    auto* rm = lfs::python::get_rendering_manager();
                    if (!rm)
                        return;
                    auto settings = rm->getSettings();
                    settings.gt_comparison_actual_size = enabled;
                    rm->updateSettings(settings, vis::DirtyFlag::SPLIT_VIEW);
                });
            },
            nb::arg("enabled"),
            "Enable or disable GT comparison 1:1 pixel mode.");

        m.def(
            "is_gt_comparison_actual_size_available",
            []() {
                return invoke_on_viewer(
                    []() {
                        auto* rm = lfs::python::get_rendering_manager();
                        return rm && rm->isGTComparisonActualSizeAvailable(
                                         lfs::python::get_scene_manager());
                    },
                    false);
            },
            "Return whether the selected GT camera supports RGB perspective 1:1 pixel mode, "
            "including usable saved undistortion calibration when distortion is present. "
            "Legacy projects may require dataset reimport and resave.");

        m.def(
            "is_gt_comparison_actual_size_active",
            []() {
                return invoke_on_viewer(
                    []() {
                        auto* rm = lfs::python::get_rendering_manager();
                        return rm && rm->isGTComparisonActualSizeActive();
                    },
                    false);
            },
            "Return whether the currently published viewport frame uses GT comparison "
            "1:1 pixel mode.");

        m.def(
            "get_gt_comparison_actual_size_error",
            []() {
                return invoke_on_viewer(
                    []() -> std::string {
                        auto* rm = lfs::python::get_rendering_manager();
                        return rm ? rm->getGTComparisonActualSizeError() : std::string{};
                    },
                    std::string{});
            },
            "Return the current GT 1:1 preparation error, retained during automatic recovery.");

        m.def(
            "retry_gt_comparison_actual_size",
            []() {
                invoke_on_viewer([] {
                    if (auto* rm = lfs::python::get_rendering_manager()) {
                        rm->retryGTComparisonActualSize();
                    }
                });
            },
            "Retry requested GT 1:1 preparation immediately, reusing any valid source or active load.");

        m.def(
            "cycle_gt_comparison_mode",
            []() -> const char* {
                return invoke_on_viewer(
                    []() -> const char* {
                        auto* rm = lfs::python::get_rendering_manager();
                        if (!rm)
                            return "rgb";
                        auto settings = rm->getSettings();
                        switch (settings.gt_comparison_mode) {
                        case vis::GTComparisonMode::RGB:
                            settings.gt_comparison_mode = vis::GTComparisonMode::Normal;
                            break;
                        case vis::GTComparisonMode::Normal:
                            settings.gt_comparison_mode = vis::GTComparisonMode::Depth;
                            break;
                        case vis::GTComparisonMode::Depth:
                            settings.gt_comparison_mode = vis::GTComparisonMode::Loss;
                            break;
                        case vis::GTComparisonMode::Loss:
                        default:
                            settings.gt_comparison_mode = vis::GTComparisonMode::RGB;
                            break;
                        }
                        rm->updateSettings(settings, vis::DirtyFlag::ALL);
                        switch (settings.gt_comparison_mode) {
                        case vis::GTComparisonMode::Normal: return "normal";
                        case vis::GTComparisonMode::Depth: return "depth";
                        case vis::GTComparisonMode::Loss: return "loss";
                        case vis::GTComparisonMode::RGB:
                        default: return "rgb";
                        }
                    },
                    "rgb");
            },
            "Cycle ground-truth comparison mode: rgb -> normal -> depth -> loss -> rgb.");

        m.def(
            "reveal_in_file_manager",
            [](const std::string& utf8_path) {
                return lfs::core::reveal_in_file_manager(lfs::core::utf8_to_path(utf8_path));
            },
            nb::arg("path"),
            "Reveal a file or directory in the OS file manager. Returns true on success.");

        m.def(
            "apply_cropbox",
            []() { lfs::core::events::cmd::ApplyCropBox{}.emit(); },
            "Apply the selected cropbox");

        m.def(
            "set_crop_tool_shape",
            [](const std::string& shape) {
                if (auto* const gui = lfs::python::get_gui_manager()) {
                    gui->gizmo().setCropToolShape(shape);
                }
                markProjectSessionChapterCommitted("VIEW");
            },
            nb::arg("shape"),
            "Set the active crop tool shape: box, ellipsoid, or polygon");

        m.def(
            "get_crop_tool_shape",
            []() -> std::string {
                if (auto* const gui = lfs::python::get_gui_manager()) {
                    return gui->gizmo().cropToolShape();
                }
                return "box";
            },
            "Get the active crop tool shape");

        m.def(
            "set_crop_tool_operation",
            [](const std::string& operation) {
                if (auto* const gui = lfs::python::get_gui_manager()) {
                    gui->gizmo().setCropToolOperation(operation);
                }
                markProjectSessionChapterCommitted("VIEW");
            },
            nb::arg("operation"),
            "Set the active crop or selection-volume gizmo operation: translate, rotate, or scale");

        m.def(
            "get_crop_tool_operation",
            []() -> std::string {
                if (auto* const gui = lfs::python::get_gui_manager()) {
                    return gui->gizmo().cropToolOperation();
                }
                return "translate";
            },
            "Get the active crop or selection-volume gizmo operation");

        m.def(
            "apply_crop_tool",
            []() {
                if (auto* const gui = lfs::python::get_gui_manager()) {
                    const auto shape = gui->gizmo().cropToolShape();
                    if (shape == "ellipsoid") {
                        lfs::core::events::cmd::ApplyEllipsoid{}.emit();
                    } else if (shape == "polygon") {
                        lfs::core::events::cmd::ApplyCropPolygon{}.emit();
                    } else {
                        lfs::core::events::cmd::ApplyCropBox{}.emit();
                    }
                }
            },
            "Apply the active crop tool primitive through the node-backed crop command path");

        m.def(
            "set_crop_polygon_outline", [](const std::string& uuid, const std::vector<std::array<float, 2>>& points) {
                const auto parsed = core::Uuid::from_string(uuid);
                if (!parsed)
                    return false;
                return invoke_on_viewer([uuid = *parsed, points] {
                    auto* manager = get_scene_manager();
                    const auto* node = manager ? manager->getScene().getNodeByUuid(uuid) : nullptr;
                    if (!node || !node->crop_polygon)
                        return false;
                    // Same availability as the crop tool: no edits while locked, tools are disabled or a
                    // modal runs, and the retained training ROI stays fixed while training is active.
                    auto& scene = manager->getScene();
                    const auto* editor = vis::services().editorOrNull();
                    const auto* trainer = vis::services().trainerOrNull();
                    if (scene.isNodeEffectivelyLocked(node->id) || (editor && editor->isToolsDisabled()) ||
                        vis::op::operators().hasModalOperator() ||
                        (vis::isTrainingRoi(scene, *node) && trainer && trainer->isTrainingActive()))
                        return false;
                    std::vector<glm::vec2> vertices;
                    vertices.reserve(points.size());
                    for (const auto& p : points)
                        vertices.emplace_back(p[0], p[1]);
                    return static_cast<bool>(vis::cap::setCropPolygonOutline(
                        *manager, get_rendering_manager(), node->id, std::move(vertices)));
                },
                                        false);
            },
            nb::arg("uuid"), nb::arg("vertices"), "Update a crop polygon outline in one undo step");

        m.def(
            "start_crop_polygon",
            []() {
                if (auto* const gui = lfs::python::get_gui_manager()) {
                    gui->gizmo().activateCropPolygonTool();
                }
            },
            "Edit the selected splat's or point cloud's crop polygon, or start drawing one on a camera-facing plane");

        nb::enum_<vis::op::ModelAlignmentDisplayMode>(m, "ModelAlignmentDisplayMode")
            .value("SEPARATE", vis::op::ModelAlignmentDisplayMode::Separate)
            .value("OVERLAY_LEFT", vis::op::ModelAlignmentDisplayMode::OverlayLeft)
            .value("OVERLAY_RIGHT", vis::op::ModelAlignmentDisplayMode::OverlayRight)
            .value("WIPE", vis::op::ModelAlignmentDisplayMode::Wipe);
        nb::class_<vis::op::ModelAlignmentState>(m, "ModelAlignmentState")
            .def_ro("active", &vis::op::ModelAlignmentState::active)
            .def_ro("preview", &vis::op::ModelAlignmentState::preview)
            .def_ro("can_apply", &vis::op::ModelAlignmentState::can_apply)
            .def_ro("linked", &vis::op::ModelAlignmentState::linked)
            .def_ro("display_mode", &vis::op::ModelAlignmentState::display_mode)
            .def_ro("can_swap_roles", &vis::op::ModelAlignmentState::can_swap_roles)
            .def_ro("has_pairs", &vis::op::ModelAlignmentState::has_pairs)
            .def_ro("can_delete_pair", &vis::op::ModelAlignmentState::can_delete_pair)
            .def_ro("can_undo", &vis::op::ModelAlignmentState::can_undo);
        m.def("get_model_alignment_state", [] {
            if (!vis::op::operators().isModal(vis::op::BuiltinOp::ModelAlignment)) return vis::op::ModelAlignmentState{};
            return invoke_on_viewer([] {
                const auto* alignment = vis::op::ModelAlignmentOperator::active();
                return alignment ? alignment->state() : vis::op::ModelAlignmentState{};
            }, vis::op::ModelAlignmentState{}); }, "Current model alignment controls with named fields");
        m.def("get_model_alignment_pairs", [] { return invoke_on_viewer([] {
                                                    std::vector<std::pair<size_t, bool>> pairs;
                                                    if (const auto* alignment = vis::op::ModelAlignmentOperator::active()) {
                                                        for (const auto& pair : alignment->pairs())
                                                            pairs.emplace_back(pair.slot + 1, pair.complete());
                                                    }
                                                    return pairs;
                                                },
                                                                        std::vector<std::pair<size_t, bool>>{}); }, "Get alignment pair numbers and whether both endpoints are placed");
        m.def("select_model_alignment_pair", [](size_t number) { invoke_on_viewer([number] {
                                                                     if (auto* alignment = vis::op::ModelAlignmentOperator::active(); alignment && number > 0)
                                                                         alignment->selectPair(number - 1);
                                                                 }); }, nb::arg("number"), "Select a numbered alignment pair");
        m.def("swap_model_alignment_roles", [] { invoke_on_viewer([] {
                                                     auto* alignment = vis::op::ModelAlignmentOperator::active();
                                                     const auto* scene = vis::services().sceneOrNull();
                                                     if (alignment && scene && alignment->state().can_swap_roles)
                                                         alignment->swapRoles(scene->getScene());
                                                 }); }, "Swap reference and moving model before picking points");
        m.def("set_model_alignment_display", [](vis::op::ModelAlignmentDisplayMode mode) { invoke_on_viewer([mode] {
                                                                                               if (auto* alignment = vis::op::ModelAlignmentOperator::active()) {
                                                                                                   alignment->setDisplayMode(mode);
                                                                                               }
                                                                                           }); }, nb::arg("mode"), "Choose separate views, an overlay in either panel, or a shared-camera wipe");
        m.def("set_model_alignment_camera_link", [](bool linked) { invoke_on_viewer([linked] {
                                                                       if (auto* alignment = vis::op::ModelAlignmentOperator::active(); alignment && alignment->state().linked != linked)
                                                                           alignment->toggleCameraLink();
                                                                   }); }, nb::arg("linked"), "Link or unlink navigation in the alignment preview");
        m.def("cancel_model_alignment", [] { invoke_on_viewer([] {
                                                 if (vis::op::operators().isModal(vis::op::BuiltinOp::ModelAlignment))
                                                     vis::op::operators().cancelModalOperator();
                                             }); }, "Cancel model alignment and restore the previous views");
        m.def("undo_model_alignment", [] { invoke_on_viewer([] {
                                               if (!vis::op::operators().isModal(vis::op::BuiltinOp::ModelAlignment))
                                                   return;
                                               vis::op::ModalEvent event{};
                                               event.type = vis::op::ModalEvent::Type::ACTION;
                                               event.data = vis::op::ActionEvent{vis::input::Action::UNDO, 0, {0, 0}};
                                               (void)vis::op::operators().dispatchModalEvent(event);
                                           }); }, "Undo the last point edit or exit alignment preview");
        m.def("delete_model_alignment_pair", [] { invoke_on_viewer([] {
                                                      if (auto* alignment = vis::op::ModelAlignmentOperator::active())
                                                          (void)dispatchPointPickUiAction(vis::op::BuiltinOp::ModelAlignment, alignment->pointState(),
                                                                                          vis::PointPickState::UiAction::DeleteSelected);
                                                  }); }, "Delete the selected matching point pair");

        m.def("apply_model_alignment", [] { return dispatchModelAlignmentUiAction(vis::PointPickState::UiAction::Apply) == vis::op::OperatorResult::FINISHED; }, "Apply the matching-point alignment and end the session");
        m.def("clear_model_alignment_points", [] { (void)dispatchModelAlignmentUiAction(vis::PointPickState::UiAction::Clear); }, "Clear matching points while keeping them available to Undo");
        m.def("toggle_model_alignment_preview", [] { (void)dispatchModelAlignmentUiAction(vis::PointPickState::UiAction::TogglePreview); }, "Switch between picking matching points and previewing model alignment");

        m.def(
            "can_apply_align",
            []() -> bool {
                const auto* scene = lfs::vis::services().sceneOrNull();
                return scene &&
                       lfs::vis::op::pointsAreNonDegenerate(lfs::vis::services().alignPointPick().getPickedPoints()) &&
                       lfs::vis::op::resolveAlignSnapTargetWorld(*scene).has_value();
            },
            "True when the align tool has 3 non-degenerate points ready to apply");

        m.def(
            "apply_align",
            []() -> bool {
                return dispatchPointPickUiAction(vis::op::BuiltinOp::AlignPickPoint,
                                                 vis::services().alignPointPick(), vis::PointPickState::UiAction::Apply)
                    .has_value();
            },
            "Request the running align modal to apply the current triangle");

        m.def(
            "clear_align_points",
            []() {
                (void)dispatchPointPickUiAction(vis::op::BuiltinOp::AlignPickPoint,
                                                vis::services().alignPointPick(), vis::PointPickState::UiAction::Clear);
            },
            "Request the running align modal to clear all picked points");

        m.def("get_align_preview", [] { return lfs::vis::services().getAlignPreviewEnabled(); }, "Whether the alignment result is being previewed");
        m.def("toggle_align_preview", [] { (void)dispatchPointPickUiAction(vis::op::BuiltinOp::AlignPickPoint,
                                                                           vis::services().alignPointPick(), vis::PointPickState::UiAction::TogglePreview); }, "Switch between the original scene and the alignment preview");

        m.def(
            "get_align_axis_snap",
            []() -> bool { return lfs::vis::services().getAlignAxisSnapEnabled(); },
            "Whether align plane-normal axis snap is enabled");

        m.def(
            "set_align_axis_snap",
            [](const bool enabled) {
                lfs::vis::services().setAlignAxisSnapEnabled(enabled);
                if (lfs::vis::services().getAlignPreviewEnabled()) {
                    lfs::vis::services().alignPointPick().requestUiAction(lfs::vis::PointPickState::UiAction::RefreshPreview);
                    lfs::vis::op::ModalEvent event{};
                    lfs::vis::op::operators().dispatchModalEvent(event);
                }
                if (auto* const rm = lfs::vis::services().renderingOrNull()) {
                    rm->markDirty(lfs::vis::DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
                }
            },
            nb::arg("enabled"),
            "Enable or disable align plane-normal axis snap (session lifetime)");

        m.def(
            "get_align_edge_to_axis",
            []() -> bool { return lfs::vis::services().getAlignEdgeToAxisEnabled(); },
            "Whether align edge-to-+X in-plane yaw is enabled");

        m.def(
            "set_align_edge_to_axis",
            [](const bool enabled) {
                lfs::vis::services().setAlignEdgeToAxisEnabled(enabled);
                if (lfs::vis::services().getAlignPreviewEnabled()) {
                    lfs::vis::services().alignPointPick().requestUiAction(lfs::vis::PointPickState::UiAction::RefreshPreview);
                    lfs::vis::op::ModalEvent event{};
                    lfs::vis::op::operators().dispatchModalEvent(event);
                }
                if (auto* const rm = lfs::vis::services().renderingOrNull()) {
                    rm->markDirty(lfs::vis::DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
                }
            },
            nb::arg("enabled"),
            "Enable or disable align edge-to-+X in-plane yaw (session lifetime)");

        auto can_apply_scale_distance_fn = []() -> bool {
            const auto& pts = lfs::vis::services().scaleDistancePointPick().getPickedPoints();
            if (pts.size() != 2)
                return false;
            const float dist = glm::length(pts[1] - pts[0]);
            return std::isfinite(dist) && dist > 1e-6f;
        };
        m.def("can_apply_scale_distance", can_apply_scale_distance_fn, "True when 2 valid points are picked for scale distance");

        auto get_scale_distance_measured_fn = []() -> float {
            const auto& pts = lfs::vis::services().scaleDistancePointPick().getPickedPoints();
            if (pts.size() != 2)
                return 0.0f;
            const float dist = glm::length(pts[1] - pts[0]);
            return std::isfinite(dist) ? dist : 0.0f;
        };
        m.def("get_scale_distance_measured", get_scale_distance_measured_fn, "Get measured distance between 2 picked points");

        auto apply_scale_distance_fn = [](const float target_distance) -> bool {
            return dispatchPointPickUiAction(vis::op::BuiltinOp::ScaleDistancePickPoint,
                                             vis::services().scaleDistancePointPick(), vis::PointPickState::UiAction::Apply,
                                             target_distance) == vis::op::OperatorResult::FINISHED;
        };
        m.def("apply_scale_distance", apply_scale_distance_fn, nb::arg("target_distance"), "Request scale distance modal to rescale scene");

        auto clear_scale_distance_fn = []() {
            (void)dispatchPointPickUiAction(vis::op::BuiltinOp::ScaleDistancePickPoint,
                                            vis::services().scaleDistancePointPick(), vis::PointPickState::UiAction::Clear);
        };
        m.def("clear_scale_distance", clear_scale_distance_fn, "Request scale distance modal to clear picked points");

        auto get_scale_distance_points_fn = []() -> std::vector<std::array<float, 3>> {
            const auto& pts = lfs::vis::services().scaleDistancePointPick().getPickedPoints();
            std::vector<std::array<float, 3>> out;
            out.reserve(pts.size());
            for (const auto& p : pts) {
                out.push_back({p.x, p.y, p.z});
            }
            return out;
        };
        m.def("get_scale_distance_points", get_scale_distance_points_fn, "Get picked points for scale distance tool");

        m.def(
            "fit_crop_tool",
            [](bool use_percentile) {
                if (auto* const gui = lfs::python::get_gui_manager()) {
                    const auto shape = gui->gizmo().cropToolShape();
                    if (shape == "polygon") {
                        gui->gizmo().fitSelectedCropPolygon(use_percentile);
                    } else if (shape == "ellipsoid") {
                        lfs::core::events::cmd::FitEllipsoidToScene{.use_percentile = use_percentile}.emit();
                    } else {
                        lfs::core::events::cmd::FitCropBoxToScene{.use_percentile = use_percentile}.emit();
                    }
                }
            },
            nb::arg("use_percentile") = false,
            "Fit the active crop tool primitive through the node-backed crop command path");

        m.def(
            "reset_crop_tool",
            []() {
                if (auto* const gui = lfs::python::get_gui_manager()) {
                    const auto shape = gui->gizmo().cropToolShape();
                    if (shape == "polygon") {
                        gui->gizmo().resetSelectedCropPolygon();
                    } else if (shape == "ellipsoid") {
                        lfs::core::events::cmd::ResetEllipsoid{}.emit();
                    } else {
                        lfs::core::events::cmd::ResetCropBox{}.emit();
                    }
                }
            },
            "Reset the active crop tool primitive through the node-backed crop command path");

        m.def(
            "delete_crop_tool_volume",
            []() {
                if (auto* const gui = lfs::python::get_gui_manager()) {
                    gui->gizmo().deleteActiveCropToolVolume();
                }
            },
            "Delete the active crop tool primitive and leave the crop tool");

        m.def(
            "toggle_crop_tool_inverse",
            []() {
                if (auto* const gui = lfs::python::get_gui_manager())
                    gui->gizmo().toggleSelectedCropInverse();
            },
            "Invert the selected crop polygon, crop box or ellipsoid, as the pie menu's Invert does");

        m.def(
            "get_crop_tool_inverse",
            []() -> std::optional<bool> {
                auto* const gui = lfs::python::get_gui_manager();
                return gui ? gui->gizmo().selectedCropInverse() : std::nullopt;
            },
            "Whether the crop volume Invert acts on is inverted, or None without one");

        m.def(
            "fit_cropbox_to_scene",
            [](bool use_percentile) { lfs::core::events::cmd::FitCropBoxToScene{.use_percentile = use_percentile}.emit(); },
            nb::arg("use_percentile") = false, "Fit cropbox to scene bounds");

        m.def(
            "reset_cropbox",
            []() { lfs::core::events::cmd::ResetCropBox{}.emit(); },
            "Reset the selected cropbox");

        m.def(
            "add_cropbox",
            [](const std::string& node_name) { lfs::core::events::cmd::AddCropBox{.node_name = node_name}.emit(); },
            nb::arg("node_name"), "Add a cropbox to the specified node");

        m.def(
            "add_ellipsoid",
            [](const std::string& node_name) { lfs::core::events::cmd::AddCropEllipsoid{.node_name = node_name}.emit(); },
            nb::arg("node_name"), "Add an ellipsoid to the specified node");

        m.def(
            "apply_ellipsoid",
            []() { lfs::core::events::cmd::ApplyEllipsoid{}.emit(); },
            "Apply the selected ellipsoid");

        m.def(
            "reset_ellipsoid",
            []() { lfs::core::events::cmd::ResetEllipsoid{}.emit(); },
            "Reset the selected ellipsoid");

        m.def(
            "fit_ellipsoid_to_scene",
            [](bool use_percentile) { lfs::core::events::cmd::FitEllipsoidToScene{.use_percentile = use_percentile}.emit(); },
            nb::arg("use_percentile") = false, "Fit ellipsoid to scene bounds");

        m.def(
            "duplicate_node",
            [](const std::string& name) { lfs::core::events::cmd::DuplicateNode{.name = name}.emit(); },
            nb::arg("name"), "Duplicate a node and its children");

        m.def(
            "merge_group",
            [](const std::string& name) { lfs::core::events::cmd::MergeGroup{.name = name}.emit(); },
            nb::arg("name"), "Merge group children into a single model");

        m.def(
            "save_node_to_disk",
            [](const std::string& node_name) {
                lfs::core::Scene* scene = get_application_scene();
                if (!scene)
                    scene = get_scene_for_python();
                if (!scene) {
                    LOG_WARN("save_node_to_disk: no scene available");
                    return;
                }

                const auto* node = scene->getNode(node_name);
                if (!node) {
                    LOG_WARN("save_node_to_disk: node not found: '{}'", node_name);
                    return;
                }
                if (const auto* manager = get_scene_manager(); manager && &manager->getScene() == scene &&
                                                               manager->isTemporalSplatExportBlocked(core::ExportFormat::PLY, std::span(&node_name, 1))) {
                    LOG_WARN("{}", LOC("scene.temporal_operation_unavailable"));
                    return;
                }

                std::string default_name = node_name;
                if (default_name.empty())
                    default_name = "scene_node";

                const auto path = lfs::vis::gui::SavePlyFileDialog(default_name);
                if (path.empty())
                    return;

                const lfs::io::PlySaveOptions options{
                    .output_path = path,
                    .binary = true,
                    .async = false,
                    .provenance = lfs::core::make_provenance_stamp()};

                lfs::io::Result<void> result = std::unexpected(
                    lfs::io::Error{lfs::io::ErrorCode::INTERNAL_ERROR, "uninitialized"});
                switch (node->type) {
                case lfs::core::NodeType::POINTCLOUD: {
                    if (!node->point_cloud || node->point_cloud->size() <= 0) {
                        LOG_WARN("save_node_to_disk: point cloud '{}' has no data", node_name);
                        return;
                    }
                    result = lfs::io::save_ply(*node->point_cloud, options);
                    break;
                }
                case lfs::core::NodeType::SPLAT: {
                    if (!node->model || node->model->size() <= 0) {
                        LOG_WARN("save_node_to_disk: splat '{}' has no data", node_name);
                        return;
                    }
                    const auto without_noise = lfs::core::without_noise_infill(*node->model);
                    result = lfs::io::save_ply(without_noise ? *without_noise : *node->model, options);
                    break;
                }
                default:
                    LOG_WARN("save_node_to_disk: unsupported node type for '{}': {}", node_name, static_cast<int>(node->type));
                    return;
                }

                if (!result) {
                    LOG_ERROR("Failed to save '{}' to {}: {}",
                              node_name,
                              lfs::core::path_to_utf8(path),
                              result.error().message);
                    lfs::core::events::state::ExportFailed{.error = result.error().message}.emit();
                } else {
                    LOG_INFO("Saved '{}' to {}", node_name, lfs::core::path_to_utf8(path));
                }
            },
            nb::arg("node_name"),
            "Save a SPLAT or POINTCLOUD node to disk as a PLY file. Opens a file dialog; does nothing if cancelled.");
    }

    static void register_ui_images_and_overlays(nb::module_& m) {
        // Image texture APIs for Python image preview
        m.def(
            "load_image_texture",
            [](const std::string& path) -> nb::tuple {
                try {
                    auto [data, w, h, channels] = lfs::core::load_image(lfs::core::utf8_to_path(path), -1, -1);
                    if (!data)
                        return nb::make_tuple(0, 0, 0);

                    auto [tex_id, width, height] = create_ui_texture_from_data(data, w, h, channels);
                    lfs::core::free_image(data);
                    return nb::make_tuple(tex_id, width, height);
                } catch (const std::exception& e) {
                    LOG_WARN("Failed to load image texture {}: {}", path, e.what());
                    return nb::make_tuple(0, 0, 0);
                }
            },
            nb::arg("path"), "Load image as UI texture, returns (texture_id, width, height)");

        m.def(
            "load_thumbnail",
            [](const std::string& path, int max_size) -> nb::tuple {
                try {
                    auto [data, w, h, channels] = lfs::core::load_image_thumbnail(lfs::core::utf8_to_path(path), max_size);
                    if (!data)
                        return nb::make_tuple(0, 0, 0);

                    auto [tex_id, width, height] = create_ui_texture_from_data(data, w, h, channels);
                    lfs::core::free_image(data);
                    return nb::make_tuple(tex_id, width, height);
                } catch (const std::exception& e) {
                    LOG_WARN("Failed to load thumbnail {}: {}", path, e.what());
                    return nb::make_tuple(0, 0, 0);
                }
            },
            nb::arg("path"), nb::arg("max_size"), "Load downscaled image as UI texture, returns (texture_id, width, height)");

        m.def(
            "release_texture",
            [](const uint64_t tex_id) {
                if (tex_id > 0)
                    lfs::python::delete_ui_texture(tex_id);
            },
            nb::arg("texture_id"), "Release a UI texture");

        m.def(
            "release_rml_texture",
            [](const std::string& source) {
                return Rml::ReleaseTexture(source);
            },
            nb::arg("source"),
            "Release a cached RmlUi texture by source URL");

        m.def("on_open_image_preview", [](nb::object callback, bool include_sequence) {
            g_open_image_preview_callback = callback;
            g_open_image_preview_with_sequence = include_sequence;
            if (g_open_image_preview_handler_id != 0) {
                lfs::event::EventBridge::instance().unsubscribe(typeid(core::events::cmd::OpenImagePreview), g_open_image_preview_handler_id);
                g_open_image_preview_handler_id = 0;
            }
            if (!callback || callback.is_none())
                return;
            g_open_image_preview_handler_id = core::events::cmd::OpenImagePreview::when([](const auto& event) {
                nb::gil_scoped_acquire guard;
                if (g_open_image_preview_callback && !g_open_image_preview_callback.is_none()) {
                    bool sequence_opened = false;
                    try {
                        std::vector<std::string> paths;
                        for (const auto& path : event.paths)
                            paths.push_back(core::path_to_utf8(path));
                        if (g_open_image_preview_with_sequence) {
                            nb::object sequence = nb::none();
                            if (!event.run.is_nil() && !event.frames.empty()) {
                                require_ui_texture_creation_thread();
                                auto* gui = get_gui_manager();
                                if (!gui || event.frames.size() != event.paths.size())
                                    throw std::runtime_error(LOC("image_preview.sam_sequence_invalid"));
                                for (size_t i = 0; i < event.frames.size(); ++i)
                                    if (event.frames[i].path.lexically_normal() != event.paths[i].lexically_normal())
                                        throw std::runtime_error(LOC("image_preview.sam_sequence_invalid"));
                                auto& masking = gui->asyncTasks().assistedMasking();
                                const bool new_sequence = masking.sequenceFrames(event.run, 0, 1).empty();
                                masking.beginSequence(event.run, event.frames, event.output, event.weights);
                                sequence_opened = new_sequence;
                                nb::dict data;
                                data["run"] = event.run.to_string();
                                data["video"] = core::path_to_utf8(event.video);
                                data["output"] = core::path_to_utf8(event.output);
                                nb::list frames;
                                for (const auto& frame : event.frames) {
                                    nb::dict item;
                                    item["time"] = frame.timestamp;
                                    item["source_frame"] = frame.source_frame;
                                    frames.append(std::move(item));
                                }
                                data["frames"] = std::move(frames);
                                sequence = std::move(data);
                            }
                            g_open_image_preview_callback(paths, core::path_to_utf8(event.weights), sequence);
                        } else {
                            g_open_image_preview_callback(paths, core::path_to_utf8(event.weights));
                        }
                    } catch (const std::exception& error) {
                        LOG_ERROR("OpenImagePreview callback error: {}", error.what());
                        if (auto* gui = get_gui_manager()) {
                            if (sequence_opened)
                                gui->asyncTasks().assistedMasking().endSequence(event.run);
                            gui->enqueueToast({.title = LOC("image_preview.sam_title"), .message = error.what(),
                                               .level = vis::gui::ErrorNoticeLevel::Error});
                        }
                    }
                }
            }); }, nb::arg("callback"), nb::arg("include_sequence") = false, "Register the preview callback for extracted images; optionally receive extraction-run metadata as a third argument.");

        m.def("sam_preview_submit", [](const std::string& path, const std::string& revision, int64_t mtime_ns, uint64_t size_bytes, std::vector<std::array<float, 3>> points, std::optional<std::array<float, 4>> box, uint64_t refine_request, int refine_candidate, const std::string& weights, int export_candidate, bool exclude, nb::object sequence, nb::object semantic) {
            require_ui_texture_creation_thread();
            auto* gui = get_gui_manager();
            if (!gui)
                throw std::runtime_error(LOC("runtime.video_gui_manager_unavailable"));
            vis::gui::AssistedMaskRequest input{.image = core::utf8_to_path(path), .weights = core::utf8_to_path(weights), .revision = revision,
                .mtime_ns = mtime_ns, .size_bytes = size_bytes, .points = std::move(points), .box = box,
                .refine_request = refine_request, .refine_candidate = refine_candidate, .export_candidate = export_candidate, .exclude = exclude};
            if (!sequence.is_none()) {
                const auto context = nb::cast<nb::dict>(sequence);
                const auto run = core::Uuid::from_string(nb::cast<std::string>(context["run"]));
                if (!run || run->is_nil())
                    throw std::invalid_argument(LOC("image_preview.sam_sequence_invalid"));
                input.run = *run;
                if (context.contains("inspect"))
                    input.review_frame = nb::cast<int>(context["inspect"]);
                if (context.contains("retain"))
                    input.retain_frame = nb::cast<bool>(context["retain"]);
                if (context.contains("publish"))
                    input.publish_approved = nb::cast<bool>(context["publish"]);
                if (context.contains("first")) {
                    const auto direction = nb::cast<std::string>(context["direction"]);
                    if (direction != "both" && direction != "forward" && direction != "reverse")
                        throw std::invalid_argument(LOC("image_preview.sam_sequence_invalid"));
                    input.tracking = vis::gui::AssistedMaskTracking{
                        .first = nb::cast<int>(context["first"]),
                        .last = nb::cast<int>(context["last"]),
                        .seed = nb::cast<int>(context["seed"]),
                        .direction = direction == "both" ? preprocessing::VideoMaskDirection::Both : direction == "forward" ? preprocessing::VideoMaskDirection::Forward
                                                                                                                            : preprocessing::VideoMaskDirection::Reverse,
                    };
                }
            }
            if (!semantic.is_none()) {
                const auto context = nb::cast<nb::dict>(semantic);
                if (!context.contains("descriptions"))
                    throw std::invalid_argument(LOC("image_preview.sam_semantic_invalid"));
                vis::gui::AssistedMaskSemantic selection;
                selection.prepare_weights = [](const std::function<bool()>& cancelled) {
                    return preprocessing::ensure_llmdet_weights(true, cancelled);
                };
                selection.prepare_weights_with_progress = [](const std::function<bool()>& cancelled,
                                                             const preprocessing::ModelPreparationCallback& progress) {
                    return preprocessing::ensure_llmdet_weights(true, cancelled, progress);
                };
                const auto rows = nb::cast<nb::list>(context["descriptions"]);
                if (rows.empty() || rows.size() > 16)
                    throw std::invalid_argument(LOC("image_preview.sam_semantic_invalid"));
                for (const auto row : rows) {
                    if (nb::len(row) > 256)
                        throw std::invalid_argument(LOC("image_preview.sam_semantic_invalid"));
                    selection.descriptions.push_back(nb::cast<std::vector<int>>(row));
                }
                if (context.contains("confidence"))
                    selection.confidence = nb::cast<float>(context["confidence"]);
                if (context.contains("frames")) {
                    const auto frames = nb::cast<nb::list>(context["frames"]);
                    if (frames.size() != 2)
                        throw std::invalid_argument(LOC("image_preview.sam_sequence_invalid"));
                    selection.frames = std::array{nb::cast<int>(frames[0]), nb::cast<int>(frames[1])};
                }
                input.semantic = std::move(selection);
            }
            return gui->asyncTasks().assistedMasking().submit(std::move(input)); }, nb::arg("path"), nb::arg("revision"), nb::arg("mtime_ns"), nb::arg("size_bytes"), nb::arg("points"), nb::arg("box") = nb::none(), nb::arg("refine_request") = 0, nb::arg("refine_candidate") = -1, nb::arg("weights") = "", nb::arg("export_candidate") = -1, nb::arg("exclude") = false, nb::arg("sequence") = nb::none(), nb::arg("semantic") = nb::none(), "UI thread: queue native SAM inference, bounded text/category detection, sequence tracking/inspection, or render a selected original-resolution mask. Semantic descriptions are BERT token ID lists; optional frames [first, last] searches an inclusive zero-based extraction interval without approving or saving proposals. The shared cache downloads the verified native LLMDet Tiny archive. Apply is a separate explicit action.");
        m.def("sam_preview_sequence_frames", [](const std::string& run, size_t first, size_t count) {
            require_ui_texture_creation_thread();
            nb::list result;
            auto* gui = get_gui_manager();
            const auto id = core::Uuid::from_string(run);
            if (gui && id) {
                for (const auto& frame : gui->asyncTasks().assistedMasking().sequenceFrames(*id, first, count)) {
                    nb::dict item;
                    item["revision"] = frame.revision;
                    item["score"] = frame.score;
                    item["reliable"] = frame.reliable;
                    item["approved"] = frame.approved;
                    item["mask_path"] = core::path_to_utf8(frame.mask_path);
                    item["keyframe"] = frame.keyframe;
                    item["matched_objects"] = frame.matched_objects;
                    item["semantic_limited"] = frame.semantic_limited;
                    result.append(std::move(item));
                }
            }
            return result; }, nb::arg("run"), nb::arg("first") = 0, nb::arg("count") = 64, "UI thread: read at most 256 current frame summaries from an extraction run.");
        m.def("sam_preview_approve_frames", [](const std::string& run, const std::vector<std::tuple<size_t, uint64_t, bool>>& updates) {
            require_ui_texture_creation_thread();
            auto* gui = get_gui_manager();
            const auto id = core::Uuid::from_string(run);
            if (!gui || !id)
                return false;
            std::vector<vis::gui::AssistedMaskApproval> approvals;
            approvals.reserve(updates.size());
            for (const auto& [index, revision, approved] : updates)
                approvals.push_back({index, revision, approved});
            return gui->asyncTasks().assistedMasking().approveFrames(*id, approvals); }, nb::arg("run"), nb::arg("updates"), "UI thread: atomically approve/revoke a group of (index, revision, approved) updates. Missing, duplicate or stale frames reject the whole group.");
        m.def("sam_preview_end_sequence", [](const std::string& run) {
            require_ui_texture_creation_thread();
            const auto id = core::Uuid::from_string(run);
            if (auto* gui = get_gui_manager(); gui && id)
                gui->asyncTasks().assistedMasking().endSequence(*id); }, nb::arg("run"), "UI thread: release an extraction review document; old run IDs cannot close a new document.");
        m.def("sam_preview_invalidate_frame", [](const std::string& run, size_t index) {
            require_ui_texture_creation_thread();
            const auto id = core::Uuid::from_string(run);
            if (auto* gui = get_gui_manager(); gui && id)
                gui->asyncTasks().assistedMasking().invalidateFrame(*id, index); }, nb::arg("run"), nb::arg("index"), "UI thread: revoke a changed frame's proposal/approval while idle. Reject active work and preserve saved masks.");
        m.def("sam_preview_poll", [] {
            require_ui_texture_creation_thread();
            nb::dict result;
            auto* gui = get_gui_manager();
            if (!gui)
                return result;
            const auto state = gui->asyncTasks().assistedMasking().poll();
            result["request"] = state.request;
            result["revision"] = state.revision;
            result["phase"] = state.phase;
            result["error"] = state.error;
            result["scores"] = state.scores;
            result["sequence_revision"] = state.sequence_revision;
            result["completed"] = state.completed;
            result["total"] = state.total;
            result["approved"] = state.approved;
            result["empty_approved"] = state.empty_approved;
            result["matched_objects"] = state.matched_objects;
            result["semantic_limited"] = state.semantic_limited;
            result["download_model"] = state.download_model;
            result["download_done"] = state.download_done;
            result["download_total"] = state.download_total;
            nb::list overlays;
            for (const auto& mask : state.overlays)
                overlays.append(nb::cast(PyTensor(mask)));
            result["overlays"] = overlays;
            return result; }, "UI thread: inspect the current disposable SAM proposal.");
        m.def("sam_preview_close", [] {
            require_ui_texture_creation_thread();
            if (auto* gui = get_gui_manager())
                gui->asyncTasks().assistedMasking().close(); }, "UI thread: cancel the SAM session and retire GPU resources asynchronously.");
        m.def("sam_preview_apply", [](const std::string& uuid, uint64_t request) {
            require_ui_texture_creation_thread();
            auto* viewer = get_visualizer();
            auto* gui = get_gui_manager();
            auto id = core::Uuid::from_string(uuid);
            if (!viewer || !gui || !id || id->is_nil())
                throw std::runtime_error(LOC("image_preview.sam_unavailable"));
            const auto state = gui->asyncTasks().assistedMasking().poll();
            if (!request || state.request != request || state.phase != "mask_ready")
                throw std::runtime_error(LOC("image_preview.sam_proposal_expired"));
            std::error_code ec;
            const auto stamp = core::native_fs::last_write_time(state.image, ec);
            if (ec || stamp != state.source_time)
                throw std::runtime_error(LOC("image_preview.sam_source_changed"));
            const auto size = core::native_fs::file_size(state.image, ec);
            if (ec || size != state.source_bytes)
                throw std::runtime_error(LOC("image_preview.sam_source_changed"));
            auto applied = viewer->applyCameraMask(*id, state.image, state.mask, state.width, state.height);
            if (!applied)
                throw std::runtime_error(std::string(LOC("image_preview.sam_apply_failed")) + ": " + std::string(applied.error().user_message()));
            gui->enqueueToast({.title = LOC("image_preview.sam_title"),
                               .message = LOC("image_preview.sam_applied"),
                               .level = vis::gui::ErrorNoticeLevel::Info}); }, nb::arg("camera_uuid"), nb::arg("request"), "UI thread: apply the rendered full-resolution proposal to its unchanged source camera, with shared undo and project persistence.");

        m.def("preview_texture_status", [](const std::string& source, PyRmlDocument* document) {
            lfs::python::require_ui_texture_creation_thread();
            const auto* gui = lfs::python::get_gui_manager();
            auto* context = document && document->raw_doc() ? document->raw_doc()->GetContext() : nullptr;
            using Status = lfs::vis::gui::PreviewTextureStatus;
            switch (gui ? gui->previewTextureStatus(source, context) : Status::Unknown) {
            case Status::Pending: return "pending";
            case Status::Ready: return "ready";
            case Status::Error: return "error";
            case Status::Unknown: return "unknown";
            }
            return "unknown"; }, nb::arg("source"), nb::arg("document") = nb::none(), "UI thread: return unknown, pending, ready or error for a revisioned preview URL in the given document, or the main context when omitted.");

        m.def(
            "get_image_info",
            [](const std::string& path) -> nb::tuple {
                int w, h, c;
                {
                    nb::gil_scoped_release release;
                    std::tie(w, h, c) = lfs::core::get_image_info(lfs::core::utf8_to_path(path));
                }
                return nb::make_tuple(w, h, c);
            },
            nb::arg("path"), "Get image dimensions without loading pixel data, returns (width, height, channels)");

        m.def(
            "sample_image_color",
            [](const std::string& path, int x, int y, int radius) -> nb::tuple {
                std::array<float, 3> color{};
                {
                    nb::gil_scoped_release release;
                    auto [pixels, w, h, channels] = lfs::core::load_image(lfs::core::utf8_to_path(path), -1, -1);
                    const auto free_pixels = [](unsigned char* p) { lfs::core::free_image(p); };
                    const std::unique_ptr<unsigned char, decltype(free_pixels)> data(pixels, free_pixels);
                    if (!pixels || channels < 1)
                        throw std::runtime_error("Unable to decode the image for color sampling");
                    if (x < 0 || y < 0 || x >= w || y >= h || radius < 0)
                        throw std::invalid_argument("Color sample is outside the image");
                    std::array<double, 3> sum{};
                    uint64_t count = 0;
                    // Widen before adding radius to avoid overflowing a caller-provided integer.
                    const int x0 = static_cast<int>(std::max<int64_t>(0, int64_t(x) - radius));
                    const int y0 = static_cast<int>(std::max<int64_t>(0, int64_t(y) - radius));
                    const int x1 = static_cast<int>(std::min<int64_t>(w - 1, int64_t(x) + radius));
                    const int y1 = static_cast<int>(std::min<int64_t>(h - 1, int64_t(y) + radius));
                    for (int py = y0; py <= y1; ++py) {
                        for (int px = x0; px <= x1; ++px) {
                            const auto* pixel = pixels + (static_cast<size_t>(py) * w + px) * channels;
                            for (int c = 0; c < 3; ++c)
                                sum[c] += pixel[channels >= 3 ? c : 0];
                            ++count;
                        }
                    }
                    for (int c = 0; c < 3; ++c)
                        color[c] = static_cast<float>(sum[c] / (double(count) * 255.0));
                }
                return nb::make_tuple(color[0], color[1], color[2]);
            },
            nb::arg("path"), nb::arg("x"), nb::arg("y"), nb::arg("radius") = 10,
            "Sample source pixels as (r, g, b) in 0..1. Releases the GIL during image IO.\n"
            "Raises RuntimeError on decode failure and ValueError on invalid coordinates or radius.\n"
            "Unlike earlier versions, failures raise instead of returning (0, 0, 0); plugins must handle errors.");

        m.def(
            "preload_image_async",
            [](const std::string& path) {
                std::lock_guard lock(g_preload_mutex);
                if (g_preload_cache.contains(path))
                    return;

                auto entry = std::make_unique<PreloadEntry>();
                entry->future = std::async(std::launch::async, [path_copy = path]() {
                    return lfs::core::load_image(lfs::core::utf8_to_path(path_copy), -1, -1);
                });
                g_preload_cache[path] = std::move(entry);
            },
            nb::arg("path"), "Start async preload of image data");

        m.def(
            "is_preload_ready",
            [](const std::string& path) -> bool {
                std::lock_guard lock(g_preload_mutex);
                auto it = g_preload_cache.find(path);
                if (it == g_preload_cache.end())
                    return false;
                if (it->second->ready)
                    return true;
                if (it->second->future.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                    it->second->ready = true;
                    return true;
                }
                return false;
            },
            nb::arg("path"), "Check if preloaded image is ready");

        m.def(
            "get_preloaded_texture",
            [](const std::string& path) -> nb::tuple {
                std::lock_guard lock(g_preload_mutex);
                auto it = g_preload_cache.find(path);
                if (it == g_preload_cache.end() || !it->second->ready)
                    return nb::make_tuple(0, 0, 0);

                auto [data, w, h, channels] = it->second->future.get();
                g_preload_cache.erase(it);

                if (!data)
                    return nb::make_tuple(0, 0, 0);

                auto [tex_id, width, height] = create_ui_texture_from_data(data, w, h, channels);
                lfs::core::free_image(data);
                return nb::make_tuple(tex_id, width, height);
            },
            nb::arg("path"), "Get preloaded image as UI texture, returns (texture_id, width, height)");

        m.def(
            "cancel_preload",
            [](const std::string& path) {
                std::lock_guard lock(g_preload_mutex);
                g_preload_cache.erase(path);
            },
            nb::arg("path"), "Cancel a pending preload");

        m.def(
            "clear_preload_cache",
            []() {
                std::lock_guard lock(g_preload_mutex);
                g_preload_cache.clear();
            },
            "Clear all pending preloads");

        m.def("is_sequencer_visible", &is_sequencer_visible, "Check if sequencer panel is visible");

        m.def(
            "section_header",
            [](const std::string&) {},
            nb::arg("text"), "Draw a section header with text and separator");

        m.def("set_sequencer_visible", &set_sequencer_visible, nb::arg("visible"),
              "Set sequencer panel visibility");

        m.def("show_sequencer_export", &show_sequencer_export,
              "Open the sequencer and its video export dialog; returns false when video export is unavailable");

        // Overlay state functions for Python overlay panels
        m.def("is_drag_hovering", &is_drag_hovering,
              "Check if files are being dragged over the window");
        m.def("is_startup_visible", &is_startup_visible,
              "Check if startup overlay is visible");

        m.def(
            "is_scene_empty",
            []() {
                auto* editor = get_editor_context();
                return editor ? editor->isEmpty() : true;
            },
            "Check if no scene is loaded");

        m.def(
            "get_export_state",
            []() {
                nb::dict state;
                auto export_state = get_export_state();
                state["active"] = export_state.active;
                state["progress"] = export_state.progress;
                state["stage"] = export_state.stage;
                state["outcome"] = export_state.outcome;
                state["format"] = export_state.format;
                state["path"] = export_state.path;
                state["error"] = export_state.error;
                state["warning"] = export_state.warning;
                state["commit_uuid"] = export_state.commit_uuid;
                return state;
            },
            "Get current export progress state");

        m.def("cancel_export", &cancel_export,
              "Cancel an ongoing export operation");

        m.def(
            "get_import_state",
            []() {
                nb::dict state;
                auto import_state = get_import_state();
                state["active"] = import_state.active;
                state["show_completion"] = import_state.show_completion;
                state["progress"] = import_state.progress;
                state["stage"] = import_state.stage;
                state["dataset_type"] = import_state.dataset_type;
                state["path"] = import_state.path;
                state["success"] = import_state.success;
                state["error"] = import_state.error;
                state["num_images"] = import_state.num_images;
                state["num_points"] = import_state.num_points;
                state["seconds_since_completion"] = import_state.seconds_since_completion;
                return state;
            },
            "Get current import progress state");

        m.def("dismiss_import", &dismiss_import,
              "Dismiss the import completion overlay");
        m.def("cancel_gallery_import", [] { return invoke_on_viewer([] {
                                                auto* gui = get_gui_manager();
                                                return gui && gui->asyncTasks().requestGalleryImportCancel();
                                            },
                                                                    false); }, "Request gallery import cancellation without waiting for its worker");

        m.def(
            "get_video_export_state",
            []() {
                nb::dict state;
                auto video_state = get_video_export_state();
                state["active"] = video_state.active;
                state["progress"] = video_state.progress;
                state["current_frame"] = video_state.current_frame;
                state["total_frames"] = video_state.total_frames;
                state["stage"] = video_state.stage;
                return state;
            },
            "Get current video export progress state");

        m.def("cancel_video_export", &cancel_video_export,
              "Cancel an ongoing video export operation");
    }

    static void register_ui_sequencer_and_panels(nb::module_& m) {
        // Sequencer UI state for Python access
        nb::class_<SequencerUIStateData>(m, "SequencerUIState")
            .def_rw("show_camera_path", &SequencerUIStateData::show_camera_path, "Whether camera path is displayed in viewport")
            .def_rw("snap_to_grid", &SequencerUIStateData::snap_to_grid, "Whether keyframe snapping is enabled")
            .def_rw("snap_interval", &SequencerUIStateData::snap_interval, "Snap grid interval in frames")
            .def_rw("playback_speed", &SequencerUIStateData::playback_speed, "Playback speed multiplier")
            .def_rw("follow_playback", &SequencerUIStateData::follow_playback, "Whether viewport follows playback position")
            .def_rw("show_pip_preview", &SequencerUIStateData::show_pip_preview, "Whether PiP preview window is shown")
            .def_rw("pip_preview_scale", &SequencerUIStateData::pip_preview_scale, "Picture-in-picture preview scale factor")
            .def_rw("show_film_strip", &SequencerUIStateData::show_film_strip, "Whether film strip thumbnails are shown above sequencer")
            .def_rw("sequence_fps", &SequencerUIStateData::sequence_fps, "Playback FPS for loaded PLY sequences")
            .def_rw("camera_width", &SequencerUIStateData::camera_width, "Sequence camera aspect width (1-8192)")
            .def_rw("camera_height", &SequencerUIStateData::camera_height, "Sequence camera aspect height (1-8192)")
            .def_ro("framerate", &SequencerUIStateData::framerate, "Video export FPS numerator")
            .def_ro("framerate_denominator", &SequencerUIStateData::framerate_denominator, "Video export FPS denominator")
            .def_ro("export_fit", &SequencerUIStateData::export_fit, "Video fitting: 0 fit, 1 crop, 2 stretch")
            .def_ro("selected_keyframe", &SequencerUIStateData::selected_keyframe);

        m.def(
            "get_sequencer_state",
            []() -> SequencerUIStateData* { return get_sequencer_ui_state(); },
            nb::rv_policy::reference,
            "Get sequencer UI state for modification");

        m.def(
            "get_reveal_clip",
            []() {
                const auto result = invoke_on_viewer(
                    []() -> std::string {
                        auto* gui = get_gui_manager();
                        if (!gui)
                            return "null";
                        const auto& clip = gui->sequencer().timeline().revealClip();
                        return clip ? clip->toJson().dump() : "null";
                    },
                    std::string("null"));
                return nb::module_::import_("json").attr("loads")(result);
            },
            "Read the live sequencer reveal clip, including shader_id for Custom, or None if absent");

        m.def(
            "set_reveal_clip",
            [](nb::dict value) {
                const auto serialized = nb::cast<std::string>(nb::module_::import_("json").attr("dumps")(value));
                return invoke_on_viewer(
                    [serialized]() -> bool {
                        auto* gui = get_gui_manager();
                        if (!gui)
                            return false;
                        try {
                            const auto data = nlohmann::json::parse(serialized);
                            if (!data.contains("effect"))
                                return false;
                            const auto clip = lfs::sequencer::RevealClip::fromJson(data);
                            if (!clip) {
                                LOG_WARN("set_reveal_clip rejected the clip: {}", clip.error().user_message());
                                return false;
                            }
                            const auto changed = gui->sequencer().setRevealClip(*clip);
                            if (!changed)
                                LOG_WARN("set_reveal_clip rejected the clip: {}", changed.error().user_message());
                            return bool(changed);
                        } catch (const std::exception& e) {
                            LOG_WARN("set_reveal_clip rejected the clip: {}", e.what());
                            return false;
                        }
                    },
                    false);
            },
            nb::arg("value"),
            "Set the live sequencer reveal clip; Custom (effect 12) requires shader_id; returns false for invalid "
            "input");

        m.def("remove_reveal_clip", []() { return invoke_on_viewer([]() -> bool {
                                               auto* gui = get_gui_manager();
                                               if (!gui)
                                                   return false;
                                               return bool(gui->sequencer().setRevealClip(std::nullopt));
                                           },
                                                                   false); }, "Remove the live sequencer reveal clip");

        m.def("has_keyframes", &has_keyframes,
              "Check if sequencer has any keyframes");

        m.def("get_camera_path", []() { return nb::module_::import_("json").attr("loads")(get_camera_path_data()); }, "Get the native camera path with clip duration, loop mode and playback speed");
        m.def("set_camera_path", [](nb::dict value) {
            const auto json = nb::cast<std::string>(nb::module_::import_("json").attr("dumps")(value, nb::arg("allow_nan") = false));
            return set_camera_path_data(json); }, nb::arg("value"), "Restore a native camera path including loop mode and playback speed");

        m.def("save_camera_path", &save_camera_path,
              nb::arg("path"),
              "Save camera path to JSON file");

        m.def("load_camera_path", &load_camera_path,
              nb::arg("path"),
              "Load camera path from JSON file");

        m.def("clear_keyframes", &clear_keyframes,
              "Clear all keyframes");

        m.def("set_playback_speed", &set_playback_speed,
              nb::arg("speed"),
              "Set sequencer playback speed");

        m.def(
            "get_video_reconstruction_selection",
            [] {
                using Selection = io::video::VideoReconstructionSelection;
                const auto selection = invoke_on_viewer(
                    []() -> std::optional<Selection> {
                        auto* const viewer = get_visualizer();
                        auto* const gui = get_gui_manager();
                        if (!viewer || !viewer->acceptsPostedWork() || !gui)
                            return std::nullopt;
                        return gui->getSequencerUIState().reconstruction;
                    },
                    std::optional<Selection>{});
                if (!selection)
                    throw std::runtime_error("Viewer is unavailable");
                nb::dict result;
                result["backend_id"] = selection->backend_id;
                result["preset_id"] = selection->preset_id;
                result["fallback"] = std::string(io::video::videoReconstructionFallbackId(selection->fallback));
                return result;
            },
            "Return the saved video reconstruction selection used by both export entry points.");

        m.def(
            "set_video_reconstruction_selection",
            [](const std::string& backend_id, const std::string& preset_id, const std::string& fallback) {
                const auto policy = io::video::videoReconstructionFallbackFromId(fallback);
                if (!policy)
                    throw nb::value_error("Video reconstruction fallback must be 'abort' or 'native'");
                const io::video::VideoReconstructionSelection selection{
                    .backend_id = backend_id,
                    .preset_id = preset_id,
                    .fallback = *policy};
                if (const auto valid = io::video::validateVideoReconstructionSelection(selection); !valid)
                    throw nb::value_error(valid.error().message.c_str());
                if (!set_video_reconstruction_selection(selection))
                    throw std::runtime_error("Viewer is unavailable");
            },
            nb::arg("backend_id"), nb::arg("preset_id"), nb::arg("fallback") = "abort",
            "Set the persisted video reconstruction selection. Validates metadata only, without loading a backend.");

        m.def(
            "reset_video_reconstruction_selection",
            [] {
                if (!set_video_reconstruction_selection({}))
                    throw std::runtime_error("Viewer is unavailable");
            },
            "Reset the saved video reconstruction selection to native/native with abort policy.");

        m.def(
            "export_video",
            [](int width, int height, int framerate, int crf, const std::string& path,
               bool include_provenance, const std::string& codec, int framerate_denominator, int camera_width,
               int camera_height, const std::string& framing) {
                if (!media::videoEncodeCodecFromId(codec))
                    throw nb::value_error("Video codec must be 'h264', 'hevc' or 'av1'");
                using namespace lfs::io::video;
                VideoExportOptions options;
                options.width = width;
                options.height = height;
                options.framerate = framerate;
                options.crf = crf;
                options.framerate_denominator = framerate_denominator;
                options.camera_width = camera_width;
                options.camera_height = camera_height;
                if (framing == "fit")
                    options.framing = VideoFrameFit::FIT;
                else if (framing == "crop" || framing == "fill")
                    options.framing = VideoFrameFit::CROP;
                else if (framing == "stretch")
                    options.framing = VideoFrameFit::STRETCH;
                else
                    throw nb::value_error("framing must be 'fit', 'crop' (or 'fill'), or 'stretch'");
                if (const auto result = validateVideoEncodingOptions(options); !result)
                    throw nb::value_error(result.error().c_str());
                const bool dispatched = invoke_on_viewer(
                    [width, height, framerate, crf, path, include_provenance, codec, options] {
                        auto* const viewer = get_visualizer();
                        auto* const gui = get_gui_manager();
                        if (!viewer || !viewer->acceptsPostedWork() || !gui)
                            return false;
                        auto request = gui->getSequencerUIState().videoExportRequest(
                            width, height, framerate, crf, path, include_provenance, codec);
                        request.framerate_denominator = options.framerate_denominator;
                        request.camera_width = options.camera_width;
                        request.camera_height = options.camera_height;
                        request.framing = static_cast<int>(options.framing);
                        request.emit();
                        return true;
                    },
                    false);
                if (!dispatched)
                    throw std::runtime_error("Viewer is unavailable");
            },
            nb::arg("width"), nb::arg("height"), nb::arg("framerate"), nb::arg("crf"),
            nb::arg("path") = std::string{},
            nb::arg("include_provenance") = true,
            nb::arg("codec") = "h264",
            nb::arg("framerate_denominator") = 1,
            nb::arg("camera_width") = 0,
            nb::arg("camera_height") = 0,
            nb::arg("framing") = "fit",
            "Export video with specified settings. Without a path a save dialog opens, "
            "which a script cannot answer; pass one to export directly. "
            "Uses the saved video reconstruction selection, as does the Sequencer button. "
            "codec selects 'h264' (default), 'hevc' or 'av1'; AV1 uses NVENC where available or the built-in libaom CPU fallback, without changing codec. "
            "include_provenance (default true) writes a full provenance stamp into the video comment; when false, a minimal build stamp is still embedded. "
            "FPS is framerate/framerate_denominator. Camera aspect defaults to the output size (0, 0); "
            "framing is 'fit', 'crop' (alias 'fill'), or 'stretch'.");

        m.def(
            "export_image_sequence",
            [](int width, int height, int framerate, const std::string& path,
               const std::string& format, const std::string& filename_pattern,
               int first_frame_number, bool overwrite, bool transparent, bool include_provenance, bool metadata_sidecars) {
                const auto parsed = media::parseOutputOption<media::FrameFileFormat>(format);
                if (!parsed)
                    throw nb::value_error("Image sequence format must be png, jpeg, exr, tiff16, jxl or avif");
                if (path.empty() || path.find('\0') != std::string::npos)
                    throw nb::value_error("Image sequence requires an explicit output directory without NUL");
                if (width <= 0 || height <= 0 || framerate < 1 || framerate > 1000 || first_frame_number < 0)
                    throw nb::value_error("Invalid image sequence dimensions, framerate or first frame number");
                if (transparent && (*parsed == media::FrameFileFormat::PNG || *parsed == media::FrameFileFormat::JPEG))
                    throw nb::value_error("Transparent sequences require exr, tiff16, jxl or avif");
                media::ImageSequenceOptions preflight;
                preflight.files.output_directory = core::utf8_to_path(path);
                preflight.files.format = *parsed;
                preflight.files.filename_pattern = filename_pattern;
                preflight.files.first_source_frame_number = first_frame_number;
                preflight.frame_count = 1;
                preflight.framerate = framerate;
                preflight.write_metadata_sidecars = metadata_sidecars;
                const bool bytes = *parsed == media::FrameFileFormat::PNG || *parsed == media::FrameFileFormat::JPEG;
                preflight.layout = {width, height, static_cast<size_t>(width) * (bytes ? 3 : (transparent ? 4 : 3) * sizeof(float)), bytes ? media::FramePixelFormat::RGB8 : transparent ? media::FramePixelFormat::RGBAFloat32
                                                                                                                                                                                         : media::FramePixelFormat::RGBFloat32,
                                    {bytes ? media::ColorTransfer::Srgb : media::ColorTransfer::Linear, media::ColorPrimaries::Bt709, transparent ? media::AlphaMode::Independent : media::AlphaMode::None}};
                if (const auto valid = media::validateImageSequenceOptions(preflight); !valid) {
                    if (valid.error().code() == ErrorCode::InvalidArgument || valid.error().code() == ErrorCode::Unsupported)
                        throw nb::value_error(std::string(valid.error().detail()).c_str());
                    throw Exception(valid.error());
                }
                const bool dispatched = invoke_on_viewer(
                    [=] {
                        auto* const viewer = get_visualizer();
                        auto* const gui = get_gui_manager();
                        if (!viewer || !viewer->acceptsPostedWork() || !gui)
                            return false;
                        auto request = gui->getSequencerUIState().videoExportRequest(width, height, framerate, 18, path, include_provenance);
                        request.image_sequence_format = std::string(media::outputOptionName(*parsed));
                        request.filename_pattern = filename_pattern;
                        request.first_frame_number = first_frame_number;
                        request.overwrite_images = overwrite;
                        request.transparent_images = transparent;
                        request.image_sequence_metadata_sidecars = metadata_sidecars;
                        request.emit();
                        return true;
                    },
                    false);
                if (!dispatched)
                    throw std::runtime_error("Viewer is unavailable");
            },
            nb::arg("width"), nb::arg("height"), nb::arg("framerate"), nb::arg("path"),
            nb::arg("format") = "png", nb::arg("filename_pattern") = "frame_%06d",
            nb::arg("first_frame_number") = 0, nb::arg("overwrite") = false,
            nb::arg("transparent") = false, nb::arg("include_provenance") = true,
            nb::arg("metadata_sidecars") = false,
            "Export timeline frames through the shared image sinks. PNG/JPEG use the existing SDR video render; "
            "EXR/TIFF16/JXL/AVIF use the Gaussian linear float capture before PPISP/environment post-processing. "
            "Linear capture rejects mesh/environment compositing and non-native reconstruction. "
            "Uses the saved reconstruction selection and existing export progress/cancellation job. "
            "Embedded full provenance selection applies to EXR/TIFF16; other formats retain their existing writer metadata. "
            "metadata_sidecars writes image-filename+.xmp with render geometry, exact output time and the selected provenance stamp. "
            "Completed images survive interruption; automatic resume and a new GUI selector are not provided.");

        m.def(
            "add_keyframe",
            []() { lfs::core::events::cmd::SequencerAddKeyframe{}.emit(); },
            "Add a keyframe at current camera position");

        m.def(
            "update_keyframe",
            []() { lfs::core::events::cmd::SequencerUpdateKeyframe{}.emit(); },
            "Update selected keyframe to current camera position");

        m.def(
            "play_pause",
            []() { lfs::core::events::cmd::SequencerPlayPause{}.emit(); },
            "Toggle sequencer playback");

        m.def(
            "go_to_keyframe",
            [](size_t index) { lfs::core::events::cmd::SequencerGoToKeyframe{.keyframe_index = index}.emit(); },
            nb::arg("index"),
            "Navigate viewport to keyframe camera pose");

        m.def(
            "select_keyframe",
            [](size_t index) { lfs::core::events::cmd::SequencerSelectKeyframe{.keyframe_index = index}.emit(); },
            nb::arg("index"),
            "Select keyframe in timeline");

        m.def(
            "delete_keyframe",
            [](size_t index) {
                lfs::core::events::cmd::SequencerDeleteKeyframe{.keyframe_index = index}.emit();
            },
            nb::arg("index"),
            "Delete a real keyframe by index, including the first; synthetic loop points cannot be deleted");

        m.def(
            "set_keyframe_easing",
            [](size_t index, int easing) {
                lfs::core::events::cmd::SequencerSetKeyframeEasing{.keyframe_index = index, .easing_type = easing}.emit();
            },
            nb::arg("index"), nb::arg("easing"),
            "Set easing type for keyframe (0=Linear, 1=EaseIn, 2=EaseOut, 3=EaseInOut)");

        // Section drawing wrappers - callable from Python panel draw()
        // These use callbacks to keep py_ui.cpp independent of visualizer internals
        m.def("draw_tools_section", &draw_tools_section,
              "Draw tools section (C++ implementation)");

        m.def("draw_console_button", &draw_console_button,
              "Draw system console button (C++ implementation)");

        m.def("toggle_system_console", &toggle_system_console,
              "Toggle system console visibility");

        m.def(
            "toggle_vram_hud", []() { lfs::core::events::ui::ToggleVramHud{}.emit(); },
            "Toggle the VRAM diagnostics HUD overlay");

        m.def(
            "is_perf_hud_visible",
            []() -> bool { return lfs::vis::app_store().perf_hud.get().visible; },
            "True when the performance HUD is currently shown");

        m.def(
            "is_windows_platform", []() -> bool {
#ifdef WIN32
                return true;
#else
                return false;
#endif
            },
            "Returns true on Windows");

        m.def(
            "register_file_associations", []() -> bool {
                return lfs::vis::gui::registerFileAssociations();
            },
            "Register LichtFeld Studio as a supported handler for .ply, .sog, .spz, .rad, .usd, .usda, .usdc, .usdz, .licht files (Windows only)");

        m.def(
            "open_file_association_settings", []() -> bool {
                return lfs::vis::gui::openFileAssociationSettings();
            },
            "Open the Windows Default Apps UI for LichtFeld Studio file associations (Windows only)");

        m.def(
            "unregister_file_associations", []() -> bool {
                return lfs::vis::gui::unregisterFileAssociations();
            },
            "Remove LichtFeld Studio file associations for .ply, .sog, .spz, .rad, .usd, .usda, .usdc, .usdz, .licht (Windows only)");

        m.def(
            "are_file_associations_registered", []() -> bool {
                return lfs::vis::gui::areFileAssociationsRegistered();
            },
            "Check if LichtFeld Studio is the default handler for .ply, .sog, .spz, .rad, .usd, .usda, .usdc, .usdz, .licht (Windows only)");

        m.def("get_pivot_mode", &get_pivot_mode, "Get pivot mode (0=Origin, 1=Bounds)");

        m.def("set_pivot_mode", &set_pivot_mode, nb::arg("mode"), "Set pivot mode (0=Origin, 1=Bounds)");

        m.def("get_transform_space", &get_transform_space, "Get transform space (0=Local, 1=World)");

        m.def("set_transform_space", &set_transform_space, nb::arg("space"), "Set transform space (0=Local, 1=World)");

        m.def("get_multi_transform_mode", &get_multi_transform_mode, "Get multi-transform mode (0=Group, 1=Individual)");

        m.def("set_multi_transform_mode", &set_multi_transform_mode, nb::arg("mode"), "Set multi-transform mode (0=Group, 1=Individual)");

        m.attr("MULTI_TRANSFORM_MODE_SELECTION") =
            static_cast<int>(lfs::vis::gui::MultiTransformMode::Selection);
        m.attr("MULTI_TRANSFORM_MODE_INDIVIDUAL") =
            static_cast<int>(lfs::vis::gui::MultiTransformMode::Individual);

        // Thumbnail system (for Getting Started window)
        m.def("request_thumbnail", &request_thumbnail, nb::arg("video_id"),
              "Request download of a YouTube thumbnail for the given video ID");
        m.def("process_thumbnails", &process_thumbnails,
              "Process pending thumbnail downloads (call every frame)");
        m.def("is_thumbnail_ready", &is_thumbnail_ready, nb::arg("video_id"),
              "Check if a thumbnail is ready to be displayed");
        m.def("get_thumbnail_texture", &get_thumbnail_texture, nb::arg("video_id"),
              "Get the UI texture ID for a downloaded thumbnail (0 if not ready)");

        // Icon loading for data-driven toolbar
        m.def(
            "load_icon", [](const std::string& name) -> uint64_t {
                return static_cast<uint64_t>(load_icon_texture(name));
            },
            nb::arg("name"), "Load icon by name (e.g., 'selection.png'), returns texture ID");

        // Scene panel icons (e.g., 'visible', 'hidden', 'splat', etc.)
        m.def(
            "load_scene_icon", [](const std::string& name) -> uint64_t {
                return static_cast<uint64_t>(load_scene_icon(name));
            },
            nb::arg("name"), "Load scene icon by name (e.g., 'visible', 'splat'), returns texture ID");

        m.def(
            "load_plugin_icon",
            [](const std::string& icon_name, const std::string& plugin_path,
               const std::string& plugin_name) -> uint64_t {
                return static_cast<uint64_t>(load_plugin_icon(icon_name, plugin_path, plugin_name));
            },
            nb::arg("icon_name"), nb::arg("plugin_path"), nb::arg("plugin_name"),
            "Load icon from plugin folder with fallback to assets");

        m.def("free_plugin_icons", &free_plugin_icons, nb::arg("plugin_name"),
              "Free all icons associated with a plugin");

        m.def("free_plugin_textures", &free_plugin_textures, nb::arg("plugin_name"),
              "Free all dynamic textures associated with a plugin");

        nb::class_<PyDynamicTexture>(m, "DynamicTexture")
            .def(nb::init<>())
            .def(
                "__init__", [](PyDynamicTexture* self, PyTensor& tensor, const std::string& plugin_name) {
                    new (self) PyDynamicTexture(plugin_name);
                    self->update(tensor);
                },
                nb::arg("tensor"), nb::arg("plugin_name") = "")
            .def("update", &PyDynamicTexture::update, nb::arg("tensor"))
            .def("destroy", &PyDynamicTexture::destroy)
            .def("rml_src", &PyDynamicTexture::rml_src_url, nb::arg("width") = 0, nb::arg("height") = 0, "RmlUI image source owned by this texture; release it before destroying the texture")
            .def_prop_ro("id", &PyDynamicTexture::texture_id)
            .def_prop_ro("width", &PyDynamicTexture::width)
            .def_prop_ro("height", &PyDynamicTexture::height)
            .def_prop_ro("valid", &PyDynamicTexture::valid)
            .def_prop_ro("rml_source", [](const PyDynamicTexture& texture) {
                return texture.rml_src_url(0, 0);
            })
            .def_prop_ro("uv1", &PyDynamicTexture::uv1);
    }

    static void register_ui_view_preferences(nb::module_& m) {
        // Scene panel state for Python scene panel
        m.def(
            "get_selected_camera_uid",
            []() -> int { return python::get_selected_camera_uid(); },
            "Get the UID of the currently selected camera, or -1 if no camera is selected");

        m.def(
            "get_invert_masks",
            []() -> bool { return python::get_invert_masks(); },
            "Get whether masks are inverted");

        // Theme control (for Python-driven View menu)
        m.def(
            "set_theme",
            [](std::string name) {
                invoke_on_viewer([name = std::move(name)]() {
                    if (vis::setThemeByName(name))
                        vis::saveThemePreferenceName(name);
                });
            },
            nb::arg("name"), "Set theme by stable theme id");

        m.def(
            "get_theme",
            []() -> std::string { return vis::currentThemeId(); },
            "Get current stable theme id");

        m.def(
            "set_theme_family",
            [](std::string family_id, std::string mode) {
                return invoke_on_viewer(
                    [family_id = std::move(family_id), mode = std::move(mode)]() {
                        return vis::setThemeFamilySelection(family_id, mode);
                    },
                    false);
            },
            nb::arg("family_id"),
            nb::arg("mode"),
            "Select a theme family using dark, light, or automatic system mode");

        m.def(
            "get_theme_family",
            []() -> std::string { return vis::currentThemeFamilyId(); },
            "Get the selected theme family id");

        m.def(
            "get_theme_mode",
            []() -> std::string { return vis::currentThemeSelectionMode(); },
            "Get the selected family mode: dark, light, or auto");

        m.def(
            "supports_system_theme",
            []() { return vis::supportsSystemThemePreference(); },
            "Return whether automatic OS light/dark detection is available in this session");

        m.def(
            "themes",
            []() {
                nb::list themes;
                vis::visitThemePresetInfos([&themes](const vis::ThemePresetInfo& info) {
                    nb::dict item;
                    item["id"] = info.id;
                    item["name"] = info.name;
                    item["label_key"] = info.label_key;
                    item["mode"] = info.mode;
                    item["family_id"] = info.family_id;
                    item["family_name"] = info.family_name;
                    item["variant_name"] = info.variant_name;
                    item["order"] = info.order;
                    themes.append(item);
                });
                return themes;
            },
            "Get available theme presets with stable ids and UI metadata");

        m.def("get_native_floating_windows", [] { return vis::UserPreferences::instance().nativeFloatingWindows(); }, "Whether floating panels use native windows on the next application start.");
        m.def("set_native_floating_windows", [](bool enabled) { vis::UserPreferences::instance().setNativeFloatingWindows(enabled); }, nb::arg("enabled"), "Save the experimental window mode. Requires an application restart.");
        m.def(
            "set_ui_scale",
            [](float scale) {
                vis::saveUiScalePreference(scale);
                core::events::internal::UiScaleChangeRequested{scale}.emit();
            },
            nb::arg("scale"), "Set UI scale (0.0 = auto from OS, or 1.0-4.0)");

        m.def(
            "get_ui_scale",
            []() -> float { return python::get_shared_dpi_scale(); },
            "Get current UI scale factor");

        m.def(
            "get_ui_scale_preference",
            []() -> float { return vis::loadUiScalePreference(); },
            "Get saved UI scale preference (0.0 = auto)");

        m.def(
            "set_zoom_speed_preference",
            [](const float speed, const bool persist) {
                vis::saveZoomSpeedPreference(speed, persist);
                const float zoom_speed = vis::loadZoomSpeedPreference();
                const float navigation_speed = vis::loadNavigationSpeedPreference();
                invoke_on_viewer([zoom_speed, navigation_speed, persist] {
                    if (auto* const controller = vis::InputController::instance())
                        controller->applyNavigationSpeedPreferences(zoom_speed, navigation_speed);
                    if (persist) {
                        markProjectSessionChapterCommitted("VIEW");
                    }
                });
            },
            nb::arg("speed"), nb::arg("persist") = true,
            "Set the default camera zoom speed (1-100)");

        m.def(
            "get_zoom_speed_preference",
            []() -> float { return vis::loadZoomSpeedPreference(); },
            "Get the default camera zoom speed");

        m.def(
            "set_zoom_to_cursor_preference",
            [](const bool enabled) { vis::saveZoomToCursorPreference(enabled); },
            nb::arg("enabled"),
            "Enable or disable cursor-centered 3D viewport zoom");

        m.def(
            "get_zoom_to_cursor_preference",
            []() -> bool { return vis::loadZoomToCursorPreference(); },
            "Get whether cursor-centered 3D viewport zoom is enabled");

        m.def(
            "set_navigation_speed_preference",
            [](const float speed, const bool persist) {
                vis::saveNavigationSpeedPreference(speed, persist);
                const float zoom_speed = vis::loadZoomSpeedPreference();
                const float navigation_speed = vis::loadNavigationSpeedPreference();
                invoke_on_viewer([zoom_speed, navigation_speed, persist] {
                    if (auto* const controller = vis::InputController::instance())
                        controller->applyNavigationSpeedPreferences(zoom_speed, navigation_speed);
                    if (persist) {
                        markProjectSessionChapterCommitted("VIEW");
                    }
                });
            },
            nb::arg("speed"), nb::arg("persist") = true,
            "Set the default WASD navigation speed (1-100)");

        m.def("get_camera_browse_repeat", [] { return vis::UserPreferences::instance().cameraBrowseRepeat(); }, "Get whether held camera shortcuts repeat through dataset images");
        m.def("set_camera_browse_repeat", [](bool enabled) { vis::UserPreferences::instance().setCameraBrowseRepeat(enabled); }, nb::arg("enabled"), "Enable held camera shortcuts through dataset images");
        m.def("get_camera_selection_operation", [] { return get_camera_selection_operation(); }, "Get the Scene Graph camera-selection dialog operation");
        m.def("get_camera_selection_group_id", [] { return get_camera_selection_group_id(); }, "Get the Scene Graph camera-selection dialog target group id");
        m.def("get_camera_browse_repeat_rate", [] { return vis::UserPreferences::instance().cameraBrowseRepeatRate(); }, "Get camera image repeat rate in images per second");
        m.def("set_camera_browse_repeat_rate", [](float rate, bool persist) { vis::UserPreferences::instance().setCameraBrowseRepeatRate(rate, persist); }, nb::arg("rate"), nb::arg("persist") = true, "Set camera image repeat rate (1-20 images per second)");

        m.def(
            "get_navigation_speed_preference",
            []() -> float { return vis::loadNavigationSpeedPreference(); },
            "Get the default WASD navigation speed");

        const auto gamepad_test_state = [](bool consume_presses) {
            const auto state = invoke_on_viewer([consume_presses] {
                if (get_visualizer())
                    if (auto* window = vis::services().windowOrNull())
                        return consume_presses ? window->gamepads().takeDiagnosticSnapshot() : window->gamepads().snapshot();
                return vis::input::GamepadSnapshot{};
            },
                                                vis::input::GamepadSnapshot{});
            nb::dict result;
            result["available"] = state.available;
            result["error"] = state.error;
            result["selected"] = state.selected;
            result["generation"] = state.sample.generation;
            nb::list devices;
            for (const auto& device : state.devices) {
                nb::dict entry;
                entry["id"] = device.id;
                entry["name"] = device.name;
                entry["mapped"] = device.mapped;
                entry["type"] = static_cast<int>(device.type);
                entry["error"] = device.error;
                devices.append(entry);
            }
            result["devices"] = devices;
            nb::list axes, has_axes, buttons, pressed;
            for (auto axis : state.sample.axes)
                axes.append(axis);
            for (auto present : state.sample.has_axis)
                has_axes.append(present);
            for (int i = 0; i < SDL_GAMEPAD_BUTTON_COUNT; ++i) {
                if (state.sample.buttons[i])
                    buttons.append(SDL_GetGamepadStringForButton(static_cast<SDL_GamepadButton>(i)));
                if (state.sample.pressed[i])
                    pressed.append(SDL_GetGamepadStringForButton(static_cast<SDL_GamepadButton>(i)));
            }
            result["axes"] = axes;
            result["has_axes"] = has_axes;
            result["buttons"] = buttons;
            result["pressed"] = pressed;
            nb::list raw_buttons, raw_pressed;
            for (int i = 0; i < SDL_GAMEPAD_BUTTON_COUNT; ++i) {
                raw_buttons.append(state.sample.buttons[i]);
                raw_pressed.append(state.sample.pressed[i]);
            }
            result["raw_buttons"] = raw_buttons;
            result["raw_pressed"] = raw_pressed;
            return result;
        };
        m.def("get_gamepad_test_state", [gamepad_test_state] { return gamepad_test_state(false); }, "Read connected controllers and the selected diagnostic sample; never consumes input or moves the camera.");
        m.def("take_gamepad_test_state", [gamepad_test_state] { return gamepad_test_state(true); }, "Read and consume diagnostic presses, independently of navigation commands.");

        m.def("set_gamepad_test_active", [](bool active) { invoke_on_viewer([active] {
                                                               if (auto* window = vis::services().windowOrNull())
                                                                   window->setGamepadDiagnosticsActive(active);
                                                           }); }, nb::arg("active"), "Acquire controller discovery while the gamepad preferences page is visible; release it on exit.");

        m.def("set_gamepad_test_device", [](uint32_t id) { return invoke_on_viewer([id] {
                                                               if (get_visualizer())
                                                                   if (auto* window = vis::services().windowOrNull())
                                                                       return window->gamepads().select(id);
                                                               return false;
                                                           },
                                                                                   false); }, nb::arg("device_id"), "Select a connected controller for input testing, or zero for none.");

        m.def("get_gamepad_navigation_state", [] {
            using State = std::tuple<bool, uint32_t, float, float, float, std::string, std::string, std::string, uint64_t, std::string>;
            const auto state = invoke_on_viewer([]() -> State {
                auto* controller = vis::InputController::instance();
                auto* window = vis::services().windowOrNull();
                if (!controller || !window)
                    return {false, 0, 0.15f, 1.5f, 1.0f, "disabled", "orbit", "", 0, ""};
                const auto& settings = controller->gamepadNavigationSettings();
                return {settings.enabled, window->gamepads().navigationSelected(),
                        settings.dead_zone, settings.look_speed, settings.move_speed,
                        controller->gamepadNavigationStatus(),
                        vis::InputController::cameraNavigationModeName(controller->cameraNavigationMode()), controller->gamepadConfigurationError(),
                        settings.revision, window->gamepads().navigationProfileKey()};
            }, State{false, 0, 0.15f, 1.5f, 1.0f, "disabled", "orbit", "", 0, ""});
            nb::dict result;
            result["enabled"] = std::get<0>(state);
            result["selected"] = std::get<1>(state);
            result["dead_zone"] = std::get<2>(state);
            result["look_speed"] = std::get<3>(state);
            result["move_speed"] = std::get<4>(state);
            result["status"] = std::get<5>(state);
            result["mode"] = std::get<6>(state);
            result["configuration_error"] = std::get<7>(state);
            result["profile_revision"] = std::get<8>(state);
            result["device_key"] = std::get<9>(state);
            return result; }, "Read saved gamepad preferences, current connection and navigation routing status.");

        m.def("set_gamepad_navigation", [](bool enabled, uint32_t device, float dead_zone, float look_speed, float move_speed) { return invoke_on_viewer([=] {
                                                                                                                                     if (auto* controller = vis::InputController::instance()) {
                                                                                                                                         auto settings = controller->gamepadNavigationSettings();
                                                                                                                                         settings.enabled = enabled;
                                                                                                                                         settings.dead_zone = dead_zone;
                                                                                                                                         settings.look_speed = look_speed;
                                                                                                                                         settings.move_speed = move_speed;
                                                                                                                                         return controller->configureGamepadNavigation(settings, device);
                                                                                                                                     }
                                                                                                                                     return false;
                                                                                                                                 },
                                                                                                                                                         false); }, nb::arg("enabled"), nb::arg("device_id"), nb::arg("dead_zone") = 0.15f, nb::arg("look_speed") = 1.5f, nb::arg("move_speed") = 1.0f, "Persist navigation enablement, tuning and assignments; connection IDs and viewport arming remain session-local.");

        m.def("get_gamepad_profiles_json", [] { return invoke_on_viewer([] { return vis::UserPreferences::instance().gamepadProfiles(); }, std::string("{}")); }, "Get the named controller layouts and optional model associations; independent of keymaps.");
        m.def("set_gamepad_profiles_json", [](const std::string& serialized, const std::string& expected) {
            if (serialized.size() > 4 * 1024 * 1024) throw nb::value_error("Gamepad profile library is too large");
            return invoke_on_viewer([serialized, expected] {
                if (auto* controller = vis::InputController::instance()) return controller->configureGamepadProfiles(serialized, false, expected);
                return false;
            }, false); }, nb::arg("serialized"), nb::arg("expected") = "", "Validate and atomically apply named profiles, preserving global enablement and connected-device selection.");
        m.def("reset_gamepad_profiles", [] { return invoke_on_viewer([] {
                                                 if (auto* controller = vis::InputController::instance()) {
                                                     // Migration shape also describes a fresh, unassociated personal profile.
                                                     const auto defaults = vis::UserPreferences::instance().gamepadProfiles();
                                                     auto library = nlohmann::json::parse(defaults);
                                                     library["active"] = "personal";
                                                     auto settings = vis::input::GamepadNavigationSettings{}.json();
                                                     settings.erase("enabled");
                                                     library["profiles"] = {{{"id", "personal"}, {"name", "Personal"}, {"settings", settings}}};
                                                     library["device_profiles"] = nlohmann::json::object();
                                                     return controller->configureGamepadProfiles(library.dump(), true);
                                                 }
                                                 return false;
                                             },
                                                                     false); }, "Reset all controller profiles and model associations and disable navigation. Does not affect keyboard profiles.");

        m.def("get_gamepad_profile_json", [] {
            return invoke_on_viewer([] {
                const auto* controller = vis::InputController::instance();
                return controller ? controller->gamepadNavigationSettings().json().dump() : vis::input::GamepadNavigationSettings{}.json().dump();
            },
                                    std::string("{}"));
        });
        m.def("get_gamepad_default_profile_json", [] { return vis::input::GamepadNavigationSettings{}.json().dump(); });
        m.def("set_gamepad_bindings_json", [](const std::string& serialized, uint64_t expected_revision) {
            if (serialized.size() > 256 * 1024) throw nb::value_error("Gamepad bindings are too large");
            const auto bindings = vis::input::GamepadBindings::fromJson(nlohmann::json::parse(serialized));
            return invoke_on_viewer([bindings, expected_revision] {
                auto* controller = vis::InputController::instance();
                if (!controller) return false;
                auto settings = controller->gamepadNavigationSettings();
                if (settings.revision != expected_revision)
                    throw std::runtime_error("Gamepad configuration changed during editing");
                settings.bindings = bindings;
                return controller->configureGamepadNavigation(settings, controller->gamepadNavigationDevice());
            }, false); }, nb::arg("serialized"), nb::arg("expected_revision"), "Atomically edit bindings without replacing enablement or tuning.");
        m.def("set_gamepad_profile_json", [](const std::string& serialized) {
            const auto settings = vis::input::GamepadNavigationSettings::fromJson(nlohmann::json::parse(serialized));
            return invoke_on_viewer([settings] {
                auto* controller = vis::InputController::instance();
                if (!controller) return false;
                return controller->configureGamepadNavigation(settings, controller->gamepadNavigationDevice());
            }, false); }, nb::arg("serialized"));
        m.def("get_gamepad_binding_catalog_json", [] {
            using namespace vis::input;
            nlohmann::json catalog{{"actions", nlohmann::json::array()}, {"controls", nlohmann::json::array()}, {"modes", gamepad_binding_contexts}};
            for (size_t a = 0; a < gamepad_action_count; ++a) {
                nlohmann::json modes = nlohmann::json::array();
                for (size_t m = 0; m < gamepad_binding_contexts.size(); ++m)
                    if (allowedGamepadAction(m, a))
                        modes.push_back(gamepad_binding_contexts[m]);
                catalog["actions"].push_back({{"id", gamepad_actions[a]}, {"continuous", continuousAction(a)}, {"modes", modes}});
            }
            for (int c = -1; c < static_cast<int>(SDL_GAMEPAD_AXIS_COUNT) + static_cast<int>(SDL_GAMEPAD_BUTTON_COUNT); ++c)
                catalog["controls"].push_back({{"id", controlName(c)}, {"axis", c >= 0 && c < SDL_GAMEPAD_AXIS_COUNT}, {"signed", c >= 0 && c < SDL_GAMEPAD_AXIS_LEFT_TRIGGER}, {"index", c < SDL_GAMEPAD_AXIS_COUNT ? c : c - SDL_GAMEPAD_AXIS_COUNT}});
            return catalog.dump();
        });

        m.def("get_rendering_defaults_json", [] { return vis::UserPreferences::instance().renderingDefaults(); }, "Get user defaults for new projects; project VIEW values are independent overrides.");
        m.def("set_rendering_defaults_json", [](const std::string& serialized) {
            if (auto result = vis::UserPreferences::instance().setRenderingDefaults(serialized); !result)
                throw nb::value_error(lfs::format_for_developer(result.error()).c_str()); }, nb::arg("serialized"), "Validate and persist rendering defaults without changing the current project.");
        m.def("capture_rendering_defaults", [] {
            if (const auto* rendering = get_rendering_manager()) {
                const auto result = vis::UserPreferences::instance().setRenderingDefaults(vis::renderingDefaultsFromSettings(rendering->getSettings()));
                if (!result) throw nb::value_error(lfs::format_for_developer(result.error()).c_str());
            } }, "Save current project overlay style and LOD cache limits as defaults for new projects.");
        m.def("apply_rendering_defaults", [] {
            if (auto* rendering = get_rendering_manager()) {
                auto settings = rendering->getSettings();
                if (const auto result = vis::applyRenderingDefaults(settings, vis::UserPreferences::instance().renderingDefaults()); !result)
                    throw nb::value_error(lfs::format_for_developer(result.error()).c_str());
                if (const auto result = rendering->updateSettingsFromUser(settings); !result)
                    throw nb::value_error(lfs::format_for_developer(result.error()).c_str());
            } }, "Explicitly apply user defaults to the current project; other rendering fields are preserved.");

        m.def(
            "get_trackpad_preferences",
            [] {
                const auto state = vis::loadTrackpadPreferences();
                nb::dict result;
                result["device"] = std::string(vis::navigationDeviceName(state.device));
                result["swipe_pans"] = state.swipe_pans;
                result["swipe_speed"] = state.swipe_speed;
                result["zoom_speed"] = state.zoom_speed;
                return result;
            },
            "Get trackpad navigation preferences");

        m.def(
            "set_trackpad_preferences",
            [](const std::string& device, const bool swipe_pans, const float swipe_speed, const float zoom_speed,
               const bool persist) {
                const auto parsed = vis::parseNavigationDevice(device);
                if (!parsed)
                    throw nb::value_error("device must be 'mouse', 'trackpad' or 'automatic'");
                vis::saveTrackpadPreferences({
                                                 .device = *parsed,
                                                 .swipe_pans = swipe_pans,
                                                 .swipe_speed = swipe_speed,
                                                 .zoom_speed = zoom_speed,
                                             },
                                             persist);
                const auto state = vis::loadTrackpadPreferences();
                invoke_on_viewer([state] {
                    if (auto* const controller = vis::InputController::instance())
                        controller->setTrackpadPreferences(state);
                });
            },
            nb::arg("device"), nb::arg("swipe_pans"), nb::arg("swipe_speed"), nb::arg("zoom_speed"),
            nb::arg("persist") = true,
            "Apply trackpad navigation preferences with optional persistence (device 'mouse', 'trackpad' or 'automatic'; speeds 1-100, 50 is the default)");

        m.def(
            "get_marketplace_preferences",
            [] {
                auto& preferences = vis::UserPreferences::instance();
                nb::dict result;
                result["view"] = preferences.marketplaceView();
                result["git_checkout"] = preferences.marketplaceGitCheckout();
                return result;
            },
            "Get Marketplace preferences from the canonical user preferences store");
        m.def(
            "set_marketplace_view",
            [](const std::string& view) { vis::UserPreferences::instance().setMarketplaceView(view); },
            nb::arg("view"), "Set the Marketplace layout (card or list)");
        m.def(
            "set_marketplace_git_checkout",
            [](bool enabled) { vis::UserPreferences::instance().setMarketplaceGitCheckout(enabled); },
            nb::arg("enabled"), "Set whether Marketplace installs use Git checkouts");
        m.def(
            "reset_marketplace_preferences",
            [] { vis::UserPreferences::instance().resetMarketplacePreferences(); },
            "Reset Marketplace layout and installation preferences");

        m.def(
            "get_project_manager_preferences",
            [] {
                auto& preferences = vis::UserPreferences::instance();
                nb::dict result;
                result["defaultView"] = preferences.projectManagerDefaultView();
                result["openAtStartup"] = preferences.openProjectManagerAtStartup();
                result["rememberState"] = preferences.rememberProjectManagerState();
                return result;
            },
            "Get Project Manager preferences from the canonical user preferences store");

        m.def(
            "set_project_manager_default_view",
            [](const std::string& view) {
                vis::UserPreferences::instance().setProjectManagerDefaultView(view);
            },
            nb::arg("view"), "Set the default Project Manager view");

        m.def(
            "set_project_manager_open_at_startup",
            [](const bool enabled) {
                vis::UserPreferences::instance().setOpenProjectManagerAtStartup(enabled);
            },
            nb::arg("enabled"), "Set whether Project Manager opens at application startup");

        m.def(
            "set_project_manager_remember_state",
            [](const bool enabled) {
                vis::UserPreferences::instance().setRememberProjectManagerState(enabled);
            },
            nb::arg("enabled"), "Set whether Project Manager layout state is remembered");

        m.def(
            "get_project_manager_state",
            [] { return vis::UserPreferences::instance().projectManagerState(); },
            "Get remembered Project Manager layout state as JSON");

        m.def(
            "set_project_manager_state",
            [](const std::string& state) {
                vis::UserPreferences::instance().setProjectManagerState(state);
            },
            nb::arg("state"), "Set remembered Project Manager layout state from JSON");

        m.def(
            "reset_project_manager_preferences",
            [] { vis::UserPreferences::instance().resetProjectManagerPreferences(); },
            "Reset Project Manager preferences and remembered layout state");

        m.def(
            "get_scene_reconstruction_options",
            [] {
                nb::list backends;
                for (const auto& descriptor : vis::sceneUpscalerDescriptors()) {
                    nb::dict backend;
                    backend["id"] = std::string(descriptor.id);
                    backend["label_key"] = std::string(descriptor.label_key);
                    backend["display_name"] = descriptor.display_name;
                    nb::list presets;
                    for (const auto& preset : descriptor.presets) {
                        nb::dict item;
                        item["id"] = std::string(preset.id);
                        item["label_key"] = std::string(preset.label_key);
                        item["input_scale"] = preset.input_scale;
                        presets.append(item);
                    }
                    backend["presets"] = presets;
                    backends.append(backend);
                }
                return backends;
            },
            "Get registered scene reconstruction backends and their presets");

        m.def(
            "get_scene_reconstruction_preset_preference",
            [](const std::string& backend_id) {
                nb::gil_scoped_release release;
                return vis::loadSceneUpscalerPresetPreference(backend_id);
            },
            nb::arg("backend_id"),
            "Get the saved preset for a scene reconstruction backend");

        m.def(
            "set_scene_reconstruction",
            [](const std::string& backend_id, const std::string& preset_id) {
                const auto backend = vis::sceneUpscalerBackendFromId(backend_id);
                if (!backend || !vis::sceneUpscalerBackendAvailable(*backend) ||
                    !vis::sceneUpscalerPreset(*backend, preset_id))
                    return false;
                nb::gil_scoped_release release;
                auto settings = vis::get_render_settings();
                if (!settings)
                    return false;
                settings->scene_upscaler = backend_id;
                settings->scene_upscaler_preset = preset_id;
                vis::update_render_settings(
                    *settings,
                    {.scene_upscaler_explicit = true,
                     .scene_upscaler_preset_explicit = true});
                return true;
            },
            nb::arg("backend_id"), nb::arg("preset_id"),
            "Atomically select a scene reconstruction backend and preset");

        m.def(
            "reset_scene_reconstruction_preferences",
            [] {
                nb::gil_scoped_release release;
                vis::clearSceneUpscalerPreference();
            },
            "Clear all saved scene reconstruction backend and preset preferences");

        m.def("get_graphics_backend", [] {
#ifdef LFS_GRAPHICS_METAL
            return "Metal";
#else
            return "Vulkan";
#endif
        },
              "Get the graphics backend compiled into this application");

        m.def("get_vulkan_hardware", [] {
            nb::list result;
            for (const auto& device : core::enumerate_vulkan_hardware()) {
                nb::dict item;
                item["name"] = device.name;
                item["uuid"] = device.uuid;
                item["index"] = device.index;
                item["memory_bytes"] = device.total_memory_bytes;
                item["shared_memory"] = device.shared_memory;
                item["discrete"] = device.discrete;
                item["software"] = device.software;
                item["tensor_reason"] = device.tensor_unavailable_reason;
                item["rendering_reason"] = device.rendering_unavailable_reason;
                result.append(item);
            }
            return result; }, "Enumerate Vulkan GPU names and identities without initializing tensor contexts");

        m.def("get_cuda_hardware", [] {
            nb::list result;
            for (const auto& device : core::enumerate_cuda_hardware()) {
                nb::dict item;
                item["name"] = device.name;
                item["uuid"] = device.uuid;
                item["index"] = device.index;
                item["memory_bytes"] = device.total_memory_bytes;
                item["shared_memory"] = device.shared_memory;
                item["tensor_reason"] = device.tensor_unavailable_reason;
                result.append(item);
            }
            return result; }, "Discover CUDA adapters without selecting a tensor backend");

        m.def("get_gpu_runtime_status", [] {
            const auto state = vis::gpuPreferenceRuntimeStatus();
            nb::dict result;
            result["restart_required"] = state.restart_required;
            result["tensor_backend"] = state.tensor_backend;
            result["tensor_gpu"] = state.tensor_gpu;
            result["rendering_gpu"] = state.rendering_gpu;
            return result; }, "Get running GPU identities and whether saved GPU changes require a restart");

        m.def("get_tensor_backend_preferences", [] {
            const auto state = vis::UserPreferences::instance().tensorBackend();
            nb::dict result;
            std::string backend = state.backend ? core::gpu_backend_name(*state.backend) : "auto";
            std::transform(backend.begin(), backend.end(), backend.begin(),
                           [](const unsigned char c) { return std::tolower(c); });
            result["backend"] = backend;
            result["vulkan_device"] = state.options.vulkan_device;
            result["rendering_vulkan_device"] = state.options.rendering_vulkan_device;
            result["cuda_device"] = state.options.cuda_device;
            result["vulkan_validation"] = state.options.vulkan_validation;
            result["force_fp32_half"] = state.options.force_fp32_half;
            result["force_no_atomic_float"] = state.options.force_no_atomic_float;
            static const bool cuda_compatible = [] {
                const auto devices = core::enumerate_cuda_hardware();
                return std::any_of(devices.begin(), devices.end(), [](const auto& device) {
                    return device.tensor_unavailable_reason.empty();
                });
            }();
            result["cuda_available"] = cuda_compatible;
            result["metal_available"] = core::gpu_backend_available(core::GpuBackend::Metal);
#ifdef LFS_TENSOR_VULKAN
            static const bool vulkan_compatible = [] {
                const auto devices = core::enumerate_vulkan_hardware();
                return std::any_of(devices.begin(), devices.end(), [](const auto& device) {
                    return device.tensor_unavailable_reason.empty();
                });
            }();
            result["vulkan_available"] = vulkan_compatible;
#else
            result["vulkan_available"] = false;
#endif
            return result; }, "Get saved tensor backend preferences; changes apply after restart");

        m.def("set_tensor_backend_preferences", [](const std::string& backend, const std::string& device, int validation, bool fp32_half, bool no_atomic_float, const std::string& rendering_device, const std::string& cuda_device) {
                  if (backend != "auto" && backend != "cuda" && backend != "vulkan" && backend != "metal")
                      throw nb::value_error("Backend must be auto, cuda, vulkan or metal");
                  if constexpr (!LFS_HAS_CUDA) {
                    if (backend == "cuda")
                      throw nb::value_error("CUDA is not compiled into this build");
                  }
                  if (backend == "metal" && !core::gpu_backend_available(core::GpuBackend::Metal))
                      throw nb::value_error("Metal needs macOS 26 and a Metal 4 GPU");
#ifndef LFS_TENSOR_VULKAN
                  if (backend == "vulkan")
                      throw nb::value_error("Vulkan is not compiled into this Metal-only build");
#endif
                  if (validation < 0 || validation > 2)
                      throw nb::value_error("Validation must be 0, 1, or 2");
                  const vis::TensorPreferenceState state{
                      .backend = backend == "auto"     ? std::nullopt
                                 : backend == "vulkan" ? std::optional(core::GpuBackend::Vulkan)
                                 : backend == "metal"  ? std::optional(core::GpuBackend::Metal)
                                                       : std::optional(core::GpuBackend::CUDA),
                      .options = {.vulkan_device = device, .rendering_vulkan_device = rendering_device, .cuda_device = cuda_device, .vulkan_validation = validation,
                                  .force_fp32_half = fp32_half, .force_no_atomic_float = no_atomic_float},
                  };
                  const auto previous = vis::UserPreferences::instance().tensorBackend();
                  vis::UserPreferences::instance().setTensorBackend(state);
                  if (previous.backend != state.backend ||
                      previous.options.vulkan_device != state.options.vulkan_device ||
                      previous.options.cuda_device != state.options.cuda_device ||
                      previous.options.rendering_vulkan_device != state.options.rendering_vulkan_device ||
                      previous.options.vulkan_validation != state.options.vulkan_validation ||
                      previous.options.force_fp32_half != state.options.force_fp32_half ||
                      previous.options.force_no_atomic_float != state.options.force_no_atomic_float) {
                      LOG_INFO("GPU preferences saved: requested tensor backend={}; active tensor backend={}; restart required={}",
                               backend, core::gpu_backend_name(core::configured_gpu_backend()),
                               vis::gpuPreferenceRuntimeStatus().restart_required);
                  } }, nb::arg("backend") = "auto", nb::arg("vulkan_device") = "", nb::arg("vulkan_validation") = 0, nb::arg("force_fp32_half") = false, nb::arg("force_no_atomic_float") = false, nb::arg("rendering_vulkan_device") = "", nb::arg("cuda_device") = "", "Save tensor and rendering GPU preferences for the next application start");

        m.def(
            "get_mcp_preferences",
            [] {
                vis::McpPreferenceState state;
                bool safe_mode = false;
                {
                    nb::gil_scoped_release release;
                    state = vis::loadMcpPreferences();
                    safe_mode = core::environment::flag("LFS_SAFE_MODE", false);
                }
                nb::dict result;
                result["enabled"] = !safe_mode && state.enabled;
                result["expose_network"] = state.expose_network;
                result["port"] = state.port;
                result["request_logging"] = !safe_mode && state.request_logging;
                result["safe_mode"] = safe_mode;
                return result;
            },
            "Get effective MCP HTTP server preferences");

        m.def("get_mcp_access_token", []() {
            nb::gil_scoped_release release;
            return mcp::mcpBearerToken(); }, "Get the local MCP network access token");

        m.def(
            "set_mcp_preferences",
            [](const bool enabled, const bool expose_network, const int port,
               const bool request_logging) {
                if (port < 1 || port > 65535)
                    throw nb::value_error("MCP port must be between 1 and 65535");
                nb::gil_scoped_release release;
                const vis::McpPreferenceState state{
                    .enabled = enabled,
                    .expose_network = expose_network,
                    .port = port,
                    .request_logging = request_logging,
                };
                vis::saveMcpPreferences(state);
                return mcp::applyActiveMcpHttpConfig({
                    .enabled = state.enabled,
                    .expose_network = state.expose_network,
                    .port = vis::mcpPortOverride().value_or(state.port),
                    .request_logging = state.request_logging,
                });
            },
            nb::arg("enabled"), nb::arg("expose_network"), nb::arg("port"),
            nb::arg("request_logging") = false,
            "Persist and immediately apply MCP HTTP server preferences");

        m.def(
            "is_temporal_splat_export_blocked",
            [](const int format, const std::vector<std::string>& names, std::optional<double> output_fps, std::optional<double> opacity_tolerance) {
                return invoke_on_viewer([&] {
                    const auto* sm = get_scene_manager();
                    return !sm || sm->isTemporalSplatExportBlocked(static_cast<core::ExportFormat>(format), names, {.fps = output_fps, .motion_tolerance = {}, .opacity_tolerance = opacity_tolerance});
                },
                                        true);
            },
            nb::arg("format"), nb::arg("names"), nb::arg("output_fps") = nb::none(), nb::arg("opacity_tolerance") = nb::none(),
            "Check the native export policy for the selected splat nodes");

        m.def(
            "temporal_splat_export_error",
            [](const int format, const std::vector<std::string>& names, std::optional<double> output_fps, std::optional<double> opacity_tolerance) {
                return invoke_on_viewer([&] {
                    const auto* sm = get_scene_manager();
                    return sm ? sm->temporalSplatExportError(static_cast<core::ExportFormat>(format), names, {.fps = output_fps, .motion_tolerance = {}, .opacity_tolerance = opacity_tolerance}) : std::string(LOC("scene.temporal_operation_unavailable"));
                },
                                        std::string(LOC("scene.temporal_operation_unavailable")));
            },
            nb::arg("format"), nb::arg("names"), nb::arg("output_fps") = nb::none(), nb::arg("opacity_tolerance") = nb::none(),
            "Return the native export rejection reason, or an empty string when allowed.");

        m.def(
            "get_vr_state",
            [] {
                const auto state = vis::app_store().vr_state.get();
                nb::dict result;
                const auto temporal_blocked = invoke_on_viewer([]() -> std::optional<bool> {
                    const auto* sm = get_scene_manager();
                    if (!sm)
                        return std::nullopt;
                    return sm->hasVisibleTemporalSplats();
                },
                                                               std::nullopt);
                result["available"] = state.available && !temporal_blocked.value_or(true);
                result["active"] = state.active;
                result["temporal_blocked"] = temporal_blocked.value_or(false);
                if (!temporal_blocked.has_value())
                    result["status"] = LOC("runtime.scene_manager_unavailable");
                else if (*temporal_blocked)
                    result["status"] = LOC("scene.temporal_operation_unavailable");
                else
                    result["status"] = LOCF(state.status_key, state.status_detail);
                return result;
            },
            "Get whether VR can be entered, whether it is active, and the runtime status");

        m.def(
            "get_vr_preferences",
            [] {
                const auto preferences = vis::UserPreferences::instance().vrPreferences();
                nb::dict result;
                result["enabled"] = preferences.enabled;
                result["resolution_scale"] = preferences.resolution_scale;
                result["scene_units_per_meter"] = preferences.scene_units_per_meter;
                result["move_speed"] = preferences.move_speed;
                result["show_hands"] = preferences.show_hands;
                return result;
            },
            "Get the VR preferences");

        m.def(
            "set_vr_preferences",
            [](const bool enabled, const float resolution_scale, const float scene_units_per_meter,
               const float move_speed, const bool show_hands, const bool persist) {
                invoke_on_viewer([=] {
                    lfs::core::events::cmd::SetVrPreferences{.enabled = enabled,
                                                             .resolution_scale = resolution_scale,
                                                             .scene_units_per_meter = scene_units_per_meter,
                                                             .move_speed = move_speed,
                                                             .show_hands = show_hands,
                                                             .persist = persist}
                        .emit();
                });
            },
            nb::arg("enabled"), nb::arg("resolution_scale"), nb::arg("scene_units_per_meter"), nb::arg("move_speed"),
            nb::arg("show_hands") = true, nb::arg("persist") = true,
            "Set the VR preferences; VR support takes effect after restart");

        m.def(
            "get_vr_runtimes",
            [] {
                const auto runtimes = vis::vr::installedOpenXrRuntimes();
                nb::dict result;
                result["active"] = runtimes.active;
                result["selected"] = vis::UserPreferences::instance().vrRuntime();
                nb::list installed;
                for (const auto& runtime : runtimes.installed) {
                    nb::dict entry;
                    entry["name"] = runtime.name;
                    entry["manifest"] = runtime.manifest;
                    installed.append(entry);
                }
                result["installed"] = installed;
                return result;
            },
            "Get the OpenXR runtimes installed on this computer, the name of the system's active one, and the "
            "manifest of the one chosen for VR (empty: the active one)");

        m.def(
            "set_vr_runtime",
            [](const std::string& manifest) { vis::UserPreferences::instance().setVrRuntime(manifest); },
            nb::arg("manifest"),
            "Choose the OpenXR runtime VR uses by its manifest path; empty follows the system's active runtime. "
            "Takes effect after restart");

        m.def(
            "get_mcp_port_override",
            []() -> std::optional<int> {
                nb::gil_scoped_release release;
                return vis::mcpPortOverride();
            },
            "Get the MCP port set on the command line for this session, or None");

        m.def(
            "get_project_location",
            []() -> std::string {
                nb::gil_scoped_release release;
                return lfs::core::path_to_utf8(vis::loadProjectLocationPreference());
            },
            "Get the effective project location.");

        m.def(
            "get_project_location_preference",
            []() -> std::string {
                nb::gil_scoped_release release;
                return lfs::core::path_to_utf8(vis::projectLocationPreferenceRaw());
            },
            "Get the raw project location preference.");

        m.def(
            "get_default_project_location",
            []() -> std::string {
                nb::gil_scoped_release release;
                return lfs::core::path_to_utf8(vis::defaultProjectLocation());
            },
            "Get the default project location.");

        m.def(
            "set_project_location",
            [](const std::string& path) -> std::string {
                lfs::Status result;
                {
                    nb::gil_scoped_release release;
                    result = vis::setProjectLocationPreference(
                        lfs::core::utf8_to_path(path));
                }
                if (!result)
                    return std::string(result.error().user_message());
                if (auto panel = vis::gui::PanelRegistry::instance().get_panel_instance("lfs.asset_manager"))
                    panel->on_content_changed();
                return {};
            },
            nb::arg("path"),
            "Set the project location. Returns an empty string on success, or a user-facing error.");

        m.def(
            "clear_project_location",
            [] {
                nb::gil_scoped_release release;
                vis::clearProjectLocationPreference();
                if (auto panel = vis::gui::PanelRegistry::instance().get_panel_instance("lfs.asset_manager"))
                    panel->on_content_changed();
            },
            "Clear the project location preference so the default is used.");

        m.def(
            "get_embed_dataset_by_default",
            []() {
                auto* const viewer = lfs::python::get_visualizer();
                if (!viewer) {
                    return false;
                }
                auto info = viewer->projectGetMenuInfo();
                return info && info->embed_dataset_by_default;
            },
            "Get whether new projects copy datasets into the project by default.");

        m.def(
            "mark_project_session_chapter_committed",
            [](const std::string& chapter) {
                markProjectSessionChapterCommitted(chapter);
            },
            nb::arg("chapter"),
            "Mark a committed project session setting change for autosave.");

        m.def(
            "set_embed_dataset_by_default",
            [](const bool enabled) {
                nb::gil_scoped_release release;
                lfs::core::events::cmd::SetEmbedDatasetByDefault{
                    .enabled = enabled}
                    .emit();
                return true;
            },
            nb::arg("enabled"),
            "Set whether new projects copy datasets into the project by default.");

        m.def(
            "get_mcp_status",
            [] {
                mcp::McpHttpStatus status;
                bool safe_mode = false;
                {
                    nb::gil_scoped_release release;
                    status = mcp::activeMcpHttpStatus();
                    safe_mode = core::environment::flag("LFS_SAFE_MODE", false);
                }
                nb::dict result;
                result["enabled"] = status.enabled;
                result["running"] = status.running;
                result["safe_mode"] = safe_mode;
                switch (status.phase) {
                case mcp::McpHttpPhase::Disabled: result["phase"] = "disabled"; break;
                case mcp::McpHttpPhase::Starting: result["phase"] = "starting"; break;
                case mcp::McpHttpPhase::Running: result["phase"] = "running"; break;
                case mcp::McpHttpPhase::Stopping: result["phase"] = "stopping"; break;
                case mcp::McpHttpPhase::Failed: result["phase"] = "failed"; break;
                }
                result["expose_network"] = status.expose_network;
                result["port"] = status.port;
                result["request_count"] = status.request_count;
                result["success_count"] = status.success_count;
                result["error_count"] = status.error_count;
                result["endpoints"] = status.endpoints;
                result["request_logging"] = status.request_logging;
                result["log_file"] = status.log_file;
                result["error"] = status.error;
                switch (status.error_kind) {
                case mcp::McpHttpErrorKind::None: result["error_kind"] = "none"; break;
                case mcp::McpHttpErrorKind::InvalidPort:
                    result["error_kind"] = "invalid_port";
                    break;
                case mcp::McpHttpErrorKind::BindFailed:
                    result["error_kind"] = "bind_failed";
                    break;
                case mcp::McpHttpErrorKind::ListenerFailed:
                    result["error_kind"] = "listener_failed";
                    break;
                case mcp::McpHttpErrorKind::CredentialFailed:
                    result["error_kind"] = "credential_failed";
                    break;
                }
                result["error_address"] = status.error_address;
                result["error_port"] = status.error_port;
                return result;
            },
            "Get current MCP HTTP server runtime status");

        m.def(
            "get_mcp_log_directory",
            [] {
                std::string path;
                std::string error;
                {
                    nb::gil_scoped_release release;
                    const auto paths = core::UserPaths::resolve();
                    if (paths)
                        path = core::path_to_utf8(paths->mcpLogDir());
                    else
                        error = lfs::format_for_developer(paths.error());
                }
                if (!error.empty())
                    throw std::runtime_error(error);
                return path;
            },
            "Return the MCP per-session log directory");

        m.def("open_preferences", &vis::gui::openPreferencesPanel,
              nb::arg("section") = "", "Open Preferences at the requested section");

        m.def(
            "take_preferences_section_request",
            [] { return vis::gui::consumePreferencesSectionRequest(); },
            "Consume a requested Preferences section name");

        m.def(
            "set_clipboard_text",
            [](const std::string& text) { SDL_SetClipboardText(text.c_str()); },
            nb::arg("text"), "Copy text to the system clipboard");

        m.def(
            "has_clipboard_image",
            []() { return clipboard_has_image(); },
            "Return True if the system clipboard holds an image");

        m.def(
            "get_clipboard_image_texture",
            []() -> nb::tuple {
                auto [data, w, h, channels] = decode_clipboard_image();
                if (!data)
                    return nb::make_tuple(0, 0, 0);
                const auto [tex_id, width, height] = create_ui_texture_from_data(data, w, h, channels);
                lfs::core::free_image(data);
                return nb::make_tuple(tex_id, width, height);
            },
            "Read an image from the clipboard as a UI texture, returns (texture_id, width, height)");

        m.def(
            "save_clipboard_image",
            [](const std::string& path) {
                const auto image = decode_clipboard_image();
                if (!std::get<0>(image))
                    return false;
                bool saved = false;
                try {
                    saved = lfs::core::save_img_data(lfs::core::utf8_to_path(path), image);
                } catch (const std::exception& e) {
                    LOG_WARN("Failed to save clipboard image to {}: {}", path, e.what());
                }
                lfs::core::free_image(std::get<0>(image));
                return saved;
            },
            nb::arg("path"), "Decode the clipboard image and write it to path; returns success");

        m.def(
            "set_mouse_cursor_hand",
            []() {},
            "Set mouse cursor to hand pointer for this frame");
    }

    static void register_ui_language_and_events(nb::module_& m) {
        // Language control (for Python-driven Edit menu)
        m.def(
            "set_language",
            [](const std::string& lang_code) {
                if (lfs::event::LocalizationManager::getInstance().setLanguage(lang_code)) {
                    lfs::vis::saveLanguagePreference(lang_code);
                    if (lang_code == "ja" || lang_code == "ko" || lang_code == "zh")
                        if (auto* const gui_manager = get_gui_manager())
                            gui_manager->ensureCjkFontsLoaded();
                    lfs::vis::publish_language_generation();
                    if (auto* const gui_manager = get_gui_manager())
                        gui_manager->requestLocalizationUiRefresh();
                }
            },
            nb::arg("lang_code"), "Set language by code (e.g., 'en', 'de')");

        m.def("resource_directory", []() { return lfs::core::path_to_utf8(lfs::core::getResourceBaseDir()); }, "Directory containing the bundled UI resources");

        m.def(
            "get_current_language",
            []() -> std::string {
                return lfs::event::LocalizationManager::getInstance().getCurrentLanguage();
            },
            "Get current language code");

        m.def(
            "get_languages",
            []() -> std::vector<std::tuple<std::string, std::string>> {
                // The language list itself contains CJK names even when the
                // active language is Latin-script.
                if (auto* const gui_manager = get_gui_manager())
                    gui_manager->ensureCjkFontsLoaded();
                auto& loc = lfs::event::LocalizationManager::getInstance();
                auto codes = loc.getAvailableLanguages();
                auto names = loc.getAvailableLanguageNames();
                std::vector<std::tuple<std::string, std::string>> result;
                for (size_t i = 0; i < codes.size() && i < names.size(); ++i) {
                    result.emplace_back(codes[i], names[i]);
                }
                return result;
            },
            "Get available languages as list of (code, name) tuples");

        m.def(
            "tr",
            [](const std::string& key) -> std::string {
                return lfs::event::LocalizationManager::getInstance().get(key.c_str());
            },
            nb::arg("key"), "Translate a string key");

        // Menu bar UI functions (for Python-driven menus)
        m.def("show_python_console", &show_python_console, "Show Python console");
        m.def(
            "get_time",
            []() {
                static const auto start = std::chrono::steady_clock::now();
                const auto now = std::chrono::steady_clock::now();
                return std::chrono::duration<double>(now - start).count();
            },
            "Get time in seconds since application start");

        // Register all Python callbacks via consolidated bridge
        PyBridge bridge;
        bridge.begin_ui_frame = []() { begin_keyboard_ui_frame(); };
        bridge.prepare_ui = []() {};
        bridge.get_menu_bar_entries = [](MenuBarEntryVisitor visitor, void* ctx) {
            auto entries = PyMenuRegistry::instance().get_menu_bar_entries();
            for (auto* entry : entries) {
                visitor(entry->idname.c_str(), entry->label.c_str(), entry->order, ctx);
            }
        };
        bridge.collect_menu_content = [](const char* idname, MenuItemVisitor visitor, void* ctx) {
            if (!idname)
                return;
            auto content = PyMenuRegistry::instance().collect_menu_content(idname);
            for (const auto& item : content.items) {
                MenuItemInfo info;
                info.type = static_cast<int>(item.type);
                info.label = item.label.c_str();
                info.operator_id = item.operator_id.c_str();
                info.shortcut = item.shortcut.c_str();
                info.tooltip = item.tooltip.c_str();
                info.enabled = item.enabled;
                info.selected = item.selected;
                info.callback_index = item.callback_index;
                visitor(&info, ctx);
            }
        };
        bridge.execute_menu_callback = [](const char* idname, int idx) {
            if (idname)
                PyMenuRegistry::instance().execute_menu_callback(idname, idx);
        };
        bridge.draw_modals = []() { PyModalRegistry::instance().draw_modals(); };
        bridge.has_modals = []() { return PyModalRegistry::instance().has_open_modals(); };
        bridge.unload_panel_plugin = [](const char* panel_id) {
            return panel_id && unload_panel_plugin(panel_id);
        };

        if (const auto& enqueue_cb = get_modal_enqueue_callback())
            PyModalRegistry::instance().set_enqueue_callback(enqueue_cb);
        bridge.shutdown_ui_resources = []() { shutdown_dynamic_textures(); };
        bridge.tick_ui_callbacks = []() { PyTickCallbackRegistry::instance().invoke_all(); };
        bridge.dispatch_key_event = [](const int logical_key, const int physical_key,
                                       const int mods, const bool repeat) {
            return PyKeyHandlerRegistry::instance().dispatch(logical_key, physical_key, mods, repeat);
        };
        bridge.cleanup = []() {
            auto observer = nb::module_::import_("sys").attr("modules").attr("get")("lfs_plugins.external_training");
            if (!observer.is_none())
                observer.attr("shutdown")();
            PyPanelRegistry::instance().unregister_all();
            PyUIHookRegistry::instance().clear_all();
            PyTickCallbackRegistry::instance().clear_all();
            PyKeyHandlerRegistry::instance().clear_all();
            PyMenuRegistry::instance().unregister_all();
            PyViewportDrawRegistry::instance().clear_all();
            PyGizmoRegistry::instance().unregister_all();
            PyUIListRegistry::instance().unregister_all();
            vis::op::operators().unregisterAllPython();
            shutdown_store_bridge();
            shutdown_signal_bridge();
            g_cancel_operator_py_callback = nb::callable();
            g_modal_event_py_callback = nb::callable();
            g_popup_draw_callback = nb::object();
            g_show_new_project_callback = nb::object();
            g_show_resume_popup_callback = nb::object();
            g_request_exit_callback = nb::object();
            if (g_request_exit_handler_id != 0) {
                lfs::event::EventBridge::instance()
                    .unsubscribe(
                        typeid(lfs::core::events::cmd::
                                   ShowExitConfirmation),
                        g_request_exit_handler_id);
                g_request_exit_handler_id = 0;
            }
            g_project_switch_confirmation_callback =
                nb::object();
            register_load_file_confirmation(nb::object(), false);
            g_stop_training_confirmation_callback =
                nb::object();
            g_open_camera_preview_callback = nb::object();
            g_open_camera_preview_accepts_view_index = false;
            g_open_image_preview_callback = nb::object();
            g_open_image_preview_with_sequence = false;
            if (g_open_camera_preview_handler_id != 0) {
                lfs::event::EventBridge::instance().unsubscribe(typeid(core::events::cmd::OpenCameraPreview), g_open_camera_preview_handler_id);
                g_open_camera_preview_handler_id = 0;
            }
            if (g_open_image_preview_handler_id != 0) {
                lfs::event::EventBridge::instance().unsubscribe(typeid(core::events::cmd::OpenImagePreview), g_open_image_preview_handler_id);
                g_open_image_preview_handler_id = 0;
            }
        };
        set_bridge(bridge);

        // Operator cancel callback binding (Python sets the callback, C++ calls it on ESC)
        // Stored in EditorContext to avoid static variable duplication across shared libraries
        m.def(
            "set_cancel_operator_callback", [](nb::callable cb) {
                g_cancel_operator_py_callback = std::move(cb);
                if (auto* editor = get_editor_context()) {
                    editor->setCancelOperatorCallback([]() {
                        if (g_cancel_operator_py_callback) {
                            try {
                                g_cancel_operator_py_callback();
                            } catch (const std::exception& e) {
                                LOG_ERROR("Error in operator cancel callback: {}", e.what());
                            }
                        }
                    });
                }
            },
            nb::arg("callback"), "Set callback for operator cancellation (called on ESC)");

        // Set up operator invoke callback to use C++ registry directly
        if (auto* editor = get_editor_context()) {
            editor->setInvokeOperatorCallback([](const char* operator_id) -> bool {
                auto result = vis::op::operators().invoke(operator_id);
                return result.status == vis::op::OperatorResult::FINISHED ||
                       result.status == vis::op::OperatorResult::RUNNING_MODAL;
            });
        }

        // Selection sub-mode access (for Python to read C++ toolbar state)
        m.def("get_selection_submode", &get_selection_submode,
              "Get current selection sub-mode (0=Centers, 1=Rectangle, 2=Polygon, 3=Lasso, 4=Rings, 5=Color, 6=Box, 7=Sphere)");

        // Keyboard capture for popup windows
        m.def("request_keyboard_capture", &request_keyboard_capture, nb::arg("owner_id"), "Request exclusive keyboard capture for a named owner");
        m.def("release_keyboard_capture", &release_keyboard_capture, nb::arg("owner_id"), "Release keyboard capture for a named owner");
        m.def("has_keyboard_capture_request", &has_keyboard_capture_request, "Check if any keyboard capture is currently active");

        // Modal event routing - allows Python operators to receive input events
        nb::enum_<ModalEvent::Type>(m, "ModalEventType")
            .value("MouseButton", ModalEvent::Type::MouseButton)
            .value("MouseMove", ModalEvent::Type::MouseMove)
            .value("Scroll", ModalEvent::Type::Scroll)
            .value("Key", ModalEvent::Type::Key);

        nb::class_<ModalEvent>(m, "ModalEvent")
            .def_ro("type", &ModalEvent::type, "Event type (MouseButton, MouseMove, Scroll, Key)")
            .def_ro("x", &ModalEvent::x, "Mouse X position")
            .def_ro("y", &ModalEvent::y, "Mouse Y position")
            .def_ro("delta_x", &ModalEvent::delta_x, "Mouse delta X")
            .def_ro("delta_y", &ModalEvent::delta_y, "Mouse delta Y")
            .def_ro("button", &ModalEvent::button, "Mouse button index")
            .def_ro("action", &ModalEvent::action, "Action code (press, release, repeat)")
            .def_ro("key", &ModalEvent::key, "Key code for keyboard events")
            .def_ro("mods", &ModalEvent::mods, "Modifier key bitmask (shift, ctrl, alt)")
            .def_ro("scroll_x", &ModalEvent::scroll_x, "Horizontal scroll offset")
            .def_ro("scroll_y", &ModalEvent::scroll_y, "Vertical scroll offset")
            .def_ro("over_gui", &ModalEvent::over_gui, "Whether mouse is over a GUI element");

        auto key = m.def_submodule("key", "Key codes");
        key.attr("SPACE") = lfs::vis::input::KEY_SPACE;
        key.attr("APOSTROPHE") = lfs::vis::input::KEY_APOSTROPHE;
        key.attr("COMMA") = lfs::vis::input::KEY_COMMA;
        key.attr("MINUS") = lfs::vis::input::KEY_MINUS;
        key.attr("PERIOD") = lfs::vis::input::KEY_PERIOD;
        key.attr("SLASH") = lfs::vis::input::KEY_SLASH;
        key.attr("NUM_0") = lfs::vis::input::KEY_0;
        key.attr("NUM_1") = lfs::vis::input::KEY_1;
        key.attr("NUM_2") = lfs::vis::input::KEY_2;
        key.attr("NUM_3") = lfs::vis::input::KEY_3;
        key.attr("NUM_4") = lfs::vis::input::KEY_4;
        key.attr("NUM_5") = lfs::vis::input::KEY_5;
        key.attr("NUM_6") = lfs::vis::input::KEY_6;
        key.attr("NUM_7") = lfs::vis::input::KEY_7;
        key.attr("NUM_8") = lfs::vis::input::KEY_8;
        key.attr("NUM_9") = lfs::vis::input::KEY_9;
        key.attr("A") = lfs::vis::input::KEY_A;
        key.attr("B") = lfs::vis::input::KEY_B;
        key.attr("C") = lfs::vis::input::KEY_C;
        key.attr("D") = lfs::vis::input::KEY_D;
        key.attr("E") = lfs::vis::input::KEY_E;
        key.attr("F") = lfs::vis::input::KEY_F;
        key.attr("G") = lfs::vis::input::KEY_G;
        key.attr("H") = lfs::vis::input::KEY_H;
        key.attr("I") = lfs::vis::input::KEY_I;
        key.attr("J") = lfs::vis::input::KEY_J;
        key.attr("K") = lfs::vis::input::KEY_K;
        key.attr("L") = lfs::vis::input::KEY_L;
        key.attr("M") = lfs::vis::input::KEY_M;
        key.attr("N") = lfs::vis::input::KEY_N;
        key.attr("O") = lfs::vis::input::KEY_O;
        key.attr("P") = lfs::vis::input::KEY_P;
        key.attr("Q") = lfs::vis::input::KEY_Q;
        key.attr("R") = lfs::vis::input::KEY_R;
        key.attr("S") = lfs::vis::input::KEY_S;
        key.attr("T") = lfs::vis::input::KEY_T;
        key.attr("U") = lfs::vis::input::KEY_U;
        key.attr("V") = lfs::vis::input::KEY_V;
        key.attr("W") = lfs::vis::input::KEY_W;
        key.attr("X") = lfs::vis::input::KEY_X;
        key.attr("Y") = lfs::vis::input::KEY_Y;
        key.attr("Z") = lfs::vis::input::KEY_Z;
        key.attr("ESCAPE") = lfs::vis::input::KEY_ESCAPE;
        key.attr("ENTER") = lfs::vis::input::KEY_ENTER;
        key.attr("TAB") = lfs::vis::input::KEY_TAB;
        key.attr("BACKSPACE") = lfs::vis::input::KEY_BACKSPACE;
        key.attr("INSERT") = lfs::vis::input::KEY_INSERT;
        key.attr("DELETE") = lfs::vis::input::KEY_DELETE;
        key.attr("RIGHT") = lfs::vis::input::KEY_RIGHT;
        key.attr("LEFT") = lfs::vis::input::KEY_LEFT;
        key.attr("DOWN") = lfs::vis::input::KEY_DOWN;
        key.attr("UP") = lfs::vis::input::KEY_UP;
        key.attr("F1") = lfs::vis::input::KEY_F1;
        key.attr("F2") = lfs::vis::input::KEY_F2;
        key.attr("F3") = lfs::vis::input::KEY_F3;
        key.attr("F4") = lfs::vis::input::KEY_F4;
        key.attr("F5") = lfs::vis::input::KEY_F5;
        key.attr("F6") = lfs::vis::input::KEY_F6;
        key.attr("F7") = lfs::vis::input::KEY_F7;
        key.attr("F8") = lfs::vis::input::KEY_F8;
        key.attr("F9") = lfs::vis::input::KEY_F9;
        key.attr("F10") = lfs::vis::input::KEY_F10;
        key.attr("F11") = lfs::vis::input::KEY_F11;
        key.attr("F12") = lfs::vis::input::KEY_F12;
        key.attr("KP_0") = lfs::vis::input::KEY_KP_0;
        key.attr("KP_1") = lfs::vis::input::KEY_KP_1;
        key.attr("KP_2") = lfs::vis::input::KEY_KP_2;
        key.attr("KP_3") = lfs::vis::input::KEY_KP_3;
        key.attr("KP_4") = lfs::vis::input::KEY_KP_4;
        key.attr("KP_5") = lfs::vis::input::KEY_KP_5;
        key.attr("KP_6") = lfs::vis::input::KEY_KP_6;
        key.attr("KP_7") = lfs::vis::input::KEY_KP_7;
        key.attr("KP_8") = lfs::vis::input::KEY_KP_8;
        key.attr("KP_9") = lfs::vis::input::KEY_KP_9;
        key.attr("KP_DECIMAL") = lfs::vis::input::KEY_KP_DECIMAL;
        key.attr("KP_DIVIDE") = lfs::vis::input::KEY_KP_DIVIDE;
        key.attr("KP_MULTIPLY") = lfs::vis::input::KEY_KP_MULTIPLY;
        key.attr("KP_SUBTRACT") = lfs::vis::input::KEY_KP_SUBTRACT;
        key.attr("KP_ADD") = lfs::vis::input::KEY_KP_ADD;
        key.attr("KP_ENTER") = lfs::vis::input::KEY_KP_ENTER;
        key.attr("KP_EQUAL") = lfs::vis::input::KEY_KP_EQUAL;

        auto mouse = m.def_submodule("mouse", "Mouse buttons");
        mouse.attr("LEFT") = static_cast<int>(lfs::vis::input::AppMouseButton::LEFT);
        mouse.attr("RIGHT") = static_cast<int>(lfs::vis::input::AppMouseButton::RIGHT);
        mouse.attr("MIDDLE") = static_cast<int>(lfs::vis::input::AppMouseButton::MIDDLE);

        auto mod = m.def_submodule("mod", "Modifier keys");
        mod.attr("SHIFT") = lfs::vis::input::KEYMOD_SHIFT;
        mod.attr("CONTROL") = lfs::vis::input::KEYMOD_CTRL;
        mod.attr("ALT") = lfs::vis::input::KEYMOD_ALT;
        mod.attr("SUPER") = lfs::vis::input::KEYMOD_SUPER;

        auto action = m.def_submodule("action", "Action values");
        action.attr("PRESS") = lfs::vis::input::ACTION_PRESS;
        action.attr("RELEASE") = lfs::vis::input::ACTION_RELEASE;
        action.attr("REPEAT") = lfs::vis::input::ACTION_REPEAT;

        m.def(
            "set_modal_event_callback", [](nb::callable cb) {
                g_modal_event_py_callback = std::move(cb);
                if (auto* editor = get_editor_context()) {
                    editor->setModalEventCallback([](const lfs::core::ModalEvent& evt) -> bool {
                        if (!g_modal_event_py_callback) {
                            return false;
                        }
                        try {
                            // Convert core::ModalEvent to python::ModalEvent for Python binding
                            ModalEvent py_evt{};
                            py_evt.type = static_cast<ModalEvent::Type>(evt.type);
                            py_evt.x = evt.x;
                            py_evt.y = evt.y;
                            py_evt.delta_x = evt.delta_x;
                            py_evt.delta_y = evt.delta_y;
                            py_evt.button = evt.button;
                            py_evt.action = evt.action;
                            py_evt.key = evt.key;
                            py_evt.mods = evt.mods;
                            py_evt.scroll_x = evt.scroll_x;
                            py_evt.scroll_y = evt.scroll_y;
                            py_evt.over_gui = evt.over_gui;
                            nb::object result = g_modal_event_py_callback(py_evt);
                            return nb::cast<bool>(result);
                        } catch (const std::exception& e) {
                            LOG_ERROR("Error in modal event callback: {}", e.what());
                            return false;
                        }
                    });
                }
            },
            nb::arg("callback"), "Set callback for modal events (input dispatch to active operator)");

        m.def(
            "is_point_cloud_forced", []() -> bool {
                auto* ec = get_editor_context();
                return ec && ec->forcePointCloudMode();
            },
            "Check if point cloud mode is forced (pre-training mode)");
    }

    static void register_ui_status_and_hooks(nb::module_& m) {
        // Status bar bindings
        m.def(
            "get_fps", []() -> float {
                auto* rm = get_rendering_manager();
                if (!rm) {
                    return 0.0f;
                }
                return rm->getAverageFPS();
            },
            "Get viewport renders in the trailing second (cached and deferred results excluded)");

        m.def(
            "get_ui_fps", []() -> float {
                auto* rm = get_rendering_manager();
                return rm ? rm->getPresentedAverageFPS() : 0.0f;
            },
            "Get successful GUI presents in the trailing second (idle-clear frame excluded)");

        m.def(
            "get_content_type", []() -> const char* {
                auto* sm = get_scene_manager();
                if (!sm)
                    return "empty";
                switch (sm->getContentType()) {
                case vis::SceneManager::ContentType::SplatFiles: return "splat_files";
                case vis::SceneManager::ContentType::Dataset: return "dataset";
                default: return "empty";
                }
            },
            "Get content type (empty, splat_files, dataset)");

        m.def(
            "get_git_commit", []() { return GIT_COMMIT_HASH_SHORT; },
            "Get git commit hash");

        m.def(
            "get_split_view_info", []() -> nb::dict {
                auto* rm = get_rendering_manager();
                nb::dict d;
                if (!rm) {
                    d["enabled"] = false;
                    return d;
                }
                auto info = rm->getSplitViewInfo();
                d["enabled"] = info.enabled;
                d["left_name"] = info.left_name;
                d["right_name"] = info.right_name;
                return d;
            },
            "Get split view info");

        m.def(
            "get_current_camera_id", []() -> int {
                auto* rm = get_rendering_manager();
                return rm ? rm->getCurrentCameraId() : -1;
            },
            "Get current camera ID for GT comparison");

        m.def("get_active_view_id", []() {
            auto* rendering = lfs::vis::services().renderingOrNull();
            return rendering ? rendering->activeViewId() : lfs::vis::kNoView;
        });

        m.def(
            "get_split_view_mode", []() -> const char* {
                auto* rm = get_rendering_manager();
                if (!rm)
                    return "none";
                switch (rm->getSplitViewMode()) {
                case vis::SplitViewMode::GTComparison: return "gt_comparison";
                case vis::SplitViewMode::NodeComparison: return "ply_comparison";
                default: return "none";
                }
            },
            "Get split view mode (none, gt_comparison, ply_comparison)");

        m.def(
            "get_speed_overlay", []() -> std::tuple<float, float, float, float> {
                auto [wasd_speed, wasd_alpha] = g_speed_overlay_state.get_wasd();
                auto [zoom_speed, zoom_alpha] = g_speed_overlay_state.get_zoom();
                return {wasd_speed, wasd_alpha, zoom_speed, zoom_alpha};
            },
            "Get speed overlay state (wasd_speed, wasd_alpha, zoom_speed, zoom_alpha)");

        // Subscribe to speed events
        static bool speed_events_initialized = false;
        if (!speed_events_initialized) {
            lfs::core::events::ui::SpeedChanged::when([](const auto& e) {
                g_speed_overlay_state.show_wasd(e.current_speed);
            });
            lfs::core::events::ui::ZoomSpeedChanged::when([](const auto& e) {
                g_speed_overlay_state.show_zoom(e.zoom_speed);
            });
            speed_events_initialized = true;
        }

        m.def(
            "register_property_group", &register_python_property_group, nb::arg("group_id"),
            nb::arg("group_name"), nb::arg("property_group_class"),
            "Register a Python PropertyGroup class with the property registry");

        m.def(
            "unregister_property_group", &unregister_python_property_group, nb::arg("group_id"),
            "Unregister a Python PropertyGroup from the property registry");

        m.def(
            "property_group_info", &property_group_info, nb::arg("group_id"),
            "Get registered property metadata for a property group");

        set_python_hook_invoker([](const char* panel, const char* section, bool prepend) {
            auto& registry = PyUIHookRegistry::instance();
            if (registry.has_hooks(panel, section)) {
                registry.invoke(panel, section, prepend ? PyHookPosition::Prepend : PyHookPosition::Append);
            }
        });

        set_python_document_hook_invoker([](const char* panel, const char* section,
                                            void* document, bool prepend) -> bool {
            auto& registry = PyUIHookRegistry::instance();
            const auto position = prepend ? PyHookPosition::Prepend : PyHookPosition::Append;
            if (registry.has_hooks(panel, section, position)) {
                return registry.invoke_document(
                    panel, section, static_cast<Rml::ElementDocument*>(document), position);
            }
            return false;
        });

        set_python_hook_checker([](const char* panel, const char* section, const bool prepend) -> bool {
            return PyUIHookRegistry::instance().has_hooks(
                panel, section, prepend ? PyHookPosition::Prepend : PyHookPosition::Append);
        });

        set_popup_draw_callback([]() {
            auto& registry = PyUIHookRegistry::instance();
            if (registry.has_hooks(LEGACY_POPUP_PANEL_STR, LEGACY_POPUP_SECTION_STR)) {
                registry.invoke(LEGACY_POPUP_PANEL_STR,
                                LEGACY_POPUP_SECTION_STR,
                                PyHookPosition::Append);
            }
        });
        set_popup_has_callback([]() {
            return PyUIHookRegistry::instance().has_hooks(
                LEGACY_POPUP_PANEL_STR,
                LEGACY_POPUP_SECTION_STR,
                PyHookPosition::Append);
        });
    }

    // Register groups in the order expected by the Python UI and stub generator.
    void register_ui(nb::module_& m) {
        register_ui_core_and_layout(m);
        register_ui_dialogs_and_input(m);
        register_ui_localization_and_view_tools(m);
        register_ui_scene_actions(m);
        register_ui_images_and_overlays(m);
        register_ui_sequencer_and_panels(m);
        register_ui_view_preferences(m);
        register_ui_language_and_events(m);
        register_ui_status_and_hooks(m);
    }

    void register_class_api(nb::module_& m) {
        m.def(
            "register_class",
            [](nb::object cls) {
                nb::module_ builtins = nb::module_::import_("builtins");
                auto issubclass = builtins.attr("issubclass");

                nb::object Panel_type = nb::module_::import_("lichtfeld").attr("ui").attr("Panel");
                nb::module_ types_module = nb::module_::import_("lfs_plugins.types");
                nb::object Operator_type = types_module.attr("Operator");
                const nb::object Menu_type = types_module.attr("Menu");

                if (nb::cast<bool>(issubclass(cls, Panel_type))) {
                    PyPanelRegistry::instance().register_panel(cls);
                } else if (nb::cast<bool>(issubclass(cls, Operator_type))) {
                    std::string idname = get_class_id(cls);
                    std::string label = idname;
                    if (nb::hasattr(cls, "label"))
                        label = nb::cast<std::string>(cls.attr("label"));
                    register_python_property_group("operator." + idname, label, cls);
                    const bool group_registered =
                        core::prop::PropertyRegistry::instance()
                            .get_group_snapshot("operator." + idname)
                            .has_value();
                    if (!group_registered || !register_python_operator_to_cpp(cls)) {
                        unregister_python_property_group("operator." + idname);
                    }
                } else if (nb::cast<bool>(issubclass(cls, Menu_type))) {
                    PyMenuRegistry::instance().register_menu(cls);
                } else {
                    throw nb::type_error(
                        "register_class: cls must be a subclass of Panel, Operator, or Menu");
                }
            },
            nb::arg("cls"), "Register a class (Panel, Operator, or Menu)");

        m.def(
            "unregister_class",
            [](nb::object cls) {
                nb::module_ builtins = nb::module_::import_("builtins");
                auto issubclass = builtins.attr("issubclass");

                nb::object Panel_type = nb::module_::import_("lichtfeld").attr("ui").attr("Panel");
                nb::module_ types_module = nb::module_::import_("lfs_plugins.types");
                nb::object Operator_type = types_module.attr("Operator");
                const nb::object Menu_type = types_module.attr("Menu");

                if (nb::cast<bool>(issubclass(cls, Panel_type))) {
                    PyPanelRegistry::instance().unregister_panel(cls);
                } else if (nb::cast<bool>(issubclass(cls, Operator_type))) {
                    std::string idname = get_class_id(cls);
                    vis::op::operators().unregisterOperator(idname);
                    unregister_python_property_group("operator." + idname);
                    remove_python_operator_instance(idname);
                } else if (nb::cast<bool>(issubclass(cls, Menu_type))) {
                    PyMenuRegistry::instance().unregister_menu(cls);
                }
            },
            nb::arg("cls"), "Unregister a class (Panel, Operator, or Menu)");
    }

} // namespace lfs::python
