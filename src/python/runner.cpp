/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "runner.hpp"
#include "core/events.hpp"
#include "core/native_fs.hpp"
#include "core/slam_capture_path.hpp"
#include "package_manager.hpp"
#include "python_buffer_analysis.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>
#include <thread>

#include <core/crash_handler.hpp>
#include <core/environment.hpp>
#include <core/error_bus.hpp>
#include <core/executable_path.hpp>
#include <core/logger.hpp>
#include <core/path_utils.hpp>

#include <optional>

#include "gil.hpp"
#include "python_compat.hpp"
#include "python_runtime.hpp"
#include "training/control/control_boundary.hpp"
#include <atomic>
#include <mutex>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace lfs::python {

    static bool g_we_initialized_python = false;

    namespace {
        struct EnsureInitializedRegistrar {
            EnsureInitializedRegistrar() {
                set_ensure_initialized_callback([] { (void)ensure_initialized(); });
            }
        };
        static EnsureInitializedRegistrar g_registrar;
    } // namespace

    static std::function<void(const std::string&, bool)> g_output_callback;
    static std::mutex g_output_mutex;
    static std::mutex g_plugin_init_mutex;
    static std::atomic<bool> g_python_bridge_ready{false};
    static std::atomic<bool> g_builtin_ui_ready{false};
    static std::atomic<bool> g_builtin_ui_deferred_logged{false};
    static std::atomic<bool> g_python_bridge_failed{false};
    static std::atomic<bool> g_user_plugin_loading_enabled{true};
    static std::mutex g_python_bridge_failure_mutex;
    static std::optional<lfs::Error> g_python_bridge_failure_error;

    // Phase 9 Section 3: the latched Python-init state (pure C++, GIL-free).
    static std::atomic<PyInitState> g_py_init_state{PyInitState::Uninitialized};
    static std::mutex g_py_init_error_mutex;
    static std::optional<lfs::Error> g_py_init_error;           // engaged iff Failed
    static std::atomic<bool> g_py_init_failure_reported{false}; // one INFO line + one toast
    static std::atomic<bool> g_py_real_init_succeeded{false};   // real once-lambda reached Ready
    static std::atomic<bool> g_force_py_init_failure{false};    // test-only latch override

    [[nodiscard]] bool user_plugin_loading_enabled() noexcept {
        return g_user_plugin_loading_enabled.load(std::memory_order_acquire) &&
               !lfs::core::environment::flag("LFS_SAFE_MODE", false);
    }

    enum class PluginPreloadState : std::uint8_t {
        NotStarted,
        Discovering,
        Loading,
        Completed,
        Cancelled,
    };

    struct PluginPreloadResult {
        std::string name;
        bool success = false;
    };

    struct PluginAutoloadCoordinator {
        std::mutex mutex;
        std::condition_variable cv;
        std::jthread worker;
        std::atomic<PluginPreloadState> state{PluginPreloadState::NotStarted};
        std::atomic<bool> stop_requested{false};
        std::thread::id owner_thread;
        std::string phase = "idle";
        std::string current_plugin;
        std::string detail;
        std::size_t attempted = 0;
        std::size_t total = 0;
        std::vector<PluginPreloadResult> results;
    };

    static PluginAutoloadCoordinator g_plugin_preload;
    static std::atomic<void (*)()> g_plugin_preload_completion_hook{nullptr};

    // Python C extension for capturing output
    static PyObject* capture_write(PyObject* self, PyObject* args) {
        (void)self;
        const char* text = nullptr;
        int is_stderr = 0;
        if (!PyArg_ParseTuple(args, "si", &text, &is_stderr)) {
            return nullptr;
        }
        if (text && *text) {
            std::lock_guard lock(g_output_mutex);
            if (g_output_callback) {
                g_output_callback(text, is_stderr != 0);
            } else {
                if (is_stderr) {
                    LOG_WARN("[Python] {}", text);
                } else {
                    LOG_INFO("[Python] {}", text);
                }
            }
        }
        Py_RETURN_NONE;
    }

    static PyMethodDef g_capture_methods[] = {
        {"write", capture_write, METH_VARARGS, "Write to output callback"},
        {nullptr, nullptr, 0, nullptr}};

    static PyModuleDef g_capture_module = {
        PyModuleDef_HEAD_INIT, "_lfs_output", nullptr, -1, g_capture_methods};

    static PyObject* init_capture_module() {
        return PyModule_Create(&g_capture_module);
    }

    static void register_output_module_post_init() {
        PyObject* modules = PyImport_GetModuleDict();
        if (PyDict_GetItemString(modules, "_lfs_output")) {
            return;
        }
        PyObject* module = PyModule_Create(&g_capture_module);
        if (module) {
            PyDict_SetItemString(modules, "_lfs_output", module);
            Py_DECREF(module);
        }
    }

    static void redirect_output() {
        const char* redirect_code = R"(
import sys
import _lfs_output

class OutputCapture:
    def __init__(self, is_stderr=False):
        self._is_stderr = 1 if is_stderr else 0
    def write(self, text):
        if text:
            _lfs_output.write(text, self._is_stderr)
    def flush(self):
        pass

sys.stdout = OutputCapture(False)
sys.stderr = OutputCapture(True)
)";
        PyRun_SimpleString(redirect_code);
        LOG_DEBUG("Python output redirect installed");
    }

    void set_output_callback(std::function<void(const std::string&, bool)> callback) {
        std::lock_guard lock(g_output_mutex);
        g_output_callback = std::move(callback);
    }

    void write_output(const std::string& text, bool is_error) {
        std::lock_guard lock(g_output_mutex);
        if (g_output_callback) {
            g_output_callback(text, is_error);
        }
    }

    static void add_dll_directories() {
#ifdef _WIN32
        // Python 3.8+ on Windows requires os.add_dll_directory() for DLL loading
        // First add the executable directory using C++ (more reliable)
        const auto exe_dir = lfs::core::getRuntimeDir();
        const auto exe_dir_str = lfs::core::path_to_native_utf8(exe_dir);

        std::string add_dll_code = std::format(R"(
import os
def _add_dll_dirs():
    dirs_to_add = [
        r'{}',  # Executable directory
    ]
    # Also add CUDA path if available
    cuda_path = os.environ.get('CUDA_PATH')
    if cuda_path:
        dirs_to_add.append(os.path.join(cuda_path, 'bin'))

    # Add vcpkg bin if it exists
    vcpkg_bin = os.path.join(r'{}', 'vcpkg_installed', 'x64-windows', 'bin')
    if os.path.isdir(vcpkg_bin):
        dirs_to_add.append(vcpkg_bin)

    for d in dirs_to_add:
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
                print(f'[DLL] Added: {{d}}')
            except Exception as e:
                print(f'[DLL] Failed to add {{d}}: {{e}}')
_add_dll_dirs()
)",
                                               exe_dir_str, exe_dir_str);

        PyRun_SimpleString(add_dll_code.c_str());
        LOG_INFO("Windows DLL directories configured for: {}", exe_dir_str);
#endif
    }

    namespace {
        class ScopedGilReleaseIfHeld {
        public:
            ScopedGilReleaseIfHeld() {
                if (PyGILState_Check())
                    thread_state_ = PyEval_SaveThread();
            }

            ~ScopedGilReleaseIfHeld() {
                if (thread_state_)
                    PyEval_RestoreThread(thread_state_);
            }

            ScopedGilReleaseIfHeld(const ScopedGilReleaseIfHeld&) = delete;
            ScopedGilReleaseIfHeld& operator=(const ScopedGilReleaseIfHeld&) = delete;

        private:
            PyThreadState* thread_state_ = nullptr;
        };

        bool plugin_preload_terminal(const PluginPreloadState state) {
            return state == PluginPreloadState::Completed ||
                   state == PluginPreloadState::Cancelled;
        }

        const char* plugin_preload_state_name(const PluginPreloadState state) {
            switch (state) {
            case PluginPreloadState::NotStarted: return "not_started";
            case PluginPreloadState::Discovering: return "discovering";
            case PluginPreloadState::Loading: return "loading";
            case PluginPreloadState::Completed: return "completed";
            case PluginPreloadState::Cancelled: return "cancelled";
            }
            return "unknown";
        }

        std::string normalized_plugin_preload_phase(const std::string_view phase) {
            if (phase == "environment" || phase == "dependencies" ||
                phase == "import" || phase == "activation") {
                return std::string{phase};
            }
            return "idle";
        }

        StartupPluginLoadStatus plugin_preload_status_snapshot() {
            StartupPluginLoadStatus status;
            {
                std::lock_guard lock(g_plugin_preload.mutex);
                status.state = plugin_preload_state_name(
                    g_plugin_preload.state.load(std::memory_order_acquire));
                status.phase = g_plugin_preload.phase;
                status.plugin = g_plugin_preload.current_plugin;
                status.detail = g_plugin_preload.detail;
                status.attempted = g_plugin_preload.attempted;
                status.total = g_plugin_preload.total;
                status.failed = static_cast<std::size_t>(std::ranges::count_if(
                    g_plugin_preload.results,
                    [](const PluginPreloadResult& result) { return !result.success; }));
            }
            status.active = status.state == "discovering" || status.state == "loading";
            status.progress = status.total == 0
                                  ? (status.state == "completed" ? 1.0f : 0.0f)
                                  : static_cast<float>(status.attempted) /
                                        static_cast<float>(status.total);
            return status;
        }

        void publish_plugin_preload_status() {
            set_startup_plugin_load_status(plugin_preload_status_snapshot());
        }

        std::string bounded_plugin_stage(std::string text) {
            constexpr std::size_t MAX_STAGE_BYTES = 240;
            if (text.size() > MAX_STAGE_BYTES) {
                text.resize(MAX_STAGE_BYTES - 3);
                text += "...";
            }
            return text;
        }

        void update_plugin_preload_detail(std::string detail) {
            {
                std::lock_guard lock(g_plugin_preload.mutex);
                g_plugin_preload.detail = bounded_plugin_stage(std::move(detail));
            }
            publish_plugin_preload_status();
        }

        void update_plugin_preload_stage(const std::string_view phase, std::string detail) {
            {
                std::lock_guard lock(g_plugin_preload.mutex);
                g_plugin_preload.phase = normalized_plugin_preload_phase(phase);
                g_plugin_preload.detail = bounded_plugin_stage(std::move(detail));
            }
            publish_plugin_preload_status();
        }

        // SIGTERM/SIGINT are reasserted after preload becomes terminal:
        // GUI via MainLoop::installInterruptHandlers; headless via
        // set_plugin_preload_completion_hook (HeadlessRunCoordinator).
        void finish_plugin_preload(const PluginPreloadState terminal_state,
                                   std::string detail,
                                   const bool mark_loaded) {
            assert(plugin_preload_terminal(terminal_state));
            if (mark_loaded)
                mark_plugins_loaded();
            {
                std::lock_guard lock(g_plugin_preload.mutex);
                g_plugin_preload.phase = "idle";
                g_plugin_preload.detail = bounded_plugin_stage(std::move(detail));
                g_plugin_preload.current_plugin.clear();
                g_plugin_preload.owner_thread = {};
                g_plugin_preload.state.store(terminal_state,
                                             std::memory_order_release);
            }
            publish_plugin_preload_status();
            g_plugin_preload.cv.notify_all();
            if (const auto hook = g_plugin_preload_completion_hook.load(
                    std::memory_order_acquire)) {
                hook();
            }
        }

        bool prepend_sys_path_once(PyObject* const sys_path,
                                   const std::filesystem::path& path,
                                   const char* label) {
            if (!sys_path || path.empty()) {
                return false;
            }

            const auto path_utf8 = lfs::core::path_to_native_utf8(path);
            PyObject* const py_path = PyUnicode_FromString(path_utf8.c_str());
            if (!py_path) {
                LOG_WARN("Failed to create Python path string for {}: {}", label, path_utf8);
                PyErr_Clear();
                return false;
            }

            const int contains = PySequence_Contains(sys_path, py_path);
            if (contains < 0) {
                LOG_WARN("Failed to inspect sys.path while adding {}: {}", label, path_utf8);
                PyErr_Clear();
                Py_DECREF(py_path);
                return false;
            }

            if (contains == 0) {
                if (PyList_Insert(sys_path, 0, py_path) != 0) {
                    LOG_WARN("Failed to prepend {} to sys.path: {}", label, path_utf8);
                    PyErr_Clear();
                    Py_DECREF(py_path);
                    return false;
                }
            }

            Py_DECREF(py_path);
            return true;
        }

#ifdef LFS_DEV_PYTHON_SOURCE_DIR
        void prepend_dev_python_source_path(PyObject* const sys_path) {
            const auto source_dir = lfs::core::utf8_to_path(LFS_DEV_PYTHON_SOURCE_DIR);
            std::error_code ec;
            if (!lfs::core::native_fs::exists(source_dir / "lfs_plugins", ec)) {
                LOG_WARN("Python dev source path is unavailable: {}",
                         lfs::core::path_to_utf8(source_dir));
                return;
            }

            prepend_sys_path_once(sys_path, source_dir, "dev source Python dir");
        }

        void start_dev_python_watcher(PyObject* const lfs_plugins) {
            if (!lfs::core::environment::flag("LFS_DEV_HOT_RELOAD", true)) {
                LOG_INFO("Python dev hot reload disabled by LFS_DEV_HOT_RELOAD");
                return;
            }
            if (!lfs_plugins) {
                return;
            }

            PyObject* const manager_cls = PyObject_GetAttrString(lfs_plugins, "PluginManager");
            if (!manager_cls) {
                PyErr_Print();
                LOG_WARN("Python dev hot reload: lfs_plugins.PluginManager not found");
                return;
            }

            PyObject* const manager = PyObject_CallMethod(manager_cls, "instance", nullptr);
            Py_DECREF(manager_cls);
            if (!manager) {
                PyErr_Print();
                LOG_WARN("Python dev hot reload: failed to get PluginManager instance");
                return;
            }

            PyObject* const result = PyObject_CallMethod(manager, "start_watcher", nullptr);
            Py_DECREF(manager);
            if (!result) {
                PyErr_Print();
                LOG_WARN("Python dev hot reload: failed to start watcher");
                return;
            }

            Py_DECREF(result);
        }
#endif

        std::string consume_python_error_detailed() {
            PyObject* type = nullptr;
            PyObject* value = nullptr;
            PyObject* tb = nullptr;
            PyErr_Fetch(&type, &value, &tb);
            PyErr_NormalizeException(&type, &value, &tb);

            std::string message = "(unknown error)";

            auto pyobject_to_utf8 = [](PyObject* obj) -> std::string {
                if (!obj) {
                    return {};
                }
                PyObject* str = PyObject_Str(obj);
                if (!str) {
                    return {};
                }
                std::string result;
                if (const char* text = PyUnicode_AsUTF8(str)) {
                    result = text;
                }
                Py_DECREF(str);
                return result;
            };

            PyObject* traceback_module = PyImport_ImportModule("traceback");
            if (traceback_module) {
                PyObject* format_exception = PyObject_GetAttrString(traceback_module, "format_exception");
                if (format_exception && PyCallable_Check(format_exception)) {
                    PyObject* args = PyTuple_Pack(3, type ? type : Py_None, value ? value : Py_None, tb ? tb : Py_None);
                    PyObject* lines = args ? PyObject_CallObject(format_exception, args) : nullptr;
                    if (lines) {
                        PyObject* empty = PyUnicode_FromString("");
                        PyObject* joined = empty ? PyUnicode_Join(empty, lines) : nullptr;
                        if (joined) {
                            if (const char* text = PyUnicode_AsUTF8(joined)) {
                                message = text;
                            }
                            Py_DECREF(joined);
                        }
                        Py_XDECREF(empty);
                        Py_DECREF(lines);
                    }
                    Py_XDECREF(args);
                }
                Py_XDECREF(format_exception);
                Py_DECREF(traceback_module);
            }

            if (message == "(unknown error)" || message.empty()) {
                if (const auto value_text = pyobject_to_utf8(value); !value_text.empty()) {
                    message = value_text;
                } else if (const auto type_text = pyobject_to_utf8(type); !type_text.empty()) {
                    message = type_text;
                }
            }

            Py_XDECREF(type);
            Py_XDECREF(value);
            Py_XDECREF(tb);
            return message;
        }

        std::string compile_python_buffer_error(const std::string& code) {
            PyObject* const compiled = Py_CompileString(code.c_str(), "<lfs_formatter>", Py_file_input);
            if (compiled) {
                Py_DECREF(compiled);
                return {};
            }

            return "Python syntax error: " + consume_python_error_detailed();
        }

        // Precondition: GIL held, a Python error pending from a failed lichtfeld
        // import. Consumes the pending error and wraps it as a typed init failure
        // (Unavailable/Python, traceback in detail, py_type in fields). Section 3.2.
        lfs::Error make_python_bridge_error() {
            std::string py_type;
            if (PyObject* type = PyErr_Occurred()) {
                if (PyObject* name = PyObject_GetAttrString(type, "__name__")) {
                    if (const char* text = PyUnicode_AsUTF8(name))
                        py_type = text;
                    Py_DECREF(name);
                } else {
                    PyErr_Clear();
                }
            }
            std::string detail = consume_python_error_detailed();
            lfs::SmallFields fields;
            if (!py_type.empty())
                fields.add("py_type", py_type);
            return lfs::make_error({
                .code = lfs::ErrorCode::Unavailable,
                .domain = lfs::ErrorDomain::Python,
                .severity = lfs::Severity::Error,
                .user_message = "Python runtime failed to initialize; plugins are disabled.",
                .detail = lfs::truncate_utf8_safe(std::move(detail), lfs::kMaxDeveloperStringBytes),
                .detection = LFS_SOURCE_SITE_CURRENT(),
                .fields = std::move(fields),
            });
        }

        void remember_python_bridge_failure(lfs::Error error) {
            bool expected = false;
            if (g_python_bridge_failed.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                std::lock_guard lock(g_python_bridge_failure_mutex);
                g_python_bridge_failure_error = std::move(error);
            }
        }

        std::string python_bridge_failure_detail() {
            std::lock_guard lock(g_python_bridge_failure_mutex);
            return g_python_bridge_failure_error ? std::string(g_python_bridge_failure_error->detail())
                                                 : std::string{};
        }

        PyObject* import_lichtfeld_module(const char* context, const bool latch_failure = false) {
            if (g_python_bridge_failed.load(std::memory_order_acquire)) {
                LOG_ERROR("{}: skipping lichtfeld import after previous initialization failure. Restart required. {}",
                          context, python_bridge_failure_detail());
                return nullptr;
            }

            PyObject* lf = PyImport_ImportModule("lichtfeld");
            if (!lf) {
                if (latch_failure) {
                    lfs::Error error = make_python_bridge_error();
                    LOG_ERROR("{}: {}", context, std::string(error.detail()));
                    remember_python_bridge_failure(std::move(error));
                } else {
                    LOG_ERROR("{}: {}", context, consume_python_error_detailed());
                }
                return nullptr;
            }

            return lf;
        }

        bool ensure_builtin_ui_ready_locked() {
            if (g_builtin_ui_ready.load(std::memory_order_acquire)) {
                return true;
            }

            if (!lfs::python::get_rml_manager()) {
                bool expected = false;
                if (g_builtin_ui_deferred_logged.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                    LOG_INFO("Builtin Python UI registration deferred until retained UI runtime is available");
                }
                return false;
            }

            PyObject* lfs_plugins = PyImport_ImportModule("lfs_plugins");
            if (!lfs_plugins) {
                PyErr_Print();
                return false;
            }

            bool builtin_panels_registered = false;
            PyObject* register_fn = PyObject_GetAttrString(lfs_plugins, "register_builtin_panels");
            if (register_fn) {
                PyObject* result = PyObject_CallNoArgs(register_fn);
                if (!result) {
                    PyErr_Print();
                    LOG_ERROR("Failed to register builtin panels");
                } else {
                    const int registered = PyObject_IsTrue(result);
                    if (registered < 0) {
                        PyErr_Print();
                    } else {
                        builtin_panels_registered = registered != 0;
                    }
                    Py_DECREF(result);
                }
                Py_DECREF(register_fn);
            } else {
                PyErr_Clear();
                LOG_ERROR("lfs_plugins.register_builtin_panels not found");
            }

#ifdef LFS_DEV_PYTHON_SOURCE_DIR
            if (builtin_panels_registered) {
                start_dev_python_watcher(lfs_plugins);
            } else {
                LOG_INFO("Python dev hot reload watcher skipped because builtin panels were not registered");
            }
#endif
            Py_DECREF(lfs_plugins);

            if (builtin_panels_registered) {
                g_builtin_ui_ready.store(true, std::memory_order_release);
            }
            return builtin_panels_registered;
        }

        bool ensure_python_bridge_ready_locked() {
            if (g_python_bridge_ready.load(std::memory_order_acquire)) {
                ensure_builtin_ui_ready_locked();
                return true;
            }

            add_dll_directories();

            PyObject* lf = import_lichtfeld_module("Failed to import lichtfeld", true);
            if (!lf) {
                return false;
            }

            ensure_builtin_ui_ready_locked();

            // Initialize signal bridge after lfs_plugins.ui.state is available
            // Note: signals is registered as lichtfeld.ui.signals
            PyObject* ui_module = PyObject_GetAttrString(lf, "ui");
            if (ui_module) {
                PyObject* signals = PyObject_GetAttrString(ui_module, "signals");
                if (signals) {
                    PyObject* init_fn = PyObject_GetAttrString(signals, "init");
                    if (init_fn) {
                        PyObject* result = PyObject_CallNoArgs(init_fn);
                        if (!result) {
                            PyErr_Print();
                            LOG_ERROR("Failed to initialize signal bridge");
                        } else {
                            Py_DECREF(result);
                        }
                        Py_DECREF(init_fn);
                    } else {
                        LOG_ERROR("signals.init function not found");
                    }
                    Py_DECREF(signals);
                } else {
                    LOG_ERROR("signals submodule not found in lichtfeld.ui");
                }
                Py_DECREF(ui_module);
            } else {
                LOG_ERROR("ui submodule not found in lichtfeld module");
            }

            Py_DECREF(lf);
            g_python_bridge_ready.store(true, std::memory_order_release);
            return true;
        }

        std::vector<std::string> discover_enabled_plugins_locked(
            std::vector<std::string>& rejected_manifests) {
            std::vector<std::string> names;

            PyObject* lf = import_lichtfeld_module("Failed to import lichtfeld for plugin discovery");
            if (!lf) {
                return names;
            }

            PyObject* plugins = PyObject_GetAttrString(lf, "plugins");
            if (!plugins) {
                Py_DECREF(lf);
                return names;
            }

            PyObject* discover = PyObject_GetAttrString(plugins, "discover");
            if (!discover) {
                Py_DECREF(plugins);
                Py_DECREF(lf);
                return names;
            }

            PyObject* discovered = PyObject_CallNoArgs(discover);
            if (!discovered) {
                PyErr_Print();
                Py_DECREF(discover);
                Py_DECREF(plugins);
                Py_DECREF(lf);
                return names;
            }

            PyObject* discovery_errors = nullptr;
            // Pre-register all discovered plugins so load() skips re-discovery
            PyObject* mgr_mod = PyImport_ImportModule("lfs_plugins.manager");
            if (mgr_mod) {
                PyObject* mgr_cls = PyObject_GetAttrString(mgr_mod, "PluginManager");
                if (mgr_cls) {
                    PyObject* mgr = PyObject_CallMethod(mgr_cls, "instance", nullptr);
                    if (mgr) {
                        PyObject* result = PyObject_CallMethod(mgr, "pre_register", "O", discovered);
                        Py_XDECREF(result);
                        discovery_errors = PyObject_CallMethod(mgr, "get_discovery_errors", nullptr);
                        Py_DECREF(mgr);
                    }
                    Py_DECREF(mgr_cls);
                }
                Py_DECREF(mgr_mod);
            }

            PyObject* settings_mod = PyImport_ImportModule("lfs_plugins.settings");
            PyObject* settings_mgr = nullptr;
            if (settings_mod) {
                PyObject* cls = PyObject_GetAttrString(settings_mod, "SettingsManager");
                if (cls) {
                    PyObject* instance = PyObject_CallMethod(cls, "instance", nullptr);
                    if (instance) {
                        settings_mgr = instance;
                    }
                    Py_DECREF(cls);
                }
                Py_DECREF(settings_mod);
            }

            PyObject* iter = PyObject_GetIter(discovered);
            if (iter) {
                PyObject* item;
                while ((item = PyIter_Next(iter)) != nullptr) {
                    PyObject* name_attr = PyObject_GetAttrString(item, "name");
                    if (name_attr && PyUnicode_Check(name_attr)) {
                        const char* plugin_name = PyUnicode_AsUTF8(name_attr);
                        bool enabled = false;
                        if (settings_mgr && plugin_name) {
                            PyObject* prefs = PyObject_CallMethod(settings_mgr, "get", "s", plugin_name);
                            if (prefs) {
                                PyObject* val = PyObject_CallMethod(prefs, "get", "sO",
                                                                    "load_on_startup", Py_False);
                                if (val) {
                                    enabled = PyObject_IsTrue(val);
                                    Py_DECREF(val);
                                }
                                Py_DECREF(prefs);
                            }
                        }
                        if (enabled && plugin_name) {
                            names.emplace_back(plugin_name);
                        }
                    }
                    Py_XDECREF(name_attr);
                    Py_DECREF(item);
                }
                Py_DECREF(iter);
            }

            if (discovery_errors && PyDict_Check(discovery_errors)) {
                Py_ssize_t position = 0;
                PyObject* key = nullptr;
                PyObject* value = nullptr;
                while (PyDict_Next(discovery_errors, &position, &key, &value)) {
                    if (!PyUnicode_Check(key))
                        continue;
                    const char* name = PyUnicode_AsUTF8(key);
                    if (!name)
                        continue;
                    bool enabled = false;
                    if (settings_mgr) {
                        PyObject* prefs = PyObject_CallMethod(settings_mgr, "get", "s", name);
                        if (prefs) {
                            PyObject* flag = PyObject_CallMethod(prefs, "get", "sO", "load_on_startup", Py_False);
                            if (flag) {
                                enabled = PyObject_IsTrue(flag) > 0;
                                Py_DECREF(flag);
                            }
                            Py_DECREF(prefs);
                        } else
                            PyErr_Clear();
                    }
                    if (enabled)
                        rejected_manifests.emplace_back(name);
                }
            }
            Py_XDECREF(discovery_errors);
            Py_XDECREF(settings_mgr);
            Py_DECREF(discovered);
            Py_DECREF(discover);
            Py_DECREF(plugins);
            Py_DECREF(lf);
            return names;
        }

        PyObject* plugin_preload_progress_callback(PyObject*, PyObject* args) {
            const char* message = nullptr;
            if (!PyArg_ParseTuple(args, "s", &message))
                return nullptr;

            std::string plugin;
            {
                std::lock_guard lock(g_plugin_preload.mutex);
                plugin = g_plugin_preload.current_plugin;
            }
            update_plugin_preload_detail(
                plugin.empty() ? std::string{message}
                               : std::format("{}: {}", plugin, message));
            Py_RETURN_NONE;
        }

        PyObject* plugin_preload_stage_callback(PyObject*, PyObject* args) {
            const char* phase = nullptr;
            const char* detail = nullptr;
            if (!PyArg_ParseTuple(args, "ss", &phase, &detail))
                return nullptr;

            update_plugin_preload_stage(phase, detail);
            Py_RETURN_NONE;
        }

        PyObject* plugin_preload_cancel_callback(PyObject*, PyObject*) {
            return PyBool_FromLong(
                g_plugin_preload.stop_requested.load(std::memory_order_acquire));
        }

        PyMethodDef g_plugin_preload_progress_method = {
            "_lfs_plugin_preload_progress",
            plugin_preload_progress_callback,
            METH_VARARGS,
            nullptr};
        PyMethodDef g_plugin_preload_stage_method = {
            "_lfs_plugin_preload_stage",
            plugin_preload_stage_callback,
            METH_VARARGS,
            nullptr};
        PyMethodDef g_plugin_preload_cancel_method = {
            "_lfs_plugin_preload_cancelled",
            plugin_preload_cancel_callback,
            METH_NOARGS,
            nullptr};

        enum class PluginLoadOutcome : std::uint8_t {
            Success,
            Failure,
            Interrupted,
            Cancelled,
        };

        struct PluginLoadAttempt {
            PluginLoadOutcome outcome = PluginLoadOutcome::Failure;
            std::string error;
        };

        PluginLoadAttempt load_single_plugin(const std::string& name) {
            PyObject* manager_module = PyImport_ImportModule("lfs_plugins.manager");
            if (!manager_module)
                return {.error = consume_python_error_detailed()};

            PyObject* manager_class = PyObject_GetAttrString(manager_module, "PluginManager");
            PyObject* manager = manager_class
                                    ? PyObject_CallMethod(manager_class, "instance", nullptr)
                                    : nullptr;
            PyObject* load_method = manager
                                        ? PyObject_GetAttrString(manager, "load_startup")
                                        : nullptr;
            PyObject* py_name = PyUnicode_FromString(name.c_str());
            PyObject* progress = PyCFunction_New(&g_plugin_preload_progress_method, nullptr);
            PyObject* stage = PyCFunction_New(&g_plugin_preload_stage_method, nullptr);
            PyObject* should_cancel = PyCFunction_New(&g_plugin_preload_cancel_method, nullptr);

            PyObject* result = nullptr;
            if (load_method && py_name && progress && stage && should_cancel) {
                result = PyObject_CallFunctionObjArgs(
                    load_method, py_name, progress, stage, should_cancel, nullptr);
            }

            PluginLoadAttempt attempt;
            if (!result) {
                if (g_plugin_preload.stop_requested.load(std::memory_order_acquire)) {
                    PyErr_Clear();
                    attempt.outcome = PluginLoadOutcome::Cancelled;
                } else {
                    attempt.error = consume_python_error_detailed();
                }
            } else if (result == Py_None) {
                attempt.outcome = PluginLoadOutcome::Interrupted;
                attempt.error = "Skipped after an interrupted startup";
            } else {
                const int truth = PyObject_IsTrue(result);
                if (truth > 0) {
                    attempt.outcome = PluginLoadOutcome::Success;
                } else if (truth < 0) {
                    attempt.error = consume_python_error_detailed();
                } else if (manager) {
                    PyObject* error = PyObject_CallMethod(manager, "get_error", "s", name.c_str());
                    if (error && !Py_IsNone(error) && PyUnicode_Check(error))
                        attempt.error = PyUnicode_AsUTF8(error);
                    Py_XDECREF(error);

                    PyObject* traceback = PyObject_CallMethod(
                        manager, "get_traceback", "s", name.c_str());
                    if (traceback && !Py_IsNone(traceback) && PyUnicode_Check(traceback)) {
                        LOG_ERROR("Plugin '{}' traceback:\n{}", name,
                                  PyUnicode_AsUTF8(traceback));
                    }
                    Py_XDECREF(traceback);
                }
            }

            Py_XDECREF(result);
            Py_XDECREF(should_cancel);
            Py_XDECREF(stage);
            Py_XDECREF(progress);
            Py_XDECREF(py_name);
            Py_XDECREF(load_method);
            Py_XDECREF(manager);
            Py_XDECREF(manager_class);
            Py_DECREF(manager_module);
            return attempt;
        }

        void run_plugin_preload_pipeline() noexcept {
            try {
                {
                    std::lock_guard lock(g_plugin_preload.mutex);
                    g_plugin_preload.owner_thread = std::this_thread::get_id();
                }

                if (!ensure_initialized() || !can_acquire_gil()) {
                    LOG_WARN("Python GIL state not ready, skipping plugin preload");
                    finish_plugin_preload(
                        PluginPreloadState::Cancelled,
                        "Plugin loading skipped",
                        false);
                    return;
                }

                std::vector<std::string> to_load;
                std::vector<std::string> rejected_manifests;
                bool bridge_ready = false;
                bool already_loaded = false;
                {
                    const GilAcquire gil;
                    std::lock_guard lock(g_plugin_init_mutex);
                    bridge_ready = ensure_python_bridge_ready_locked();
                    already_loaded = are_plugins_loaded();
                    if (bridge_ready && !already_loaded)
                        to_load = discover_enabled_plugins_locked(rejected_manifests);
                }

                if (!bridge_ready) {
                    LOG_WARN("Python bridge not ready, skipping plugin preload");
                    finish_plugin_preload(
                        PluginPreloadState::Completed,
                        "Plugin loading skipped",
                        false);
                    return;
                }
                if (already_loaded) {
                    finish_plugin_preload(
                        PluginPreloadState::Completed,
                        "Loaded 0/0 plugins",
                        false);
                    return;
                }

                {
                    std::lock_guard lock(g_plugin_preload.mutex);
                    g_plugin_preload.total = to_load.size();
                    g_plugin_preload.detail = "Discovering plugins";
                    g_plugin_preload.state.store(PluginPreloadState::Loading,
                                                 std::memory_order_release);
                }
                publish_plugin_preload_status();

                if (to_load.empty()) {
                    finish_plugin_preload(
                        PluginPreloadState::Completed,
                        rejected_manifests.empty()
                            ? "Loaded 0/0 plugins"
                            : "Plugin issue|manifest|" + rejected_manifests.front(),
                        true);
                    return;
                }

                std::string failed_plugin;
                std::string failed_reason;
                for (std::size_t index = 0; index < to_load.size(); ++index) {
                    if (g_plugin_preload.stop_requested.load(std::memory_order_acquire)) {
                        finish_plugin_preload(
                            PluginPreloadState::Cancelled,
                            std::format("Plugin loading cancelled after {}/{} plugins",
                                        index, to_load.size()),
                            false);
                        return;
                    }

                    const auto& name = to_load[index];
                    {
                        std::lock_guard lock(g_plugin_preload.mutex);
                        g_plugin_preload.phase = "environment";
                        g_plugin_preload.current_plugin = name;
                        g_plugin_preload.detail = std::format(
                            "Loading plugin {}/{}: {}", index + 1, to_load.size(), name);
                    }
                    publish_plugin_preload_status();

                    PluginLoadAttempt attempt;
                    {
                        const GilAcquire gil;
                        attempt = load_single_plugin(name);
                    }

                    if (attempt.outcome == PluginLoadOutcome::Cancelled ||
                        g_plugin_preload.stop_requested.load(std::memory_order_acquire)) {
                        finish_plugin_preload(
                            PluginPreloadState::Cancelled,
                            std::format("Plugin loading cancelled while loading {}", name),
                            false);
                        return;
                    }

                    const bool success = attempt.outcome == PluginLoadOutcome::Success;
                    {
                        std::lock_guard lock(g_plugin_preload.mutex);
                        g_plugin_preload.results.push_back({.name = name,
                                                            .success = success});
                        g_plugin_preload.attempted = index + 1;
                        g_plugin_preload.detail = success
                                                      ? std::format("Loaded {}", name)
                                                      : std::format("Failed to load {}: {}", name,
                                                                    attempt.error.empty()
                                                                        ? "unknown error"
                                                                        : attempt.error);
                    }
                    if (success)
                        LOG_INFO("Loaded plugin: {}", name);
                    else {
                        LOG_ERROR("Failed to load plugin '{}': {}", name,
                                  attempt.error.empty() ? "unknown error" : attempt.error);
                        if (failed_plugin.empty()) {
                            failed_plugin = name;
                            failed_reason = attempt.outcome == PluginLoadOutcome::Interrupted
                                                ? "interrupted"
                                            : attempt.error.find("plugin API") != std::string::npos
                                                ? "api"
                                                : "load";
                        }
                    }
                    publish_plugin_preload_status();
                }

                std::string failure_summary;
                std::size_t failure_count = 0;
                {
                    std::lock_guard lock(g_plugin_preload.mutex);
                    for (const auto& result : g_plugin_preload.results) {
                        if (result.success)
                            continue;
                        if (!failure_summary.empty())
                            failure_summary += ", ";
                        failure_summary += result.name;
                        ++failure_count;
                    }
                }

                const std::string final_stage = !rejected_manifests.empty()
                                                    ? "Plugin issue|manifest|" + rejected_manifests.front()
                                                : !failed_plugin.empty()
                                                    ? "Plugin issue|" + failed_reason + "|" + failed_plugin
                                                : failure_count == 0
                                                    ? std::format("Loaded {}/{} plugins",
                                                                  to_load.size(), to_load.size())
                                                    : std::format(
                                                          "Loaded {}/{} plugins; failed: {}",
                                                          to_load.size() - failure_count,
                                                          to_load.size(), failure_summary);
                finish_plugin_preload(
                    PluginPreloadState::Completed, final_stage, true);
            } catch (const std::exception& error) {
                LOG_ERROR("Plugin preload coordinator failed: {}", error.what());
                finish_plugin_preload(
                    g_plugin_preload.stop_requested.load(std::memory_order_acquire)
                        ? PluginPreloadState::Cancelled
                        : PluginPreloadState::Completed,
                    std::format("Plugin loading stopped: {}", error.what()),
                    false);
            } catch (...) {
                LOG_ERROR("Plugin preload coordinator failed with an unknown error");
                finish_plugin_preload(
                    g_plugin_preload.stop_requested.load(std::memory_order_acquire)
                        ? PluginPreloadState::Cancelled
                        : PluginPreloadState::Completed,
                    "Plugin loading stopped with an unknown error",
                    false);
            }
        }

        bool claim_plugin_preload() {
            auto expected = PluginPreloadState::NotStarted;
            if (!g_plugin_preload.state.compare_exchange_strong(
                    expected, PluginPreloadState::Discovering,
                    std::memory_order_acq_rel)) {
                return false;
            }

            g_plugin_preload.stop_requested.store(false, std::memory_order_release);
            {
                std::lock_guard lock(g_plugin_preload.mutex);
                g_plugin_preload.owner_thread = {};
                g_plugin_preload.phase = "idle";
                g_plugin_preload.current_plugin.clear();
                g_plugin_preload.detail = "Discovering plugins";
                g_plugin_preload.attempted = 0;
                g_plugin_preload.total = 0;
                g_plugin_preload.results.clear();
            }
            publish_plugin_preload_status();
            return true;
        }

        bool start_plugin_preload_worker() {
            if (!claim_plugin_preload())
                return false;

            std::string start_error;
            bool worker_started = false;
            {
                std::lock_guard lock(g_plugin_preload.mutex);
                try {
                    g_plugin_preload.worker = std::jthread([] {
                        run_plugin_preload_pipeline();
                    });
                    worker_started = true;
                } catch (const std::exception& error) {
                    start_error = error.what();
                }
            }

            if (!worker_started) {
                if (start_error.empty())
                    start_error = "unknown thread creation error";
                LOG_ERROR("Failed to start plugin preload worker: {}", start_error);
                finish_plugin_preload(
                    PluginPreloadState::Cancelled,
                    std::format("Plugin loading could not start: {}", start_error),
                    false);
                return false;
            }
            return true;
        }

    } // namespace

    std::filesystem::path get_user_packages_dir() {
        return PackageManager::instance().site_packages_dir();
    }

    namespace {
        lfs::Error make_init_status_error(const PyStatus& status) {
            return lfs::make_error({
                .code = lfs::ErrorCode::Unavailable,
                .domain = lfs::ErrorDomain::Python,
                .severity = lfs::Severity::Error,
                .user_message = "Python runtime failed to initialize; plugins are disabled.",
                .detail = status.err_msg ? status.err_msg : "unknown",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        lfs::Error make_forced_init_failure_error() {
            return lfs::make_error({
                .code = lfs::ErrorCode::Unavailable,
                .domain = lfs::ErrorDomain::Python,
                .severity = lfs::Severity::Error,
                .user_message = "Python runtime failed to initialize; plugins are disabled.",
                .detail = "forced initialization failure (test-only)",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        lfs::Error python_bridge_failure_error_or_default() {
            std::lock_guard lock(g_python_bridge_failure_mutex);
            if (g_python_bridge_failure_error)
                return *g_python_bridge_failure_error;
            return lfs::make_error({
                .code = lfs::ErrorCode::Unavailable,
                .domain = lfs::ErrorDomain::Python,
                .severity = lfs::Severity::Error,
                .user_message = "Python runtime failed to initialize; plugins are disabled.",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        void latch_init_failure(lfs::Error error) {
            const bool first = !g_py_init_failure_reported.exchange(true, std::memory_order_acq_rel);
            {
                std::lock_guard lock(g_py_init_error_mutex);
                g_py_init_error = error;
            }
            g_py_init_state.store(PyInitState::Failed, std::memory_order_release);
            if (first) {
                // One INFO line the GUI-validation harness greps for.
                LOG_INFO("python-init state=Failed: {}", std::string(error.user_message()));
                lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                    .error = std::move(error),
                    .surface = lfs::ErrorSurface::Toast,
                });
            }
        }

        lfs::Status current_init_status() {
            PyInitStatus status = init_state();
            if (status.state == PyInitState::Failed && status.error) {
                return lfs::Status::failure(std::move(*status.error));
            }
            return {};
        }

        void run_python_init_once() {
            std::optional<GilAcquire> external_gil;
            if (!Py_IsInitialized()) {
                PyImport_AppendInittab("_lfs_output", init_capture_module);

                PyConfig config;
                PyConfig_InitPythonConfig(&config);
                config.user_site_directory = 0;
#ifdef LFS_BUILD_PORTABLE
                // Isolate portable bundles from external system PYTHONPATH / PYTHONHOME
                // whose mismatched stdlib or native DLLs can abort or crash embedded Python.
                config.use_environment = 0;
#endif

                const auto python_home = lfs::core::getPythonHome();
                if (!python_home.empty()) {
                    const auto home_wstr = lfs::core::native_fs::native_path(python_home).wstring();
                    PyStatus st = PyConfig_SetString(&config, &config.home, home_wstr.c_str());
                    if (PyStatus_Exception(st)) {
                        LOG_ERROR("Failed to set Python home: {}", st.err_msg ? st.err_msg : "unknown");
                        PyConfig_Clear(&config);
                        latch_init_failure(make_init_status_error(st));
                        return;
                    }
                }

                PyStatus status = Py_InitializeFromConfig(&config);
                PyConfig_Clear(&config);
                if (PyStatus_Exception(status)) {
                    LOG_ERROR("Failed to initialize Python: {}",
                              status.err_msg ? status.err_msg : "unknown");
                    latch_init_failure(make_init_status_error(status));
                    return;
                }

                g_we_initialized_python = true;
            } else {
                LOG_WARN("Python already initialized by external code (e.g., .pyd loading)");
                g_we_initialized_python = false;
                // Python entry points may release the GIL before reaching the runner.
                // Restore the caller's ownership on every exit, including failures.
                external_gil.emplace();
            }

            register_output_module_post_init();

            // Add user site-packages to sys.path
            std::filesystem::path user_packages = get_user_packages_dir();
            if (!lfs::core::native_fs::exists(user_packages)) {
                std::error_code ec;
                lfs::core::native_fs::create_directories(user_packages, ec);
                if (ec) {
                    LOG_WARN("Failed to create user packages dir: {}", ec.message());
                }
            }

            PyObject* sys_path = PySys_GetObject("path");
            if (sys_path) {
                prepend_sys_path_once(sys_path, user_packages, "user packages dir");

                const auto python_module_dir = lfs::core::getPythonModuleDir();
                if (!python_module_dir.empty()) {
                    prepend_sys_path_once(sys_path, python_module_dir, "Python module dir");
                } else {
                    const auto exe_dir_utf8 = lfs::core::path_to_utf8(lfs::core::getRuntimeDir());
                    LOG_WARN("Python module 'lichtfeld' not found. Expected a lichtfeld*.so/.pyd in: {}/src/python, {}",
                             exe_dir_utf8, exe_dir_utf8);
                }

#ifdef LFS_DEV_PYTHON_SOURCE_DIR
                prepend_dev_python_source_path(sys_path);
#endif
            }

            bool bridge_ready = false;
            {
                std::lock_guard lock(g_plugin_init_mutex);
                bridge_ready = ensure_python_bridge_ready_locked();
            }

            if (g_we_initialized_python) {
                set_main_thread_state(PyEval_SaveThread());
            }
            set_gil_state_ready(true);
            LOG_DEBUG("GIL released, external_init={}", !g_we_initialized_python);

            if (!bridge_ready) {
                latch_init_failure(python_bridge_failure_error_or_default());
                return;
            }

            g_py_real_init_succeeded.store(true, std::memory_order_release);
            g_py_init_state.store(PyInitState::Ready, std::memory_order_release);
        }
    } // namespace

    PyInitStatus init_state() noexcept {
        PyInitStatus status;
        status.state = g_py_init_state.load(std::memory_order_acquire);
        if (status.state == PyInitState::Failed) {
            std::lock_guard lock(g_py_init_error_mutex);
            status.error = g_py_init_error;
        }
        return status;
    }

    void force_python_init_failure_for_testing(bool should_fail) noexcept {
        g_force_py_init_failure.store(should_fail, std::memory_order_release);
    }

    void reset_python_init_state_for_testing() noexcept {
        g_force_py_init_failure.store(false, std::memory_order_release);
        g_py_init_failure_reported.store(false, std::memory_order_release);
        {
            std::lock_guard lock(g_py_init_error_mutex);
            g_py_init_error.reset();
        }
        g_py_init_state.store(g_py_real_init_succeeded.load(std::memory_order_acquire)
                                  ? PyInitState::Ready
                                  : PyInitState::Uninitialized,
                              std::memory_order_release);
    }

    lfs::Status ensure_initialized() {
        if (g_force_py_init_failure.load(std::memory_order_acquire)) {
            latch_init_failure(make_forced_init_failure_error());
            return current_init_status();
        }
        call_once_py_init([] {
            g_py_init_state.store(PyInitState::Initializing, std::memory_order_release);
            run_python_init_once();
        });
        return current_init_status();
    }

    void ensure_builtin_ui_registered() {
        if (!ensure_initialized()) {
            return;
        }
        if (!can_acquire_gil()) {
            LOG_WARN("Python GIL state not ready, skipping builtin UI registration");
            return;
        }

        const GilAcquire gil;
        std::lock_guard lock(g_plugin_init_mutex);
        if (!ensure_python_bridge_ready_locked()) {
            return;
        }
        ensure_builtin_ui_ready_locked();
    }

    void set_plugin_preload_completion_hook(void (*hook)()) {
        g_plugin_preload_completion_hook.store(hook, std::memory_order_release);
    }

    void set_user_plugin_loading_enabled(const bool enabled) noexcept {
        g_user_plugin_loading_enabled.store(enabled, std::memory_order_release);
#ifdef _WIN32
        (void)_putenv_s("LFS_SAFE_MODE", enabled ? "0" : "1");
#else
        (void)setenv("LFS_SAFE_MODE", enabled ? "0" : "1", 1);
#endif
    }

    bool ensure_plugins_loaded(const bool wait_for_completion) {
        if (!user_plugin_loading_enabled()) {
            LOG_INFO("User plugin loading is disabled for this process");
            return false;
        }
        if (!ensure_initialized()) {
            return false;
        }
        if (!can_acquire_gil()) {
            LOG_WARN("Python GIL state not ready, skipping plugin load");
            return false;
        }
        if (are_plugins_loaded())
            return true;

        if (g_plugin_preload.state.load(std::memory_order_acquire) ==
            PluginPreloadState::NotStarted) {
            if (on_graphics_thread() && !wait_for_completion) {
                start_plugin_preload_worker();
                return are_plugins_loaded();
            }
            if (claim_plugin_preload()) {
                run_plugin_preload_pipeline();
                return are_plugins_loaded();
            }
        }

        const auto state = g_plugin_preload.state.load(std::memory_order_acquire);
        if (plugin_preload_terminal(state))
            return are_plugins_loaded();

        {
            std::lock_guard lock(g_plugin_preload.mutex);
            if (g_plugin_preload.owner_thread == std::this_thread::get_id())
                return true;
        }

        if (on_graphics_thread() && !wait_for_completion) {
            LOG_ERROR("Synchronous plugin load requested on the graphics thread while startup loading is active");
            return false;
        }

        {
            ScopedGilReleaseIfHeld release_gil;
            std::unique_lock lock(g_plugin_preload.mutex);
            g_plugin_preload.cv.wait(lock, [] {
                return plugin_preload_terminal(
                    g_plugin_preload.state.load(std::memory_order_acquire));
            });
        }
        return are_plugins_loaded();
    }

    void preload_user_plugins_async() {
        if (!user_plugin_loading_enabled()) {
            LOG_INFO("Skipping user plugin preload because safe mode is active");
            return;
        }
        if (!lfs::core::environment::flag("LFS_PLUGIN_AUTOLOAD", true))
            return;

        start_plugin_preload_worker();
    }

    bool is_plugin_preload_running() {
        const auto state = g_plugin_preload.state.load(std::memory_order_acquire);
        return state == PluginPreloadState::Discovering ||
               state == PluginPreloadState::Loading;
    }

    bool is_plugin_preload_blocking_python() {
        const auto state = g_plugin_preload.state.load(std::memory_order_acquire);
        if (state != PluginPreloadState::Discovering &&
            state != PluginPreloadState::Loading)
            return false;

        std::lock_guard lock(g_plugin_preload.mutex);
        return g_plugin_preload.phase != "environment" &&
               g_plugin_preload.phase != "dependencies";
    }

    void request_plugin_preload_stop() {
        if (!is_plugin_preload_running())
            return;

        g_plugin_preload.stop_requested.store(true, std::memory_order_release);
        {
            std::lock_guard lock(g_plugin_preload.mutex);
            g_plugin_preload.detail = "Cancelling plugin loading";
        }
        publish_plugin_preload_status();
    }

    bool start_debugpy(const int port) {
        (void)ensure_initialized();

        auto& pm = PackageManager::instance();
        if (!pm.is_installed("debugpy")) {
            LOG_INFO("Installing debugpy...");
            const auto result = pm.install("debugpy");
            if (!result.success) {
                LOG_ERROR("Failed to install debugpy: {}", result.error);
                return false;
            }
            update_python_path();
        }

        int rc;
        {
            const GilAcquire gil;
            const std::string code = std::format("import debugpy; debugpy.listen(('0.0.0.0', {}))", port);
            rc = PyRun_SimpleString(code.c_str());
        }

        if (rc != 0) {
            LOG_ERROR("Failed to start debugpy on port {}", port);
            return false;
        }

        LOG_INFO("debugpy listening on port {}", port);
        return true;
    }

    void join_plugin_preload() {
        request_plugin_preload_stop();

        constexpr auto SHUTDOWN_TIMEOUT = std::chrono::seconds(5);
        std::jthread worker;
        {
            std::unique_lock lock(g_plugin_preload.mutex);
            const bool stopped = g_plugin_preload.cv.wait_for(lock, SHUTDOWN_TIMEOUT, [] {
                const auto state =
                    g_plugin_preload.state.load(std::memory_order_acquire);
                return state == PluginPreloadState::NotStarted ||
                       plugin_preload_terminal(state);
            });
            if (!stopped) {
                const auto plugin = g_plugin_preload.current_plugin;
                const auto phase = g_plugin_preload.phase;
                lock.unlock();
                // The bounded panic path deliberately skips GPU
                // teardown because an in-flight worker could make device sync hang.
                LOG_CRITICAL(
                    "Plugin preload did not stop within {} seconds (plugin='{}', phase='{}'); exiting without Python or GPU teardown",
                    SHUTDOWN_TIMEOUT.count(), plugin, phase);
                lfs::core::flush_and_exit(EXIT_FAILURE);
            }

            if (g_plugin_preload.worker.joinable()) {
                if (g_plugin_preload.worker.get_id() == std::this_thread::get_id()) {
                    // The bounded panic path deliberately skips GPU
                    // teardown because the active worker may still own CUDA work.
                    LOG_CRITICAL(
                        "Plugin preload worker attempted to join itself; exiting without GPU teardown");
                    lfs::core::flush_and_exit(EXIT_FAILURE);
                }
                worker = std::move(g_plugin_preload.worker);
            }
        }
        if (worker.joinable())
            worker.join();
    }

    void finalize() {
        join_plugin_preload();

        if (!Py_IsInitialized()) {
            return;
        }

        set_gil_state_ready(false);

        if (get_main_thread_state()) {
            acquire_gil_main_thread();
        } else {
            LOG_WARN("No saved thread state, using PyGILState_Ensure");
            PyGILState_Ensure();
        }

        // Clear all callbacks that hold Python objects (nanobind::object)
        // This must be done while GIL is held since nanobind::object
        // destructor decrements Python reference counts
        lfs::training::ControlBoundary::instance().clear_all();

        // Clear animation callbacks if set
        clear_frame_callback();
        clear_scene_time_callback();

        // Clear Python UI registries that hold nb::object references
        // These singletons would otherwise destroy nb::objects during
        // static destruction, after Python is gone
        invoke_python_cleanup();

        PyGC_Collect();

        // Skip Py_FinalizeEx() - nanobind static destructors need Python alive
    }

    void install_output_redirect() {
        call_once_redirect([] {
            const GilAcquire gil;
            redirect_output();
        });
    }

    static std::thread g_repl_thread;
    static std::atomic<bool> g_repl_running{false};
    static std::atomic<int> g_repl_read_fd{-1};
    static std::atomic<int> g_repl_write_fd{-1};

    static void close_fd(int fd) {
        if (fd < 0)
            return;
#ifdef _WIN32
        _close(fd);
#else
        ::close(fd);
#endif
    }

    void start_embedded_repl(int read_fd, int write_fd) {
        stop_embedded_repl();
        (void)ensure_initialized();

        auto& pm = PackageManager::instance();
        if (!pm.is_installed("ptpython")) {
            LOG_INFO("Installing ptpython...");
            const auto result = pm.install("ptpython");
            if (!result.success) {
                LOG_WARN("Failed to install ptpython: {} (falling back to code.interact)", result.error);
            } else {
                update_python_path();
            }
        }

        g_repl_read_fd = read_fd;
        g_repl_write_fd = write_fd;
        g_repl_running = true;

        g_repl_thread = std::thread([read_fd, write_fd]() {
            {
                const GilAcquire gil;
                install_output_redirect();

                SceneContextGuard ctx(get_application_scene());

                const std::string setup = std::format(R"(
import sys, os, atexit

_repl_read_fd = {}
_repl_write_fd = {}
_repl_in  = os.fdopen(os.dup(_repl_read_fd), 'r', buffering=1)
_repl_out = os.fdopen(os.dup(_repl_write_fd), 'w', buffering=1)

_saved_stdin  = sys.stdin
_saved_stdout = sys.stdout
_saved_stderr = sys.stderr
sys.stdin  = _repl_in
sys.stdout = _repl_out
sys.stderr = _repl_out

import lichtfeld as lf
_repl_locals = {{"lf": lf, "__name__": "__console__", "__doc__": None}}

_histroot = os.environ.get(
    "LFS_RESOLVED_DATA_DIR",
    os.path.join(os.path.expanduser("~"), ".lichtfeld"),
)
_histfile = os.path.join(_histroot, "repl_history")
os.makedirs(os.path.dirname(_histfile), exist_ok=True)

_used_ptpython = False
try:
    from ptpython.repl import embed as _pt_embed
    from prompt_toolkit.output.vt100 import Vt100_Output
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.application import create_app_session

    _pt_output = Vt100_Output(_repl_out, get_size=lambda: Size(rows=24, columns=80), enable_cpr=False)
    _pt_input = None
    if not _repl_in.isatty():
        from prompt_toolkit.input.vt100 import Vt100Input
        _pt_input = Vt100Input(_repl_in)

    _used_ptpython = True
    with create_app_session(input=_pt_input, output=_pt_output):
        _pt_embed(
            globals=_repl_locals,
            locals=_repl_locals,
            history_filename=_histfile,
            title="LichtFeld Python Console",
        )
except ImportError:
    pass
except SystemExit:
    pass

if not _used_ptpython:
    try:
        import readline
    except ImportError:
        readline = None
    if readline is not None:
        import rlcompleter
        readline.set_completer(rlcompleter.Completer(_repl_locals).complete)
        readline.parse_and_bind("tab: complete")
        readline.set_history_length(1000)
        try:
            readline.read_history_file(_histfile)
        except FileNotFoundError:
            pass
        atexit.register(readline.write_history_file, _histfile)
    try:
        import code
        code.interact(banner="LichtFeld Python Console", local=_repl_locals, exitmsg="")
    except SystemExit:
        pass

sys.stdin  = _saved_stdin
sys.stdout = _saved_stdout
sys.stderr = _saved_stderr
_repl_in.close()
_repl_out.close()
)",
                                                      read_fd, write_fd);

                PyRun_SimpleString(setup.c_str());
            }

            close_fd(read_fd);
            close_fd(write_fd);
            g_repl_read_fd = -1;
            g_repl_write_fd = -1;
            g_repl_running = false;
            LOG_INFO("Embedded REPL thread exited");
        });
    }

    void stop_embedded_repl() {
        if (g_repl_running.load()) {
            const int rfd = g_repl_read_fd.load();
            const int wfd = g_repl_write_fd.load();
            if (rfd >= 0) {
                close_fd(rfd);
                g_repl_read_fd = -1;
            }
            if (wfd >= 0 && wfd != rfd) {
                close_fd(wfd);
                g_repl_write_fd = -1;
            }
        }
        if (g_repl_thread.joinable()) {
            g_repl_thread.join();
        }
    }

    void update_python_path() {
        const auto packages = get_user_packages_dir();
        if (!lfs::core::native_fs::exists(packages))
            return;

        const GilAcquire gil;

        PyObject* const sys_path = PySys_GetObject("path");
        if (sys_path) {
            const auto path_str = lfs::core::path_to_native_utf8(packages);
            PyObject* const py_path = PyUnicode_FromString(path_str.c_str());
            if (PySequence_Contains(sys_path, py_path) == 0) {
                PyList_Insert(sys_path, 0, py_path);
                LOG_INFO("Added to sys.path: {}", path_str);
            }
            Py_DECREF(py_path);
        }
    }

    lfs::Result<void> run_scripts(const std::vector<std::filesystem::path>& scripts, const bool load_plugins) {
        if (scripts.empty()) {
            return {};
        }

        if (auto status = ensure_initialized(); !status)
            return status;
        if (load_plugins && !ensure_plugins_loaded())
            return lfs::Status::failure(lfs::make_error({
                .code = lfs::ErrorCode::Unavailable,
                .domain = lfs::ErrorDomain::Python,
                .severity = lfs::Severity::Error,
                .user_message = "Plugins are still loading",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));

        const GilAcquire gil;

        // Install output redirect (calls redirect_output() once)
        call_once_redirect([] { redirect_output(); });

        // Add Python module directory (where lichtfeld.so lives) to sys.path
        {
            const auto python_module_dir = lfs::core::getPythonModuleDir();
            if (!python_module_dir.empty()) {
                const auto python_module_dir_utf8 = lfs::core::path_to_native_utf8(python_module_dir);
                PyObject* sys_path = PySys_GetObject("path"); // borrowed
                PyObject* py_path = PyUnicode_FromString(python_module_dir_utf8.c_str());
                PyList_Append(sys_path, py_path);
                Py_DECREF(py_path);
                LOG_DEBUG("Added {} to Python path", python_module_dir_utf8);
            }
        }

        // Pre-import lichtfeld module to catch any initialization errors early
        {
            PyObject* lf_module = import_lichtfeld_module("Failed to pre-import lichtfeld module");
            if (!lf_module) {
                return lfs::Status::failure(lfs::make_error({
                    .code = lfs::ErrorCode::Unavailable,
                    .domain = lfs::ErrorDomain::Python,
                    .severity = lfs::Severity::Error,
                    .user_message = "Failed to import lichtfeld module - see startup log for traceback",
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }
            Py_DECREF(lf_module);
            LOG_INFO("Successfully pre-imported lichtfeld module");
        }

        for (const auto& script : scripts) {
            const auto script_utf8 = lfs::core::path_to_utf8(script);
            if (!lfs::core::native_fs::exists(script)) {
                return lfs::Status::failure(lfs::make_error({
                    .code = lfs::ErrorCode::NotFound,
                    .domain = lfs::ErrorDomain::IO,
                    .severity = lfs::Severity::Error,
                    .user_message = std::format("Python script not found: {}", script_utf8),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }

            // Ensure script directory is on sys.path
            const auto parent_utf8 = lfs::core::path_to_native_utf8(script.parent_path());
            if (!parent_utf8.empty()) {
                PyObject* sys_path = PySys_GetObject("path"); // borrowed ref
                PyObject* py_parent = PyUnicode_FromString(parent_utf8.c_str());
                if (sys_path && py_parent) {
                    PyList_Append(sys_path, py_parent);
                }
                Py_XDECREF(py_parent);
            }

#ifdef _WIN32
            FILE* const fp = _wfopen(lfs::core::native_fs::native_path(script.wstring().c_str()).c_str(), L"r");
#else
            FILE* const fp = fopen(script.c_str(), "r");
#endif
            if (!fp) {
                return lfs::Status::failure(lfs::make_error({
                    .code = lfs::ErrorCode::NotFound,
                    .domain = lfs::ErrorDomain::IO,
                    .severity = lfs::Severity::Error,
                    .user_message = std::format("Failed to open Python script: {}", script_utf8),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }

            LOG_INFO("Executing Python script: {}", script_utf8);
            PyObject* main = PyImport_AddModule("__main__");             // borrowed
            PyObject* globals = main ? PyModule_GetDict(main) : nullptr; // borrowed
            PyObject* filename = PyUnicode_FromString(script_utf8.c_str());
            PyObject* previous_file = globals ? PyDict_GetItemString(globals, "__file__") : nullptr;
            Py_XINCREF(previous_file);
            const bool installed_file = globals && filename && PyDict_SetItemString(globals, "__file__", filename) == 0;
            Py_XDECREF(filename);
            PyObject* result = nullptr;
            if (installed_file)
                result = PyRun_FileExFlags(fp, script_utf8.c_str(), Py_file_input, globals, globals, 1, nullptr);
            else
                std::fclose(fp);
            int rc = result ? 0 : -1;
            Py_XDECREF(result);
            if (!result && PyErr_ExceptionMatches(PyExc_SystemExit)) {
                PyObject *type = nullptr, *value = nullptr, *traceback = nullptr;
                PyErr_Fetch(&type, &value, &traceback);
                PyErr_NormalizeException(&type, &value, &traceback);
                PyObject* code = value ? PyObject_GetAttrString(value, "code") : nullptr;
                if (code == Py_None || (code && PyLong_Check(code) && PyLong_AsLongLong(code) == 0 && !PyErr_Occurred()))
                    rc = 0;
                else {
                    PyErr_Clear();
                    PyObject* description = code ? PyObject_Str(code) : nullptr;
                    const char* message = description ? PyUnicode_AsUTF8(description) : nullptr;
                    LOG_ERROR("Python script requested exit {}: {}", message ? message : "unknown", script_utf8);
                    Py_XDECREF(description);
                }
                Py_XDECREF(code);
                Py_XDECREF(type);
                Py_XDECREF(value);
                Py_XDECREF(traceback);
                PyErr_Clear();
            } else if (!result) {
                PyErr_Print();
            }
            if (installed_file) {
                if (previous_file)
                    PyDict_SetItemString(globals, "__file__", previous_file);
                else
                    PyDict_DelItemString(globals, "__file__");
                PyErr_Clear();
            }
            Py_XDECREF(previous_file);
            if (rc != 0) {
                return lfs::Status::failure(lfs::make_error({
                    .code = lfs::ErrorCode::Internal,
                    .domain = lfs::ErrorDomain::Python,
                    .severity = lfs::Severity::Error,
                    .user_message = std::format("Python script failed: {} (rc={})", script_utf8, rc),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }

            LOG_INFO("Python script completed: {}", script_utf8);
        }

        return {};
    }

    enum class PythonFormatMode {
        Strict,
        Cleanup,
    };

    FormatResult format_python_code_impl(const std::string& code, const PythonFormatMode mode) {
        if (code.empty())
            return {code, "", true};

        if (mode == PythonFormatMode::Strict) {
            const auto buffer_analysis = analyze_python_buffer(code);
            if (!buffer_analysis.clean()) {
                return {code, buffer_analysis.summary, false};
            }

            (void)ensure_initialized();
            {
                const GilAcquire gil;
                if (const auto compile_error = compile_python_buffer_error(code); !compile_error.empty()) {
                    return {code, compile_error, false};
                }
            }
        }

        auto& pm = PackageManager::instance();
        if (!pm.is_installed("black")) {
            if (!pm.ensure_venv()) {
                LOG_ERROR("Failed to create venv for black");
                return {code, "Failed to create venv for black", false};
            }
            LOG_INFO("Installing black...");
            const auto install_result = pm.install("black");
            if (!install_result.success) {
                LOG_ERROR("Failed to install black: {}", install_result.error);
                return {code, install_result.error, false};
            }
            update_python_path();
        }

        (void)ensure_initialized();
        const GilAcquire gil;

        static constexpr const char* FORMAT_CODE = R"(
def _lfs_format_code(code, comment_preamble):
    import importlib
    import re
    import textwrap
    importlib.invalidate_caches()
    try:
        import black
    except ImportError as e:
        return (None, f"ImportError: {e}")

    def _looks_like_code_line(stripped):
        if not stripped:
            return False
        if stripped.startswith('#'):
            return True
        if stripped.startswith((
            'import ', 'from ', 'def ', 'class ', '@',
            'if ', 'for ', 'while ', 'try', 'with ',
            'async ', 'match ', 'case ', 'return ',
            'raise ', 'pass', 'break', 'continue',
            'global ', 'nonlocal ', 'assert ', 'yield ',
            'del ', 'elif ', 'else:', 'except', 'finally:'
        )):
            return True
        if stripped[:1] in ('"', "'", '(', '[', '{'):
            return True
        if re.match(r'[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\s*[:=([{.]', stripped):
            return True
        return False

    def _comment_leading_preamble(source):
        lines = source.split('\n')
        changed = False
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            if _looks_like_code_line(stripped):
                break
            indent = line[:len(line) - len(line.lstrip(' '))]
            lines[i] = indent + '# ' + stripped
            changed = True
        return ('\n'.join(lines), changed)

    def _indent_width(line):
        return len(line) - len(line.lstrip(' '))

    def _previous_significant_line(lines, idx):
        for j in range(idx - 1, -1, -1):
            stripped = lines[j].strip()
            if stripped and not stripped.startswith('#'):
                return j, stripped
        return None, ''

    def _expected_indent(lines, idx):
        prev_idx, prev_stripped = _previous_significant_line(lines, idx)
        if prev_idx is None:
            return 0
        prev_indent = _indent_width(lines[prev_idx])
        if prev_stripped.endswith(':'):
            return prev_indent + 4
        return prev_indent

    def _repair_indentation(source):
        lines = source.split('\n')
        changed = False

        def _block_boundary(start_idx, header_indent):
            blank_seen = False
            for k in range(start_idx, len(lines)):
                stripped = lines[k].strip()
                if not stripped:
                    blank_seen = True
                    continue

                indent = _indent_width(lines[k])
                if k > start_idx and indent <= header_indent:
                    if stripped.startswith(('def ', 'class ', '@')):
                        return k
                    if blank_seen and not stripped.startswith((
                            'return ', 'raise ', 'pass', 'break', 'continue',
                            'elif ', 'else:', 'except', 'finally:'
                    )):
                        return k
            return len(lines)

        for _ in range(len(lines)):
            try:
                compile('\n'.join(lines), '<lfs_formatter>', 'exec')
                return ('\n'.join(lines), changed)
            except IndentationError as err:
                lineno = getattr(err, 'lineno', None)
                if lineno is None:
                    break

                idx = lineno - 1
                if idx < 0 or idx >= len(lines):
                    break

                stripped = lines[idx].lstrip()
                if not stripped:
                    break

                msg = str(err)
                target_indent = _expected_indent(lines, idx)

                if 'expected an indented block' in msg:
                    prev_idx, prev_stripped = _previous_significant_line(lines, idx)
                    if prev_idx is not None and prev_stripped.startswith(('def ', 'class ')):
                        header_indent = _indent_width(lines[prev_idx])
                        prefix = ' ' * (header_indent + 4)
                        block_end = _block_boundary(idx, header_indent)
                        for k in range(idx, block_end):
                            if lines[k].strip():
                                lines[k] = prefix + lines[k]
                        changed = True
                        continue
                    target_indent = max(target_indent, 4)
                elif 'unexpected indent' not in msg and \
                        'unindent does not match any outer indentation level' not in msg:
                    break

                new_line = (' ' * target_indent) + stripped
                if new_line == lines[idx]:
                    break

                lines[idx] = new_line
                changed = True
            except SyntaxError:
                break

        return ('\n'.join(lines), changed)

    # Normalize unicode characters that break parsing (from copy-paste)
    replacements = {
        '\u201c': '"', '\u201d': '"',  # Smart double quotes
        '\u2018': "'", '\u2019': "'",  # Smart single quotes
        '\u2212': '-',                  # Unicode minus
        '\u2013': '-', '\u2014': '-',  # En-dash, em-dash
        '\u00a0': ' ',                  # Non-breaking space
        '\u2003': ' ', '\u2002': ' ',  # Em space, en space
        '\u2009': ' ',                  # Thin space
    }
    for old, new in replacements.items():
        code = code.replace(old, new)

    # Normalize line endings and remove trailing whitespace
    code = code.replace('\r\n', '\n').replace('\r', '\n')
    lines = [line.rstrip() for line in code.split('\n')]

    # Remove leading empty lines
    while lines and not lines[0].strip():
        lines.pop(0)

    # Remove trailing empty lines
    while lines and not lines[-1].strip():
        lines.pop()

    if not lines:
        return (code, None)

    # Convert tabs to spaces consistently
    cleaned = '\n'.join(line.replace('\t', '    ') for line in lines)
    if comment_preamble:
        cleaned, _ = _comment_leading_preamble(cleaned)

    try:
        return (black.format_str(cleaned, mode=black.Mode()), None)
    except Exception as first_error:
        repaired, changed = _repair_indentation(cleaned)
        if changed and repaired != cleaned:
            try:
                return (black.format_str(repaired, mode=black.Mode()), None)
            except Exception:
                pass

        non_empty = [line for line in cleaned.split('\n') if line.strip()]
        first_non_empty = non_empty[0] if non_empty else ''
        dedented = textwrap.dedent(cleaned)

        # Only try to dedent when the snippet itself starts indented.
        if first_non_empty[:1].isspace() and dedented != cleaned:
            try:
                return (black.format_str(dedented, mode=black.Mode()), None)
            except Exception as dedent_error:
                return (None, str(dedent_error))

        return (None, str(first_error))
)";

        PyRun_SimpleString(FORMAT_CODE);

        PyObject* const main_module = PyImport_AddModule("__main__");
        if (!main_module) {
            return {code, "Failed to get __main__ module", false};
        }

        PyObject* const main_dict = PyModule_GetDict(main_module);
        PyObject* const format_func = PyDict_GetItemString(main_dict, "_lfs_format_code");
        if (!format_func || !PyCallable_Check(format_func)) {
            return {code, "Format function not found", false};
        }

        FormatResult result{code, "", false};
        PyObject* const py_code = PyUnicode_FromString(code.c_str());
        if (!py_code) {
            result.error = consume_python_error_detailed();
            return result;
        }
        // Strict input already compiled, so a leading line is code even when the preamble heuristic misses it.
        PyObject* const comment_preamble = mode == PythonFormatMode::Cleanup ? Py_True : Py_False;
        PyObject* const py_result = PyObject_CallFunctionObjArgs(format_func, py_code, comment_preamble, nullptr);
        Py_DECREF(py_code);

        if (!py_result) {
            result.error = consume_python_error_detailed();
            return result;
        }

        if (PyTuple_Check(py_result) && PyTuple_Size(py_result) == 2) {
            PyObject* formatted = PyTuple_GetItem(py_result, 0);
            PyObject* error = PyTuple_GetItem(py_result, 1);

            if (formatted && PyUnicode_Check(formatted)) {
                const char* const str = PyUnicode_AsUTF8(formatted);
                if (str) {
                    result.code = str;
                    result.success = true;
                }
            }

            if (error && !Py_IsNone(error) && PyUnicode_Check(error)) {
                const char* const err = PyUnicode_AsUTF8(error);
                if (err) {
                    result.error = err;
                    result.success = false;
                }
            }

            Py_DECREF(py_result);
        } else {
            result.error = std::format("Format function returned unexpected result of type {}",
                                       Py_TYPE(py_result)->tp_name ? Py_TYPE(py_result)->tp_name : "<unknown>");
            Py_DECREF(py_result);
        }

        return result;
    }

    FormatResult format_python_code(const std::string& code) {
        return format_python_code_impl(code, PythonFormatMode::Strict);
    }

    FormatResult clean_python_code(const std::string& code) {
        return format_python_code_impl(code, PythonFormatMode::Cleanup);
    }

    // Frame callback for animations
    static std::function<void(float)> g_frame_callback;
    static std::mutex g_frame_mutex;
    static std::chrono::steady_clock::time_point g_frame_callback_deadline{};
    static bool g_frame_callback_warn_on_expiry = false;
    static bool g_frame_callback_deprecation_logged = false;

    void set_frame_callback(std::function<void(float)> callback, const std::optional<double> duration_s) {
        std::function<void(float)> old_callback;
        {
            std::lock_guard lock(g_frame_mutex);
            old_callback.swap(g_frame_callback);
            g_frame_callback = std::move(callback);
            g_frame_callback_warn_on_expiry = !duration_s.has_value();
            const auto duration = std::chrono::duration<double>(duration_s.value_or(10.0));
            g_frame_callback_deadline = std::chrono::steady_clock::now() +
                                        std::chrono::duration_cast<std::chrono::steady_clock::duration>(duration);
        }
    }

    void clear_frame_callback() {
        std::function<void(float)> old_callback;
        {
            std::lock_guard lock(g_frame_mutex);
            old_callback.swap(g_frame_callback);
            g_frame_callback_deadline = {};
            g_frame_callback_warn_on_expiry = false;
        }
    }

    bool has_frame_callback() {
        std::function<void(float)> expired_callback;
        bool has_callback = false;
        {
            std::lock_guard lock(g_frame_mutex);
            if (g_frame_callback && g_frame_callback_deadline != std::chrono::steady_clock::time_point{} &&
                std::chrono::steady_clock::now() >= g_frame_callback_deadline) {
                expired_callback.swap(g_frame_callback);
                g_frame_callback_deadline = {};
                if (g_frame_callback_warn_on_expiry && !g_frame_callback_deprecation_logged) {
                    g_frame_callback_deprecation_logged = true;
                    LOG_WARN("Python frame callback expired after 10 seconds; pass duration_s to set_frame_callback");
                }
                g_frame_callback_warn_on_expiry = false;
            }
            has_callback = g_frame_callback != nullptr;
        }
        return has_callback;
    }

    void tick_frame_callback(float dt) {
        std::function<void(float)> cb;
        {
            std::lock_guard lock(g_frame_mutex);
            cb = g_frame_callback;
        }
        if (cb) {
            const GilAcquire gil;
            try {
                cb(dt);
            } catch (const std::exception& e) {
                LOG_ERROR("Frame callback error: {}", e.what());
            }
        }
    }

    // Scene-time callback for deterministic animations
    static std::function<void(float)> g_scene_time_callback;
    static std::mutex g_scene_time_mutex;

    void set_scene_time_callback(std::function<void(float)> callback) {
        std::function<void(float)> old_callback;
        {
            std::lock_guard lock(g_scene_time_mutex);
            old_callback.swap(g_scene_time_callback);
            g_scene_time_callback = std::move(callback);
        }
    }

    void clear_scene_time_callback() {
        std::function<void(float)> old_callback;
        {
            std::lock_guard lock(g_scene_time_mutex);
            old_callback.swap(g_scene_time_callback);
        }
    }

    bool has_scene_time_callback() {
        std::lock_guard lock(g_scene_time_mutex);
        return g_scene_time_callback != nullptr;
    }

    void tick_scene_time_callback(float clip_time) {
        std::function<void(float)> cb;
        {
            std::lock_guard lock(g_scene_time_mutex);
            cb = g_scene_time_callback;
        }
        if (cb) {
            const GilAcquire gil;
            try {
                cb(clip_time);
            } catch (const std::exception& e) {
                LOG_ERROR("Scene-time callback error: {}", e.what());
            }
        }
    }

    CapabilityResult invoke_capability(const std::string& name, const std::string& args_json) {
        (void)ensure_initialized();
        if (!ensure_plugins_loaded())
            return {false, "", "Plugins are still loading"};
        const GilAcquire gil;
        CapabilityResult result;

        PyObject* lichtfeld = import_lichtfeld_module("Failed to import lichtfeld while invoking capability");
        if (!lichtfeld) {
            return {false, "", "Failed to import lichtfeld"};
        }
        Py_DECREF(lichtfeld);

        PyObject* lfs_plugins = PyImport_ImportModule("lfs_plugins");
        if (!lfs_plugins) {
            PyErr_Print();
            return {false, "", "Failed to import lfs_plugins"};
        }

        PyObject* registry_class = PyObject_GetAttrString(lfs_plugins, "CapabilityRegistry");
        if (!registry_class) {
            Py_DECREF(lfs_plugins);
            return {false, "", "CapabilityRegistry not found"};
        }

        PyObject* instance_method = PyObject_GetAttrString(registry_class, "instance");
        PyObject* registry = PyObject_CallNoArgs(instance_method);
        Py_DECREF(instance_method);
        Py_DECREF(registry_class);

        if (!registry) {
            Py_DECREF(lfs_plugins);
            return {false, "", "Failed to get capability registry instance"};
        }

        PyObject* json_module = PyImport_ImportModule("json");
        PyObject* loads = PyObject_GetAttrString(json_module, "loads");
        PyObject* dumps = PyObject_GetAttrString(json_module, "dumps");
        PyObject* py_args_str = PyUnicode_FromString(args_json.c_str());
        PyObject* args_dict = PyObject_CallOneArg(loads, py_args_str);
        Py_DECREF(py_args_str);

        if (!args_dict) {
            PyErr_Clear();
            args_dict = PyDict_New();
        }

        PyObject* invoke_method = PyObject_GetAttrString(registry, "invoke");
        PyObject* py_name = PyUnicode_FromString(name.c_str());
        PyObject* py_result = PyObject_CallFunctionObjArgs(invoke_method, py_name, args_dict, nullptr);
        Py_DECREF(py_name);
        Py_DECREF(args_dict);
        Py_DECREF(invoke_method);

        if (py_result && PyDict_Check(py_result)) {
            PyObject* success = PyDict_GetItemString(py_result, "success");
            result.success = success && PyObject_IsTrue(success);

            if (!result.success) {
                PyObject* error = PyDict_GetItemString(py_result, "error");
                if (error && PyUnicode_Check(error)) {
                    result.error = PyUnicode_AsUTF8(error);
                }
            }

            PyObject* json_str = PyObject_CallOneArg(dumps, py_result);
            if (json_str) {
                result.result_json = PyUnicode_AsUTF8(json_str);
                Py_DECREF(json_str);
            }
            Py_DECREF(py_result);
        } else {
            if (PyErr_Occurred())
                PyErr_Print();
            result = {false, "", "Capability invocation failed"};
        }

        Py_DECREF(dumps);
        Py_DECREF(loads);
        Py_DECREF(json_module);
        Py_DECREF(registry);
        Py_DECREF(lfs_plugins);
        return result;
    }

    bool has_capability(const std::string& name) {
        (void)ensure_initialized();
        if (!ensure_plugins_loaded())
            return false;
        const GilAcquire gil;
        bool result = false;

        PyObject* lfs_plugins = PyImport_ImportModule("lfs_plugins");
        if (lfs_plugins) {
            PyObject* registry_class = PyObject_GetAttrString(lfs_plugins, "CapabilityRegistry");
            if (registry_class) {
                PyObject* instance_method = PyObject_GetAttrString(registry_class, "instance");
                PyObject* registry = PyObject_CallNoArgs(instance_method);
                if (registry) {
                    PyObject* has_method = PyObject_GetAttrString(registry, "has");
                    PyObject* py_name = PyUnicode_FromString(name.c_str());
                    PyObject* py_result = PyObject_CallOneArg(has_method, py_name);
                    if (py_result) {
                        result = PyObject_IsTrue(py_result);
                        Py_DECREF(py_result);
                    }
                    Py_DECREF(py_name);
                    Py_DECREF(has_method);
                    Py_DECREF(registry);
                }
                Py_DECREF(instance_method);
                Py_DECREF(registry_class);
            }
            Py_DECREF(lfs_plugins);
        }

        return result;
    }

    std::vector<CapabilityInfo> list_capabilities() {
        std::vector<CapabilityInfo> result;
        (void)ensure_initialized();
        if (!ensure_plugins_loaded())
            return result;
        const GilAcquire gil;

        PyObject* lfs_plugins = PyImport_ImportModule("lfs_plugins");
        if (lfs_plugins) {
            PyObject* registry_class = PyObject_GetAttrString(lfs_plugins, "CapabilityRegistry");
            if (registry_class) {
                PyObject* instance_method = PyObject_GetAttrString(registry_class, "instance");
                PyObject* registry = PyObject_CallNoArgs(instance_method);
                if (registry) {
                    PyObject* list_method = PyObject_GetAttrString(registry, "list_all");
                    PyObject* caps = PyObject_CallNoArgs(list_method);
                    if (caps && PyList_Check(caps)) {
                        const Py_ssize_t n = PyList_Size(caps);
                        for (Py_ssize_t i = 0; i < n; ++i) {
                            PyObject* cap = PyList_GetItem(caps, i);
                            CapabilityInfo info;

                            PyObject* name = PyObject_GetAttrString(cap, "name");
                            if (name && PyUnicode_Check(name))
                                info.name = PyUnicode_AsUTF8(name);
                            Py_XDECREF(name);

                            PyObject* desc = PyObject_GetAttrString(cap, "description");
                            if (desc && PyUnicode_Check(desc))
                                info.description = PyUnicode_AsUTF8(desc);
                            Py_XDECREF(desc);

                            PyObject* plugin = PyObject_GetAttrString(cap, "plugin_name");
                            if (plugin && PyUnicode_Check(plugin))
                                info.plugin_name = PyUnicode_AsUTF8(plugin);
                            Py_XDECREF(plugin);

                            result.push_back(info);
                        }
                        Py_DECREF(caps);
                    }
                    Py_DECREF(list_method);
                    Py_DECREF(registry);
                }
                Py_DECREF(instance_method);
                Py_DECREF(registry_class);
            }
            Py_DECREF(lfs_plugins);
        }

        return result;
    }

    void reset_slam_project() {
        if (!Py_IsInitialized())
            return;
        const GilAcquire gil;
        if (auto* cap_mod = PyDict_GetItemString(PyImport_GetModuleDict(), "lfs_plugins.capture")) {
            auto* res = PyObject_CallMethod(cap_mod, "reset_for_new_project", nullptr);
            if (!res) {
                PyErr_Print();
                LOG_ERROR("Failed to reset Capture for the new project");
            }
            Py_XDECREF(res);
        }
        auto* module = PyDict_GetItemString(PyImport_GetModuleDict(), "lfs_plugins.slam_panel");
        if (!module)
            return;
        auto* result = PyObject_CallMethod(module, "reset_project", nullptr);
        if (!result) {
            PyErr_Print();
            LOG_ERROR("Failed to reset Camera Tracking for the new project");
        }
        Py_XDECREF(result);
    }

    namespace {
        // The GIL must be held.
        bool query_legacy_capture_windows(PyObject* const capture_module) {
            PyObject* const preference = PyObject_GetAttrString(capture_module, "use_legacy_windows");
            if (!preference) {
                PyErr_Clear();
                return false;
            }
            bool legacy = false;
            if (PyCallable_Check(preference)) {
                if (PyObject* const result = PyObject_CallNoArgs(preference)) {
                    legacy = PyObject_IsTrue(result) == 1;
                    Py_DECREF(result);
                }
                PyErr_Clear();
            }
            Py_DECREF(preference);
            return legacy;
        }
    } // namespace

    bool uses_legacy_capture_windows() {
        if (!can_acquire_gil())
            return false;
        const GilAcquire gil;
        PyObject* const capture_module = PyImport_ImportModule("lfs_plugins.capture");
        if (!capture_module) {
            PyErr_Clear();
            return false;
        }
        const bool legacy = query_legacy_capture_windows(capture_module);
        Py_DECREF(capture_module);
        return legacy;
    }

    bool open_slam_capture(const std::filesystem::path& path,
                           const bool auto_start,
                           const std::filesystem::path& output_path) {
        return open_slam_capture(std::vector<std::filesystem::path>{path}, auto_start, output_path);
    }

    bool open_slam_capture(const std::vector<std::filesystem::path>& paths,
                           const bool auto_start,
                           const std::filesystem::path& output_path,
                           const std::filesystem::path& calibration_path,
                           const std::vector<std::filesystem::path>& mask_paths,
                           const bool append_videos, const bool extraction) {
        if (paths.empty() && calibration_path.empty() && mask_paths.empty())
            return false;
        if (const auto init = ensure_initialized(); !init) {
            LOG_ERROR("Cannot open SLAM capture: Python initialization failed");
            return false;
        }
        ensure_builtin_ui_registered();
        const GilAcquire gil;

        auto make_path_arg = [&]() -> PyObject* {
            if (paths.empty())
                return PyUnicode_FromString("");
            if (paths.size() == 1) {
                const std::string path_utf8 = lfs::core::path_to_utf8(paths.front());
                return PyUnicode_FromStringAndSize(path_utf8.data(), static_cast<Py_ssize_t>(path_utf8.size()));
            }
            PyObject* list = PyList_New(static_cast<Py_ssize_t>(paths.size()));
            for (size_t i = 0; i < paths.size(); ++i) {
                const std::string utf8 = lfs::core::path_to_utf8(paths[i]);
                PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i),
                                PyUnicode_FromStringAndSize(utf8.data(), static_cast<Py_ssize_t>(utf8.size())));
            }
            return list;
        };
        const std::string label_utf8 =
            !paths.empty() ? lfs::core::path_to_utf8(paths.front()) : lfs::core::path_to_utf8(calibration_path);
        const std::string output_utf8 = output_path.empty() ? std::string{} : lfs::core::path_to_utf8(output_path);
        const std::string calib_utf8 =
            calibration_path.empty() ? std::string{} : lfs::core::path_to_utf8(calibration_path);

        const bool rig_extraction = extraction && std::ranges::any_of(paths, [](const auto& path) {
                                        return core::is_rig_video_file_extension(core::path_to_utf8(path.extension()));
                                    });
        bool use_legacy = false;
        if (PyObject* cap_mod = PyImport_ImportModule("lfs_plugins.capture")) {
            use_legacy = query_legacy_capture_windows(cap_mod);
            if (!use_legacy || rig_extraction) {
                PyObject* open_fn = PyObject_GetAttrString(cap_mod, "open_capture");
                Py_DECREF(cap_mod);
                if (open_fn && PyCallable_Check(open_fn)) {
                    PyObject* py_args = PyTuple_New(3);
                    PyTuple_SET_ITEM(py_args, 0, make_path_arg());
                    PyTuple_SET_ITEM(py_args, 1, PyBool_FromLong(auto_start ? 1 : 0));
                    PyTuple_SET_ITEM(py_args, 2, PyUnicode_FromStringAndSize(output_utf8.data(), static_cast<Py_ssize_t>(output_utf8.size())));
                    PyObject* py_kwargs = PyDict_New();
                    if (extraction)
                        PyDict_SetItemString(py_kwargs, "extraction", Py_True);
                    if (append_videos)
                        PyDict_SetItemString(py_kwargs, "append_videos", Py_True);
                    if (!calib_utf8.empty()) {
                        PyObject* py_cal = PyUnicode_FromStringAndSize(calib_utf8.data(), static_cast<Py_ssize_t>(calib_utf8.size()));
                        PyDict_SetItemString(py_kwargs, "calibration_path", py_cal);
                        Py_DECREF(py_cal);
                    }
                    if (!mask_paths.empty()) {
                        PyObject* py_masks = PyList_New(static_cast<Py_ssize_t>(mask_paths.size()));
                        for (size_t i = 0; i < mask_paths.size(); ++i) {
                            const std::string m_utf8 = lfs::core::path_to_utf8(mask_paths[i]);
                            PyList_SET_ITEM(py_masks, static_cast<Py_ssize_t>(i),
                                            PyUnicode_FromStringAndSize(m_utf8.data(), static_cast<Py_ssize_t>(m_utf8.size())));
                        }
                        PyDict_SetItemString(py_kwargs, "mask_paths", py_masks);
                        Py_DECREF(py_masks);
                    }
                    PyObject* py_res = PyObject_Call(open_fn, py_args, py_kwargs);
                    Py_DECREF(py_kwargs);
                    Py_DECREF(py_args);
                    Py_DECREF(open_fn);
                    if (!py_res) {
                        PyErr_Print();
                        LOG_ERROR("Failed to open capture '{}' in Capture", label_utf8);
                        return false;
                    }
                    const bool accepted = PyObject_IsTrue(py_res) == 1;
                    Py_DECREF(py_res);
                    return accepted;
                }
                Py_XDECREF(open_fn);
                PyErr_Clear();
            } else {
                Py_DECREF(cap_mod);
            }
        } else {
            PyErr_Clear();
        }

        if (extraction) {
            if (!use_legacy || rig_extraction || paths.empty())
                return false;
            core::events::cmd::ShowVideoExtractor{.video_path = paths.front(), .video_paths = paths}.emit();
            return true;
        }

        PyObject* slam_mod = PyImport_ImportModule("lfs_plugins.slam_panel");
        if (!slam_mod) {
            PyErr_Print();
            LOG_ERROR("Failed to import lfs_plugins.slam_panel");
            return false;
        }
        PyObject* open_fn = PyObject_GetAttrString(slam_mod, "open_video");
        Py_DECREF(slam_mod);
        if (!open_fn || !PyCallable_Check(open_fn)) {
            Py_XDECREF(open_fn);
            PyErr_Clear();
            LOG_ERROR("lfs_plugins.slam_panel.open_video is unavailable");
            return false;
        }

        PyObject* py_args = PyTuple_New(3);
        PyTuple_SET_ITEM(py_args, 0, make_path_arg());
        PyTuple_SET_ITEM(py_args, 1, PyBool_FromLong(auto_start ? 1 : 0));
        PyTuple_SET_ITEM(py_args, 2, PyUnicode_FromStringAndSize(output_utf8.data(), static_cast<Py_ssize_t>(output_utf8.size())));

        PyObject* py_res = PyObject_CallObject(open_fn, py_args);
        Py_DECREF(py_args);
        Py_DECREF(open_fn);
        if (!py_res) {
            PyErr_Print();
            LOG_ERROR("Failed to open SLAM capture '{}' in Camera Tracking panel", label_utf8);
            return false;
        }
        Py_DECREF(py_res);
        return true;
    }

} // namespace lfs::python
