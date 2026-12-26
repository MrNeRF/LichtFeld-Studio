/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/utils/native_file_dialog.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/native_fs.hpp"
#include "gui/editor/document_kind.hpp"
#include "gui/utils/file_dialog_path.hpp"

#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "io/formats/colmap.hpp"
#include "io/video/video_extensions.hpp"

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_keyboard.h>
#include <SDL3/SDL_mouse.h>
#include <SDL3/SDL_video.h>
#include <nfd.h>

#include <atomic>
#include <cassert>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#ifdef __linux__
#include <X11/Xlib.h>
#include <cstdlib>
#include <gdk/gdkx.h>
#include <gtk/gtk.h>
#endif

namespace lfs::vis::gui {

    namespace {

        std::atomic_uint native_dialog_active_count{0};
        std::atomic_uint64_t native_dialog_epoch{0};
        struct NativeDialogActivity {
            NativeDialogActivity() {
                ++native_dialog_active_count;
                ++native_dialog_epoch;
            }
            ~NativeDialogActivity() {
                --native_dialog_active_count;
                ++native_dialog_epoch;
            }
        };

        enum class DialogKind : uint8_t {
            OpenFile,
            SaveFile,
            PickFolder,
        };

        struct DialogFilter {
            std::string name;
            std::vector<std::string> extensions;
        };

        struct DialogRequest {
            DialogKind kind;
            std::vector<DialogFilter> filters;
            std::filesystem::path default_path;
            std::string default_name;
            std::string required_extension;
        };

        [[nodiscard]] DialogFilter makeFilter(std::string name,
                                              std::vector<std::string> extensions) {
            return DialogFilter{
                .name = std::move(name),
                .extensions = std::move(extensions),
            };
        }

        [[nodiscard]] DialogRequest makeOpenFileRequest(std::vector<DialogFilter> filters,
                                                        std::filesystem::path defaultPath) {
            return DialogRequest{
                .kind = DialogKind::OpenFile,
                .filters = std::move(filters),
                .default_path = std::move(defaultPath),
                .default_name = {},
                .required_extension = {},
            };
        }

        [[nodiscard]] DialogRequest makeSaveFileRequest(std::vector<DialogFilter> filters,
                                                        std::filesystem::path defaultPath,
                                                        std::string defaultName,
                                                        std::string requiredExtension) {
            return DialogRequest{
                .kind = DialogKind::SaveFile,
                .filters = std::move(filters),
                .default_path = std::move(defaultPath),
                .default_name = std::move(defaultName),
                .required_extension = std::move(requiredExtension),
            };
        }

        [[nodiscard]] DialogRequest makePickFolderRequest(std::filesystem::path defaultPath) {
            return DialogRequest{
                .kind = DialogKind::PickFolder,
                .filters = {},
                .default_path = std::move(defaultPath),
                .default_name = {},
                .required_extension = {},
            };
        }

#ifdef __linux__
        // GTK is sensitive to in-process state. GDK picks a windowing backend
        // on first touch, and GTK auto-loads accessibility / IM modules that
        // drag in their own dynamic state. Both routinely misbehave in a
        // process that already owns SDL3 + Vulkan surfaces and an embedded
        // Python interpreter. Pin the environment to a known-good config
        // before GTK initializes:
        //   - GDK_BACKEND=x11 routes GTK through X11 / XWayland, isolated
        //     from our Vulkan-on-Wayland surfaces,
        //   - NO_AT_BRIDGE=1 disables the AT-SPI accessibility bridge,
        //   - GTK_MODULES is cleared so distro-injected modules
        //     (canberra-gtk-module, pk-gtk-module, ...) can't run inside
        //     our address space.
        // All defaults respect a caller-set value.
        void preflightGtkEnvironmentOnce() {
            static const bool applied = []() {
                ::setenv("GDK_BACKEND", "x11", /*overwrite=*/0);
                ::setenv("NO_AT_BRIDGE", "1", /*overwrite=*/0);
                ::unsetenv("GTK_MODULES");
                ::unsetenv("GTK3_MODULES");
                return true;
            }();
            (void)applied;
        }
#endif

        class ThreadLocalNfdContext {
        public:
            ThreadLocalNfdContext() {
#ifdef __linux__
                preflightGtkEnvironmentOnce();
#endif
                const nfdresult_t result = NFD_Init();
                initialized_ = (result == NFD_OKAY);
                if (!initialized_) {
                    const char* error = NFD_GetError();
                    LOG_ERROR("Failed to initialize native file dialogs: {}",
                              error ? error : "unknown error");
                }
            }

            ~ThreadLocalNfdContext() {
                if (initialized_) {
                    NFD_Quit();
                }
            }

            [[nodiscard]] bool initialized() const {
                return initialized_;
            }

        private:
            bool initialized_ = false;
        };

        [[nodiscard]] bool ensureDialogBackendInitialized() {
            static thread_local ThreadLocalNfdContext context;
            return context.initialized();
        }

        [[nodiscard]] std::string normalizeExtension(std::string extension) {
            while (!extension.empty() &&
                   (extension.front() == '*' || extension.front() == '.')) {
                extension.erase(extension.begin());
            }
            return extension;
        }

        [[nodiscard]] std::filesystem::path absoluteDialogDirectory(
            const std::filesystem::path& directory) {
            std::error_code ec;
            auto canonical = lfs::core::native_fs::weakly_canonical(directory, ec);
            if (!ec && !canonical.empty()) {
                return canonical;
            }

            ec.clear();
            auto absolute = std::filesystem::absolute(directory, ec);
            if (!ec && !absolute.empty()) {
                return absolute.lexically_normal();
            }

            return directory;
        }

        [[nodiscard]] std::filesystem::path normalizeDefaultDirectory(
            const std::filesystem::path& inputPath) {
            if (inputPath.empty()) {
                return {};
            }

            std::error_code ec;
            if (lfs::core::native_fs::exists(inputPath, ec)) {
                if (lfs::core::native_fs::is_directory(inputPath, ec)) {
                    return absoluteDialogDirectory(inputPath);
                }
                return absoluteDialogDirectory(inputPath.parent_path());
            }

            const std::filesystem::path parent = inputPath.parent_path();
            if (!parent.empty() && lfs::core::native_fs::exists(parent, ec) &&
                lfs::core::native_fs::is_directory(parent, ec)) {
                return absoluteDialogDirectory(parent);
            }
            return {};
        }

        [[nodiscard]] std::filesystem::path resolveColmapSparseDialogDirectory(
            const std::filesystem::path& inputPath) {
            if (inputPath.empty()) {
                return {};
            }

            if (auto sparsePath = lfs::io::find_colmap_sparse_model_path(inputPath); sparsePath) {
                return *sparsePath;
            }

            return inputPath;
        }

        [[nodiscard]] bool isPortalAbruptDismissal(const char* error) {
            if (error == nullptr) {
                return false;
            }

            const std::string_view message(error);
            return message.find("D-Bus file dialog interaction was ended abruptly") !=
                       std::string_view::npos &&
                   message.find("response code 2") != std::string_view::npos;
        }

#ifndef __linux__
        void warnUnsupportedDialogTitleOnce() {
            static std::once_flag flag;
            std::call_once(flag, []() {
                LOG_WARN("Custom native file-dialog titles are unavailable on this platform");
            });
        }
#endif

        class FilterListStorage {
        public:
            explicit FilterListStorage(const std::vector<DialogFilter>& filters) {
                friendly_names_.reserve(filters.size());
                filter_specs_.reserve(filters.size());

                for (const DialogFilter& filter : filters) {
                    std::vector<std::string> normalizedExtensions;
                    normalizedExtensions.reserve(filter.extensions.size());
                    for (const std::string& extension : filter.extensions) {
                        const std::string normalized = normalizeExtension(extension);
                        if (!normalized.empty()) {
                            normalizedExtensions.push_back(normalized);
                        }
                    }

                    if (normalizedExtensions.empty()) {
                        continue;
                    }

                    friendly_names_.push_back(filter.name);

                    std::string joined;
                    for (size_t i = 0; i < normalizedExtensions.size(); ++i) {
                        if (i > 0) {
                            joined += ',';
                        }
                        joined += normalizedExtensions[i];
                    }
                    filter_specs_.push_back(std::move(joined));
                }

                items_.reserve(friendly_names_.size());
                for (size_t i = 0; i < friendly_names_.size(); ++i) {
                    items_.push_back(
                        nfdu8filteritem_t{friendly_names_[i].c_str(), filter_specs_[i].c_str()});
                }
            }

            [[nodiscard]] const nfdu8filteritem_t* data() const {
                return items_.empty() ? nullptr : items_.data();
            }

            [[nodiscard]] nfdfiltersize_t size() const {
                return static_cast<nfdfiltersize_t>(items_.size());
            }

        private:
            std::vector<std::string> friendly_names_;
            std::vector<std::string> filter_specs_;
            std::vector<nfdu8filteritem_t> items_;
        };

        [[nodiscard]] SDL_Window* currentSdlWindow() {
            if (SDL_Window* const window = SDL_GetKeyboardFocus()) {
                return window;
            }
            if (SDL_Window* const window = SDL_GetMouseFocus()) {
                return window;
            }
            int count = 0;
            SDL_Window** const windows = SDL_GetWindows(&count);
            SDL_Window* fallback = nullptr;
            if (windows != nullptr) {
                for (int i = 0; i < count; ++i) {
                    if (windows[i] != nullptr &&
                        (SDL_GetWindowFlags(windows[i]) & SDL_WINDOW_HIDDEN) == 0) {
                        fallback = windows[i];
                        break;
                    }
                }
                if (fallback == nullptr && count > 0) {
                    fallback = windows[0];
                }
                SDL_free(windows);
            }
            return fallback;
        }

#ifdef __linux__
        [[nodiscard]] Window currentLinuxX11ParentWindow() {
            SDL_Window* const window = currentSdlWindow();
            if (window == nullptr) {
                return 0;
            }
            const SDL_PropertiesID props = SDL_GetWindowProperties(window);
            if (!props) {
                return 0;
            }
            return static_cast<Window>(
                SDL_GetNumberProperty(props, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0));
        }

        // Attach a GTK dialog directly via X11 WM_TRANSIENT_FOR without creating a
        // foreign GdkWindow (which crashes across SDL/GDK X11 connections). Falls back
        // to keep-above when SDL is not using X11 (e.g. Wayland + GTK XWayland).
        void attachLinuxDialogToParent(GtkWidget* const widget, const Window parent_xid) {
            if (widget == nullptr || !GTK_IS_WINDOW(widget)) {
                return;
            }
            gtk_window_set_modal(GTK_WINDOW(widget), TRUE);
            bool attached_x11 = false;
            if (parent_xid != 0 && gtk_widget_get_realized(widget)) {
                GdkDisplay* const gdk_display = gtk_widget_get_display(widget);
                GdkWindow* const gdk_window = gtk_widget_get_window(widget);
                if (gdk_display != nullptr && gdk_window != nullptr &&
                    GDK_IS_X11_DISPLAY(gdk_display)) {
                    Display* const xdisplay = gdk_x11_display_get_xdisplay(gdk_display);
                    const Window dialog_xid = gdk_x11_window_get_xid(gdk_window);
                    if (xdisplay != nullptr && dialog_xid != 0) {
                        XSetTransientForHint(xdisplay, dialog_xid, parent_xid);
                        XFlush(xdisplay);
                        attached_x11 = true;
                    }
                }
            }
            if (!attached_x11) {
                gtk_window_set_keep_above(GTK_WINDOW(widget), TRUE);
            }
            gtk_window_present_with_time(GTK_WINDOW(widget), GDK_CURRENT_TIME);
        }

        // Keeps SDL's native event connection alive while gtk_dialog_run() blocks the
        // main thread, so GNOME/Mutter _NET_WM_PING keep-alives are answered and
        // NFD-created GTK dialogs stay above maximized/borderless windows.
        class ScopedLinuxSdlEventPump {
        public:
            explicit ScopedLinuxSdlEventPump(const Window parent_xid) : parent_xid_(parent_xid) {
                timer_id_ = g_timeout_add(
                    50,
                    +[](gpointer userdata) -> gboolean {
                        static_cast<ScopedLinuxSdlEventPump*>(userdata)->tick();
                        return G_SOURCE_CONTINUE;
                    },
                    this);
            }

            ~ScopedLinuxSdlEventPump() {
                if (timer_id_ != 0) {
                    g_source_remove(timer_id_);
                }
            }

            ScopedLinuxSdlEventPump(const ScopedLinuxSdlEventPump&) = delete;
            ScopedLinuxSdlEventPump& operator=(const ScopedLinuxSdlEventPump&) = delete;

        private:
            void tick() const {
                if (SDL_WasInit(SDL_INIT_VIDEO) != 0) {
                    SDL_PumpEvents();
                }

                GList* const toplevels = gtk_window_list_toplevels();
                for (GList* it = toplevels; it != nullptr; it = it->next) {
                    auto* const widget = static_cast<GtkWidget*>(it->data);
                    if (widget == nullptr || !GTK_IS_DIALOG(widget) ||
                        !gtk_widget_get_visible(widget)) {
                        continue;
                    }
                    if (g_object_get_data(G_OBJECT(widget), "lfs-dialog-parented") != nullptr) {
                        continue;
                    }
                    attachLinuxDialogToParent(widget, parent_xid_);
                    g_object_set_data(G_OBJECT(widget), "lfs-dialog-parented", GINT_TO_POINTER(1));
                }
                g_list_free(toplevels);
            }

            Window parent_xid_ = 0;
            guint timer_id_ = 0;
        };
#endif

        [[nodiscard]] nfdwindowhandle_t currentParentWindowHandle() {
            nfdwindowhandle_t handle{};
            SDL_Window* const window = currentSdlWindow();
            if (!window) {
                return handle;
            }

            const SDL_PropertiesID props = SDL_GetWindowProperties(window);
            if (!props) {
                return handle;
            }

            if (void* hwnd =
                    SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr)) {
                handle.type = NFD_WINDOW_HANDLE_TYPE_WINDOWS;
                handle.handle = hwnd;
                return handle;
            }

            if (void* cocoaWindow =
                    SDL_GetPointerProperty(props, SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr)) {
                handle.type = NFD_WINDOW_HANDLE_TYPE_COCOA;
                handle.handle = cocoaWindow;
                return handle;
            }

#ifndef __linux__
            // On Linux, NFD's GTK backend takes the X11 parent handle and feeds it to
            // gdk_x11_window_foreign_new_for_display, which crashes when the supplied
            // window belongs to SDL3's own X11/XWayland connection. The dialog works
            // fine unparented (top-level window grabs focus via the WM), so we leave
            // the handle UNSET on Linux. Windows and macOS pickers still get a proper
            // parent.
            const Sint64 x11Window = SDL_GetNumberProperty(
                props, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0);
            if (x11Window != 0) {
                handle.type = NFD_WINDOW_HANDLE_TYPE_X11;
                handle.handle = reinterpret_cast<void*>(static_cast<uintptr_t>(x11Window));
                return handle;
            }
#endif

            // SDL exposes Wayland properties, but nativefiledialog-extended does not currently
            // provide a Wayland parent handle type, so dialogs will be unparented on Wayland.
            return handle;
        }

        thread_local int dialog_block_depth = 0;
        thread_local std::uint64_t suppressed_dialog_count = 0;

        [[nodiscard]] const char* dialogKindName(const DialogKind kind) {
            switch (kind) {
            case DialogKind::OpenFile: return "open-file";
            case DialogKind::SaveFile: return "save-file";
            case DialogKind::PickFolder: return "pick-folder";
            }
            return "unknown";
        }

        bool runDialog(const DialogRequest& request, std::filesystem::path& resultPath, bool* overwriteConfirmed = nullptr) {
            if (overwriteConfirmed)
                *overwriteConfirmed = false;
            resultPath.clear();
            if (dialog_block_depth > 0) {
                ++suppressed_dialog_count;
                LOG_WARN("Native {} dialog suppressed: requested while serving an MCP call, which cannot answer it",
                         dialogKindName(request.kind));
                return false;
            }
            if (!ensureDialogBackendInitialized()) {
                return false;
            }

            const NativeDialogActivity activity;
#ifdef __linux__
            const ScopedLinuxSdlEventPump linux_sdl_pump(currentLinuxX11ParentWindow());
#endif
            const FilterListStorage filters(request.filters);
            const std::filesystem::path defaultDirectory =
                normalizeDefaultDirectory(request.default_path);
            const std::string defaultDirectoryUtf8 =
                defaultDirectory.empty() ? std::string{} : lfs::core::path_to_utf8(defaultDirectory);
            const char* const defaultDirectoryArg =
                defaultDirectoryUtf8.empty() ? nullptr : defaultDirectoryUtf8.c_str();

            const nfdwindowhandle_t parentWindow = currentParentWindowHandle();
            nfdresult_t dialogResult = NFD_ERROR;
            nfdu8char_t* selectedPath = nullptr;
            NFD_ClearError();

            if (request.kind == DialogKind::OpenFile) {
                const nfdopendialogu8args_t args{
                    filters.data(),
                    filters.size(),
                    defaultDirectoryArg,
                    parentWindow,
                };
                dialogResult = NFD_OpenDialogU8_With(&selectedPath, &args);
            } else if (request.kind == DialogKind::SaveFile) {
                const std::string defaultName =
                    detail::saveDialogDefaultName(request.default_name, request.required_extension);
                const char* const defaultNameArg =
                    defaultName.empty() ? nullptr : defaultName.c_str();
                const nfdsavedialogu8args_t args{
                    filters.data(),
                    filters.size(),
                    defaultDirectoryArg,
                    defaultNameArg,
                    parentWindow,
                };
                dialogResult = NFD_SaveDialogU8_With(&selectedPath, &args);
            } else {
                const nfdpickfolderu8args_t args{
                    defaultDirectoryArg,
                    parentWindow,
                };
                dialogResult = NFD_PickFolderU8_With(&selectedPath, &args);
            }

            if (dialogResult == NFD_CANCEL) {
                NFD_ClearError();
                return false;
            }

            if (dialogResult != NFD_OKAY) {
                const char* error = NFD_GetError();
                if (isPortalAbruptDismissal(error)) {
                    LOG_DEBUG("Native file dialog dismissed by portal: {}", error);
                    NFD_ClearError();
                    return false;
                }

                LOG_ERROR("Native file dialog failed: {}",
                          error ? error : "unknown error");
                NFD_ClearError();
                return false;
            }

            resultPath = lfs::core::utf8_to_path(selectedPath);
            NFD_FreePathU8(selectedPath);
            const auto selected = resultPath;
            resultPath = detail::appendRequiredExtension(resultPath, request.required_extension);
            if (overwriteConfirmed) {
                std::error_code ec;
                // NFD confirms replacement of the selected file, not a suffix appended afterwards.
                *overwriteConfirmed = selected == resultPath && core::native_fs::exists(selected, ec) && !ec;
            }
            return !resultPath.empty();
        }

        bool runMultiOpenDialog(const DialogRequest& request,
                                std::vector<std::filesystem::path>& result_paths) {
            result_paths.clear();
            if (dialog_block_depth > 0) {
                ++suppressed_dialog_count;
                LOG_WARN("Native open-file dialog suppressed: requested while serving an MCP call, which cannot answer it");
                return false;
            }
            if (!ensureDialogBackendInitialized())
                return false;

            const NativeDialogActivity activity;
#ifdef __linux__
            const ScopedLinuxSdlEventPump linux_sdl_pump(currentLinuxX11ParentWindow());
#endif
            const FilterListStorage filters(request.filters);
            const std::filesystem::path default_directory = normalizeDefaultDirectory(request.default_path);
            const std::string default_directory_utf8 =
                default_directory.empty() ? std::string{} : lfs::core::path_to_utf8(default_directory);
            const nfdopendialogu8args_t args{
                filters.data(),
                filters.size(),
                default_directory_utf8.empty() ? nullptr : default_directory_utf8.c_str(),
                currentParentWindowHandle(),
            };
            const nfdpathset_t* selected_paths = nullptr;
            NFD_ClearError();
            const nfdresult_t result = NFD_OpenDialogMultipleU8_With(&selected_paths, &args);
            if (result == NFD_CANCEL) {
                NFD_ClearError();
                return false;
            }
            if (result != NFD_OKAY) {
                const char* const error = NFD_GetError();
                LOG_ERROR("Native multi-file dialog failed: {}", error ? error : "unknown error");
                NFD_ClearError();
                return false;
            }

            nfdpathsetsize_t count = 0;
            if (NFD_PathSet_GetCount(selected_paths, &count) != NFD_OKAY) {
                NFD_PathSet_Free(selected_paths);
                LOG_ERROR("Native multi-file dialog returned an unreadable path set");
                return false;
            }
            result_paths.reserve(static_cast<size_t>(count));
            for (nfdpathsetsize_t i = 0; i < count; ++i) {
                nfdu8char_t* path = nullptr;
                if (NFD_PathSet_GetPathU8(selected_paths, i, &path) == NFD_OKAY && path != nullptr) {
                    result_paths.push_back(lfs::core::utf8_to_path(path));
                    NFD_PathSet_FreePathU8(path);
                }
            }
            NFD_PathSet_Free(selected_paths);
            return !result_paths.empty();
        }

        [[nodiscard]] std::vector<DialogFilter> imageFilters() {
            return {makeFilter("Image Files",
                               {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tga", ".hdr", ".exr"})};
        }

        [[nodiscard]] std::vector<DialogFilter> environmentMapFilters() {
            return {makeFilter("Environment Maps", {".hdr", ".exr"})};
        }

        [[nodiscard]] std::vector<DialogFilter> pointCloudFilters() {
            // .json admits 3D Tiles tilesets; the loader recognizes them by content.
            return {makeFilter("Point Cloud Files", {".ply", ".sog", ".ssog", ".lcc2", ".spz", ".glb", ".rad", ".usd", ".usda", ".usdc", ".usdz", ".json", ".trigsbin", ".asog"})};
        }

        [[nodiscard]] std::vector<DialogFilter> meshFilters() {
            return {makeFilter("3D Mesh Files",
                               {".obj", ".fbx", ".gltf", ".glb", ".stl", ".dae", ".3ds", ".ply"})};
        }

        [[nodiscard]] std::vector<DialogFilter> initFilters() {
            return {makeFilter("Splat, Point Cloud and Mesh Files",
                               {".ply", ".sog", ".ssog", ".spz", ".glb", ".rad", ".usd", ".usda", ".usdc", ".usdz",
                                ".obj", ".fbx", ".gltf", ".stl", ".dae", ".3ds"})};
        }

        [[nodiscard]] std::vector<DialogFilter> checkpointFilters() {
            return {makeFilter("Checkpoint Files", {".resume"})};
        }

        [[nodiscard]] std::vector<DialogFilter> ppispFilters() {
            return {makeFilter("PPISP Sidecar Files", {".ppisp"})};
        }

        // Native NFD/GTK filters are extension-only and cannot exclude
        // *.tmp.licht. Unpublished picks are rejected later by
        // ProjectLifecycle::normalizedProjectPath / isPublishedLichtPath.
        [[nodiscard]] std::vector<DialogFilter> projectFilters() {
            return {makeFilter("LichtFeld Projects", {".licht"})};
        }

        [[nodiscard]] std::vector<DialogFilter> jsonFilters() {
            return {makeFilter("JSON Files", {".json"})};
        }

        [[nodiscard]] std::vector<DialogFilter> cubeFilters() {
            return {makeFilter("3D LUT Files", {".cube"})};
        }

        [[nodiscard]] std::vector<DialogFilter> csvFilters() {
            return {makeFilter("CSV Files", {".csv"})};
        }

        [[nodiscard]] std::vector<DialogFilter> xmlFilters() {
            return {makeFilter("Metashape XML Files", {".xml"})};
        }

        [[nodiscard]] std::vector<DialogFilter> lasFilters() {
            return {makeFilter("LAS Point Cloud Files", {".las"})};
        }

        [[nodiscard]] std::vector<DialogFilter> lazFilters() {
            return {makeFilter("LAZ Compressed Point Cloud Files", {".laz"})};
        }

        [[nodiscard]] std::vector<DialogFilter> lasLazFilters() {
            return {makeFilter("LAS/LAZ Point Cloud Files", {".las", ".laz"})};
        }

        [[nodiscard]] std::vector<DialogFilter> videoFilters() {
            std::vector<std::string> extensions;
            extensions.reserve(lfs::io::video::kSupportedVideoExtensions.size());
            for (const std::string_view ext : lfs::io::video::kSupportedVideoExtensions)
                extensions.emplace_back(ext);
            return {makeFilter("Video Files", std::move(extensions))};
        }

        [[nodiscard]] std::vector<DialogFilter> slamCaptureFilters() {
            std::vector<std::string> extensions;
            extensions.reserve(lfs::io::video::kSupportedVideoExtensions.size() + 3);
            for (const std::string_view ext : lfs::io::video::kSupportedVideoExtensions)
                extensions.emplace_back(ext);
            extensions.emplace_back(".insv");
            extensions.emplace_back(".osv");
            extensions.emplace_back(".mcap");
            return {makeFilter("Video & MCAP Captures", std::move(extensions))};
        }

        [[nodiscard]] std::vector<DialogFilter> newProjectSourceFilters() {
            std::vector<std::string> all_extensions{
                ".ply", ".sog", ".ssog", ".lcc2", ".spz", ".glb", ".rad",
                ".usd", ".usda", ".usdc", ".usdz"};
            for (const std::string_view ext : lfs::io::video::kSupportedVideoExtensions)
                all_extensions.emplace_back(ext);
            all_extensions.emplace_back(".insv");
            all_extensions.emplace_back(".osv");
            all_extensions.emplace_back(".mcap");
            auto filters = std::vector<DialogFilter>{makeFilter("Supported Files", std::move(all_extensions))};
            auto splat = pointCloudFilters();
            auto captures = slamCaptureFilters();
            filters.insert(filters.end(), splat.begin(), splat.end());
            filters.insert(filters.end(), captures.begin(), captures.end());
            return filters;
        }

        [[nodiscard]] std::vector<DialogFilter> editorFilters(const editor::DocumentKind kind, const bool save) {
            const bool shader = kind == editor::DocumentKind::Shader;
            return {makeFilter(!save ? LOC("editor.documents") : shader ? LOC("editor.shader_files")
                                                                        : LOC("editor.python_files"),
                               save ? std::vector<std::string>{shader ? ".slang" : ".py"}
                                    : std::vector<std::string>{".py", ".slang"})};
        }

        [[nodiscard]] std::vector<DialogFilter> singleExtensionFilter(
            const std::string& name,
            const std::string& extension) {
            return {makeFilter(name, {extension})};
        }

#ifdef __linux__
        [[nodiscard]] std::filesystem::path runLinuxGtkPathPicker(
            const std::filesystem::path& defaultDirectory,
            const char* title,
            const GtkFileChooserAction action,
            const bool returnCurrentFolder) {
            if (dialog_block_depth > 0) {
                ++suppressed_dialog_count;
                LOG_WARN("Native GTK path picker suppressed: requested while serving an MCP call, which cannot answer it");
                return {};
            }
            if (!ensureDialogBackendInitialized()) {
                return {};
            }

            const NativeDialogActivity activity;
#ifdef __linux__
            const Window parent_xid = currentLinuxX11ParentWindow();
            const ScopedLinuxSdlEventPump linux_sdl_pump(parent_xid);
#endif
            const char* const acceptLabel =
                action == GTK_FILE_CHOOSER_ACTION_OPEN ? "_Open" : "_Select";
            GtkWidget* const dialog = gtk_file_chooser_dialog_new(
                title,
                nullptr,
                action,
                "_Cancel", GTK_RESPONSE_CANCEL,
                acceptLabel, GTK_RESPONSE_ACCEPT,
                nullptr);
            if (dialog == nullptr) {
                LOG_ERROR("Failed to construct GTK file chooser dialog");
                return {};
            }

            if (!defaultDirectory.empty()) {
                const std::string utf8 = lfs::core::path_to_utf8(defaultDirectory);
                gtk_file_chooser_set_current_folder(GTK_FILE_CHOOSER(dialog), utf8.c_str());
            }

            gtk_widget_realize(dialog);
            attachLinuxDialogToParent(dialog, parent_xid);
            g_object_set_data(G_OBJECT(dialog), "lfs-dialog-parented", GINT_TO_POINTER(1));
            gtk_widget_show_all(dialog);
            gtk_window_present_with_time(GTK_WINDOW(dialog), GDK_CURRENT_TIME);

            std::filesystem::path result;
            if (gtk_dialog_run(GTK_DIALOG(dialog)) == GTK_RESPONSE_ACCEPT) {
                gchar* selected =
                    returnCurrentFolder
                        ? gtk_file_chooser_get_current_folder(GTK_FILE_CHOOSER(dialog))
                        : gtk_file_chooser_get_filename(GTK_FILE_CHOOSER(dialog));
                if (selected != nullptr) {
                    result = lfs::core::utf8_to_path(selected);
                    g_free(selected);
                }
            }

            gtk_widget_destroy(dialog);
            // Drain queued GTK events so destroyed widgets are torn down
            // before control returns to SDL3's loop.
            while (gtk_events_pending()) {
                gtk_main_iteration();
            }
            return result;
        }

        // The COLMAP export picker selects the directory currently being
        // browsed, rather than a highlighted child inside that directory.
        [[nodiscard]] std::filesystem::path runLinuxGtkFolderPicker(
            const std::filesystem::path& defaultDirectory,
            const char* title) {
            return runLinuxGtkPathPicker(
                defaultDirectory, title, GTK_FILE_CHOOSER_ACTION_SELECT_FOLDER, true);
        }
#endif

    } // namespace

    ScopedNativeFileDialogBlock::ScopedNativeFileDialogBlock()
        : suppressed_before_(suppressed_dialog_count) {
        ++dialog_block_depth;
    }

    ScopedNativeFileDialogBlock::~ScopedNativeFileDialogBlock() {
        assert(dialog_block_depth > 0);
        --dialog_block_depth;
    }

    bool ScopedNativeFileDialogBlock::suppressedDialog() const {
        return suppressed_dialog_count != suppressed_before_;
    }

    void warmupNativeFileDialogBackend() {
        (void)ensureDialogBackendInitialized();
    }

    bool nativeFileDialogActive() noexcept { return native_dialog_active_count.load() != 0; }
    uint64_t nativeFileDialogEpoch() noexcept { return native_dialog_epoch.load(); }

    std::filesystem::path OpenReframePhotoFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest({makeFilter("Photos", {".jpg", ".jpeg", ".png", ".heic", ".heif", ".jxl", ".tif", ".tiff", ".bmp"})}, defaultPath), result);
        return result;
    }

    std::filesystem::path OpenImageFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(imageFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenEnvironmentMapFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(environmentMapFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenFileDialog(const std::filesystem::path& defaultPath,
                                         const std::string& dialogTitle) {
#ifdef __linux__
        if (!dialogTitle.empty()) {
            return runLinuxGtkPathPicker(
                normalizeDefaultDirectory(defaultPath), dialogTitle.c_str(),
                GTK_FILE_CHOOSER_ACTION_OPEN, false);
        }
#else
        if (!dialogTitle.empty())
            warnUnsupportedDialogTitleOnce();
#endif
        std::filesystem::path result;
        runDialog(makeOpenFileRequest({}, defaultPath), result);
        return result;
    }

    std::filesystem::path PickFolderDialog(const std::filesystem::path& defaultPath,
                                           const std::string& dialogTitle) {
#ifdef __linux__
        return runLinuxGtkPathPicker(
            normalizeDefaultDirectory(defaultPath),
            dialogTitle.empty() ? "Select Folder" : dialogTitle.c_str(),
            GTK_FILE_CHOOSER_ACTION_SELECT_FOLDER,
            false);
#else
        if (!dialogTitle.empty())
            warnUnsupportedDialogTitleOnce();
        std::filesystem::path result;
        runDialog(makePickFolderRequest(defaultPath), result);
        return result;
#endif
    }

    std::filesystem::path OpenPointCloudFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(pointCloudFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenMeshFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(meshFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenInitFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(initFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenCheckpointFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(checkpointFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenPPISPFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(ppispFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenProjectFileDialog(const std::filesystem::path& defaultPath) {
        // Filter stays {".licht"}; unpublished temps are rejected after pick.
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(projectFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenDatasetFolderDialog(const std::filesystem::path& defaultPath) {
        return PickFolderDialog(defaultPath);
    }

    std::filesystem::path PickColmapSparseFolderDialog(const std::filesystem::path& defaultSparsePath) {
        const std::filesystem::path defaultDirectory =
            normalizeDefaultDirectory(resolveColmapSparseDialogDirectory(defaultSparsePath));
        if (!defaultDirectory.empty()) {
            LOG_INFO("Opening COLMAP sparse folder picker at: {}",
                     lfs::core::path_to_utf8(defaultDirectory));
        }

#ifdef __linux__
        return runLinuxGtkFolderPicker(defaultDirectory, "Select COLMAP sparse export folder");
#else
        std::filesystem::path result;
        runDialog(makePickFolderRequest(defaultDirectory), result);
        return result;
#endif
    }

    std::filesystem::path OpenJsonFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(jsonFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenCubeFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(cubeFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenCsvFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(csvFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenXmlFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(xmlFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenLasFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(lasLazFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path SaveLasFileDialog(const std::string& defaultName,
                                            const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(lasFilters(), defaultPath, defaultName, ".las"), result);
        return result;
    }

    std::filesystem::path SaveLazFileDialog(const std::string& defaultName,
                                            const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(lazFilters(), defaultPath, defaultName, ".laz"), result);
        return result;
    }

    std::filesystem::path OpenVideoFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(videoFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenSlamCaptureFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(slamCaptureFilters(), defaultPath), result);
        return result;
    }

    std::vector<std::filesystem::path> OpenSlamCaptureFilesDialog(const std::filesystem::path& defaultPath) {
        std::vector<std::filesystem::path> result;
        runMultiOpenDialog(makeOpenFileRequest(slamCaptureFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenNewProjectFileDialog(const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(newProjectSourceFilters(), defaultPath), result);
        return result;
    }

    std::vector<std::filesystem::path> OpenVideoFilesDialog(const std::filesystem::path& defaultPath) {
        std::vector<std::filesystem::path> result;
        runMultiOpenDialog(makeOpenFileRequest(videoFilters(), defaultPath), result);
        return result;
    }

    std::filesystem::path OpenPythonFileDialog(const std::filesystem::path& defaultPath) {
        return OpenPythonFileDialog(defaultPath, editor::DocumentKind::Python);
    }

    std::filesystem::path OpenPythonFileDialog(const std::filesystem::path& defaultPath, const editor::DocumentKind kind) {
        std::filesystem::path result;
        runDialog(makeOpenFileRequest(editorFilters(kind, false), defaultPath), result);
        return result;
    }

    std::filesystem::path SavePlyFileDialog(const std::string& defaultName,
                                            const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("PLY Files", ".ply"),
                                      defaultPath,
                                      defaultName,
                                      ".ply"),
                  result);
        return result;
    }

    std::filesystem::path SaveJsonFileDialog(const std::string& defaultName,
                                             const std::filesystem::path& defaultPath) {
        return SaveJsonFileDialogWithConfirmation(defaultName, defaultPath).first;
    }

    std::pair<std::filesystem::path, bool> SaveJsonFileDialogWithConfirmation(
        const std::string& defaultName, const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        bool confirmed = false;
        runDialog(makeSaveFileRequest(jsonFilters(), defaultPath, defaultName, ".json"), result, &confirmed);
        return {std::move(result), confirmed};
    }

    std::pair<std::filesystem::path, bool> SaveObjFileDialogWithConfirmation(const std::string& defaultName) {
        std::filesystem::path result;
        bool confirmed = false;
        runDialog(makeSaveFileRequest(singleExtensionFilter("Wavefront OBJ", ".obj"), {}, defaultName, ".obj"), result, &confirmed);
        return {std::move(result), confirmed};
    }

    std::filesystem::path SavePngFileDialog(const std::string& defaultName,
                                            const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("PNG Image", ".png"),
                                      defaultPath,
                                      defaultName,
                                      ".png"),
                  result);
        return result;
    }

    std::filesystem::path SaveJpgFileDialog(const std::string& defaultName,
                                            const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("JPEG Image", ".jpg"),
                                      defaultPath,
                                      defaultName,
                                      ".jpg"),
                  result);
        return result;
    }

    std::filesystem::path SaveTextFileDialog(const std::string& defaultName,
                                             const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("Text Files", ".txt"),
                                      defaultPath,
                                      defaultName,
                                      ".txt"),
                  result);
        return result;
    }

    std::filesystem::path SaveSogFileDialog(const std::string& defaultName,
                                            const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("SOG Files", ".sog"),
                                      defaultPath,
                                      defaultName,
                                      ".sog"),
                  result);
        return result;
    }

    std::filesystem::path SaveSsogFileDialog(const std::string& defaultName) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("SSOG Files", ".ssog"),
                                      {},
                                      defaultName,
                                      ".ssog"),
                  result);
        return result;
    }

    std::filesystem::path SaveSpzFileDialog(const std::string& defaultName,
                                            const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("SPZ Files", ".spz"),
                                      defaultPath,
                                      defaultName,
                                      ".spz"),
                  result);
        return result;
    }

    std::filesystem::path SaveSchematicFileDialog(const std::string& defaultName) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("Voxel Schematic", ".schem"), {}, defaultName, ".schem"), result);
        return result;
    }

    std::filesystem::path SaveAsogFileDialog(const std::string& defaultName) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("ASOG", ".asog"),
                                      {}, defaultName, ".asog"),
                  result);
        return result;
    }

    std::filesystem::path SaveTrigsbinFileDialog(const std::string& defaultName) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("TRiGS", ".trigsbin"),
                                      {}, defaultName, ".trigsbin"),
                  result);
        return result;
    }

    std::filesystem::path SaveGlbFileDialog(const std::string& defaultName,
                                            const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("GLB Files", ".glb"),
                                      defaultPath,
                                      defaultName,
                                      ".glb"),
                  result);
        return result;
    }

    std::filesystem::path SaveUsdFileDialog(const std::string& defaultName,
                                            const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("USD Files", ".usd"),
                                      defaultPath,
                                      defaultName,
                                      ".usd"),
                  result);
        return result;
    }

    std::filesystem::path SaveUsdzFileDialog(const std::string& defaultName,
                                             const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("USDZ Files", ".usdz"),
                                      defaultPath,
                                      defaultName,
                                      ".usdz"),
                  result);
        return result;
    }

    std::filesystem::path SaveHtmlFileDialog(const std::string& defaultName,
                                             const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("HTML Files", ".html"),
                                      defaultPath,
                                      defaultName,
                                      ".html"),
                  result);
        return result;
    }

    std::filesystem::path SaveRadFileDialog(const std::string& defaultName,
                                            const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("RAD Files", ".rad"),
                                      defaultPath,
                                      defaultName,
                                      ".rad"),
                  result);
        return result;
    }

    std::filesystem::path SaveMp4FileDialog(const std::string& defaultName,
                                            const std::filesystem::path& defaultPath) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(singleExtensionFilter("MP4 Video", ".mp4"),
                                      defaultPath,
                                      defaultName,
                                      ".mp4"),
                  result);
        return result;
    }

    std::filesystem::path SavePythonFileDialog(const std::string& defaultName, const std::filesystem::path& defaultPath) {
        return SavePythonFileDialog(defaultName, defaultPath, editor::DocumentKind::Python);
    }

    std::filesystem::path SavePythonFileDialog(const std::string& defaultName,
                                               const std::filesystem::path& defaultPath, const editor::DocumentKind kind) {
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(editorFilters(kind, true), defaultPath, defaultName,
                                      kind == editor::DocumentKind::Shader ? ".slang" : ".py"),
                  result);
        return result;
    }

    std::filesystem::path SaveProjectFileDialog(const std::string& defaultName,
                                                const std::filesystem::path& defaultPath) {
        // Filter stays {".licht"}; unpublished temps are rejected after pick.
        std::filesystem::path result;
        runDialog(makeSaveFileRequest(projectFilters(), defaultPath, defaultName, ".licht"), result);
        return result;
    }

} // namespace lfs::vis::gui
