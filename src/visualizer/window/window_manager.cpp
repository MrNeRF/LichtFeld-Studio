/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "window_manager.hpp"
#include "core/environment.hpp"
#include "core/events.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/services.hpp"
#include "graphics_context.hpp"
#include "gui/gui_manager.hpp"
#include "gui/utils/native_drag_scheduler.hpp"
#include "gui/utils/native_file_dialog.hpp"
#include "gui/utils/native_file_drag.hpp"
#include "input/input_controller.hpp"
#include "input/sdl_coordinate_utils.hpp"
#include "input/sdl_key_mapping.hpp"
#include "python/python_runtime.hpp"
#include "rendering/rendering_manager.hpp"
#ifdef __APPLE__
#include "preferences.hpp"
#endif
#ifndef LFS_GRAPHICS_METAL
#include "vulkan_loader_probe.hpp"
#endif
#ifdef LFS_GRAPHICS_VULKAN
#include "vulkan_graphics_context.hpp"
#endif
#include "window_state_utils.hpp"
#include "x11_input_modifier.hpp"
#include <SDL3/SDL.h>
#if defined(__linux__)
#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <dlfcn.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>

namespace lfs::vis {

    namespace {
        constexpr double kPendingResizeMinWaitSeconds = 0.001;
        constexpr int kResizeBorder = 6;
        constexpr int kMinWindowWidth = 640;
        constexpr int kMinWindowHeight = 360;
        constexpr int kMinimumVisibleWindowWidth = 96;
        constexpr int kMinimumVisibleWindowHeight = 64;
#if defined(_WIN32)
        constexpr bool kUseManualBorderlessResize = true;
#else
        constexpr bool kUseManualBorderlessResize = false;
#endif
        constexpr unsigned kResizeLeft = 1u << 0;
        constexpr unsigned kResizeRight = 1u << 1;
        constexpr unsigned kResizeTop = 1u << 2;
        constexpr unsigned kResizeBottom = 1u << 3;

        bool screenGestureAtWindowPoint(SDL_Window* const window, const int x, const int y) {
            if (!window)
                return false;
            auto* const gui = services().guiOrNull();
            if (!gui)
                return false;
            const auto position = glm::vec2(x, y) * input::windowPixelScale(window);
            return gui->screenHost().resizeGestureAt(position.x, position.y);
        }

        std::vector<WindowRectangle> availableDisplayRectangles() {
            int display_count = 0;
            SDL_DisplayID* displays = SDL_GetDisplays(&display_count);
            if (!displays)
                return {};

            std::vector<WindowRectangle> rectangles;
            rectangles.reserve(static_cast<std::size_t>(std::max(0, display_count)));
            for (int display = 0; display < display_count; ++display) {
                SDL_Rect bounds{};
                if (!SDL_GetDisplayUsableBounds(displays[display], &bounds) &&
                    !SDL_GetDisplayBounds(displays[display], &bounds))
                    continue;
                rectangles.push_back({bounds.x, bounds.y, bounds.w, bounds.h});
            }
            SDL_free(displays);
            return rectangles;
        }

        WindowRectangle centeredWindowRectangleOnPrimaryDisplay(const int width,
                                                                const int height) {
            WindowRectangle target{0, 0, width, height};
            SDL_Rect available{};
            const SDL_DisplayID primary_display = SDL_GetPrimaryDisplay();
            if (primary_display &&
                (SDL_GetDisplayUsableBounds(primary_display, &available) ||
                 SDL_GetDisplayBounds(primary_display, &available)) &&
                available.w > 0 && available.h > 0) {
                return centerWindowOnDisplay(
                    target, {available.x, available.y, available.w, available.h},
                    kMinWindowWidth, kMinWindowHeight);
            }

            target.x = SDL_WINDOWPOS_CENTERED;
            target.y = SDL_WINDOWPOS_CENTERED;
            return target;
        }

        void sanitizeInitialWindowState(WindowManager::PersistentWindowState& state) {
            const WindowRectangle saved{state.x, state.y, state.width, state.height};
            SDL_Rect fallback{};
            const SDL_DisplayID primary_display = SDL_GetPrimaryDisplay();
            if (primary_display &&
                (SDL_GetDisplayUsableBounds(primary_display, &fallback) ||
                 SDL_GetDisplayBounds(primary_display, &fallback))) {
                const auto recovered = recoverWindowRectangle(
                    saved, availableDisplayRectangles(),
                    {fallback.x, fallback.y, fallback.w, fallback.h},
                    kMinimumVisibleWindowWidth, kMinimumVisibleWindowHeight,
                    kMinWindowWidth, kMinWindowHeight);
                if (recovered == saved)
                    return;
                state.x = recovered.x;
                state.y = recovered.y;
                state.width = recovered.width;
                state.height = recovered.height;
                LOG_WARN("Saved window geometry does not fit the available displays; recovered to {}x{} at {},{}",
                         state.width, state.height, state.x, state.y);
            } else {
                if (windowRectangleVisible(saved, availableDisplayRectangles(),
                                           kMinimumVisibleWindowWidth,
                                           kMinimumVisibleWindowHeight))
                    return;
                state.x = SDL_WINDOWPOS_CENTERED;
                state.y = SDL_WINDOWPOS_CENTERED;
                LOG_WARN("Saved window geometry is outside all displays; using SDL default positioning");
            }
        }

#if defined(__linux__)
        bool ibusXimAvailable() {
            const char* const input_modifier = SDL_getenv_unsafe("XMODIFIERS");
            if (!input_modifier || std::strcmp(input_modifier, "@im=ibus") != 0)
                return false;

            XSetLocaleModifiers("");
            Display* const display = XOpenDisplay(nullptr);
            if (!display)
                return false;
            XIM const input_method = XOpenIM(display, nullptr, nullptr, nullptr);
            if (input_method)
                XCloseIM(input_method);
            XCloseDisplay(display);
            return input_method != nullptr;
        }
#endif

        void configureValidationLayerSearchPath() {
#ifdef LFS_VULKAN_VALIDATION_LAYER_DIR
#ifdef _WIN32
            constexpr char path_separator = ';';
#else
            constexpr char path_separator = ':';
#endif
            std::string layer_path = LFS_VULKAN_VALIDATION_LAYER_DIR;
            if (const auto existing_path = lfs::core::environment::value("VK_ADD_LAYER_PATH")) {
                layer_path += path_separator;
                layer_path += *existing_path;
            }

#ifdef _WIN32
            const bool configured = SetEnvironmentVariableW(
                                        L"VK_ADD_LAYER_PATH",
                                        lfs::core::utf8_to_wstring(layer_path).c_str()) != 0;
#else
            const bool configured = ::setenv("VK_ADD_LAYER_PATH", layer_path.c_str(), 1) == 0;
#endif
            if (!configured) {
                LOG_WARN("Failed to configure the pinned Vulkan validation layer path");
            } else if (const auto override_path = lfs::core::environment::value("VK_LAYER_PATH")) {
                LOG_WARN("VK_LAYER_PATH overrides the pinned Vulkan validation layer path: {}", *override_path);
            } else {
                LOG_INFO("Vulkan validation layer path: {}", LFS_VULKAN_VALIDATION_LAYER_DIR);
            }
#endif
        }

        const char* windowEventName(const Uint32 event_type) {
            switch (event_type) {
            case SDL_EVENT_WINDOW_RESIZED:
                return "WINDOW_RESIZED";
            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
                return "WINDOW_PIXEL_SIZE_CHANGED";
            case SDL_EVENT_WINDOW_MINIMIZED:
                return "WINDOW_MINIMIZED";
            case SDL_EVENT_WINDOW_MAXIMIZED:
                return "WINDOW_MAXIMIZED";
            case SDL_EVENT_WINDOW_RESTORED:
                return "WINDOW_RESTORED";
            case SDL_EVENT_WINDOW_ENTER_FULLSCREEN:
                return "WINDOW_ENTER_FULLSCREEN";
            case SDL_EVENT_WINDOW_LEAVE_FULLSCREEN:
                return "WINDOW_LEAVE_FULLSCREEN";
            case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED:
                return "WINDOW_DISPLAY_SCALE_CHANGED";
            default:
                return "WINDOW_EVENT";
            }
        }

        bool eventTargetsWindow(const SDL_Event& event, const SDL_WindowID target_window_id) {
            if (target_window_id == 0)
                return true;

            switch (event.type) {
            case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
            case SDL_EVENT_WINDOW_FOCUS_LOST:
            case SDL_EVENT_WINDOW_FOCUS_GAINED:
            case SDL_EVENT_WINDOW_RESIZED:
            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
            case SDL_EVENT_WINDOW_MINIMIZED:
            case SDL_EVENT_WINDOW_MAXIMIZED:
            case SDL_EVENT_WINDOW_RESTORED:
            case SDL_EVENT_WINDOW_ENTER_FULLSCREEN:
            case SDL_EVENT_WINDOW_LEAVE_FULLSCREEN:
            case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED:
                return event.window.windowID == target_window_id;
            case SDL_EVENT_MOUSE_BUTTON_DOWN:
            case SDL_EVENT_MOUSE_BUTTON_UP:
                return event.button.windowID == target_window_id;
            case SDL_EVENT_MOUSE_MOTION:
                return event.motion.windowID == target_window_id;
            case SDL_EVENT_MOUSE_WHEEL:
                return event.wheel.windowID == target_window_id;
            case SDL_EVENT_KEY_DOWN:
            case SDL_EVENT_KEY_UP:
                return event.key.windowID == target_window_id;
            case SDL_EVENT_TEXT_INPUT:
                return event.text.windowID == target_window_id;
            case SDL_EVENT_TEXT_EDITING:
                return event.edit.windowID == target_window_id;
            case SDL_EVENT_DROP_FILE:
            case SDL_EVENT_DROP_COMPLETE:
                return event.drop.windowID == target_window_id;
            default:
                return true;
            }
        }

        std::string compiledVideoDrivers() {
            const int num_drivers = SDL_GetNumVideoDrivers();
            if (num_drivers <= 0) {
                return "<none>";
            }

            std::string result;
            for (int i = 0; i < num_drivers; ++i) {
                const char* const driver = SDL_GetVideoDriver(i);
                if (i > 0) {
                    result += ", ";
                }
                result += driver ? driver : "<null>";
            }
            return result;
        }

        bool hasCompiledVideoDriver(const char* const expected_driver) {
            const int num_drivers = SDL_GetNumVideoDrivers();
            for (int i = 0; i < num_drivers; ++i) {
                const char* const driver = SDL_GetVideoDriver(i);
                if (driver && std::strcmp(driver, expected_driver) == 0) {
                    return true;
                }
            }
            return false;
        }

        bool containsToken(const char* const haystack, const char* const needle) {
            return haystack && needle && std::strstr(haystack, needle) != nullptr;
        }

        glm::ivec2 globalMousePosition(SDL_Window* window) {
            float global_x = 0.0f;
            float global_y = 0.0f;
            input::globalMouseState(window, &global_x, &global_y);
            return {
                static_cast<int>(std::lround(global_x)),
                static_cast<int>(std::lround(global_y)),
            };
        }

#if defined(__linux__)
        bool getX11WindowHandle(SDL_Window* const window, Display*& display, ::Window& xwindow) {
            if (!window)
                return false;

            const SDL_PropertiesID props = SDL_GetWindowProperties(window);
            if (!props)
                return false;

            display = static_cast<Display*>(
                SDL_GetPointerProperty(props, SDL_PROP_WINDOW_X11_DISPLAY_POINTER, nullptr));
            xwindow = static_cast<::Window>(
                SDL_GetNumberProperty(props, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0));
            return display != nullptr && xwindow != 0;
        }

        bool hasX11NativeMoveSupport(SDL_Window* const window) {
            Display* display = nullptr;
            ::Window xwindow = 0;
            return getX11WindowHandle(window, display, xwindow);
        }

        bool requestX11WindowMove(SDL_Window* const window) {
            Display* display = nullptr;
            ::Window xwindow = 0;
            if (!getX11WindowHandle(window, display, xwindow))
                return false;

            const glm::ivec2 global_mouse = globalMousePosition(window);

            const Atom moveresize = XInternAtom(display, "_NET_WM_MOVERESIZE", False);
            if (moveresize == None)
                return false;

            XEvent event{};
            event.xclient.type = ClientMessage;
            event.xclient.display = display;
            event.xclient.window = xwindow;
            event.xclient.message_type = moveresize;
            event.xclient.format = 32;
            event.xclient.data.l[0] = static_cast<long>(global_mouse.x);
            event.xclient.data.l[1] = static_cast<long>(global_mouse.y);
            event.xclient.data.l[2] = 8; // _NET_WM_MOVERESIZE_MOVE
            event.xclient.data.l[3] = 1; // left mouse button
            event.xclient.data.l[4] = 1; // normal application source

            XUngrabPointer(display, CurrentTime);
            const int sent = XSendEvent(display,
                                        DefaultRootWindow(display),
                                        False,
                                        SubstructureRedirectMask | SubstructureNotifyMask,
                                        &event);
            XFlush(display);
            return sent != 0;
        }
#else
        bool hasX11NativeMoveSupport(SDL_Window*) {
            return false;
        }

        bool requestX11WindowMove(SDL_Window*) {
            return false;
        }
#endif

        SDL_HitTestResult resizeHitTestResult(const unsigned edge_mask) {
            const bool left = (edge_mask & kResizeLeft) != 0;
            const bool right = (edge_mask & kResizeRight) != 0;
            const bool top = (edge_mask & kResizeTop) != 0;
            const bool bottom = (edge_mask & kResizeBottom) != 0;

            if (top && left)
                return SDL_HITTEST_RESIZE_TOPLEFT;
            if (top && right)
                return SDL_HITTEST_RESIZE_TOPRIGHT;
            if (bottom && left)
                return SDL_HITTEST_RESIZE_BOTTOMLEFT;
            if (bottom && right)
                return SDL_HITTEST_RESIZE_BOTTOMRIGHT;
            if (left)
                return SDL_HITTEST_RESIZE_LEFT;
            if (right)
                return SDL_HITTEST_RESIZE_RIGHT;
            if (top)
                return SDL_HITTEST_RESIZE_TOP;
            if (bottom)
                return SDL_HITTEST_RESIZE_BOTTOM;
            return SDL_HITTEST_NORMAL;
        }

        SDL_HitTestResult SDLCALL borderlessWindowHitTest(SDL_Window* window, const SDL_Point* const area, void* data) {
            auto* const self = static_cast<WindowManager*>(data);
            if (!self || !area)
                return SDL_HITTEST_NORMAL;
            if (self->isFullscreen())
                return SDL_HITTEST_NORMAL;

            if constexpr (kUseManualBorderlessResize) {
                const unsigned active_resize_edge = self->manualResizeEdgeMask();
                if (active_resize_edge != 0)
                    return resizeHitTestResult(active_resize_edge);
            }

            glm::ivec2 size = self->getWindowSize();
            if (window)
                SDL_GetWindowSize(window, &size.x, &size.y);

            // Area corner gestures share the outermost pixels with borderless
            // window resize hit testing. Deliver those presses to the app.
            if (screenGestureAtWindowPoint(window, area->x, area->y))
                return SDL_HITTEST_NORMAL;

            const bool left = area->x >= 0 && area->x < kResizeBorder;
            const bool right = area->x >= size.x - kResizeBorder && area->x < size.x;
            const bool top = area->y >= 0 && area->y < kResizeBorder;
            const bool bottom = area->y >= size.y - kResizeBorder && area->y < size.y;
            const bool titlebar_point = self->isTitlebarDragPoint(area->x, area->y);

            // Wayland supplies per-edge constraints to SDL. Let the compositor
            // decide whether a tiled or maximized window can be resized.
            if (!self->isMaximized() || self->usesWayland()) {
                unsigned edge_mask = 0;
                if (left)
                    edge_mask |= kResizeLeft;
                if (right)
                    edge_mask |= kResizeRight;
                if (top && !titlebar_point)
                    edge_mask |= kResizeTop;
                if (bottom)
                    edge_mask |= kResizeBottom;

                if constexpr (kUseManualBorderlessResize) {
                    if (edge_mask != 0)
                        return SDL_HITTEST_NORMAL;
                } else {
                    const SDL_HitTestResult resize_result = resizeHitTestResult(edge_mask);
                    if (resize_result != SDL_HITTEST_NORMAL)
                        return resize_result;
                }
            }

            if (titlebar_point) {
                if (self->isMaximized() && !self->usesWayland())
                    return SDL_HITTEST_NORMAL;
                if (self->usesEventDrivenTitlebarDrag())
                    return SDL_HITTEST_NORMAL;
                return SDL_HITTEST_DRAGGABLE;
            }

            return SDL_HITTEST_NORMAL;
        }

        bool shouldPreferX11OnGnome() {
#if defined(__linux__)
            // GNOME on Wayland can present undecorated SDL toplevels when the
            // compositor expects client-side decorations but libdecor is not
            // available at runtime. Prefer X11/Xwayland in that case so the
            // native min/max/close buttons remain available.
            const char* const current_desktop = std::getenv("XDG_CURRENT_DESKTOP");
            const char* const session_desktop = std::getenv("XDG_SESSION_DESKTOP");
            const bool is_gnome = containsToken(current_desktop, "GNOME") ||
                                  containsToken(session_desktop, "gnome") ||
                                  containsToken(session_desktop, "GNOME");
            const bool has_wayland = std::getenv("WAYLAND_DISPLAY") != nullptr;
            const bool has_x11 = std::getenv("DISPLAY") != nullptr;
            const bool explicit_driver = std::getenv("SDL_VIDEO_DRIVER") != nullptr;
            return is_gnome && has_wayland && has_x11 && !explicit_driver;
#else
            return false;
#endif
        }

        void reportSdlVideoInitFailure() {
            std::cerr << "Failed to initialize SDL: " << SDL_GetError() << std::endl;

#if defined(__linux__)
            std::cerr << "Compiled SDL video drivers: " << compiledVideoDrivers() << std::endl;
            if (!hasCompiledVideoDriver("x11") && !hasCompiledVideoDriver("wayland")) {
                std::cerr
                    << "This SDL build lacks both X11 and Wayland support. Install the Linux GUI build "
                       "dependencies and rebuild SDL3."
                    << std::endl;
            }
#endif
        }

#if defined(__linux__)
        // Xlib handlers for external window destruction (e.g. xdotool windowclose / XDestroyWindow).
        // Resolved via dlsym so we do not add a hard link requirement beyond what SDL already loads.
        // Handlers run on the event-pump thread; plain stores match the should_close_ convention.
        WindowManager* g_x11_error_owner = nullptr;
        unsigned long g_x11_main_window_id = 0;
        unsigned g_x11_error_main_count = 0;
        unsigned g_x11_error_other_count = 0;
        bool g_x11_io_error_logged = false;

        using XErrorHandlerFn = int (*)(Display*, XErrorEvent*);
        using XIOErrorHandlerFn = int (*)(Display*);
        using XSetErrorHandlerFn = XErrorHandlerFn (*)(XErrorHandlerFn);
        using XSetIOErrorHandlerFn = XIOErrorHandlerFn (*)(XIOErrorHandlerFn);

        bool g_x11_handlers_installed = false;
        XErrorHandlerFn g_x11_previous_error_handler = nullptr;
        XIOErrorHandlerFn g_x11_previous_io_error_handler = nullptr;

        int x11ErrorHandler(Display* /*display*/, XErrorEvent* event) {
            if (!event) {
                return 0;
            }

            const unsigned long resource_id = static_cast<unsigned long>(event->resourceid);
            // Unknown main-window id must not force-exit on unrelated errors;
            // those errors take the swallow branch instead.
            const bool is_main_window =
                g_x11_main_window_id != 0 && resource_id == g_x11_main_window_id;

            if (is_main_window) {
                ++g_x11_error_main_count;
                if (g_x11_error_main_count == 1) {
                    LOG_WARN(
                        "X11 error on main window (error={}, request={}.{}, resourceid=0x{:x}, serial={}); "
                        "requesting clean shutdown (further main-window X errors suppressed)",
                        event->error_code,
                        event->request_code,
                        event->minor_code,
                        resource_id,
                        event->serial);
                }
                // Window is already gone: requestClose alone is cancelled by the exit-confirm UI.
                // ForceExit is the census-clean path that skips confirmation (same as requestApplicationClose).
                if (g_x11_error_owner) {
                    g_x11_error_owner->requestClose();
                }
                lfs::core::events::cmd::ForceExit{}.emit();
            } else {
                ++g_x11_error_other_count;
                if (g_x11_error_other_count == 1) {
                    LOG_WARN(
                        "X11 error on non-main resource (error={}, request={}.{}, resourceid=0x{:x}, "
                        "serial={}, main_window=0x{:x}); swallowing (further non-main X errors suppressed)",
                        event->error_code,
                        event->request_code,
                        event->minor_code,
                        resource_id,
                        event->serial,
                        g_x11_main_window_id);
                }
            }
            // Swallow: do not chain to the previous handler (_XDefaultError calls exit()).
            return 0;
        }

        int x11IOErrorHandler(Display* /*display*/) {
            // Teardown cannot run against a dead display and Python atexit finalization is unsafe here; _exit skips both.
            if (!g_x11_io_error_logged) {
                g_x11_io_error_logged = true;
                LOG_ERROR("X11 IO error: display connection dead; aborting without teardown");
            }
            _exit(1);
        }
#endif
    } // namespace

    WindowManager::WindowManager(const std::string& title, const int width, const int height,
                                 const int monitor_x, const int monitor_y,
                                 const int monitor_width, const int monitor_height)
        : title_(title),
          window_size_(width, height),
          framebuffer_size_(width, height),
          monitor_pos_(monitor_x, monitor_y),
          monitor_size_(monitor_width, monitor_height) {
    }

    gui::NativeDragContext& WindowManager::nativeFileDragContext() {
        if (!native_file_drag_)
            native_file_drag_ = std::make_unique<gui::NativeDragContext>();
        return *native_file_drag_;
    }

    gui::NativeDragScheduler& WindowManager::nativeDragScheduler() {
        if (!native_drag_scheduler_)
            native_drag_scheduler_ = std::make_unique<gui::NativeDragScheduler>();
        return *native_drag_scheduler_;
    }

    void WindowManager::dispatchNativeDrags(std::function<bool()> frame) {
        native_transfer_frame_ = std::move(frame);
        if (native_drag_scheduler_)
            native_drag_scheduler_->dispatch();
    }

    bool WindowManager::advanceNativeTransferFrame() {
        if (!native_transfer_frame_)
            return false;
        auto frame = native_transfer_frame_;
        wakeEventLoop();
        return frame();
    }

    WindowManager::~WindowManager() {
        gamepads_.shutdown();
        // Release our Wayland proxies/queue while SDL's borrowed display is
        // still alive. One context also avoids rebinding globals on panel reload.
        native_file_drag_.reset();
        SDL_RemoveEventWatch(watchEvent, this);
#if defined(__linux__)
        if (g_x11_error_owner == this) {
            g_x11_error_owner = nullptr;
        }
#endif
        if (graphics_context_)
            graphics_context_->disconnectTensorBackend();
        graphics_context_.reset();
        if (window_) {
            SDL_DestroyWindow(window_);
        }
        SDL_Quit();
#if defined(__linux__)
        // Restore after SDL teardown so our swallow handler covers Xlib calls against an
        // externally destroyed window; XSetErrorHandler is display-independent.
        if (g_x11_handlers_installed) {
            const auto set_error_handler =
                reinterpret_cast<XSetErrorHandlerFn>(::dlsym(RTLD_DEFAULT, "XSetErrorHandler"));
            const auto set_io_error_handler =
                reinterpret_cast<XSetIOErrorHandlerFn>(::dlsym(RTLD_DEFAULT, "XSetIOErrorHandler"));
            if (set_error_handler) {
                set_error_handler(g_x11_previous_error_handler);
            }
            if (set_io_error_handler) {
                set_io_error_handler(g_x11_previous_io_error_handler);
            }
            g_x11_handlers_installed = false;
        }
#endif
    }

    void WindowManager::installX11ErrorHandlers() {
#if defined(__linux__)
        const char* const video_driver = SDL_GetCurrentVideoDriver();
        if (!video_driver || std::strcmp(video_driver, "x11") != 0) {
            return;
        }

        const auto set_error_handler =
            reinterpret_cast<XSetErrorHandlerFn>(::dlsym(RTLD_DEFAULT, "XSetErrorHandler"));
        const auto set_io_error_handler =
            reinterpret_cast<XSetIOErrorHandlerFn>(::dlsym(RTLD_DEFAULT, "XSetIOErrorHandler"));
        if (!set_error_handler || !set_io_error_handler) {
            LOG_DEBUG("X11 error handler symbols unavailable via dlsym; skipping install");
            return;
        }

        g_x11_error_owner = this;
        g_x11_main_window_id = 0;
        g_x11_error_main_count = 0;
        g_x11_error_other_count = 0;
        g_x11_io_error_logged = false;
        Display* display = nullptr;
        ::Window xwindow = 0;
        if (getX11WindowHandle(window_, display, xwindow)) {
            g_x11_main_window_id = static_cast<unsigned long>(xwindow);
        } else {
            LOG_WARN("X11 main window id unresolved; X errors will be swallowed, not escalated");
        }

        g_x11_previous_error_handler = set_error_handler(x11ErrorHandler);
        g_x11_previous_io_error_handler = set_io_error_handler(x11IOErrorHandler);
        g_x11_handlers_installed = true;
        LOG_DEBUG("Installed X11 error handlers (main window id=0x{:x})", g_x11_main_window_id);
#endif
    }

    void WindowManager::setInitialWindowState(PersistentWindowState state) {
        if (state.width <= 0 || state.height <= 0)
            return;
        initial_window_state_ = state;
    }

    WindowManager::PersistentWindowState WindowManager::persistentWindowState() const {
        if (hidden_window_state_)
            return *hidden_window_state_;
        PersistentWindowState state;
        state.maximized = isMaximized();
        if (!window_)
            return state;

        // Fullscreen is process-local presentation state. Persist the last
        // windowed rectangle instead so the next launch never inherits the
        // fullscreen display dimensions as ordinary window geometry.
        if (is_fullscreen_) {
            const auto restore_position = is_borderless_maximized_
                                              ? borderless_restore_pos_
                                              : windowed_pos_;
            const auto restore_size = is_borderless_maximized_
                                          ? borderless_restore_size_
                                          : windowed_size_;
            state.x = restore_position.x;
            state.y = restore_position.y;
            state.width = restore_size.x;
            state.height = restore_size.y;
            return state;
        }

        if (is_borderless_maximized_) {
            state.x = borderless_restore_pos_.x;
            state.y = borderless_restore_pos_.y;
            state.width = borderless_restore_size_.x;
            state.height = borderless_restore_size_.y;
            return state;
        }

        SDL_GetWindowPosition(window_, &state.x, &state.y);
        SDL_GetWindowSize(window_, &state.width, &state.height);
        return state;
    }

    bool WindowManager::resetPersistentWindowState() {
        initial_window_state_.reset();
        if (!window_)
            return true;

        if (is_fullscreen_)
            setFullscreen(false);
        if (isMaximized())
            restoreMaximized("reset-persistent-window-state");
        if (is_fullscreen_ || isMaximized()) {
            LOG_WARN("Failed to restore the window before resetting its persistent geometry");
            return false;
        }

        const WindowRectangle target = centeredWindowRectangleOnPrimaryDisplay(1280, 720);

        const bool size_set = SDL_SetWindowSize(window_, target.width, target.height);
        const bool position_set = is_wayland_ || SDL_SetWindowPosition(window_, target.x, target.y);
        if (!size_set || !position_set) {
            LOG_WARN("Failed to reset window geometry to {}x{} at {},{}: {}",
                     target.width, target.height, target.x, target.y, SDL_GetError());
            return false;
        }

        if (target.x == SDL_WINDOWPOS_CENTERED || target.y == SDL_WINDOWPOS_CENTERED) {
            saveBorderlessRestoreGeometry();
            borderless_restore_size_ = {target.width, target.height};
        } else {
            borderless_restore_pos_ = {target.x, target.y};
            borderless_restore_size_ = {target.width, target.height};
        }
        if (!maximizeBorderless("reset-persistent-window-state", false)) {
            updateWindowSize("reset-persistent-window-state", ResizeIntent::Exact);
            wakeEventLoop();
            return false;
        }
        return true;
    }

    void WindowManager::setInputController(InputController* ic) {
        input_controller_ = ic;
        input_router_.setInputController(ic);
        if (input_controller_) {
            input_controller_->setInputRouter(&input_router_);
        }
        updateGamepadService(input_controller_ && input_controller_->gamepadNavigationSettings().enabled);
    }

    void WindowManager::updateGamepadService(bool navigation_enabled) {
        // Preference callbacks can run inside SDL's event watch. Apply their
        // demand after the pump returns, before sampling or entering a wait.
        if (watching_event_ || pumping_events_)
            return;
        const bool active = window_ && (navigation_enabled || gamepad_diagnostics_active_);
        gamepads_.setActive(active);
        if (!active) {
            gamepad_events_.clear();
            gamepad_wake_sample_ = {};
        }
    }

    void WindowManager::setGamepadDiagnosticsActive(bool active) {
        if (gamepad_diagnostics_active_ == active)
            return;
        gamepad_diagnostics_active_ = active;
        updateGamepadService(input_controller_ && input_controller_->gamepadNavigationSettings().enabled);
        if (!active)
            (void)gamepads_.select(0);
    }

    bool WindowManager::init(const VulkanDeviceHooks* const device_hooks) {
#ifndef LFS_GRAPHICS_METAL
        configureValidationLayerSearchPath();
#endif
        // Preserve the initiating press when this same gesture activates us.
        SDL_SetHint(SDL_HINT_MOUSE_FOCUS_CLICKTHROUGH, "1");

        if (shouldPreferX11OnGnome()) {
            SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "x11,wayland");
            LOG_INFO("GNOME Wayland session detected; preferring X11/Xwayland for native window decorations");
        }
        // Report macOS trackpad contacts as touch events so automatic navigation
        // can tell trackpad swipes from mouse wheels.
        SDL_SetHint(SDL_HINT_TRACKPAD_IS_TOUCH_ONLY, "1");

#if defined(__linux__)
        // SDL's X11 fallback double-encodes UTF-8 when the IBus XIM server is absent.
        // Keep IBus selected when its XIM server is available for users who rely on an IME.
        const bool initialized = window::withX11InputModifier(
            [] { return SDL_getenv_unsafe("XMODIFIERS"); },
            [](const std::string& value) { return SDL_setenv_unsafe("XMODIFIERS", value.c_str(), 1); },
            ibusXimAvailable(),
            [this] {
                if (!SDL_Init(SDL_INIT_VIDEO)) {
                    reportSdlVideoInitFailure();
                    return false;
                }

                const auto vulkan_info = probeVulkanLoader();
                if (vulkan_info.enabled && !vulkan_info.loader_available) {
                    LOG_WARN("Vulkan viewer dependency is enabled, but the loader probe failed: {}", vulkan_info.error);
                }

                window_ = SDL_CreateWindow(
                    title_.c_str(),
                    window_size_.x,
                    window_size_.y,
                    SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_HIDDEN |
                        SDL_WINDOW_BORDERLESS);
                return true;
            });
        if (!initialized)
            return false;
#else
        last_error_.clear();
        if (!SDL_Init(SDL_INIT_VIDEO)) {
            const char* const sdl_err = SDL_GetError();
            last_error_ = std::string("Failed to initialize SDL video subsystem: ") +
                          (sdl_err && *sdl_err ? sdl_err : "unknown SDL error");
            reportSdlVideoInitFailure();
            return false;
        }

#ifndef LFS_GRAPHICS_METAL
        const auto vulkan_info = probeVulkanLoader();
        if (vulkan_info.enabled && !vulkan_info.loader_available) {
            LOG_WARN("Vulkan viewer dependency is enabled, but the loader probe failed: {}", vulkan_info.error);
        }
#endif

        window_ = SDL_CreateWindow(
            title_.c_str(),
            window_size_.x,
            window_size_.y,
            (
#ifdef LFS_GRAPHICS_METAL
                SDL_WINDOW_METAL
#else
                SDL_WINDOW_VULKAN
#endif
                ) |
                SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_HIDDEN |
                SDL_WINDOW_BORDERLESS);
#endif
        if (!window_) {
            const char* const sdl_err = SDL_GetError();
            last_error_ = std::string("Failed to create SDL window: ") +
                          (sdl_err && *sdl_err ? sdl_err : "unknown SDL error");
            LOG_ERROR("{}", last_error_);
            std::cerr << last_error_ << std::endl;
            SDL_Quit();
            return false;
        }
        if (!SDL_SetWindowMinimumSize(window_, kMinWindowWidth, kMinWindowHeight)) {
            LOG_DEBUG("Failed to set window minimum size: {}", SDL_GetError());
        }

        is_wayland_ = std::strcmp(SDL_GetCurrentVideoDriver(), "wayland") == 0;
        native_titlebar_move_available_ = hasX11NativeMoveSupport(window_);
        if (native_titlebar_move_available_) {
            LOG_DEBUG("Using X11 native titlebar move for borderless window drag");
        }

        // After SDL video init + window create: swallow BadWindow when the WM destroys our X11
        // window out from under SDL, and request a clean app shutdown instead of _XDefaultError/exit.
        installX11ErrorHandlers();

        if (!SDL_SetWindowHitTest(window_, borderlessWindowHitTest, this)) {
            LOG_DEBUG("SDL window hit testing unavailable: {}", SDL_GetError());
        }

        // Position window on specified monitor (if provided)
        if (!is_wayland_ && monitor_size_.x > 0 && monitor_size_.y > 0) {
            const int xpos = monitor_pos_.x + (monitor_size_.x - window_size_.x) / 2;
            const int ypos = monitor_pos_.y + (monitor_size_.y - window_size_.y) / 2;
            SDL_SetWindowPosition(window_, xpos, ypos);
        }

        if (initial_window_state_) {
            auto state = *initial_window_state_;
            sanitizeInitialWindowState(state);
            const bool position_set = is_wayland_ || SDL_SetWindowPosition(window_, state.x, state.y);
            const bool size_set = SDL_SetWindowSize(window_, state.width, state.height);
            if (!position_set || !size_set) {
                LOG_WARN("Failed to restore saved window geometry {}x{} at {},{}: {}",
                         state.width, state.height, state.x, state.y, SDL_GetError());
            } else if (state.maximized) {
                saveBorderlessRestoreGeometry();
                maximizeBorderless("restore-saved-window-state", false);
            }
        } else if (monitor_size_.x <= 0 || monitor_size_.y <= 0) {
            const auto target = centeredWindowRectangleOnPrimaryDisplay(
                window_size_.x, window_size_.y);
            const bool size_set = SDL_SetWindowSize(window_, target.width, target.height);
            const bool position_set = is_wayland_ || SDL_SetWindowPosition(window_, target.x, target.y);
            if (!size_set || !position_set) {
                LOG_WARN("Failed to apply initial window geometry {}x{} at {},{}: {}",
                         target.width, target.height, target.x, target.y, SDL_GetError());
            } else {
                window_size_ = {target.width, target.height};
            }
        }
        if (!initial_window_state_)
            maximizeBorderless("initial-window-state", true);

        int fb_w = 0;
        int fb_h = 0;
        SDL_GetWindowSizeInPixels(window_, &fb_w, &fb_h);
        if (fb_w <= 0 || fb_h <= 0) {
            const int raw_fb_w = fb_w;
            const int raw_fb_h = fb_h;
            fb_w = window_size_.x > 0 ? window_size_.x : kMinWindowWidth;
            fb_h = window_size_.y > 0 ? window_size_.y : kMinWindowHeight;
            LOG_WARN("SDL reported {}x{} initial pixel size for hidden window; falling back to {}x{}",
                     raw_fb_w, raw_fb_h, fb_w, fb_h);
        }
        framebuffer_size_ = glm::ivec2(fb_w, fb_h);

        graphics_context_ = createGraphicsContext();
#ifdef LFS_GRAPHICS_VULKAN
        if (device_hooks)
            if (auto* const vulkan = dynamic_cast<VulkanGraphicsContext*>(graphics_context_.get()))
                vulkan->setDeviceHooks(*device_hooks);
#endif
        bool graphics_ready = graphics_context_->initialize(window_, framebuffer_size_.x, framebuffer_size_.y);
        if (!graphics_ready && device_hooks) {
            device_hooks_error_ = graphics_context_->lastError();
            LOG_WARN("Graphics init through device hooks failed; retrying without them: {}", device_hooks_error_);
            graphics_context_ = createGraphicsContext();
            graphics_ready = graphics_context_->initialize(window_, framebuffer_size_.x, framebuffer_size_.y);
        }
#ifndef LFS_GRAPHICS_VULKAN
        if (graphics_ready && device_hooks)
            device_hooks_error_ = "Only the Vulkan graphics backend takes Vulkan device hooks";
#endif
        if (!graphics_ready) {
            last_error_ = "Failed to initialize graphics context: " + graphics_context_->lastError();
            LOG_ERROR("{}", last_error_);
            std::cerr << last_error_ << std::endl;
            graphics_context_.reset();
            SDL_DestroyWindow(window_);
            window_ = nullptr;
            SDL_Quit();
            return false;
        }
        graphics_context_->connectTensorBackend();
        graphics_context_->publishPrimaryGpuState();
        if (!graphics_context_->presentBootstrapFrame(0.11f, 0.11f, 0.14f, 1.0f)) {
            last_error_ = "Failed to present graphics bootstrap frame: " + graphics_context_->lastError();
            LOG_ERROR("{}", last_error_);
            std::cerr << last_error_ << std::endl;
            graphics_context_->disconnectTensorBackend();
            graphics_context_.reset();
            SDL_DestroyWindow(window_);
            window_ = nullptr;
            SDL_Quit();
            return false;
        }
        SDL_AddEventWatch(watchEvent, this);
        return true;
    }

    void WindowManager::showWindow() {
        hidden_window_state_.reset();
        if (window_) {
            SDL_ShowWindow(window_);
            SDL_RaiseWindow(window_);
        }
    }

    void WindowManager::hideWindow() {
        if (!window_) {
            return;
        }
        if (!hidden_window_state_) {
            hidden_window_state_ = persistentWindowState();
        }
        SDL_HideWindow(window_);
        SDL_PumpEvents();
    }

    void WindowManager::updateWindowSize(const char* const reason, const ResizeIntent intent) {
        if (!window_) {
            return;
        }

        int winW, winH, fbW, fbH;
        SDL_GetWindowSize(window_, &winW, &winH);
        SDL_GetWindowSizeInPixels(window_, &fbW, &fbH);
        const glm::ivec2 next_window_size(winW, winH);
        const glm::ivec2 next_framebuffer_size(fbW, fbH);
        const bool window_size_changed = next_window_size != window_size_;
        const bool framebuffer_size_changed = next_framebuffer_size != framebuffer_size_;
        const bool size_changed = window_size_changed || framebuffer_size_changed;

        const auto flags = SDL_GetWindowFlags(window_);
        if (size_changed) {
            last_window_size_change_time_ = std::chrono::steady_clock::now();
            LOG_DEBUG("Window size update [{}]: logical {}x{} -> {}x{}, framebuffer {}x{} -> {}x{}, fullscreen={}, flags=0x{:x}",
                      reason,
                      window_size_.x,
                      window_size_.y,
                      next_window_size.x,
                      next_window_size.y,
                      framebuffer_size_.x,
                      framebuffer_size_.y,
                      next_framebuffer_size.x,
                      next_framebuffer_size.y,
                      is_fullscreen_,
                      static_cast<unsigned>(flags));
        } else {
            LOG_DEBUG("Window size update [{}]: unchanged logical {}x{}, framebuffer {}x{}, fullscreen={}, flags=0x{:x}",
                      reason,
                      next_window_size.x,
                      next_window_size.y,
                      next_framebuffer_size.x,
                      next_framebuffer_size.y,
                      is_fullscreen_,
                      static_cast<unsigned>(flags));
        }

        window_size_ = next_window_size;
        framebuffer_size_ = next_framebuffer_size;
        if (graphics_context_ && framebuffer_size_changed) {
            const ResizeIntent effective_intent =
                intent == ResizeIntent::Interactive && (is_fullscreen_ || isMaximized())
                    ? ResizeIntent::Exact
                    : intent;
            const auto graphics_resize_intent =
                effective_intent == ResizeIntent::Exact
                    ? GraphicsResizeIntent::Exact
                    : (isManualResizeActive() ? GraphicsResizeIntent::ManualInteractive
                                              : GraphicsResizeIntent::Interactive);
            graphics_context_->notifyFramebufferResized(fbW, fbH, graphics_resize_intent);
        }
        if (size_changed) {
            lfs::core::events::ui::WindowResized{.width = fbW, .height = fbH}.emit();
        }
    }

    bool WindowManager::hasRecentWindowSizeChange(
        const std::chrono::steady_clock::duration max_age) const {
        if (last_window_size_change_time_ == std::chrono::steady_clock::time_point{}) {
            return false;
        }
        return std::chrono::steady_clock::now() - last_window_size_change_time_ <= max_age;
    }

    namespace {

        [[nodiscard]] bool canCoalesceMouseMotion(const SDL_Event& prev, const SDL_Event& next) {
            return prev.type == SDL_EVENT_MOUSE_MOTION &&
                   next.type == SDL_EVENT_MOUSE_MOTION &&
                   prev.motion.windowID == next.motion.windowID &&
                   prev.motion.which == next.motion.which &&
                   prev.motion.state == next.motion.state;
        }

        void mergeMouseMotion(SDL_Event& pending, const SDL_Event& next) {
            pending.common.timestamp = next.common.timestamp;
            pending.motion.x = next.motion.x;
            pending.motion.y = next.motion.y;
            pending.motion.xrel += next.motion.xrel;
            pending.motion.yrel += next.motion.yrel;
        }

    } // namespace

    bool WindowManager::watchEvent(void* userdata, SDL_Event* event) {
        // Native events are translated on the SDL thread. Focus must be applied
        // before SDL translates the next key into text; worker events stay queued.
        // Skip mouse motion here so bursts coalesce in the main event pump without
        // invoking full UI hit-testing on every raw high-polling-rate sample.
        if (!SDL_IsMainThread())
            return true;
        auto& self = *static_cast<WindowManager*>(userdata);
        if (!self.pumping_events_ || self.watching_event_ || gui::nativeFileDialogActive() ||
            event->type == SDL_EVENT_MOUSE_MOTION)
            return true;
        self.watching_event_ = true;
        self.flushPendingMouseMotion();
        self.drainQueuedEvents();
        self.dispatched_events_.emplace_back(event->type, event->common.timestamp);
        self.dispatchQueuedEvent(*event);
        self.watching_event_ = false;
        return true;
    }

    void WindowManager::dispatchQueuedEvent(const SDL_Event& event) {
        // This path can run inside SDL's event watch. Defer handle ownership
        // changes until the native pump has returned, outside watcher locks.
        switch (event.type) {
        case SDL_EVENT_JOYSTICK_ADDED:
        case SDL_EVENT_JOYSTICK_REMOVED:
        case SDL_EVENT_GAMEPAD_ADDED:
        case SDL_EVENT_GAMEPAD_REMOVED:
        case SDL_EVENT_GAMEPAD_REMAPPED:
        case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
        case SDL_EVENT_GAMEPAD_AXIS_MOTION:
            gamepad_events_.push_back(event);
            break;
        default:
            break;
        }
        const SDL_WindowID id = window_ ? SDL_GetWindowID(window_) : 0;
        if (!input::prepareInjectedPointerEvent(event))
            return;
        if (auto* gui = services().guiOrNull())
            gui->prepareInput();
        if (!shouldSuppressGuiRoutingForResize(event, id))
            frame_input_.processEvent(event, id);
        processEvent(event);
        if (auto* gui = services().guiOrNull())
            gui->prepareInput();
    }

    void WindowManager::dispatchPolledEvent(const SDL_Event& event) {
        const auto token = std::pair(event.type, event.common.timestamp);
        const auto it = std::find(dispatched_events_.begin(), dispatched_events_.end(), token);
        if (it != dispatched_events_.end())
            dispatched_events_.erase(it);
        else
            dispatchQueuedEvent(event);
    }

    void WindowManager::flushPendingMouseMotion() {
        if (!pending_mouse_motion_)
            return;
        const SDL_Event motion = *pending_mouse_motion_;
        pending_mouse_motion_.reset();
        dispatchPolledEvent(motion);
    }

    void WindowManager::queueOrDispatchPolledEvent(const SDL_Event& event) {
        if (event.type == SDL_EVENT_MOUSE_MOTION) {
            if (pending_mouse_motion_ && canCoalesceMouseMotion(*pending_mouse_motion_, event)) {
                mergeMouseMotion(*pending_mouse_motion_, event);
            } else {
                flushPendingMouseMotion();
                pending_mouse_motion_ = event;
            }
            return;
        }
        flushPendingMouseMotion();
        dispatchPolledEvent(event);
    }

    void WindowManager::flushGamepadEvents() {
        const bool navigation_enabled = input_controller_ && input_controller_->gamepadNavigationSettings().enabled;
        updateGamepadService(navigation_enabled);
        if (!navigation_enabled && !gamepad_diagnostics_active_) {
            gamepad_events_.clear();
            return;
        }
        bool devices_changed = false;
        for (const auto& event : gamepad_events_) {
            gamepads_.handleEvent(event);
            devices_changed |= event.type != SDL_EVENT_GAMEPAD_BUTTON_DOWN && event.type != SDL_EVENT_GAMEPAD_AXIS_MOTION;
        }
        gamepad_events_.clear();
        const bool sample_changed = gamepads_.sample(navigation_enabled);
        bool navigation_changed = false;
        if (navigation_enabled) {
            navigation_changed = input::GamepadNavigationSession::needsSampleUpdate(
                gamepad_wake_sample_, gamepads_.navigationSample(), input_controller_->gamepadNavigationSettings().dead_zone,
                input_controller_->gamepadNavigationNeedsNeutral());
        }
        gamepad_wake_sample_ = gamepads_.navigationSample();
        if (devices_changed || navigation_changed || (sample_changed && gamepads_.diagnosticSelected() != 0))
            lfs::python::request_redraw();
    }

    bool WindowManager::drainQueuedEvents() {
        bool drained = false;
        SDL_Event event;
        while (SDL_PeepEvents(&event, 1, SDL_GETEVENT, SDL_EVENT_FIRST, SDL_EVENT_LAST) > 0) {
            drained = true;
            queueOrDispatchPolledEvent(event);
        }
        flushPendingMouseMotion();
        return drained;
    }

    void WindowManager::pollEvents() {
        input::finishInjectedPointerFrame();
        updateGamepadService(input_controller_ && input_controller_->gamepadNavigationSettings().enabled);
        frame_input_.beginFrame();
        SDL_Event event;
        // Drain previously queued events before pumping new native events.
        drainQueuedEvents();
        pumping_events_ = true;
        while (!gui::preserveNativeDragInput() && SDL_PollEvent(&event))
            queueOrDispatchPolledEvent(event);
        flushPendingMouseMotion();
        pumping_events_ = false;
        dispatched_events_.clear();
        if (isManualResizeActive())
            updateManualResize();
        finishTitlebarDragIfReleased();
        frame_input_.finalize(window_);
        flushGamepadEvents();
        suppressFrameInputForManualResize();
        pinFrameInputForValueDrag();
        flushPendingTitlebarDoubleClick();
    }

    void WindowManager::waitEvents(std::optional<double> timeout_seconds) {
        input::finishInjectedPointerFrame();
        updateGamepadService(input_controller_ && input_controller_->gamepadNavigationSettings().enabled);
        if (gui::preserveNativeDragInput()) {
            // SDL's native pump removes WM_LBUTTONUP from OLE's message queue.
            // Keep rendering during a hover-time export, but let DoDragDrop
            // consume the release itself when the receiver's GetData returns.
            pollEvents();
            SDL_Delay(1);
            return;
        }
        // A native receiver is waiting for our export. Minimized windows and
        // renderer recovery must not turn the modal frame into an infinite wait.
        if (native_drag_scheduler_ && native_drag_scheduler_->busy())
            timeout_seconds = timeout_seconds ? std::min(*timeout_seconds, 0.025) : std::optional<double>{0.025};
        frame_input_.beginFrame();
        SDL_Event event;
        if (graphics_context_ &&
            graphics_context_->hasPendingResize()) {
            const double resize_wait = graphics_context_->secondsUntilPendingResizeReady();
            const double resize_deadline = resize_wait > 0.0
                                               ? std::max(kPendingResizeMinWaitSeconds, resize_wait)
                                               : 0.0;
            timeout_seconds = timeout_seconds ? std::min(*timeout_seconds, resize_deadline)
                                              : std::optional<double>{resize_deadline};
        }
        if (isManualResizeActive())
            timeout_seconds = timeout_seconds ? std::min(*timeout_seconds, 1.0 / 120.0)
                                              : std::optional<double>{1.0 / 120.0};
        const int timeout_ms = drainQueuedEvents() ? 0
                               : timeout_seconds   ? static_cast<int>(std::max<long>(0, std::lround(*timeout_seconds * 1000.0)))
                                                   : -1;
        pumping_events_ = true;
        if (SDL_WaitEventTimeout(&event, timeout_ms)) {
            do {
                queueOrDispatchPolledEvent(event);
            } while (SDL_PollEvent(&event));
        }
        flushPendingMouseMotion();
        pumping_events_ = false;
        dispatched_events_.clear();
        if (isManualResizeActive())
            updateManualResize();
        finishTitlebarDragIfReleased();
        frame_input_.finalize(window_);
        flushGamepadEvents();
        suppressFrameInputForManualResize();
        pinFrameInputForValueDrag();
        flushPendingTitlebarDoubleClick();
    }

    bool WindowManager::shouldClose() const {
        return should_close_;
    }

    void WindowManager::cancelClose() {
        should_close_ = false;
    }

    void WindowManager::wakeEventLoop() {
        if (!SDL_WasInit(SDL_INIT_EVENTS)) {
            return;
        }

        // Wake SDL_WaitEventTimeout so queued viewer-thread work is serviced promptly.
        SDL_Event event{};
        event.type = SDL_EVENT_USER;
        // Watches run under SDL's watcher mutex. A worker may hold the Python
        // lock while waking us, so enqueue wakeups without invoking watches.
        SDL_PeepEvents(&event, 1, SDL_ADDEVENT, 0, 0);
    }

    bool WindowManager::shouldSuppressGuiRoutingForResize(const SDL_Event& event,
                                                          const unsigned int main_window_id) const {
        if constexpr (!kUseManualBorderlessResize)
            return false;

        switch (event.type) {
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
        case SDL_EVENT_MOUSE_BUTTON_UP:
        case SDL_EVENT_MOUSE_MOTION:
        case SDL_EVENT_MOUSE_WHEEL:
            if (!eventTargetsWindow(event, main_window_id))
                return false;
            break;
        default:
            return false;
        }

        if (isManualResizeActive())
            return true;

        if (event.type != SDL_EVENT_MOUSE_BUTTON_DOWN ||
            event.button.button != SDL_BUTTON_LEFT) {
            return false;
        }

        const int mouse_x = static_cast<int>(std::round(event.button.x));
        const int mouse_y = static_cast<int>(std::round(event.button.y));
        if (screenGestureAtWindowPoint(window_, mouse_x, mouse_y))
            return false;
        return resizeEdgeAt(mouse_x, mouse_y) != ResizeEdge::NoEdge;
    }

    void WindowManager::processEvent(const SDL_Event& event) {
        const SDL_WindowID main_window_id = window_ ? SDL_GetWindowID(window_) : 0;

        if (auto* gui = services().guiOrNull()) {
            if (gui->processNativeWindowEvent(event)) {
                gui->dispatchInputEvent(event);
                if (auto* rendering = services().renderingOrNull())
                    rendering->markDirty(DirtyFlag::OVERLAY, FrameReason::Overlay);
                return;
            }
        }

        if (std::getenv("LFS_TRACE_INPUT") && (event.type == SDL_EVENT_TEXT_INPUT || event.type == SDL_EVENT_KEY_DOWN))
            LOG_INFO("INPUT arrival type={} key={} text={} active={}", event.type,
                     event.type == SDL_EVENT_KEY_DOWN ? int(event.key.scancode) : 0,
                     event.type == SDL_EVENT_TEXT_INPUT ? event.text.text : "", SDL_TextInputActive(window_));

        gui::RmlUIManager::InputDispatchResult dispatched;
        if (eventTargetsWindow(event, main_window_id) && !shouldSuppressGuiRoutingForResize(event, main_window_id)) {
            if (auto* gui = services().guiOrNull()) {
                // A value drag owns the hidden pointer; the UI sees it resting at the grab point.
                const auto anchor = input_controller_ ? input_controller_->valueDragAnchor() : std::nullopt;
                if (!anchor) {
                    dispatched = gui->dispatchInputEvent(event);
                } else if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN || event.type == SDL_EVENT_MOUSE_BUTTON_UP) {
                    SDL_Event pinned = event;
                    pinned.button.x = anchor->x;
                    pinned.button.y = anchor->y;
                    dispatched = gui->dispatchInputEvent(pinned);
                } else if (event.type != SDL_EVENT_MOUSE_MOTION) {
                    dispatched = gui->dispatchInputEvent(event);
                }
            }
        }

        switch (event.type) {
        case SDL_EVENT_QUIT:
            should_close_ = true;
            break;

        case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
            if (!eventTargetsWindow(event, main_window_id))
                break;
            should_close_ = true;
            break;

        case SDL_EVENT_WINDOW_FOCUS_LOST:
            if (!eventTargetsWindow(event, main_window_id))
                break;
            lfs::core::events::internal::WindowFocusLost{}.emit();
            input_router_.onWindowFocusLost();
            if (input_controller_) {
                input_controller_->onWindowFocusLost();
            }
            titlebar_drag_active_ = false;
            finishManualResize();
            break;

        case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED:
            if (!eventTargetsWindow(event, main_window_id))
                break;
            if (window_) {
                const float scale = SDL_GetWindowDisplayScale(window_);
                lfs::core::events::internal::DisplayScaleChanged{.scale = scale}.emit();
            }
            updateWindowSize(windowEventName(event.type), ResizeIntent::Exact);
            break;

        case SDL_EVENT_WINDOW_MAXIMIZED:
            if (!eventTargetsWindow(event, main_window_id))
                break;
            LOG_DEBUG("SDL window event: {} data1={} data2={} fullscreen={}",
                      windowEventName(event.type),
                      event.window.data1,
                      event.window.data2,
                      is_fullscreen_);
            normalizeNativeMaximize("native-window-maximized");
            break;

        case SDL_EVENT_WINDOW_RESIZED:
        case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
        case SDL_EVENT_WINDOW_MINIMIZED:
        case SDL_EVENT_WINDOW_RESTORED:
            if (!eventTargetsWindow(event, main_window_id))
                break;
            LOG_DEBUG("SDL window event: {} data1={} data2={} fullscreen={}",
                      windowEventName(event.type),
                      event.window.data1,
                      event.window.data2,
                      is_fullscreen_);
            updateWindowSize(windowEventName(event.type),
                             event.type == SDL_EVENT_WINDOW_RESTORED ||
                                     event.type == SDL_EVENT_WINDOW_MINIMIZED
                                 ? ResizeIntent::Exact
                                 : ResizeIntent::Interactive);
            break;

        case SDL_EVENT_WINDOW_ENTER_FULLSCREEN:
            if (!eventTargetsWindow(event, main_window_id))
                break;
            is_fullscreen_ = true;
            LOG_DEBUG("SDL window event: {} data1={} data2={}",
                      windowEventName(event.type),
                      event.window.data1,
                      event.window.data2);
            updateWindowSize(windowEventName(event.type), ResizeIntent::Exact);
            break;

        case SDL_EVENT_WINDOW_LEAVE_FULLSCREEN:
            if (!eventTargetsWindow(event, main_window_id))
                break;
            is_fullscreen_ = false;
            LOG_DEBUG("SDL window event: {} data1={} data2={}",
                      windowEventName(event.type),
                      event.window.data1,
                      event.window.data2);
            updateWindowSize(windowEventName(event.type), ResizeIntent::Exact);
            break;

        case SDL_EVENT_MOUSE_BUTTON_DOWN:
        case SDL_EVENT_MOUSE_BUTTON_UP: {
            if (event.type == SDL_EVENT_MOUSE_BUTTON_UP &&
                event.button.button == SDL_BUTTON_LEFT &&
                isManualResizeActive()) {
                releaseManualResize();
                break;
            }

            if (!eventTargetsWindow(event, main_window_id))
                break;
            const int mouse_x = static_cast<int>(std::round(event.button.x));
            const int mouse_y = static_cast<int>(std::round(event.button.y));
            const bool titlebar_point = isTitlebarDragPoint(mouse_x, mouse_y);
            // Record GUI ownership at the press and carry it in the frame buffer.
            // Frame-time bounds miss GUI edges overlapping the viewport (the dock resize
            // strip) and layout changes. Input routing reuses this hit, including keyboard intent.
            const auto position = glm::vec2(event.button.x, event.button.y) * input::windowPixelScale(window_);
            gui::GuiHitTestResult press_hit;
            if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
                if (auto* const gui = services().guiOrNull())
                    press_hit = gui->hitTestMouseButton(position.x, position.y);
                frame_input_.notePressOwner(
                    event.button.button,
                    press_hit.blocks_pointer || press_hit.blocks_mouse_button);
            }
            if (event.button.button == SDL_BUTTON_LEFT) {
                if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
                    const ResizeEdge resize_edge = resizeEdgeAt(mouse_x, mouse_y);
                    if (resize_edge != ResizeEdge::NoEdge) {
                        if (!screenGestureAtWindowPoint(window_, mouse_x, mouse_y)) {
                            if constexpr (kUseManualBorderlessResize) {
                                beginManualResize(resize_edge);
                                break;
                            }
                            break;
                        }
                    }
                }

                if (event.type == SDL_EVENT_MOUSE_BUTTON_UP && titlebar_drag_active_) {
                    finishTitlebarDrag();
                    break;
                }

                if (titlebar_point && event.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
                    if (event.button.clicks >= 2 || pending_titlebar_double_click_) {
                        titlebar_drag_active_ = false;
                        pending_titlebar_double_click_ = true;
                    } else {
                        beginTitlebarDrag(mouse_x, mouse_y);
                        if (native_titlebar_move_available_ && !titlebar_drag_started_maximized_) {
                            beginTitlebarNativeMove();
                        }
                    }
                    break;
                }
            }
            if (!input_controller_)
                break;
            const int button = input::sdlMouseButtonToApp(event.button.button);
            const int action = (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN) ? input::ACTION_PRESS : input::ACTION_RELEASE;
            input_router_.beginMouseButton(action, position.x, position.y, press_hit);
            input_controller_->handleMouseButton(button, action, position.x, position.y);
            input_router_.endMouseButton(action, position.x, position.y);
            break;
        }

        case SDL_EVENT_MOUSE_MOTION:
            if (isManualResizeActive()) {
                updateManualResize();
                break;
            }
            if (!eventTargetsWindow(event, main_window_id))
                break;
            if (titlebar_drag_active_) {
                updateTitlebarDrag();
                break;
            }
            if (input_controller_) {
                const auto scale = input::windowPixelScale(window_);
                const auto position = glm::vec2(event.motion.x, event.motion.y) * scale;
                const auto motion = glm::vec2(event.motion.xrel, event.motion.yrel) * scale;
                input_controller_->handleMouseMove(position.x, position.y, glm::dvec2(motion));
            }
            updateResizeCursor(static_cast<int>(std::round(event.motion.x)),
                               static_cast<int>(std::round(event.motion.y)));
            break;

        case SDL_EVENT_MOUSE_WHEEL:
            if (!eventTargetsWindow(event, main_window_id))
                break;
            if (input_controller_) {
                input_controller_->handleScroll(event.wheel.x, event.wheel.y);
            }
            break;

        case SDL_EVENT_PINCH_UPDATE:
            // macOS sends trackpad pinches without a window, so no window filter.
            if (input_controller_) {
                input_controller_->handlePinch(event.pinch.scale);
            }
            break;

        case SDL_EVENT_FINGER_DOWN:
        case SDL_EVENT_FINGER_UP:
        case SDL_EVENT_FINGER_CANCELED:
            // Trackpad touches are indirect and arrive without a window too.
            if (input_controller_) {
                const SDL_TouchDeviceType type = SDL_GetTouchDeviceType(event.tfinger.touchID);
                if (type == SDL_TOUCH_DEVICE_INDIRECT_ABSOLUTE || type == SDL_TOUCH_DEVICE_INDIRECT_RELATIVE)
                    input_controller_->handleTrackpadTouch(event.type == SDL_EVENT_FINGER_DOWN);
            }
            break;

        case SDL_EVENT_KEY_DOWN:
        case SDL_EVENT_KEY_UP: {
            if (!eventTargetsWindow(event, main_window_id))
                break;
            if (!input_controller_)
                break;
            const int physical_key = input::sdlScancodeToAppKey(event.key.scancode);
            // Resolve shortcuts without modifiers (for example, '=' + Shift stays
            // KEY_EQUAL plus Shift), with the physical top row reserved for digits.
            const int logical_key = input::sdlShortcutKeyToAppKey(
                event.key.scancode, SDL_GetKeyFromScancode(event.key.scancode, SDL_KMOD_NONE, false));
            const int action = event.key.down
                                   ? (event.key.repeat ? input::ACTION_REPEAT : input::ACTION_PRESS)
                                   : input::ACTION_RELEASE;
            SDL_Keymod sdl_mods = event.key.mod;
            if ((SDL_GetModState() & SDL_KMOD_MODE) != 0)
                sdl_mods = static_cast<SDL_Keymod>(sdl_mods | SDL_KMOD_MODE);
            const int mods = input::sdlModsToAppMods(sdl_mods);
            input_controller_->handleKey(
                physical_key, logical_key, static_cast<int>(event.key.scancode), action, mods, dispatched.owned_release, dispatched.consumed);
            break;
        }

        case SDL_EVENT_DROP_FILE:
            if (gui::NativeDragScheduler::outgoingDragActive()) {
                pending_drop_files_.clear();
                break;
            }
            LOG_DEBUG("SDL drop file: window={} data={}", event.drop.windowID,
                      event.drop.data ? event.drop.data : "(null)");
            if (!eventTargetsWindow(event, main_window_id))
                break;
            if (event.drop.data) {
                pending_drop_files_.emplace_back(event.drop.data);
            }
            break;

        case SDL_EVENT_DROP_TEXT:
            // A file drag that reached us as text (e.g. an X11 source offering
            // text/plain ahead of text/uri-list) carries no usable file list.
            LOG_DEBUG("SDL drop text ignored: window={} text={}", event.drop.windowID,
                      event.drop.data ? event.drop.data : "(null)");
            break;

        case SDL_EVENT_DROP_BEGIN:
            LOG_DEBUG("SDL drop begin: window={}", event.drop.windowID);
            break;

        case SDL_EVENT_DROP_COMPLETE:
            if (gui::NativeDragScheduler::outgoingDragActive()) {
                pending_drop_files_.clear();
                break;
            }
            LOG_DEBUG("SDL drop complete: window={} pending_files={}", event.drop.windowID,
                      pending_drop_files_.size());
            if (!eventTargetsWindow(event, main_window_id))
                break;
            if (input_controller_ && !pending_drop_files_.empty()) {
                input_controller_->handleFileDrop(pending_drop_files_);
                pending_drop_files_.clear();
            }
            break;

        default:
            break;
        }
    }

    void WindowManager::setFullscreen(const bool fullscreen) {
        if (!window_)
            return;

        LOG_DEBUG("setFullscreen request: target={}, current={}, logical={}x{}, framebuffer={}x{}",
                  fullscreen,
                  is_fullscreen_,
                  window_size_.x,
                  window_size_.y,
                  framebuffer_size_.x,
                  framebuffer_size_.y);

        if (fullscreen == is_fullscreen_) {
            LOG_DEBUG("setFullscreen request already satisfied: fullscreen={}", is_fullscreen_);
            return;
        }

        if (!fullscreen) {
            if (!SDL_SetWindowFullscreen(window_, false)) {
                LOG_WARN("Failed to leave fullscreen: {}", SDL_GetError());
                return;
            }
            if (!is_wayland_)
                SDL_SetWindowPosition(window_, windowed_pos_.x, windowed_pos_.y);
            SDL_SetWindowSize(window_, windowed_size_.x, windowed_size_.y);
            is_fullscreen_ = false;
            LOG_DEBUG("setFullscreen leave requested: restoring windowed pos={}x{}, size={}x{}",
                      windowed_pos_.x,
                      windowed_pos_.y,
                      windowed_size_.x,
                      windowed_size_.y);
        } else {
            SDL_GetWindowPosition(window_, &windowed_pos_.x, &windowed_pos_.y);
            SDL_GetWindowSize(window_, &windowed_size_.x, &windowed_size_.y);
            if (!SDL_SetWindowFullscreen(window_, true)) {
                LOG_WARN("Failed to enter fullscreen: {}", SDL_GetError());
                return;
            }
            is_fullscreen_ = true;
            LOG_DEBUG("setFullscreen enter requested: saved windowed pos={}x{}, size={}x{}",
                      windowed_pos_.x,
                      windowed_pos_.y,
                      windowed_size_.x,
                      windowed_size_.y);
        }

        updateWindowSize(fullscreen ? "setFullscreen-enter" : "setFullscreen-leave",
                         ResizeIntent::Exact);
        wakeEventLoop();
    }

    bool WindowManager::isMaximized() const {
        return is_borderless_maximized_ || isSdlMaximized();
    }

    void WindowManager::minimize() {
        if (!window_)
            return;
        if (!SDL_MinimizeWindow(window_))
            LOG_WARN("Failed to minimize window: {}", SDL_GetError());
    }

    void WindowManager::toggleMaximized() {
        if (!window_)
            return;

        if (isMaximized()) {
            restoreMaximized("toggleMaximized-restore");
            return;
        }

        maximizeBorderless("toggleMaximized-maximize", true);
    }

    void WindowManager::setTitlebarDragRegion(const int height_px, std::vector<HitTestRect> excluded_rects) {
        titlebar_drag_height_px_ = std::max(0, height_px);
        titlebar_drag_excluded_rects_ = std::move(excluded_rects);
    }

    void WindowManager::clearTitlebarDragRegion() {
        titlebar_drag_height_px_ = 0;
        titlebar_drag_excluded_rects_.clear();
        pending_titlebar_double_click_ = false;
        titlebar_drag_active_ = false;
    }

    bool WindowManager::isTitlebarDragPoint(const int x, const int y) const {
        const auto pixel = glm::vec2(x, y) * input::windowPixelScale(window_);
        if (titlebar_drag_height_px_ <= 0 || pixel.y < 0 || pixel.y >= titlebar_drag_height_px_)
            return false;

        for (const auto& rect : titlebar_drag_excluded_rects_) {
            if (rect.w <= 0 || rect.h <= 0)
                continue;
            if (pixel.x >= rect.x && pixel.x < rect.x + rect.w &&
                pixel.y >= rect.y && pixel.y < rect.y + rect.h)
                return false;
        }

        return true;
    }

    void WindowManager::beginTitlebarNativeMove() {
        if (!window_ || is_fullscreen_ || !native_titlebar_move_available_)
            return;

        if (!requestX11WindowMove(window_)) {
            native_titlebar_move_available_ = false;
            LOG_WARN("Failed to start native titlebar window move; falling back to SDL hit-testing");
        }
    }

    unsigned WindowManager::manualResizeEdgeMask() const {
        return static_cast<unsigned>(manual_resize_edge_);
    }

    WindowManager::ResizeEdge WindowManager::resizeEdgeAt(const int x, const int y) const {
        if (!window_ || is_fullscreen_ || isMaximized())
            return ResizeEdge::NoEdge;

        glm::ivec2 size = getWindowSize();
        SDL_GetWindowSize(window_, &size.x, &size.y);
        if (size.x <= 0 || size.y <= 0)
            return ResizeEdge::NoEdge;

        const bool left = x >= 0 && x < kResizeBorder;
        const bool right = x >= size.x - kResizeBorder && x < size.x;
        const bool top = y >= 0 && y < kResizeBorder;
        const bool bottom = y >= size.y - kResizeBorder && y < size.y;

        unsigned edge = 0;
        if (left)
            edge |= static_cast<unsigned>(ResizeEdge::Left);
        if (right)
            edge |= static_cast<unsigned>(ResizeEdge::Right);
        if (top && !isTitlebarDragPoint(x, y))
            edge |= static_cast<unsigned>(ResizeEdge::Top);
        if (bottom)
            edge |= static_cast<unsigned>(ResizeEdge::Bottom);

        return static_cast<ResizeEdge>(edge);
    }

    void WindowManager::setResizeCursorForEdge(const ResizeEdge edge) {
        if (gui::NativeDragScheduler::ownsNativeCursor())
            return;
        if constexpr (!kUseManualBorderlessResize)
            return;

        if (edge == ResizeEdge::NoEdge)
            return;

        const auto has_edge = [edge](const ResizeEdge flag) {
            return (static_cast<unsigned>(edge) & static_cast<unsigned>(flag)) != 0;
        };
        SDL_Cursor* cursor = nullptr;
        static SDL_Cursor* ew_cursor = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_EW_RESIZE);
        static SDL_Cursor* ns_cursor = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_NS_RESIZE);
        static SDL_Cursor* nwse_cursor = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_NWSE_RESIZE);
        static SDL_Cursor* nesw_cursor = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_NESW_RESIZE);

        if ((has_edge(ResizeEdge::Left) && has_edge(ResizeEdge::Top)) ||
            (has_edge(ResizeEdge::Right) && has_edge(ResizeEdge::Bottom))) {
            cursor = nwse_cursor;
        } else if ((has_edge(ResizeEdge::Right) && has_edge(ResizeEdge::Top)) ||
                   (has_edge(ResizeEdge::Left) && has_edge(ResizeEdge::Bottom))) {
            cursor = nesw_cursor;
        } else if (has_edge(ResizeEdge::Left) || has_edge(ResizeEdge::Right)) {
            cursor = ew_cursor;
        } else if (has_edge(ResizeEdge::Top) || has_edge(ResizeEdge::Bottom)) {
            cursor = ns_cursor;
        }
        if (cursor)
            SDL_SetCursor(cursor);
    }

    void WindowManager::refreshResizeCursor() {
        if constexpr (!kUseManualBorderlessResize)
            return;

        if (!window_ || is_fullscreen_ || isMaximized())
            return;

        if (isManualResizeActive()) {
            setResizeCursorForEdge(manual_resize_edge_);
            return;
        }

        if ((SDL_GetWindowFlags(window_) & SDL_WINDOW_MOUSE_FOCUS) == 0)
            return;

        float mouse_x = 0.0f;
        float mouse_y = 0.0f;
        input::mouseStateInWindowCoordinates(window_, &mouse_x, &mouse_y);
        setResizeCursorForEdge(resizeEdgeAt(static_cast<int>(std::round(mouse_x)),
                                            static_cast<int>(std::round(mouse_y))));
    }

    void WindowManager::updateResizeCursor(const int x, const int y) {
        if constexpr (!kUseManualBorderlessResize)
            return;

        if (!window_ || isManualResizeActive() || is_fullscreen_ || isMaximized())
            return;

        setResizeCursorForEdge(resizeEdgeAt(x, y));
    }

    void WindowManager::beginManualResize(const ResizeEdge edge) {
        if constexpr (!kUseManualBorderlessResize)
            return;

        if (!window_ || edge == ResizeEdge::NoEdge || is_fullscreen_ || isMaximized())
            return;

        if (manual_resize_release_global_ && edge == manual_resize_edge_) {
            manual_resize_release_global_.reset();
            SDL_CaptureMouse(true);
            return;
        }
        if (isManualResizeActive()) {
            finishManualResize();
        }
        manual_resize_edge_ = edge;
        manual_resize_start_global_ = globalMousePosition(window_);
        SDL_GetWindowPosition(window_, &manual_resize_start_pos_.x, &manual_resize_start_pos_.y);
        SDL_GetWindowSize(window_, &manual_resize_start_size_.x, &manual_resize_start_size_.y);
        saveBorderlessRestoreGeometry();
        SDL_CaptureMouse(true);
        if (graphics_context_) {
            graphics_context_->prepareManualResize();
        }
        lfs::core::events::ui::WindowResizeInteraction{.active = true}.emit();
        wakeEventLoop();
    }

    void WindowManager::updateManualResize() {
        if (!window_ || !isManualResizeActive())
            return;

        const auto has_edge = [this](const ResizeEdge flag) {
            return (static_cast<unsigned>(manual_resize_edge_) & static_cast<unsigned>(flag)) != 0;
        };
        const auto current_global = manual_resize_release_global_ ? *manual_resize_release_global_ : globalMousePosition(window_);
        const glm::ivec2 delta = current_global - manual_resize_start_global_;

        int next_x = manual_resize_start_pos_.x;
        int next_y = manual_resize_start_pos_.y;
        int next_w = manual_resize_start_size_.x;
        int next_h = manual_resize_start_size_.y;

        if (has_edge(ResizeEdge::Left)) {
            next_w = manual_resize_start_size_.x - delta.x;
            next_x = manual_resize_start_pos_.x + delta.x;
            if (next_w < kMinWindowWidth) {
                next_w = kMinWindowWidth;
                next_x = manual_resize_start_pos_.x + manual_resize_start_size_.x - next_w;
            }
        } else if (has_edge(ResizeEdge::Right)) {
            next_w = manual_resize_start_size_.x + delta.x;
            next_w = std::max(next_w, kMinWindowWidth);
        }

        if (has_edge(ResizeEdge::Top)) {
            next_h = manual_resize_start_size_.y - delta.y;
            next_y = manual_resize_start_pos_.y + delta.y;
            if (next_h < kMinWindowHeight) {
                next_h = kMinWindowHeight;
                next_y = manual_resize_start_pos_.y + manual_resize_start_size_.y - next_h;
            }
        } else if (has_edge(ResizeEdge::Bottom)) {
            next_h = manual_resize_start_size_.y + delta.y;
            next_h = std::max(next_h, kMinWindowHeight);
        }

        int current_x = 0;
        int current_y = 0;
        int current_w = 0;
        int current_h = 0;
        SDL_GetWindowPosition(window_, &current_x, &current_y);
        SDL_GetWindowSize(window_, &current_w, &current_h);

        const bool position_changed = next_x != current_x || next_y != current_y;
        const bool size_changed = next_w != current_w || next_h != current_h;
        if (size_changed && graphics_context_ && graphics_context_->manualResizePreparationPending()) {
            return;
        }
        if (position_changed) {
            SDL_SetWindowPosition(window_, next_x, next_y);
        }
        if (size_changed) {
            SDL_SetWindowSize(window_, next_w, next_h);
        }
        if (position_changed || size_changed) {
            updateWindowSize("manual-resize-drag", ResizeIntent::Interactive);
        }
        if (manual_resize_release_global_) {
            finishManualResize();
        } else {
            setResizeCursorForEdge(manual_resize_edge_);
        }
    }

    void WindowManager::releaseManualResize() {
        if (!manual_resize_release_global_) {
            // A short drag can end before the padded frame is presented.
            manual_resize_release_global_ = globalMousePosition(window_);
            SDL_CaptureMouse(false);
        }
        updateManualResize();
    }

    void WindowManager::finishManualResize() {
        if (!isManualResizeActive())
            return;

        manual_resize_edge_ = ResizeEdge::NoEdge;
        manual_resize_release_global_.reset();
        SDL_CaptureMouse(false);
        SDL_SetCursor(SDL_GetDefaultCursor());
        const auto previous_framebuffer_size = framebuffer_size_;
        updateWindowSize("manual-resize-end", ResizeIntent::Exact);
        if (graphics_context_ && framebuffer_size_ == previous_framebuffer_size) {
            // Even a click with no size change can have prepared a padded swapchain.
            graphics_context_->notifyFramebufferResized(framebuffer_size_.x, framebuffer_size_.y,
                                                        GraphicsResizeIntent::Exact);
        }
        lfs::core::events::ui::WindowResizeInteraction{.active = false}.emit();
        wakeEventLoop();
    }

    void WindowManager::pinFrameInputForValueDrag() {
        const auto pin = input_controller_ ? input_controller_->takeValueDragPin() : std::nullopt;
        if (!pin)
            return;
        const glm::vec2 pixels = *pin * input::windowPixelScale(window_);
        frame_input_.mouse_x = pixels.x;
        frame_input_.mouse_y = pixels.y;
        frame_input_.mouse_dx = 0.0f;
        frame_input_.mouse_dy = 0.0f;
        for (auto& event : frame_input_.mouse_button_events) {
            event.x = pixels.x;
            event.y = pixels.y;
        }
    }

    void WindowManager::suppressFrameInputForManualResize() {
        if (!isManualResizeActive())
            return;

        frame_input_.mouse_x = -100000.0f;
        frame_input_.mouse_y = -100000.0f;
        frame_input_.mouse_down[0] = false;
        frame_input_.mouse_down[1] = false;
        frame_input_.mouse_down[2] = false;
        frame_input_.mouse_clicked[0] = false;
        frame_input_.mouse_clicked[1] = false;
        frame_input_.mouse_clicked[2] = false;
        frame_input_.mouse_released[0] = false;
        frame_input_.mouse_released[1] = false;
        frame_input_.mouse_released[2] = false;
        frame_input_.mouse_wheel = 0.0f;
        frame_input_.mouse_wheel_x = 0.0f;
        frame_input_.pinch_scale = 1.0f;
        frame_input_.mouse_dx = 0.0f;
        frame_input_.mouse_dy = 0.0f;
        frame_input_.mouse_button_events.clear();
        frame_input_.mouse_moved = false;
    }

    void WindowManager::beginTitlebarDrag(const int local_x, const int local_y) {
        if (!window_ || is_fullscreen_)
            return;

        titlebar_drag_start_global_ = globalMousePosition(window_);
        titlebar_drag_start_local_ = glm::ivec2(local_x, local_y);
        titlebar_drag_started_maximized_ = isMaximized();

        if (!titlebar_drag_started_maximized_) {
            saveBorderlessRestoreGeometry();
        }
        titlebar_drag_active_ = true;
    }

    void WindowManager::updateTitlebarDrag() {
        if (!window_ || !titlebar_drag_active_)
            return;

        if (titlebar_drag_started_maximized_) {
            if (!titlebarDragMovedEnough())
                return;

            if (isMaximized()) {
                restoreMaximizedForTitlebarDrag();
                if (isMaximized())
                    return;
            }

            if (!native_titlebar_move_available_) {
                updateManualTitlebarMove();
            }
        }
    }

    void WindowManager::finishTitlebarDrag() {
        if (!titlebar_drag_active_)
            return;

        const bool should_maximize = window_ &&
                                     !is_fullscreen_ &&
                                     !isMaximized() &&
                                     titlebarDragMovedEnough() &&
                                     isTitlebarDragAtDisplayTop();
        titlebar_drag_active_ = false;

        if (!should_maximize)
            return;

        maximizeBorderless("titlebar-drag-top-maximize", false);
    }

    void WindowManager::finishTitlebarDragIfReleased() {
        if (!titlebar_drag_active_ && !isManualResizeActive())
            return;

        const SDL_MouseButtonFlags buttons = input::globalMouseState(window_, nullptr, nullptr);
        if ((buttons & SDL_BUTTON_LMASK) != 0)
            return;

        if (isManualResizeActive())
            releaseManualResize();
        if (titlebar_drag_active_)
            finishTitlebarDrag();
    }

    bool WindowManager::isSdlMaximized() const {
        return window_ && (SDL_GetWindowFlags(window_) & SDL_WINDOW_MAXIMIZED) != 0;
    }

    void WindowManager::saveBorderlessRestoreGeometry() {
        if (!window_)
            return;

        SDL_GetWindowPosition(window_, &borderless_restore_pos_.x, &borderless_restore_pos_.y);
        SDL_GetWindowSize(window_, &borderless_restore_size_.x, &borderless_restore_size_.y);
    }

    void WindowManager::normalizeNativeMaximize(const char* const reason) {
        if (!window_ || is_fullscreen_ || is_wayland_) {
            updateWindowSize(reason, ResizeIntent::Exact);
            return;
        }

#if !defined(_WIN32)
        // The WM may maximize a window that already spans the work area (e.g.
        // auto-maximize at map). Undoing that shrinks the window to a WM-invented
        // restore size; accept the native maximize state instead.
        if (is_borderless_maximized_) {
            updateWindowSize(reason, ResizeIntent::Exact);
            return;
        }
#endif

        bool restored_sdl_maximize = false;
        if (isSdlMaximized()) {
            if (!SDL_RestoreWindow(window_)) {
                LOG_WARN("Failed to restore SDL-maximized window before normalizing maximize: {}", SDL_GetError());
                updateWindowSize(reason, ResizeIntent::Exact);
                return;
            }
            restored_sdl_maximize = true;
        }

        if (is_borderless_maximized_) {
            updateWindowSize(reason, ResizeIntent::Exact);
            return;
        }

        if (restored_sdl_maximize) {
            saveBorderlessRestoreGeometry();
        }

        maximizeBorderless(reason, !restored_sdl_maximize);
    }

    bool WindowManager::maximizeBorderless(const char* const reason, const bool save_restore_geometry) {
        if (!window_ || is_fullscreen_)
            return false;

        // Wayland owns top-level placement and maximize/restore geometry.
        // Applying work-area bounds ourselves cannot replace a native maximize.
        if (is_wayland_) {
            if (!SDL_MaximizeWindow(window_)) {
                LOG_WARN("Failed to maximize Wayland window: {}", SDL_GetError());
                return false;
            }
            return true;
        }

        if (save_restore_geometry) {
            saveBorderlessRestoreGeometry();
        }

        if (isSdlMaximized() && !SDL_RestoreWindow(window_)) {
            LOG_WARN("Failed to restore SDL-maximized window before borderless maximize: {}", SDL_GetError());
            return false;
        }

        const SDL_DisplayID display_id = SDL_GetDisplayForWindow(window_);
        SDL_Rect display_bounds{};
        SDL_Rect usable_bounds{};
        if (display_id == 0 ||
            !SDL_GetDisplayBounds(display_id, &display_bounds) ||
            !SDL_GetDisplayUsableBounds(display_id, &usable_bounds) ||
            display_bounds.w <= 0 || display_bounds.h <= 0 ||
            usable_bounds.w <= 0 || usable_bounds.h <= 0) {
            LOG_WARN("Failed to query display work area for borderless maximize: {}", SDL_GetError());
            if (!SDL_MaximizeWindow(window_)) {
                LOG_WARN("Failed to maximize window: {}", SDL_GetError());
                return false;
            }
            is_borderless_maximized_ = false;
            updateWindowSize(reason, ResizeIntent::Exact);
            wakeEventLoop();
            return true;
        }

        // Borderless windows are not constrained by the native non-client area.
        // Respect the complete work area, including its origin: a top taskbar or
        // desktop dock moves usable_bounds.y below display_bounds.y.
        const SDL_Rect target_bounds = usable_bounds;

        const bool size_set = SDL_SetWindowSize(window_, target_bounds.w, target_bounds.h);
        const bool position_set = SDL_SetWindowPosition(window_, target_bounds.x, target_bounds.y);
        if (!position_set || !size_set) {
            LOG_WARN("Failed to apply borderless maximize bounds {}x{} at {},{}: {}",
                     target_bounds.w,
                     target_bounds.h,
                     target_bounds.x,
                     target_bounds.y,
                     SDL_GetError());
            return false;
        }

        is_borderless_maximized_ = true;
        updateWindowSize(reason, ResizeIntent::Exact);
        wakeEventLoop();
        return true;
    }

    void WindowManager::restoreMaximized(const char* const reason) {
        if (!window_)
            return;

        if (is_borderless_maximized_) {
            if (isSdlMaximized() && !SDL_RestoreWindow(window_)) {
                LOG_WARN("Failed to restore SDL-maximized window before borderless restore: {}", SDL_GetError());
                return;
            }

            const bool position_set = SDL_SetWindowPosition(
                window_, borderless_restore_pos_.x, borderless_restore_pos_.y);
            const bool size_set = SDL_SetWindowSize(
                window_, borderless_restore_size_.x, borderless_restore_size_.y);
            if (!position_set || !size_set) {
                LOG_WARN("Failed to restore borderless maximized window to {}x{} at {},{}: {}",
                         borderless_restore_size_.x,
                         borderless_restore_size_.y,
                         borderless_restore_pos_.x,
                         borderless_restore_pos_.y,
                         SDL_GetError());
                return;
            }

            is_borderless_maximized_ = false;
            updateWindowSize(reason, ResizeIntent::Exact);
            wakeEventLoop();
            return;
        }

        if (!isSdlMaximized())
            return;

        if (!SDL_RestoreWindow(window_)) {
            LOG_WARN("Failed to restore window: {}", SDL_GetError());
            return;
        }

        updateWindowSize(reason, ResizeIntent::Exact);
        wakeEventLoop();
    }

    void WindowManager::restoreMaximizedForTitlebarDrag() {
        if (!window_ || !isMaximized())
            return;

        const glm::ivec2 current_global = globalMousePosition(window_);

        const float anchor_ratio_x = window_size_.x > 0
                                         ? std::clamp(static_cast<float>(titlebar_drag_start_local_.x) /
                                                          static_cast<float>(window_size_.x),
                                                      0.0f,
                                                      1.0f)
                                         : 0.5f;

        restoreMaximized("titlebar-drag-restore");
        if (isMaximized())
            return;

        int restored_w = 0;
        int restored_h = 0;
        SDL_GetWindowSize(window_, &restored_w, &restored_h);
        if (restored_w <= 0 || restored_h <= 0)
            return;

        const int pointer_offset_x = std::clamp(
            static_cast<int>(std::lround(static_cast<float>(restored_w) * anchor_ratio_x)),
            0,
            std::max(0, restored_w - 1));
        const int max_titlebar_offset_y = titlebar_drag_height_px_ > 0
                                              ? std::min(titlebar_drag_height_px_ - 1, restored_h - 1)
                                              : restored_h - 1;
        const int pointer_offset_y = std::clamp(
            titlebar_drag_start_local_.y,
            0,
            std::max(0, max_titlebar_offset_y));

        titlebar_drag_window_offset_ = glm::ivec2(pointer_offset_x, pointer_offset_y);
        SDL_SetWindowPosition(window_,
                              current_global.x - titlebar_drag_window_offset_.x,
                              current_global.y - titlebar_drag_window_offset_.y);
        wakeEventLoop();

        if (native_titlebar_move_available_) {
            beginTitlebarNativeMove();
        }
    }

    void WindowManager::updateManualTitlebarMove() {
        if (!window_)
            return;

        const glm::ivec2 current_global = globalMousePosition(window_);

        SDL_SetWindowPosition(window_,
                              current_global.x - titlebar_drag_window_offset_.x,
                              current_global.y - titlebar_drag_window_offset_.y);
        wakeEventLoop();
    }

    bool WindowManager::titlebarDragMovedEnough() const {
        if (!window_ || !titlebar_drag_active_)
            return false;

        const glm::ivec2 current_global = globalMousePosition(window_);

        constexpr int kPointerDragThresholdPx = 4;
        const glm::ivec2 pointer_delta = glm::abs(current_global - titlebar_drag_start_global_);
        return pointer_delta.x >= kPointerDragThresholdPx ||
               pointer_delta.y >= kPointerDragThresholdPx;
    }

    bool WindowManager::isTitlebarDragAtDisplayTop() const {
        if (!window_)
            return false;

        const glm::ivec2 global_mouse = globalMousePosition(window_);
        const SDL_Point global_point{global_mouse.x, global_mouse.y};

        SDL_DisplayID display_id = SDL_GetDisplayForPoint(&global_point);
        if (display_id == 0) {
            display_id = SDL_GetDisplayForWindow(window_);
        }
        if (display_id == 0)
            return false;

        SDL_Rect display_bounds{};
        if (!SDL_GetDisplayBounds(display_id, &display_bounds))
            return false;

        constexpr int kTopEdgeSnapSlopPx = 8;
        const int display_right = display_bounds.x + display_bounds.w;
        const bool within_display_x =
            global_point.x >= display_bounds.x - kTopEdgeSnapSlopPx &&
            global_point.x < display_right + kTopEdgeSnapSlopPx;
        const bool at_display_top =
            global_point.y >= display_bounds.y - kTopEdgeSnapSlopPx &&
            global_point.y <= display_bounds.y + kTopEdgeSnapSlopPx;
        return within_display_x && at_display_top;
    }

    void WindowManager::flushPendingTitlebarDoubleClick() {
        if (!pending_titlebar_double_click_)
            return;

        pending_titlebar_double_click_ = false;
        toggleMaximized();
    }

} // namespace lfs::vis
