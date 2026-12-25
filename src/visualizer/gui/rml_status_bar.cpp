/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/rml_status_bar.hpp"
#include "core/camera_metrics.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/gpu_device_info.hpp"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/number_format.hpp"
#include "core/services.hpp"
#include "core/tensor_backend.hpp"
#include "core/uuid.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "gui/gpu_memory_query.hpp"
#include "gui/gui_input.hpp"
#include "gui/gui_manager.hpp"
#include "gui/rmlui/rml_document_utils.hpp"
#include "gui/rmlui/rml_theme.hpp"
#include "gui/rmlui/rmlui_manager.hpp"
#include "gui/rmlui/sdl_rml_key_mapping.hpp"
#include "gui/status_bar_mining.hpp"
#include "gui/status_bar_progress.hpp"
#include "gui/status_bar_slam.hpp"
#include "gui/status_bar_tessle.hpp"
#include "gui/status_bar_training.hpp"
#include "gui/string_keys.hpp"
#include "gui/ui_context.hpp"
#include "gui/utils/summary_labels.hpp"
#include "input/input_controller.hpp"
#include "internal/resource_paths.hpp"
#include "ipc/view_context.hpp"
#include "preferences.hpp"
#include "python_runtime.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/scene_upscaler_registry.hpp"
#include "scene/scene_manager.hpp"
#include "theme/theme.hpp"
#include "window/graphics_context.hpp"
#include <RmlUi/Core/StringUtilities.h>
#if LFS_BUILD_TRAINER
#include "training/trainer.hpp"
#endif
#include "core/training_manager.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer_impl.hpp"

#include <RmlUi/Core.h>
#include <RmlUi/Core/Element.h>
#include <RmlUi/Core/FontEngineInterface.h>
#include <SDL3/SDL_clipboard.h>
#include <SDL3/SDL_video.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <optional>
#include <vector>

#include "git_version.h"

namespace lfs::vis::gui {

    std::string trainingBackendStatusLabel(
        const std::optional<lfs::core::param::RasterBackendId> active_backend,
        const std::string_view stored_backend) {
        const auto backend = active_backend ? active_backend
                                            : lfs::core::param::parse_training_backend(stored_backend);
        return backend ? std::string(lfs::core::param::training_backend_descriptor(*backend).label)
                       : std::string{};
    }

    using rml_theme::colorToRml;
    using rml_theme::colorToRmlAlpha;

    namespace {
        class GitCommitClickListener final : public Rml::EventListener {
        public:
            explicit GitCommitClickListener(const std::string* commit) : commit_(commit) {}

            void ProcessEvent(Rml::Event& /*event*/) override {
                if (commit_->empty())
                    return;
                SDL_SetClipboardText(commit_->c_str());
                LOG_INFO("Copied commit {} to clipboard", *commit_);
            }

        private:
            const std::string* commit_;
        };

        // Clicking the GPU icon toggles the performance HUD visibility. Profiler
        // collection remains an independent deep-diagnostics concern.
        class VramHudToggleListener final : public Rml::EventListener {
        public:
            void ProcessEvent(Rml::Event& /*event*/) override {
                lfs::core::events::ui::ToggleVramHud{}.emit();
            }
        };

        class CallbackListener final : public Rml::EventListener {
        public:
            explicit CallbackListener(std::function<void()> callback)
                : callback_(std::move(callback)) {}

            void ProcessEvent(Rml::Event& event) override {
                event.StopPropagation();
                callback_();
            }

        private:
            std::function<void()> callback_;
        };

        std::string fmtCount(int64_t n) {
            if (n >= 1'000'000)
                return std::format("{:.2f}M", n / 1e6);
            if (n >= 1'000)
                return std::format("{:.0f}K", n / 1e3);
            return std::to_string(n);
        }

        std::string formatLocalizedValue(const std::string& pattern,
                                         const std::string& value) noexcept {
            try {
                return std::vformat(pattern, std::make_format_args(value));
            } catch (...) {
                // LFS-CENSUS-OK(empty-catch): render-loop translation fallback returns the untranslated pattern; logging here would spam every frame.
                return pattern;
            }
        }

        std::string fmtTime(float secs) {
            if (secs < 0)
                return "--:--";
            int total = static_cast<int>(secs);
            int h = total / 3600;
            int m = (total % 3600) / 60;
            int s = total % 60;
            if (h > 0)
                return std::format("{}:{:02d}:{:02d}", h, m, s);
            return std::format("{}:{:02d}", m, s);
        }

        // Automatic detection needs the trackpad touches only macOS reports.
        NavigationDevice nextNavigationDevice(const NavigationDevice device) {
            switch (device) {
            case NavigationDevice::Mouse:
                return NavigationDevice::Trackpad;
            case NavigationDevice::Trackpad:
#ifdef __APPLE__
                return NavigationDevice::Automatic;
#else
                return NavigationDevice::Mouse;
#endif
            case NavigationDevice::Automatic:
                break;
            }
            return NavigationDevice::Mouse;
        }

        const char* navigationDeviceTooltip(const NavigationDevice device) {
            switch (device) {
            case NavigationDevice::Trackpad:
                return "ui.input_trackpad_tooltip";
            case NavigationDevice::Automatic:
                return "ui.input_automatic_tooltip";
            case NavigationDevice::Mouse:
                break;
            }
            return "ui.input_mouse_tooltip";
        }

        std::string formatStepLabel(const size_t step) {
            return std::format("{} {}", stripLabelColon(LOC(lichtfeld::Strings::Status::STEP)), lfs::core::format_count(step));
        }

        // Width the element's content box would need to show everything on one line.
        // RmlUi clamps a flex item's base size to the containing block, so a child that is
        // already too narrow under-reports its own size; recursing past it recovers the real
        // requirement. Overflow beyond the padding box covers text that outgrew its own box.
        float neededContentWidth(Rml::Element* element) {
            assert(element);

            float children_width = 0.0f;
            for (int i = 0; i < element->GetNumChildren(); ++i) {
                auto* const child = element->GetChild(i);
                // A display:none element keeps its last laid-out box, so its width must not be
                // read back; only the computed display tells us it is gone.
                if (!child || child->GetDisplay() == Rml::Style::Display::None)
                    continue;

                const auto position = child->GetComputedValues().position();
                if (position == Rml::Style::Position::Absolute ||
                    position == Rml::Style::Position::Fixed)
                    continue;

                const auto& child_box = child->GetBox();
                const float outer_width = child_box.GetSize(Rml::BoxArea::Margin).x;
                const float frame_width = outer_width - child_box.GetSize().x;
                children_width += std::max(outer_width, neededContentWidth(child) + frame_width);
            }

            // RmlUi only maintains a scrollable overflow rectangle on elements that clip, and it
            // is where a descendant whose box was clamped shows up as extra width.
            const bool clips =
                element->GetComputedValues().overflow_x() != Rml::Style::Overflow::Visible;
            const float overflow_width =
                clips ? std::max(0.0f, element->GetScrollWidth() - element->GetClientWidth()) : 0.0f;
            const float own_width =
                children_width > 0.0f ? children_width : element->GetBox().GetSize().x;
            return own_width + overflow_width;
        }

        struct FramebufferBlitRect {
            float x = 0.0f;
            float y = 0.0f;
            float w = 0.0f;
            float h = 0.0f;
            int screen_w = 0;
            int screen_h = 0;
        };

        FramebufferBlitRect toFramebufferBlitRect(SDL_Window* window,
                                                  float x, float y, float w, float h,
                                                  int screen_w, int screen_h) {
            FramebufferBlitRect rect{x, y, w, h, screen_w, screen_h};
            if (!window || screen_w <= 0 || screen_h <= 0)
                return rect;

            int framebuffer_w = 0;
            int framebuffer_h = 0;
            SDL_GetWindowSizeInPixels(window, &framebuffer_w, &framebuffer_h);
            if (framebuffer_w <= 0 || framebuffer_h <= 0)
                return rect;

            const float scale_x = static_cast<float>(framebuffer_w) / static_cast<float>(screen_w);
            const float scale_y = static_cast<float>(framebuffer_h) / static_cast<float>(screen_h);
            rect.x = std::round(x * scale_x);
            rect.y = std::round(y * scale_y);
            rect.w = std::max(1.0f, std::round(w * scale_x));
            rect.h = std::max(1.0f, std::round(h * scale_y));
            rect.screen_w = framebuffer_w;
            rect.screen_h = framebuffer_h;
            return rect;
        }
    } // namespace

    // StatusMessageState

    void StatusMessageState::post(std::string text, const ErrorNoticeLevel level) {
        std::lock_guard lock(mutex_);
        text_ = std::move(text);
        level_ = level;
        posted_at_ = std::chrono::steady_clock::now();
        has_message_ = true;
    }

    StatusMessageState::Snapshot
    StatusMessageState::snapshot(const std::chrono::steady_clock::time_point now) {
        std::lock_guard lock(mutex_);
        Snapshot snap;
        if (!has_message_)
            return snap;

        const auto elapsed = now - posted_at_;
        if (elapsed >= kDuration) {
            has_message_ = false;
            return snap;
        }

        snap.visible = true;
        snap.text = text_;
        snap.level = level_;
        const auto remaining =
            kDuration - std::chrono::duration_cast<std::chrono::milliseconds>(elapsed);
        const float remaining_ms = static_cast<float>(remaining.count());
        snap.alpha = remaining_ms < kFadeMs ? remaining_ms / kFadeMs : 1.0f;
        return snap;
    }

    // SpeedOverlayState

    void RmlStatusBar::SpeedOverlayState::showWasd(float speed) {
        wasd_speed = speed;
        wasd_visible = true;
        wasd_start = std::chrono::steady_clock::now();
    }

    void RmlStatusBar::SpeedOverlayState::showZoom(float speed) {
        zoom_speed = speed;
        zoom_visible = true;
        zoom_start = std::chrono::steady_clock::now();
    }

    std::pair<float, float> RmlStatusBar::SpeedOverlayState::getWasd() const {
        if (!wasd_visible)
            return {0.0f, 0.0f};
        auto now = std::chrono::steady_clock::now();
        if (now - wasd_start >= DURATION)
            return {0.0f, 0.0f};
        auto remaining = DURATION - std::chrono::duration_cast<std::chrono::milliseconds>(now - wasd_start);
        float alpha = (remaining.count() < FADE_MS) ? remaining.count() / FADE_MS : 1.0f;
        return {wasd_speed, alpha};
    }

    std::pair<float, float> RmlStatusBar::SpeedOverlayState::getZoom() const {
        if (!zoom_visible)
            return {0.0f, 0.0f};
        auto now = std::chrono::steady_clock::now();
        if (now - zoom_start >= DURATION)
            return {0.0f, 0.0f};
        auto remaining = DURATION - std::chrono::duration_cast<std::chrono::milliseconds>(now - zoom_start);
        float alpha = (remaining.count() < FADE_MS) ? remaining.count() / FADE_MS : 1.0f;
        return {zoom_speed, alpha};
    }

    // RmlStatusBar

    void RmlStatusBar::init(RmlUIManager* mgr, const bool safe_mode,
                            std::function<RuntimeServiceStatus()> mcp_status_provider) {
        assert(mgr);
        rml_manager_ = mgr;
        mcp_status_provider_ = std::move(mcp_status_provider);
        model_.safe_mode = safe_mode;

        const auto& palette = lfs::vis::theme().palette;
        model_.mode_color = colorToRml(palette.text_dim);
        model_.splat_color = colorToRml(palette.text);
        model_.split_mode_color = colorToRml(palette.warning);
        model_.wasd_color = colorToRml(palette.info);
        model_.wasd_sep_color = colorToRml(palette.text_dim);
        model_.zoom_color = colorToRml(palette.info);
        model_.zoom_sep_color = colorToRml(palette.text_dim);
        model_.mcp_color = colorToRml(palette.text_dim);
        model_.lfs_mem_color = colorToRml(palette.info);
        model_.gpu_mem_color = colorToRml(palette.text);
        model_.fps_color = colorToRml(palette.success);
        model_.status_message_color = colorToRml(palette.info);

        rml_context_ = rml_manager_->createContext("status_bar", 800, 22);
        if (!rml_context_) {
            LOG_ERROR("RmlStatusBar: failed to create RML context");
            return;
        }

        auto ctor = rml_context_->CreateDataModel("status_bar");
        assert(ctor);
        ctor.Bind("safe_mode", &model_.safe_mode);
        ctor.Bind("safe_mode_text", &model_.safe_mode_text);
        ctor.Bind("mode_text", &model_.mode_text);
        ctor.Bind("mode_color", &model_.mode_color);
        ctor.Bind("show_progress", &model_.show_progress);
        ctor.Bind("progress_interactive", &model_.progress_interactive);
        ctor.Bind("progress_miner", &model_.progress_miner);
        ctor.Bind("progress_tessle", &model_.progress_tessle);
        ctor.Bind("tessle_left", &model_.tessle_left);
        ctor.Bind("tessle_sprite", &model_.tessle_sprite);
        ctor.Bind("miner_raised", &model_.miner_raised);
        ctor.Bind("miner_step_a", &model_.miner_step_a);
        ctor.Bind("miner_strike", &model_.miner_strike);
        ctor.Bind("miner_step_b", &model_.miner_step_b);
        ctor.Bind("miner_smoke_1", &model_.miner_smoke_1);
        ctor.Bind("miner_smoke_2", &model_.miner_smoke_2);
        ctor.Bind("miner_smoke_3", &model_.miner_smoke_3);
        ctor.Bind("miner_smoke_4", &model_.miner_smoke_4);
        ctor.Bind("miner_smoke_5", &model_.miner_smoke_5);
        ctor.Bind("miner_smoke_6", &model_.miner_smoke_6);
        ctor.Bind("progress_width", &model_.progress_width);
        ctor.Bind("progress_text_left", &model_.progress_text_left);
        ctor.Bind("progress_text", &model_.progress_text);
        ctor.Bind("show_step_metric", &model_.show_step_metric);
        ctor.Bind("step_label", &model_.step_label);
        ctor.Bind("step_value", &model_.step_value);
        ctor.Bind("show_loss_metric", &model_.show_loss_metric);
        ctor.Bind("loss_label", &model_.loss_label);
        ctor.Bind("loss_value", &model_.loss_value);
        ctor.Bind("show_eval_metrics", &model_.show_eval_metrics);
        ctor.Bind("eval_metrics_value", &model_.eval_metrics_value);
        ctor.Bind("show_gaussians_metric", &model_.show_gaussians_metric);
        ctor.Bind("gaussians_label", &model_.gaussians_label);
        ctor.Bind("gaussians_value", &model_.gaussians_value);
        ctor.Bind("show_time_metric", &model_.show_time_metric);
        ctor.Bind("time_value", &model_.time_value);
        ctor.Bind("show_eta", &model_.show_eta);
        ctor.Bind("eta_label", &model_.eta_label);
        ctor.Bind("eta_value", &model_.eta_value);
        ctor.Bind("show_splats", &model_.show_splats);
        ctor.Bind("splat_text", &model_.splat_text);
        ctor.Bind("splat_color", &model_.splat_color);
        ctor.Bind("show_split", &model_.show_split);
        ctor.Bind("split_mode", &model_.split_mode);
        ctor.Bind("split_mode_color", &model_.split_mode_color);
        ctor.Bind("split_detail", &model_.split_detail);
        ctor.Bind("show_wasd", &model_.show_wasd);
        ctor.Bind("wasd_text", &model_.wasd_text);
        ctor.Bind("wasd_color", &model_.wasd_color);
        ctor.Bind("wasd_sep_color", &model_.wasd_sep_color);
        ctor.Bind("show_zoom", &model_.show_zoom);
        ctor.Bind("zoom_text", &model_.zoom_text);
        ctor.Bind("zoom_color", &model_.zoom_color);
        ctor.Bind("zoom_sep_color", &model_.zoom_sep_color);
        ctor.Bind("lfs_mem_text", &model_.lfs_mem_text);
        ctor.Bind("lfs_mem_color", &model_.lfs_mem_color);
        ctor.Bind("show_lfs_memory", &model_.show_lfs_memory);
        ctor.Bind("show_gpu_model", &model_.show_gpu_model);
        ctor.Bind("gpu_panel_active", &model_.gpu_panel_active);
        ctor.Bind("input_device", &model_.input_device);
        ctor.Bind("input_device_tooltip", &model_.input_device_tooltip);
        ctor.Bind("gpu_model_text", &model_.gpu_model_text);
        ctor.Bind("gpu_mem_text", &model_.gpu_mem_text);
        ctor.Bind("gpu_mem_color", &model_.gpu_mem_color);
        ctor.Bind("fps_value", &model_.fps_value);
        ctor.Bind("fps_view_value", &model_.fps_view_value);
        ctor.Bind("fps_ui_label", &model_.fps_ui_label);
        ctor.Bind("fps_view_label", &model_.fps_view_label);
        ctor.Bind("fps_color", &model_.fps_color);
        ctor.Bind("fps_label", &model_.fps_label);
        ctor.Bind("preview_reduced", &model_.preview_reduced);
        ctor.Bind("preview_reduced_text", &model_.preview_reduced_text);
        ctor.Bind("git_commit", &model_.git_commit);
        ctor.Bind("mcp_details_expanded", &model_.mcp_details_expanded);
        ctor.Bind("mcp_summary", &model_.mcp_summary);
        ctor.Bind("mcp_details", &model_.mcp_details);
        ctor.Bind("mcp_tooltip", &model_.mcp_tooltip);
        ctor.Bind("mcp_color", &model_.mcp_color);
        ctor.Bind("mcp_preferences_label", &model_.mcp_preferences_label);
        ctor.Bind("mcp_server_enabled", &model_.mcp_server_enabled);
        ctor.Bind("mcp_toggle_label", &model_.mcp_toggle_label);
        ctor.Bind("mcp_total_text", &model_.mcp_total_text);
        ctor.Bind("mcp_success_text", &model_.mcp_success_text);
        ctor.Bind("mcp_error_text", &model_.mcp_error_text);
        ctor.Bind("show_status_message", &model_.show_status_message);
        ctor.Bind("show_gpu_preparation", &model_.show_gpu_preparation);
        ctor.Bind("show_training_preparation", &model_.show_training_preparation);
        ctor.Bind("status_message_text", &model_.status_message_text);
        ctor.Bind("status_message_color", &model_.status_message_color);
        ctor.Bind("renderer_label", &model_.renderer_label);
        ctor.Bind("renderer_value", &model_.renderer_value);
        ctor.Bind("renderer_tooltip", &model_.renderer_tooltip);
        ctor.Bind("upscaler_label", &model_.upscaler_label);
        ctor.Bind("upscaler_value", &model_.upscaler_value);
        ctor.Bind("upscaler_tooltip", &model_.upscaler_tooltip);
        ctor.Bind("upscaler_menu", &model_.upscaler_menu);
        ctor.Bind("upscaler_menu_expanded", &model_.upscaler_menu_expanded);
        ctor.BindEventCallback("toggle_upscaler_menu", [this](Rml::DataModelHandle, Rml::Event& event, const Rml::VariantList&) {
            event.StopPropagation();
            if (model_.safe_mode)
                return;
            setModelBool("mcp_details_expanded", model_.mcp_details_expanded, false);
            setModelBool("upscaler_menu_expanded", model_.upscaler_menu_expanded, !model_.upscaler_menu_expanded);
            resetTooltip();
            markModelDirty();
        });
        ctor.BindEventCallback("choose_upscaler", [this](Rml::DataModelHandle, Rml::Event& event, const Rml::VariantList& args) {
            event.StopPropagation();
            if (args.size() == 1)
                selectUpscaler(args[0].Get<Rml::String>());
        });
        ctor.BindEventCallback("choose_upscaler_preset", [this](Rml::DataModelHandle, Rml::Event& event, const Rml::VariantList& args) {
            event.StopPropagation();
            if (args.size() == 2)
                selectUpscaler(args[0].Get<Rml::String>(), args[1].Get<Rml::String>());
        });
        ctor.Bind("tensor_label", &model_.tensor_label);
        ctor.Bind("tensor_value", &model_.tensor_value);
        ctor.Bind("tensor_tooltip", &model_.tensor_tooltip);
        ctor.Bind("gpu_restart_required", &model_.gpu_restart_required);
        ctor.Bind("gpu_restart_text", &model_.gpu_restart_text);
        ctor.Bind("gpu_restart_tooltip", &model_.gpu_restart_tooltip);
        ctor.BindEventCallback("open_gpu_preferences", [](Rml::DataModelHandle, Rml::Event&, const Rml::VariantList&) {
            openPreferencesPanel("hardware");
        });
        model_handle_ = ctor.GetModelHandle();

        try {
            const auto rml_path = lfs::vis::getAssetPath("rmlui/statusbar.rml");
            document_ = rml_documents::loadDocument(rml_context_, rml_path);
            if (!document_) {
                LOG_ERROR("RmlStatusBar: failed to load statusbar.rml");
                return;
            }
            document_->Show();
        } catch (const std::exception& e) {
            LOG_ERROR("RmlStatusBar: resource not found: {}", e.what());
            return;
        }

        attachElementListeners();
        bindReactiveStore();

        if (!speed_events_initialized_) {
            lfs::core::events::ui::SpeedChanged::when([this](const auto& e) {
                speed_state_.showWasd(e.current_speed);
                model_animation_active_ = true;
                animation_active_ = true;
                next_refresh_at_ = {};
                markModelDirty();
            });
            lfs::core::events::ui::ZoomSpeedChanged::when([this](const auto& e) {
                speed_state_.showZoom(e.zoom_speed);
                model_animation_active_ = true;
                animation_active_ = true;
                next_refresh_at_ = {};
                markModelDirty();
            });
            speed_events_initialized_ = true;
        }

        updateTheme();
    }

    void RmlStatusBar::shutdown() {
        resetTooltip();
        if (document_registered_)
            lfs::python::unregister_rml_document("status_bar");
        document_registered_ = false;
        if (pending_gpu_mem_.valid()) {
            pending_gpu_mem_.wait();
            try {
                cached_gpu_mem_ = pending_gpu_mem_.get();
            } catch (const std::exception& e) {
                LOG_WARN("RmlStatusBar: GPU memory query failed during shutdown: {}", e.what());
            }
        }

        subscriptions_.clear();
        model_handle_ = {};
        if (rml_manager_)
            rml_manager_->releaseCachedContext(direct_cache_);
        if (rml_context_ && rml_manager_)
            rml_manager_->destroyContext("status_bar");
        rml_context_ = nullptr;
        document_ = nullptr;
        model_animation_active_ = false;
        rml_animation_active_ = false;
        animation_active_ = false;
        delete git_commit_listener_;
        git_commit_listener_ = nullptr;
        delete gpu_icon_listener_;
        gpu_icon_listener_ = nullptr;
        delete mcp_toggle_listener_;
        mcp_toggle_listener_ = nullptr;
        delete mcp_power_listener_;
        mcp_power_listener_ = nullptr;
        delete mcp_preferences_listener_;
        mcp_preferences_listener_ = nullptr;
        delete input_device_listener_;
        input_device_listener_ = nullptr;
    }

    void RmlStatusBar::reloadResources() {
        resetTooltip();
        if (!rml_context_)
            return;

        if (rml_manager_)
            rml_manager_->releaseCachedContext(direct_cache_);

        if (document_) {
            if (document_registered_)
                lfs::python::unregister_rml_document("status_bar");
            document_registered_ = false;
            rml_context_->UnloadDocument(document_);
            rml_context_->Update();
        }

        document_ = nullptr;
        base_rcss_.clear();
        has_theme_signature_ = false;
        model_.progress_markers_rml.clear();
        mining_wall_rml_.clear();
        mining_debris_rml_.clear();
        mining_scene_ = {};
        progress_style_checked_at_ = {};
        model_dirty_ = true;
        model_animation_active_ = false;
        rml_animation_active_ = false;
        animation_active_ = true;
        fit_level_ = 0;
        last_dp_ratio_ = 0.0f;
        last_section_signature_ = 0;
        last_render_w_ = 0;
        last_render_h_ = 0;
        last_document_h_ = 0;
        next_refresh_at_ = {};

        try {
            const auto rml_path = lfs::vis::getAssetPath("rmlui/statusbar.rml");
            document_ = rml_documents::loadDocument(rml_context_, rml_path);
            if (!document_) {
                LOG_ERROR("RmlStatusBar: failed to reload statusbar.rml");
                return;
            }
            document_->Show();
        } catch (const std::exception& e) {
            LOG_ERROR("RmlStatusBar: resource not found during reload: {}", e.what());
            return;
        }

        attachElementListeners();
        bindReactiveStore();

        updateTheme();
    }

    void RmlStatusBar::bindReactiveStore() {
        subscriptions_.clear();
        auto& store = lfs::vis::app_store();
        const auto bind = [this](auto& observable) {
            subscriptions_.push_back(observable.subscribe([this](const auto&) {
                markModelDirty();
            }));
        };

        // Published training progress wakes the GUI; read its latest values on
        // that frame. FPS is measurement only and never publishes store changes.
        bind(store.total_iterations);
        bind(store.max_gaussians);
        bind(store.training_running);
        bind(store.training_state);
        bind(store.trainer_loaded);
        bind(store.eval_psnr);
        bind(store.eval_ssim);
        bind(store.eval_lpips);
        bind(store.scene_generation);
        bind(store.selection_generation);
        bind(store.viewer_backend);
        bind(store.render_settings_generation);
        bind(store.scene_upscaler_generation);
        bind(store.language_generation);
        bind(store.mode_text);
        bind(store.slam_progress_state);
        subscriptions_.push_back(store.perf_hud.subscribe([this](const lfs::vis::AppStore::PerfHud& state) {
            setModelBool("gpu_panel_active", model_.gpu_panel_active, state.visible);
            markModelDirty();
        }));
    }

    void RmlStatusBar::markModelDirty() {
        model_dirty_ = true;
        next_refresh_at_ = {};
    }

    bool RmlStatusBar::animationFrameDue(
        const std::chrono::steady_clock::time_point now) const {
        const auto delay = secondsUntilAnimationFrame(now);
        return delay && *delay == 0.0;
    }

    std::optional<double> RmlStatusBar::secondsUntilAnimationFrame(
        const std::chrono::steady_clock::time_point now) const {
        auto deadline = gpu_preparation_indicator_.deadline();
        if (const auto tooltip_deadline = tooltip_.revealDeadline())
            deadline = deadline ? std::min(*deadline, *tooltip_deadline) : *tooltip_deadline;
        if (animation_active_)
            deadline = deadline ? std::min(*deadline, next_refresh_at_) : next_refresh_at_;
        if (!deadline)
            return std::nullopt;
        return std::max(0.0, std::chrono::duration<double>(*deadline - now).count());
    }

    void RmlStatusBar::postStatusMessage(std::string text, const ErrorNoticeLevel level) {
        status_message_.post(std::move(text), level);
        external_model_dirty_.store(true, std::memory_order_release);
    }

    bool RmlStatusBar::updateTheme() {
        if (!document_)
            return false;

        const std::size_t theme_signature = rml_theme::currentThemeSignature();
        if (has_theme_signature_ && theme_signature == last_theme_signature_)
            return false;
        last_theme_signature_ = theme_signature;
        has_theme_signature_ = true;

        if (base_rcss_.empty())
            base_rcss_ = rml_theme::loadBaseRCSS("rmlui/statusbar.rcss");

        rml_theme::applyTheme(document_, base_rcss_, rml_theme::loadBaseRCSS("rmlui/statusbar.theme.rcss"));
        model_dirty_ = true;
        return true;
    }

    bool RmlStatusBar::layoutFits(const float reserve_px) const {
        assert(reserve_px >= 0.0f);
        if (!document_ || !rml_context_)
            return false;

        auto* const body = document_->GetElementById("body");
        auto* const status_left = document_->GetElementById("status-left");
        auto* const status_right = document_->GetElementById("status-right");
        assert(body);
        assert(status_left);
        assert(status_right);
        if (!body || !status_left || !status_right)
            return false;

        constexpr float tolerance_px = 0.5f;
        const auto height_fits = [](Rml::Element* element) {
            return element->GetScrollHeight() <= element->GetClientHeight() + tolerance_px;
        };

        return status_right->GetAbsoluteOffset().x + status_right->GetOffsetWidth() <= rml_context_->GetDimensions().x + tolerance_px &&
               height_fits(body) && height_fits(status_left) && height_fits(status_right) &&
               neededContentWidth(status_left) + reserve_px <=
                   status_left->GetBox().GetSize().x + tolerance_px &&
               neededContentWidth(status_right) <=
                   status_right->GetBox().GetSize().x + tolerance_px;
    }

    void RmlStatusBar::applyFitLevel(const int level) {
        assert(level >= 0 && level <= kMaxFitLevel);
        if (!document_)
            return;

        auto* const body = document_->GetElementById("body");
        assert(body);
        if (!body)
            return;

        static constexpr const char* fit_classes[kMaxFitLevel] = {
            "fit-1", "fit-2", "fit-3", "fit-4", "fit-5",
            "fit-6", "fit-7", "fit-8", "fit-9"};
        for (int fit_class = 1; fit_class <= kMaxFitLevel; ++fit_class)
            body->SetClass(fit_classes[fit_class - 1], level >= fit_class);
    }

    void RmlStatusBar::fitToAvailableWidth(const bool allow_expand) {
        if (!document_ || !rml_context_ || save_step_interaction_.dragging)
            return;

        if (auto* body = document_->GetElementById("body")) {
            const bool tiny = rml_context_->GetDimensions().x <= 640.0f * rml_context_->GetDensityIndependentPixelRatio();
            if (body->IsClassSet("gpu-action-tiny") != tiny) {
                body->SetClass("gpu-action-tiny", tiny);
                rml_context_->Update();
            }
        }
        const int entry_level = fit_level_;
        while (!layoutFits(0.0f) && fit_level_ < kMaxFitLevel) {
            ++fit_level_;
            applyFitLevel(fit_level_);
            rml_context_->Update();
        }

        if (allow_expand) {
            const float reserve_px = 8.0f * rml_context_->GetDensityIndependentPixelRatio();
            while (fit_level_ > 0) {
                const int previous_level = fit_level_;
                --fit_level_;
                applyFitLevel(fit_level_);
                rml_context_->Update();
                if (layoutFits(reserve_px))
                    continue;

                fit_level_ = previous_level;
                applyFitLevel(fit_level_);
                rml_context_->Update();
                break;
            }
        }

        if (fit_level_ != entry_level)
            LOG_DEBUG("Status bar fit level {} -> {} at {} px", entry_level, fit_level_,
                      rml_context_->GetDimensions().x);

#ifndef NDEBUG
        for (const char* const id : {"body", "status-left", "status-right"}) {
            auto* const element = document_->GetElementById(id);
            assert(element);
            assert(element->GetScrollHeight() <= element->GetClientHeight() + 0.5f);
        }
#endif
    }

    void RmlStatusBar::pollGpuMemoryQuery(const std::chrono::steady_clock::time_point now,
                                          const VisualizerImpl* viewer) {
        if (pending_gpu_mem_.valid() &&
            pending_gpu_mem_.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
            try {
                cached_gpu_mem_ = pending_gpu_mem_.get();
            } catch (const std::exception& e) {
                LOG_WARN("RmlStatusBar: GPU memory query failed: {}", e.what());
            }
        }

        // Both the status bar and HUD reuse the cache while the driver prepares work.
        if (pending_gpu_mem_.valid() ||
            (viewer && (viewer->isPreparingStartupGpu() || viewer->isPreparingTrainingPreview())))
            return;

        if (next_gpu_refresh_at_ != std::chrono::steady_clock::time_point{} &&
            now < next_gpu_refresh_at_) {
            return;
        }

        next_gpu_refresh_at_ = now + kGpuRefreshInterval;
        pending_gpu_mem_ = std::async(std::launch::async, [] {
            auto& profiler = lfs::diagnostics::VramProfiler::instance();
            profiler.sampleCudaMemory();
            return queryGpuMemory();
        });
    }

    void RmlStatusBar::attachElementListeners() {
        if (!document_)
            return;

        if (!git_commit_listener_)
            git_commit_listener_ = new GitCommitClickListener(&model_.git_commit);
        if (auto* el = document_->GetElementById("git-commit"))
            el->AddEventListener(Rml::EventId::Click, git_commit_listener_);

        if (!gpu_icon_listener_)
            gpu_icon_listener_ = new VramHudToggleListener();
        if (auto* el = document_->GetElementById("gpu-icon"))
            el->AddEventListener(Rml::EventId::Click, gpu_icon_listener_);

        if (!mcp_toggle_listener_) {
            mcp_toggle_listener_ = new CallbackListener([this] {
                setModelBool("upscaler_menu_expanded", model_.upscaler_menu_expanded, false);
                model_.mcp_details_expanded = !model_.mcp_details_expanded;
                model_handle_.DirtyVariable("mcp_details_expanded");
                markModelDirty();
            });
        }
        if (auto* el = document_->GetElementById("mcp-chip"))
            el->AddEventListener(Rml::EventId::Click, mcp_toggle_listener_);

        if (!mcp_preferences_listener_) {
            mcp_preferences_listener_ = new CallbackListener([this] {
                setModelBool("mcp_details_expanded", model_.mcp_details_expanded, false);
                openPreferencesPanel("mcp");
            });
        }
        if (auto* el = document_->GetElementById("mcp-preferences"))
            el->AddEventListener(Rml::EventId::Click, mcp_preferences_listener_);

        if (!mcp_power_listener_) {
            mcp_power_listener_ = new CallbackListener([this] {
                if (model_.safe_mode)
                    return;
                lfs::vis::toggleMcpRuntimeEnabled();
            });
        }
        if (auto* el = document_->GetElementById("mcp-toggle"))
            el->AddEventListener(Rml::EventId::Click, mcp_power_listener_);

        if (!input_device_listener_) {
            input_device_listener_ = new CallbackListener([this] {
                auto trackpad = lfs::vis::loadTrackpadPreferences();
                trackpad.device = nextNavigationDevice(trackpad.device);
                if (auto* const ic = lfs::vis::InputController::instance())
                    ic->setTrackpadPreferences(trackpad);
                lfs::vis::saveTrackpadPreferences(trackpad);
                markModelDirty();
            });
        }
        if (auto* el = document_->GetElementById("input-device-toggle"))
            el->AddEventListener(Rml::EventId::Click, input_device_listener_);
    }

    void RmlStatusBar::setModelString(const char* name, std::string& field, std::string value) {
        if (field == value)
            return;
        field = std::move(value);
        if (model_handle_)
            model_handle_.DirtyVariable(name);
        model_dirty_ = true;
    }

    void RmlStatusBar::setModelBool(const char* name, bool& field, bool value) {
        if (field == value)
            return;
        field = value;
        if (model_handle_)
            model_handle_.DirtyVariable(name);
        model_dirty_ = true;
    }

    void RmlStatusBar::setProgressMarkersRml(std::string value) {
        if (model_.progress_markers_rml == value)
            return;

        model_.progress_markers_rml = std::move(value);
        if (document_) {
            if (auto* el = document_->GetElementById("progress-markers"))
                el->SetInnerRML(model_.progress_markers_rml);
        }
        model_dirty_ = true;
    }

    void RmlStatusBar::setProgressWallRml(std::string value) {
        if (mining_wall_rml_ == value)
            return;

        mining_wall_rml_ = std::move(value);
        if (document_) {
            if (auto* el = document_->GetElementById("progress-wall"))
                el->SetInnerRML(mining_wall_rml_);
        }
        markModelDirty();
    }

    void RmlStatusBar::setProgressDebrisRml(std::string value) {
        if (mining_debris_rml_ == value)
            return;

        mining_debris_rml_ = std::move(value);
        if (document_) {
            if (auto* el = document_->GetElementById("progress-debris"))
                el->SetInnerRML(mining_debris_rml_);
        }
        markModelDirty();
    }

    void RmlStatusBar::updateMiningScene(const float progress,
                                         const std::chrono::steady_clock::time_point now,
                                         const bool paused) {
        float dp_ratio = 1.0f;
        if (document_ && document_->GetContext())
            dp_ratio = document_->GetContext()->GetDensityIndependentPixelRatio();
        float bar_dp = 360.0f;
        if (const auto geom = progressBarGeometry(); geom && dp_ratio > 0.0f)
            bar_dp = geom->w / dp_ratio;

        const auto layout = mining::miningLayout(bar_dp);
        const float fill_dp = progress * bar_dp - layout.offset_dp;
        const int current_block =
            std::clamp(static_cast<int>(fill_dp / 16.0f), 0, layout.block_count - 1);
        const int crack = mining::miningCrackStage(fill_dp, current_block);

        int pause_ms = 0;
        if (paused) {
            if (mining_scene_.pause_started == std::chrono::steady_clock::time_point{}) {
                mining_scene_.pause_started = now;
                mining_scene_.prev_pause_ms = -1;
            }
            pause_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                            now - mining_scene_.pause_started)
                                            .count());
            mining::spawnSmokeLetters(mining_scene_.particles, progress * bar_dp + 6.0f, 1.0f,
                                      mining_scene_.prev_pause_ms, pause_ms);
            mining_scene_.prev_pause_ms = pause_ms;
        } else {
            mining_scene_.pause_started = {};
            mining_scene_.prev_pause_ms = -1;
        }

        if (mining_scene_.block_count == layout.block_count && mining_scene_.current_block >= 0 &&
            current_block > mining_scene_.current_block) {
            const int broken_block = current_block - 1;
            mining::spawnBreakParticles(mining_scene_.particles, layout, broken_block,
                                        mining::miningBlockType(broken_block, layout.block_count));
        }

        const bool strike_active = model_.miner_strike;
        if (strike_active && !mining_scene_.strike_was_active) {
            mining::spawnStrikeChips(
                mining_scene_.particles, progress * bar_dp + 7.0f, 6.0f,
                mining::miningBlockType(current_block, layout.block_count),
                mining_scene_.strike_seed++);
        }
        mining_scene_.strike_was_active = strike_active;

        float dt_s = 0.0f;
        if (mining_scene_.last_step != std::chrono::steady_clock::time_point{}) {
            dt_s = std::clamp(std::chrono::duration<float>(now - mining_scene_.last_step).count(),
                              0.0f, 0.1f);
        }
        mining_scene_.last_step = now;
        mining::stepMiningParticles(mining_scene_.particles, dt_s);

        if (bar_dp != mining_scene_.bar_dp || layout.block_count != mining_scene_.block_count ||
            current_block != mining_scene_.current_block || crack != mining_scene_.crack_stage) {
            setProgressWallRml(mining::buildMiningWallRml(layout, current_block, crack));
            mining_scene_.bar_dp = bar_dp;
            mining_scene_.block_count = layout.block_count;
            mining_scene_.current_block = current_block;
            mining_scene_.crack_stage = crack;
        }
        if (!mining_scene_.particles.empty())
            setProgressDebrisRml(mining::buildMiningParticlesRml(mining_scene_.particles));
        else if (!mining_debris_rml_.empty())
            setProgressDebrisRml("");
    }

    std::optional<RmlStatusBar::ProgressBarGeometry> RmlStatusBar::progressBarGeometry() const {
        if (!document_)
            return std::nullopt;

        auto* el = document_->GetElementById("progress-container");
        if (!el)
            return std::nullopt;

        const auto offset = el->GetAbsoluteOffset(Rml::BoxArea::Border);
        const float width = el->GetOffsetWidth();
        const float height = el->GetOffsetHeight();
        if (width <= 0.0f || height <= 0.0f)
            return std::nullopt;

        return ProgressBarGeometry{offset.x, offset.y, width, height};
    }

    void RmlStatusBar::resetSaveStepInteraction() {
        if (!save_step_interaction_.dragging &&
            !save_step_interaction_.adding &&
            save_step_interaction_.original_step == 0 &&
            save_step_interaction_.preview_step == 0 &&
            save_step_interaction_.hover_step == 0) {
            return;
        }

        save_step_interaction_ = {};
        markModelDirty();
    }

    std::optional<size_t> RmlStatusBar::hitSaveStep(const float local_x, const float local_y,
                                                    const ProgressBarGeometry& geom,
                                                    const std::vector<size_t>& save_steps,
                                                    const int total_iterations) const {
        if (total_iterations <= 0 || save_steps.empty())
            return std::nullopt;
        if (local_y < geom.y - 4.0f || local_y > geom.y + geom.h + 4.0f)
            return std::nullopt;

        constexpr float kHitRadius = 8.0f;
        float best_distance = kHitRadius + 1.0f;
        std::optional<size_t> best_step;
        for (const size_t step : save_steps) {
            if (step == 0 || step > static_cast<size_t>(total_iterations))
                continue;
            const float x = geom.x + (static_cast<float>(step) / static_cast<float>(total_iterations)) * geom.w;
            const float distance = std::abs(local_x - x);
            if (distance <= kHitRadius && distance < best_distance) {
                best_distance = distance;
                best_step = step;
            }
        }
        return best_step;
    }

    size_t RmlStatusBar::saveStepFromProgressX(const float local_x,
                                               const ProgressBarGeometry& geom,
                                               const int current_iteration,
                                               const int total_iterations) const {
        if (total_iterations <= 0)
            return 0;

        const float t = std::clamp((local_x - geom.x) / std::max(1.0f, geom.w), 0.0f, 1.0f);
        size_t step = static_cast<size_t>(std::lround(t * static_cast<float>(total_iterations)));
        const size_t min_step = current_iteration > 0
                                    ? std::min(static_cast<size_t>(total_iterations),
                                               static_cast<size_t>(current_iteration + 1))
                                    : size_t{1};
        step = std::clamp(step, min_step, static_cast<size_t>(total_iterations));
        return step;
    }

    void RmlStatusBar::commitSaveStepEdit() {
        auto* tm = lfs::vis::services().trainerOrNull();
        if (!tm || save_step_interaction_.preview_step == 0)
            return;

        auto steps = tm->getSaveSteps();
        if (!save_step_interaction_.adding) {
            const auto original = save_step_interaction_.original_step;
            steps.erase(std::remove(steps.begin(), steps.end(), original), steps.end());
        }
        if (std::find(steps.begin(), steps.end(), save_step_interaction_.preview_step) == steps.end())
            steps.push_back(save_step_interaction_.preview_step);
        tm->setSaveSteps(std::move(steps));
        markModelDirty();
    }

    void RmlStatusBar::removeSaveStep(const size_t step) {
        auto* tm = lfs::vis::services().trainerOrNull();
        if (!tm || step == 0)
            return;

        auto steps = tm->getSaveSteps();
        const auto old_size = steps.size();
        steps.erase(std::remove(steps.begin(), steps.end(), step), steps.end());
        if (steps.size() == old_size)
            return;
        tm->setSaveSteps(std::move(steps));
        if (save_step_interaction_.hover_step == step)
            save_step_interaction_.hover_step = 0;
        markModelDirty();
    }

    void RmlStatusBar::clearSaveStepHover() {
        if (save_step_interaction_.hover_step == 0)
            return;
        save_step_interaction_.hover_step = 0;
        markModelDirty();
    }

    void RmlStatusBar::handleSaveStepInteraction(const PanelInputState& input,
                                                 const float local_x,
                                                 const float local_y) {
        if (!training_progress_active_) {
            resetSaveStepInteraction();
            return;
        }
        auto* tm = lfs::vis::services().trainerOrNull();
        if (!tm || tm->getTotalIterations() <= 0) {
            resetSaveStepInteraction();
            return;
        }

        const auto geom = progressBarGeometry();
        if (!geom) {
            resetSaveStepInteraction();
            return;
        }

        const int total = tm->getTotalIterations();
        const int current = tm->getCurrentIteration();
        const auto save_steps = tm->getSaveSteps();
        const bool inside_progress =
            local_x >= geom->x && local_x <= geom->x + geom->w &&
            local_y >= geom->y && local_y <= geom->y + geom->h;

        if (save_step_interaction_.dragging) {
            const size_t preview = saveStepFromProgressX(local_x, *geom, current, total);
            if (preview != save_step_interaction_.preview_step) {
                save_step_interaction_.preview_step = preview;
                markModelDirty();
            }
            if (input.mouse_released[0] || !input.mouse_down[0]) {
                commitSaveStepEdit();
                save_step_interaction_.dragging = false;
                save_step_interaction_.adding = false;
                save_step_interaction_.original_step = 0;
                save_step_interaction_.preview_step = 0;
                markModelDirty();
            }
            return;
        }

        const auto hit_step = hitSaveStep(local_x, local_y, *geom, save_steps, total);
        const bool hit_future_step = hit_step && static_cast<int>(*hit_step) > current;
        if (input.mouse_clicked[1] && hit_step) {
            removeSaveStep(*hit_step);
            return;
        }
        if (input.mouse_clicked[0] && input.key_ctrl && hit_step) {
            removeSaveStep(*hit_step);
            return;
        }

        if (input.mouse_clicked[0]) {
            if (hit_future_step) {
                save_step_interaction_.dragging = true;
                save_step_interaction_.adding = false;
                save_step_interaction_.original_step = *hit_step;
                save_step_interaction_.preview_step = *hit_step;
                save_step_interaction_.hover_step = *hit_step;
                markModelDirty();
                return;
            }
            if (hit_step)
                return;

            if (inside_progress) {
                const size_t step = saveStepFromProgressX(local_x, *geom, current, total);
                save_step_interaction_.dragging = true;
                save_step_interaction_.adding = true;
                save_step_interaction_.original_step = 0;
                save_step_interaction_.preview_step = step;
                save_step_interaction_.hover_step = step;
                markModelDirty();
                return;
            }
        }

        const size_t next_hover = hit_step.value_or(0);
        if (next_hover != save_step_interaction_.hover_step) {
            save_step_interaction_.hover_step = next_hover;
            markModelDirty();
        }
    }

    bool RmlStatusBar::updateContent(const PanelDrawContext& ctx) {
        if (!document_)
            return false;

        const auto now = std::chrono::steady_clock::now();
        model_dirty_ = false;

        const auto& p = lfs::vis::theme().palette;

        setModelString("safe_mode_text", model_.safe_mode_text, LOC("status_bar.safe_mode"));
        const auto* const input_controller = lfs::vis::InputController::instance();
        const auto device = input_controller ? input_controller->trackpadPreferences().device
                                             : NavigationDevice::Mouse;
        setModelString("input_device", model_.input_device, std::string(navigationDeviceName(device)));
        setModelString("input_device_tooltip", model_.input_device_tooltip, LOC(navigationDeviceTooltip(device)));
        setModelString("mcp_preferences_label", model_.mcp_preferences_label,
                       LOC("status_bar.mcp_preferences"));
        if (mcp_status_provider_) {
            const auto status = mcp_status_provider_();
            std::string summary;
            std::string details;
            std::string tooltip;
            std::string color;
            if (status.phase == RuntimeServicePhase::Disabled || !status.enabled) {
                summary = std::format("{} · {}", LOC("status_bar.mcp_off"),
                                      LOC(status.network_exposed
                                              ? "status_bar.mcp_scope_network"
                                              : "status_bar.mcp_scope_local"));
                tooltip = LOC(status.network_exposed
                                  ? "status_bar.mcp_disabled_network_detail"
                                  : "status_bar.mcp_disabled_detail");
                color = colorToRml(p.text_dim);
            } else if (status.phase == RuntimeServicePhase::Starting) {
                summary = LOC("status_bar.mcp_starting");
                const auto endpoint = std::format("{}:{}",
                                                  status.network_exposed ? "0.0.0.0"
                                                                         : "127.0.0.1",
                                                  status.port);
                details = formatLocalizedValue(LOC("status_bar.mcp_starting_detail"),
                                               endpoint);
                tooltip = details;
                color = colorToRml(p.info);
            } else if (status.phase == RuntimeServicePhase::Stopping) {
                summary = LOC("status_bar.mcp_stopping");
                tooltip = LOC("status_bar.mcp_stopping_detail");
                color = colorToRml(p.text_dim);
            } else if (status.phase == RuntimeServicePhase::Failed || !status.running) {
                summary = LOC("status_bar.mcp_error");
                if (status.error_kind == RuntimeServiceErrorKind::BindFailed) {
                    const auto endpoint = std::format("{}:{}", status.error_address,
                                                      status.error_port);
                    details = formatLocalizedValue(LOC("status_bar.mcp_bind_failed"),
                                                   endpoint);
                } else {
                    details = LOC("status_bar.mcp_error_detail");
                }
                tooltip = details;
                color = colorToRml(p.error);
            } else {
                summary = std::format("{} ({})",
                                      status.network_exposed ? LOC("status_bar.mcp_network")
                                                             : LOC("status_bar.mcp_local"),
                                      status.port);
                for (const auto& endpoint : status.endpoints) {
                    if (!details.empty())
                        details += '\n';
                    details += endpoint;
                }
                tooltip = status.network_exposed
                              ? LOC("status_bar.mcp_network_tooltip")
                              : LOC("status_bar.mcp_local_tooltip");
                color = colorToRml(status.network_exposed ? p.warning : p.success);
            }
            setModelString("mcp_summary", model_.mcp_summary, std::move(summary));
            setModelString("mcp_details", model_.mcp_details, std::move(details));
            setModelString("mcp_tooltip", model_.mcp_tooltip, std::move(tooltip));
            setModelString("mcp_color", model_.mcp_color, std::move(color));
            setModelString("mcp_toggle_label", model_.mcp_toggle_label,
                           LOC(status.enabled ? "status_bar.mcp_turn_off"
                                              : "status_bar.mcp_turn_on"));
            setModelBool("mcp_server_enabled", model_.mcp_server_enabled, status.enabled);
            setModelString("mcp_total_text", model_.mcp_total_text,
                           std::format("{} {}", lfs::core::format_count(status.request_count),
                                       LOC("status_bar.mcp_requests")));
            setModelString("mcp_success_text", model_.mcp_success_text,
                           std::format("{} {}", lfs::core::format_count(status.success_count),
                                       LOC("status_bar.mcp_successes")));
            setModelString("mcp_error_text", model_.mcp_error_text,
                           std::format("{} {}", lfs::core::format_count(status.error_count),
                                       LOC("status_bar.mcp_errors")));
        }

        // Get managers
        auto* viewer = ctx.ui ? ctx.ui->viewer : nullptr;
        auto* sm = viewer ? viewer->getSceneManager() : nullptr;
        auto* rm = viewer ? viewer->getRenderingManager() : nullptr;
        auto* tm = viewer ? viewer->getTrainerManager() : nullptr;

        // Mode text
        auto content_type = sm ? sm->getContentType() : SceneManager::ContentType::Empty;
        auto training_state = tm ? tm->getState() : TrainingState::Idle;
        const bool training_preparation = viewer && viewer->isPreparingTrainingPreview() &&
                                          training_state != TrainingState::Paused &&
                                          training_state != TrainingState::Stopping;
        setModelBool("show_training_preparation", model_.show_training_preparation, training_preparation);
        std::string stored_strategy;
        std::string stored_backend;
        if (viewer && (!tm || !tm->hasTrainer())) {
            const auto session = viewer->projectTrainingSessionState();
            if (session.available) {
                training_state = session.completed ? TrainingState::Finished
                                                   : TrainingState::Paused;
                stored_strategy = session.strategy;
                stored_backend = session.raster_backend;
            }
        }

        const auto slam_state = lfs::vis::app_store().slam_progress_state.get();
        bool slam_visible = slam_state.active;
        if (slam_visible && !slam_state.running) {
            if (content_type != SceneManager::ContentType::SplatFiles) {
                slam_visible = false;
            } else if (!slam_state.root_uuid.empty() && sm) {
                const auto parsed = lfs::core::Uuid::from_string(slam_state.root_uuid);
                if (!parsed || !sm->getScene().getNodeByUuid(*parsed))
                    slam_visible = false;
            }
        }

        // Keep the completed progress display consistent across all styles.
        const bool training_completed =
            tm && training_state == TrainingState::Finished &&
            tm->getStateMachine().getFinishReason() == FinishReason::Completed;
        const bool training_active =
            content_type == SceneManager::ContentType::Dataset &&
            (training_state == TrainingState::Running || training_state == TrainingState::Paused);
        const bool show_training =
            training_active ||
            (content_type == SceneManager::ContentType::Dataset && training_completed &&
             !(slam_visible && slam_state.running));
        const bool show_slam_mode =
            !show_training && slam_visible && !(viewer && viewer->isTrainingStartPending());
        const auto slam_pres =
            show_slam_mode
                ? slamPhasePresentation(slam_state.phase, slam_state.paused, slam_state.state_label, p)
                : SlamPhasePresentation{};
        const bool show_slam_progress = show_slam_mode && slam_pres.show_progress_bar;
        const bool show_progress = show_training || show_slam_progress;

        std::string mode_rml;
        std::string mode_color;

        if (training_preparation || (viewer && viewer->isTrainingStartPending())) {
            mode_rml = LOC("training_panel.preparing_training");
            mode_color = colorToRml(p.info);
        } else if (show_slam_mode) {
            mode_rml = std::format("{} ({})", LOC("status_bar.slam"), LOC(slam_pres.label_key));
            mode_color = colorToRml(slam_pres.color);
        } else if (content_type == SceneManager::ContentType::Empty) {
            mode_rml = LOC("mode.empty");
            mode_color = colorToRml(p.text_dim);
        } else if (content_type == SceneManager::ContentType::SplatFiles) {
            mode_rml = LOC("mode.viewer");
            mode_color = colorToRml(p.info);
        } else {
            const char* strategy_raw = !stored_strategy.empty()
                                           ? stored_strategy.c_str()
                                       : tm ? tm->getStrategyType()
                                            : "default";
            const auto* trainer = tm ? tm->getTrainer() : nullptr;
            const auto method = trainingBackendStatusLabel(
#if LFS_BUILD_TRAINER
                trainer ? std::optional{trainer->getParams().optimization.raster_backend()}
                        : std::nullopt,
#else
                std::nullopt,
#endif
                stored_backend);
            std::string strat_name;
            const std::string_view strategy = strategy_raw ? std::string_view(strategy_raw) : std::string_view{};
            if (strategy == "mcmc") {
                strat_name = LOC("training.options.strategy.mcmc");
            } else if (lfs::core::param::is_mrnf_strategy(strategy)) {
                strat_name = LOC("training.options.strategy.mrnf");
            } else if (strategy == "igs+") {
                strat_name = LOC("training.options.strategy.igs_plus");
            } else {
                strat_name = LOC("status_bar.strategy_default");
            }

            auto suffix = method.empty() ? std::format(" ({})", strat_name)
                                         : std::format(" ({}/{})", strat_name, method);

            switch (training_state) {
            case TrainingState::Running:
                mode_rml = LOC(lichtfeld::Strings::Status::TRAINING) + suffix;
                mode_color = colorToRml(p.warning);
                break;
            case TrainingState::Paused:
                mode_rml = LOC(lichtfeld::Strings::Status::PAUSED) + suffix;
                mode_color = colorToRml(p.text_dim);
                break;
            case TrainingState::Ready: {
                int cur_iter = tm ? tm->getCurrentIteration() : 0;
                const char* label_key = cur_iter > 0
                                            ? lichtfeld::Strings::TrainingPanel::RESUME
                                            : lichtfeld::Strings::Status::READY;
                mode_rml = LOC(label_key) + suffix;
                mode_color = colorToRml(p.success);
                break;
            }
            case TrainingState::Starting:
                mode_rml = LOC("training_panel.preparing_training");
                mode_color = colorToRml(p.warning);
                break;
            case TrainingState::Finished: {
                const auto reason = tm
                                        ? tm->getStateMachine().getFinishReason()
                                        : FinishReason::None;
                const auto status = finishedTrainingStatus(reason, p);
                mode_rml = LOC(status.label_key) + suffix;
                mode_color = colorToRml(status.color);
                break;
            }
            case TrainingState::Stopping:
                mode_rml = LOC(lichtfeld::Strings::Status::STOPPING) + suffix;
                mode_color = colorToRml(p.text_dim);
                break;
            default:
                mode_rml = LOC("mode.dataset");
                mode_color = colorToRml(p.text_dim);
                break;
            }
        }
        setModelString("mode_text", model_.mode_text, std::move(mode_rml));
        setModelString("mode_color", model_.mode_color, std::move(mode_color));

        // Progress section (shared between training and SLAM)
        if (progress_style_checked_at_ == std::chrono::steady_clock::time_point{} ||
            now - progress_style_checked_at_ >= std::chrono::seconds(1)) {
            progress_style_checked_at_ = now;
            const auto style = loadProgressBarStylePreference();
            setModelBool("progress_miner", model_.progress_miner, style == "miner");
            setModelBool("progress_tessle", model_.progress_tessle, style == "tessle");
        }
        const bool training_progress_ready = show_training && tm != nullptr && !training_preparation;
        training_progress_active_ = training_progress_ready;
        const bool progress_bar_visible = training_progress_ready || show_slam_progress;
        setModelBool("show_progress", model_.show_progress, progress_bar_visible);
        setModelBool("progress_interactive", model_.progress_interactive, training_progress_ready);

        if (show_slam_progress && slam_state.session_id != 0 &&
            slam_state.session_id != last_slam_session_id_) {
            last_slam_session_id_ = slam_state.session_id;
            mining_scene_ = {};
        }

        const bool progress_running =
            (training_progress_ready && training_state == TrainingState::Running) ||
            (show_slam_progress && slam_state.running && !slam_state.paused);
        const bool progress_paused =
            (training_progress_ready && training_state == TrainingState::Paused) ||
            (show_slam_progress && slam_state.running && slam_state.paused);

        const auto animation_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
        const auto swing_phase_ms = animation_ms % 550;
        const bool strike_phase = progress_running && swing_phase_ms >= 350;
        const int walk_phase = static_cast<int>((animation_ms / 275) % 4);
        const bool miner_running = model_.progress_miner && progress_bar_visible && progress_running;
        setModelBool("miner_raised", model_.miner_raised,
                     miner_running && !strike_phase && walk_phase != 0 && walk_phase != 2);
        setModelBool("miner_step_a", model_.miner_step_a,
                     miner_running && !strike_phase && walk_phase == 0);
        setModelBool("miner_strike", model_.miner_strike, miner_running && strike_phase);
        setModelBool("miner_step_b", model_.miner_step_b,
                     miner_running && !strike_phase && walk_phase == 2);
        setModelString("eta_label", model_.eta_label, LOC(lichtfeld::Strings::Status::ETA));

        const auto updateProgressVisuals = [&](const float raw_progress, const float elapsed_for_style,
                                               std::string progress_text) {
            const float progress = std::isfinite(raw_progress) ? std::clamp(raw_progress, 0.0f, 1.0f) : 0.0f;
            auto progress_pct = std::format("{:.0f}%", progress * 100.0f);
            setModelString("progress_width", model_.progress_width, progress_pct);
            setModelString("progress_text", model_.progress_text, std::move(progress_text));

            float dp_ratio = 1.0f;
            if (document_ && document_->GetContext())
                dp_ratio = document_->GetContext()->GetDensityIndependentPixelRatio();
            float bar_dp = 360.0f;
            if (const auto geom = progressBarGeometry(); geom && dp_ratio > 0.0f)
                bar_dp = geom->w / dp_ratio;
            float text_width_dp = 28.0f;
            if (document_ && dp_ratio > 0.0f) {
                if (auto* progress_text_el = document_->GetElementById("progress-text")) {
                    const float measured_width_dp = progress_text_el->GetOffsetWidth() / dp_ratio;
                    if (measured_width_dp > 0.0f)
                        text_width_dp = measured_width_dp;
                }
            }
            float text_left_dp = 0.0f;
            if (model_.progress_tessle) {
                const auto frame =
                    tessle::buildFrame(progress, bar_dp, static_cast<int64_t>(elapsed_for_style * 1000.0f));
                // Prefer the cleared trail, leaving the leaves ahead unobstructed.
                const float desired = frame.left_dp >= text_width_dp + 8.0f
                                          ? frame.left_dp - text_width_dp - 8.0f
                                          : frame.left_dp + 18.0f;
                text_left_dp = std::clamp(desired, 0.0f, std::max(0.0f, bar_dp - text_width_dp - 6.0f));
                setModelString("tessle_left", model_.tessle_left, std::format("{:.2f}dp", frame.left_dp));
                setModelString("tessle_sprite", model_.tessle_sprite, frame.sprite);
                setProgressWallRml(frame.scenery_rml);
                setProgressDebrisRml("");
                mining_scene_ = {};
            } else if (model_.progress_miner) {
                text_left_dp = mining::miningProgressTextLeftDp(progress * bar_dp, bar_dp, text_width_dp);
                updateMiningScene(progress, now, progress_paused);
            } else {
                setProgressWallRml("");
                setProgressDebrisRml("");
                mining_scene_ = {};
            }
            setModelString("progress_text_left", model_.progress_text_left,
                           std::format("{:.2f}dp", text_left_dp));
        };

        if (training_progress_ready) {
            setModelString("step_label", model_.step_label, LOC(lichtfeld::Strings::Status::STEP));
            setModelString("loss_label", model_.loss_label, LOC(lichtfeld::Strings::Status::LOSS));
            setModelString("gaussians_label", model_.gaussians_label,
                           stripLabelColon(LOC(lichtfeld::Strings::Status::GAUSSIANS)));

            int cur = tm->getCurrentIteration();
            int total = tm->getTotalIterations();
            float loss = tm->getCurrentLoss();
            int num_splats = tm->getNumSplats();
            int max_g = tm->getMaxGaussians();
            float elapsed = tm->getElapsedSeconds();
            float eta = tm->getEstimatedRemainingSeconds();
            float progress = total > 0 ? static_cast<float>(cur) / static_cast<float>(total) : 0.0f;
            auto progress_text = std::format("{:.0f}%", std::clamp(progress, 0.0f, 1.0f) * 100.0f);
            if (save_step_interaction_.dragging && save_step_interaction_.preview_step > 0) {
                progress_text = formatStepLabel(save_step_interaction_.preview_step);
            } else if (save_step_interaction_.hover_step > 0) {
                progress_text = formatStepLabel(save_step_interaction_.hover_step);
            }

            updateProgressVisuals(progress, elapsed, std::move(progress_text));

            const ProgressMarkerRenderState marker_state{
                .dragging = save_step_interaction_.dragging,
                .adding = save_step_interaction_.adding,
                .original_step = save_step_interaction_.original_step,
                .preview_step = save_step_interaction_.preview_step,
                .hover_step = save_step_interaction_.hover_step,
            };
            const auto marker_style = model_.progress_tessle  ? ProgressMarkerStyle::Tessle
                                      : model_.progress_miner ? ProgressMarkerStyle::Miner
                                                              : ProgressMarkerStyle::Classic;
            setProgressMarkersRml(buildProgressMarkersRml(tm->getSaveSteps(), total, cur, marker_state, marker_style));

            setModelBool("show_step_metric", model_.show_step_metric, true);
            auto step_value = std::format("{}/{}", lfs::core::format_count(cur), lfs::core::format_count(total));
#if LFS_BUILD_TRAINER
            if (const auto* trainer = tm->getTrainer(); trainer && tm->isTrainingActive()) {
                if (const auto frame = trainer->activeTemporalFrame(); frame.index > 0)
                    step_value += std::format(" ({} {}/{})", LOC("training.frame"), frame.index, frame.total);
            }
#endif
            setModelString("step_value", model_.step_value, std::move(step_value));

            setModelBool("show_loss_metric", model_.show_loss_metric, true);
            setModelString("loss_value", model_.loss_value, std::format("{:.4f}", loss));

            setModelBool("show_gaussians_metric", model_.show_gaussians_metric, true);
            setModelString("gaussians_value", model_.gaussians_value,
                           std::format("{}/{}", fmtCount(num_splats), fmtCount(max_g)));

            setModelBool("show_time_metric", model_.show_time_metric, true);
            setModelBool("show_eta", model_.show_eta, true);
            setModelString("time_value", model_.time_value, fmtTime(elapsed));
            setModelString("eta_value", model_.eta_value, fmtTime(eta));

            const auto eval_metrics = tm->getLastEvaluationMetrics();
            setModelBool("show_eval_metrics", model_.show_eval_metrics, eval_metrics.has_value());
            if (eval_metrics) {
                auto eval_text = std::format("{} {:.2f} / {} {:.4f}",
                                             LOC(lichtfeld::Strings::Status::PSNR),
                                             eval_metrics->psnr,
                                             LOC(lichtfeld::Strings::Status::SSIM),
                                             eval_metrics->ssim);
                if (eval_metrics->lpips)
                    eval_text += std::format(" / {} {:.4f}",
                                             LOC(lichtfeld::Strings::Status::LPIPS),
                                             *eval_metrics->lpips);
                setModelString("eval_metrics_value", model_.eval_metrics_value, eval_text);
            } else {
                setModelString("eval_metrics_value", model_.eval_metrics_value, "");
            }
        } else if (show_slam_progress) {
            resetSaveStepInteraction();
            setProgressMarkersRml("");

            const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    now.time_since_epoch())
                                    .count();
            const float live_elapsed = liveSlamElapsedSeconds(slam_state, now_ns);
            const float progress = std::isfinite(slam_state.progress)
                                       ? std::clamp(slam_state.progress, 0.0f, 1.0f)
                                       : 0.0f;
            updateProgressVisuals(progress, live_elapsed, std::format("{:.0f}%", progress * 100.0f));

            const bool show_frames = slam_state.frames > 0;
            setModelBool("show_step_metric", model_.show_step_metric, show_frames);
            setModelString("step_label", model_.step_label, LOC("status_bar.slam_frames"));
            if (show_frames) {
                auto frames_value = lfs::core::format_count(slam_state.frames);
                if (slam_state.video_count > 1) {
                    const size_t clip = std::min(slam_state.active_video_index + 1, slam_state.video_count);
                    frames_value += std::format(" ({}/{})", clip, slam_state.video_count);
                }
                setModelString("step_value", model_.step_value, std::move(frames_value));
            } else {
                setModelString("step_value", model_.step_value, "");
            }

            const bool show_keyframes = slam_state.keyframes > 0;
            setModelBool("show_loss_metric", model_.show_loss_metric, show_keyframes);
            setModelString("loss_label", model_.loss_label, LOC("status_bar.slam_keyframes"));
            setModelString("loss_value", model_.loss_value,
                           show_keyframes ? lfs::core::format_count(slam_state.keyframes) : "");

            std::string slam_eval_text;
            if (slam_state.loop_closures > 0) {
                slam_eval_text = std::format("{} {}", LOC("status_bar.slam_loops"),
                                             lfs::core::format_count(slam_state.loop_closures));
            }
            if (slam_state.lidar_rmse_m > 0.0) {
                if (!slam_eval_text.empty())
                    slam_eval_text += " / ";
                slam_eval_text += std::format("{} {:.1f} cm", LOC("status_bar.slam_lidar_fit"),
                                              slam_state.lidar_rmse_m * 100.0);
            } else if (slam_state.reprojection_median_px > 0.0) {
                if (!slam_eval_text.empty())
                    slam_eval_text += " / ";
                slam_eval_text += std::format("{:.2f} px", slam_state.reprojection_median_px);
            }
            setModelBool("show_eval_metrics", model_.show_eval_metrics, !slam_eval_text.empty());
            setModelString("eval_metrics_value", model_.eval_metrics_value, std::move(slam_eval_text));

            const bool show_points = slam_state.map_points > 0;
            setModelBool("show_gaussians_metric", model_.show_gaussians_metric, show_points);
            setModelString("gaussians_label", model_.gaussians_label, LOC("status_bar.slam_points"));
            setModelString("gaussians_value", model_.gaussians_value,
                           show_points ? fmtCount(static_cast<int64_t>(slam_state.map_points)) : "");

            setModelBool("show_time_metric", model_.show_time_metric, true);
            const bool show_eta = slam_state.running || slam_state.estimated_remaining_seconds >= 0.0f;
            setModelBool("show_eta", model_.show_eta, show_eta);
            setModelString("time_value", model_.time_value, fmtTime(live_elapsed));
            setModelString("eta_value", model_.eta_value,
                           show_eta ? fmtTime(slam_state.estimated_remaining_seconds) : "");
        } else {
            resetSaveStepInteraction();
            setModelString("progress_width", model_.progress_width, "0%");
            setModelString("progress_text_left", model_.progress_text_left, "0dp");
            setProgressWallRml("");
            setProgressDebrisRml("");
            mining_scene_ = {};
            setModelString("progress_text", model_.progress_text, "");
            setProgressMarkersRml("");
            setModelBool("show_step_metric", model_.show_step_metric, false);
            setModelString("step_value", model_.step_value, "");
            setModelBool("show_loss_metric", model_.show_loss_metric, false);
            setModelString("loss_value", model_.loss_value, "");
            setModelBool("show_eval_metrics", model_.show_eval_metrics, false);
            setModelString("eval_metrics_value", model_.eval_metrics_value, "");
            setModelBool("show_gaussians_metric", model_.show_gaussians_metric, false);
            setModelString("gaussians_value", model_.gaussians_value, "");
            setModelBool("show_time_metric", model_.show_time_metric, false);
            setModelBool("show_eta", model_.show_eta, false);
            setModelString("time_value", model_.time_value, "");
            setModelString("eta_value", model_.eta_value, "");
        }

        const bool miner_smoke = model_.progress_miner && progress_bar_visible &&
                                 progress_paused &&
                                 mining_scene_.pause_started !=
                                     std::chrono::steady_clock::time_point{};
        const int smoke_frame = miner_smoke
                                    ? mining::miningSmokeSpriteIndex(static_cast<int>(
                                          std::chrono::duration_cast<std::chrono::milliseconds>(
                                              now - mining_scene_.pause_started)
                                              .count()))
                                    : 0;
        setModelBool("miner_smoke_1", model_.miner_smoke_1, miner_smoke && smoke_frame == 0);
        setModelBool("miner_smoke_2", model_.miner_smoke_2, miner_smoke && smoke_frame == 1);
        setModelBool("miner_smoke_3", model_.miner_smoke_3, miner_smoke && smoke_frame == 2);
        setModelBool("miner_smoke_4", model_.miner_smoke_4, miner_smoke && smoke_frame == 3);
        setModelBool("miner_smoke_5", model_.miner_smoke_5, miner_smoke && smoke_frame == 4);
        setModelBool("miner_smoke_6", model_.miner_smoke_6, miner_smoke && smoke_frame == 5);

        // Splat section (non-progress)
        bool show_splats = !show_progress && content_type != SceneManager::ContentType::Empty;
        size_t total_gaussians = 0;
        if (show_splats && sm) {
            total_gaussians = sm->getScene().getVisibleGaussianCount();
            if (total_gaussians == 0)
                show_splats = false;
        }
        setModelBool("show_splats", model_.show_splats, show_splats);

        if (show_splats) {
            auto splat_rml = std::format("{} {}",
                                         fmtCount(static_cast<int64_t>(total_gaussians)),
                                         stripLabelColon(LOC(lichtfeld::Strings::Status::GAUSSIANS)));
            setModelString("splat_text", model_.splat_text, std::move(splat_rml));
            setModelString("splat_color", model_.splat_color, colorToRml(p.text));
        } else {
            setModelString("splat_text", model_.splat_text, "");
        }

        // Split view
        bool split_enabled = false;
        std::string split_mode_rml;
        std::string split_detail_rml;

        if (rm) {
            if (auto changed = rm->getSplitViewInfoIfChanged(split_info_generation_)) {
                split_info_cache_ = std::move(*changed);
            }
            split_enabled = split_info_cache_.enabled;
            if (split_enabled) {
                split_mode_rml = split_info_cache_.mode_label;
                // Model names are already shown inside their comparison panels.
                if (!splitViewUsesNodeComparison(rm->getSettings().split_view_mode))
                    split_detail_rml = split_info_cache_.detail_label;
            }
        }
        setModelBool("show_split", model_.show_split, split_enabled);

        if (split_enabled) {
            setModelString("split_mode", model_.split_mode, std::move(split_mode_rml));
            setModelString("split_mode_color", model_.split_mode_color, colorToRml(p.warning));
            setModelString("split_detail", model_.split_detail, std::move(split_detail_rml));
        } else {
            setModelString("split_mode", model_.split_mode, "");
            setModelString("split_detail", model_.split_detail, "");
        }

        // Speed overlays
        auto [wasd_speed, wasd_alpha] = speed_state_.getWasd();
        bool wasd_visible = wasd_alpha > 0.0f;

        if (wasd_visible) {
            auto wasd_rml = std::format("{}: {:.0f}",
                                        stripLabelColon(LOC(lichtfeld::Strings::Controls::WASD)),
                                        wasd_speed);
            setModelBool("show_wasd", model_.show_wasd, true);
            setModelString("wasd_text", model_.wasd_text, std::move(wasd_rml));
            setModelString("wasd_color", model_.wasd_color, colorToRmlAlpha(p.info, wasd_alpha));
            setModelString("wasd_sep_color", model_.wasd_sep_color,
                           colorToRmlAlpha(p.text_dim, wasd_alpha));
        } else {
            setModelBool("show_wasd", model_.show_wasd, false);
        }

        auto [zoom_speed, zoom_alpha] = speed_state_.getZoom();
        bool zoom_visible = zoom_alpha > 0.0f;

        if (zoom_visible) {
            auto zoom_rml = std::format("{}: {:.0f}",
                                        stripLabelColon(LOC(lichtfeld::Strings::Controls::ZOOM)),
                                        zoom_speed);
            setModelBool("show_zoom", model_.show_zoom, true);
            setModelString("zoom_text", model_.zoom_text, std::move(zoom_rml));
            setModelString("zoom_color", model_.zoom_color, colorToRmlAlpha(p.info, zoom_alpha));
            setModelString("zoom_sep_color", model_.zoom_sep_color,
                           colorToRmlAlpha(p.text_dim, zoom_alpha));
        } else {
            setModelBool("show_zoom", model_.show_zoom, false);
        }

        setModelBool("preview_reduced", model_.preview_reduced,
                     lfs::core::MemoryPressureCoordinator::instance().pressure_active());
        setModelString("preview_reduced_text", model_.preview_reduced_text,
                       LOC("status_bar.preview_reduced"));

        const bool gpu_pending = viewer && viewer->isPreparingStartupGpu();
        // Transient StatusOnly message (ErrorBus)
        const auto status_msg = status_message_.snapshot(now);
        const bool show_gpu_preparation = gpu_preparation_indicator_.update(now, gpu_pending, status_msg.visible);
        const bool show_status_message = status_msg.visible;
        setModelBool("show_gpu_preparation", model_.show_gpu_preparation, show_gpu_preparation);
        setModelBool("show_status_message", model_.show_status_message, show_status_message);
        if (show_gpu_preparation) {
            setModelString("status_message_text", model_.status_message_text,
                           LOC(lichtfeld::Strings::StatusBar::GPU_PREPARATION));
            setModelString("status_message_color", model_.status_message_color, colorToRml(p.info));
        } else if (status_msg.visible) {
            setModelString("status_message_text", model_.status_message_text, status_msg.text);
            const ThemeColor& status_col = status_msg.level == ErrorNoticeLevel::Error     ? p.error
                                           : status_msg.level == ErrorNoticeLevel::Warning ? p.warning
                                                                                           : p.info;
            setModelString("status_message_color", model_.status_message_color,
                           colorToRmlAlpha(status_col, status_msg.alpha));
        }

        pollGpuMemoryQuery(now, viewer);
        const auto mem = cached_gpu_mem_;
        const std::size_t shown_used = mem.uses_process_budget ? mem.process_budget_used : mem.total_used;
        const std::size_t shown_total = mem.uses_process_budget ? mem.process_budget : mem.total;
        float pct = shown_total > 0 ? 100.0f * static_cast<float>(shown_used) / static_cast<float>(shown_total)
                                    : 0.0f;

        ThemeColor mem_color = pct < 50.0f ? p.success : (pct < 75.0f ? p.warning : p.error);
        setModelBool("gpu_panel_active", model_.gpu_panel_active,
                     lfs::vis::app_store().perf_hud.get().visible);
        setModelString("lfs_mem_text", model_.lfs_mem_text,
                       mem.process_valid
                           ? std::format("LFS {} GiB{}", formatGpuGiB(mem.process_used),
                                         mem.process_over_budget
                                             ? std::format(" ({})", LOC("ui.vram_over_budget"))
                                             : "")
                           : "LFS —");
        setModelString("lfs_mem_color", model_.lfs_mem_color, colorToRml(mem.process_over_budget ? p.error : p.info));
        setModelBool("show_lfs_memory", model_.show_lfs_memory, !mem.uses_process_budget);
        setModelBool("show_gpu_model", model_.show_gpu_model, !mem.device_name.empty());
        setModelString("gpu_model_text", model_.gpu_model_text, mem.device_name);
        setModelString("gpu_mem_text", model_.gpu_mem_text,
                       shown_total > 0
                           ? std::format("{} {}{}/{} GiB",
                                         mem.uses_process_budget ? LOC("status_bar.gpu_budget") : LOC("status_bar.gpu"),
                                         mem.device_estimated ? "≈" : "",
                                         formatGpuGiB(shown_used), formatGpuGiB(shown_total))
                           : std::format("{} —", LOC("status_bar.gpu")));
        setModelString("gpu_mem_color", model_.gpu_mem_color, colorToRml(mem_color));
        if (document_) {
            const std::string lfs_title(LOC(gpuProcessMemoryTooltipKey(mem)));
            if (lfs_title != last_lfs_mem_title_) {
                last_lfs_mem_title_ = lfs_title;
                if (auto* element = document_->GetElementById("lfs-mem"))
                    element->SetAttribute("title", last_lfs_mem_title_);
            }
            const std::string gpu_title(LOC(gpuDeviceMemoryTooltipKey(mem)));
            if (gpu_title != last_gpu_mem_title_) {
                last_gpu_mem_title_ = gpu_title;
                if (auto* element = document_->GetElementById("gpu-mem"))
                    element->SetAttribute("title", last_gpu_mem_title_);
            }
        }

        const auto rates = rm ? rm->guiFrameRates() : FrameRates{};
        const float scene_fps = rates.view;
        const float presented_fps = rates.ui;
        setModelString("fps_value", model_.fps_value, std::format("{:.0f}", presented_fps));
        setModelString("fps_view_value", model_.fps_view_value, std::format("{:.0f}", scene_fps));
        setModelString("fps_ui_label", model_.fps_ui_label, LOC("status_bar.ui"));
        setModelString("fps_view_label", model_.fps_view_label, "3D");
        setModelString("fps_color", model_.fps_color, colorToRml(p.text));
        setModelString("fps_label", model_.fps_label, LOC(lichtfeld::Strings::Status::FPS));
        const auto* backend_manager = ctx.ui && ctx.ui->viewer ? ctx.ui->viewer->getRenderingManager() : nullptr;
        std::string renderer_name;
        if (viewer && viewer->getWindowManager()) {
            if (const auto* graphics = viewer->getWindowManager()->getGraphicsContext())
                renderer_name = graphics->deviceName();
        }
        std::string tensor_name;
        if (const auto info = core::gpu_backend_device_info(core::configured_gpu_backend()))
            tensor_name = info->name;
        if (renderer_name != renderer_gpu_name_ || tensor_name != tensor_gpu_name_) {
            renderer_gpu_name_ = std::move(renderer_name);
            tensor_gpu_name_ = std::move(tensor_name);
            backend_status_stamp_.reset();
        }
        if (backend_manager)
            updateBackendContent(backend_manager->activeViewerBackend());
        else
            updateBackendContent();
        if (backend_manager)
            updateUpscalerContent(backend_manager->getSettings(), backend_manager->sceneUpscalerRuntimeSelection());
        else
            updateUpscalerContent(RenderSettings{}, {});
        setModelString("git_commit", model_.git_commit, GIT_COMMIT_HASH_SHORT);

        section_signature_ =
            (model_.show_progress ? uint32_t{1} << 0 : 0) |
            (model_.show_eval_metrics ? uint32_t{1} << 1 : 0) |
            (model_.show_splats ? uint32_t{1} << 2 : 0) |
            (model_.show_split ? uint32_t{1} << 3 : 0) |
            (model_.show_wasd ? uint32_t{1} << 4 : 0) |
            (model_.show_zoom ? uint32_t{1} << 5 : 0) |
            (model_.show_status_message ? uint32_t{1} << 6 : 0) |
            (model_.show_gpu_model ? uint32_t{1} << 7 : 0) |
            (model_.show_step_metric ? uint32_t{1} << 8 : 0) |
            (model_.show_loss_metric ? uint32_t{1} << 9 : 0) |
            (model_.preview_reduced ? uint32_t{1} << 10 : 0) |
            (model_.show_gaussians_metric ? uint32_t{1} << 11 : 0) |
            (model_.show_time_metric ? uint32_t{1} << 12 : 0) |
            (model_.show_eta ? uint32_t{1} << 13 : 0) |
            (model_.show_gpu_preparation ? uint32_t{1} << 14 : 0) |
            (model_.show_training_preparation ? uint32_t{1} << 15 : 0);
        section_signature_ |= model_.gpu_restart_required ? uint32_t{1} << 16 : 0;

        // Freeze themed progress animations while paused; keep live SLAM timers ticking while running.
        const bool progress_animation_visible =
            (model_.progress_miner || model_.progress_tessle) && progress_bar_visible &&
            progress_running;
        const bool slam_timer_active = show_slam_progress && slam_state.running && !slam_state.paused;
        model_animation_active_ = wasd_visible || zoom_visible || status_msg.visible ||
                                  progress_animation_visible || slam_timer_active || show_gpu_preparation || training_preparation;
        animation_active_ = model_animation_active_ || rml_animation_active_;
        next_refresh_at_ = now + (progress_animation_visible || slam_timer_active
                                      ? kBusyRefreshInterval
                                  : model_animation_active_ ? kAnimatedRefreshInterval
                                  : ctx.is_training         ? kBusyRefreshInterval
                                                            : kIdleRefreshInterval);
        return model_dirty_;
    }

    void RmlStatusBar::updateBackendContent() {
        updateBackendContent(lfs::vis::app_store().viewer_backend.get());
    }

    void RmlStatusBar::updateBackendContent(const std::optional<rendering::ViewerBackend> published_backend) {
        // Published identity belongs to the active view. Do not infer it from
        // tensor preferences or reuse another view's output for an empty view.
        constexpr auto configured = rendering::desktopViewerBackend();
        const auto tensor_backend = core::configured_gpu_backend();
        const auto gpu_status = gpuPreferenceRuntimeStatus();
        const BackendStatusStamp stamp{published_backend, static_cast<int>(configured),
                                       static_cast<int>(tensor_backend),
                                       lfs::vis::app_store().language_generation.get(), gpu_status.restart_required};
        if (backend_status_stamp_ == stamp)
            return;
        backend_status_stamp_ = stamp;
        setModelBool("gpu_restart_required", model_.gpu_restart_required, gpu_status.restart_required);
        setModelString("gpu_restart_text", model_.gpu_restart_text, LOC("status_bar.gpu_restart_required"));
        setModelString("gpu_restart_tooltip", model_.gpu_restart_tooltip, LOC("status_bar.gpu_restart_tooltip"));
        const auto active_renderer = std::string(rendering::viewerBackendDisplayName(published_backend.value_or(configured)));
        setModelString("renderer_label", model_.renderer_label, LOC("status_bar.renderer_backend_short"));
        setModelString("renderer_value", model_.renderer_value, active_renderer);
        auto renderer_tooltip = std::string(LOC("status_bar.renderer_backend")) + ": " +
                                LOC("status_bar.renderer_backend_tooltip");
        if (!renderer_gpu_name_.empty())
            renderer_tooltip += "\nGPU: " + renderer_gpu_name_;
        if (!published_backend)
            renderer_tooltip += std::string("\n") + LOC("status_bar.backend_no_frame");
        setModelString("renderer_tooltip", model_.renderer_tooltip, std::move(renderer_tooltip));
        setModelString("tensor_label", model_.tensor_label, LOC("status_bar.tensor_backend_short"));
        setModelString("tensor_value", model_.tensor_value,
                       core::gpu_backend_name(tensor_backend));
        setModelString("tensor_tooltip", model_.tensor_tooltip,
                       std::string(LOC("status_bar.tensor_backend")) + ": " + LOC("status_bar.tensor_backend_tooltip") +
                           (tensor_gpu_name_.empty() ? "" : "\nGPU: " + tensor_gpu_name_));
    }

    void RmlStatusBar::selectUpscaler(const std::string& backend_id, const std::optional<std::string>& preset_id) {
        if (model_.safe_mode)
            return;
        const auto backend = sceneUpscalerBackendFromId(backend_id);
        if (!backend || !sceneUpscalerBackendAvailable(*backend) ||
            (preset_id && !sceneUpscalerPreset(*backend, *preset_id)))
            return;
        auto settings = get_render_settings();
        if (!settings)
            return;
        settings->scene_upscaler = backend_id;
        if (preset_id)
            settings->scene_upscaler_preset = *preset_id;
        // Same atomic, preference-persisting update used by Preferences/Python.
        update_render_settings(*settings, {.scene_upscaler_explicit = true,
                                           .scene_upscaler_preset_explicit = preset_id.has_value()});
        setModelBool("upscaler_menu_expanded", model_.upscaler_menu_expanded, false);
        markModelDirty();
    }

    void RmlStatusBar::updateUpscalerContent(const RenderSettings& settings, SceneUpscalerSelection selection) {
        const auto requested = sceneUpscalerBackendFromId(settings.scene_upscaler).value_or(SceneUpscalerBackend::Native);
        const bool pending = selection.requested != requested;
        const auto name = [](const SceneUpscalerDescriptor& descriptor) {
            return descriptor.display_name.empty() ? std::string(LOC(descriptor.label_key)) : descriptor.display_name;
        };
        setModelString("upscaler_label", model_.upscaler_label, LOC("status_bar.upscaler_backend_short"));
        setModelString("upscaler_value", model_.upscaler_value,
                       name(sceneUpscalerDescriptor(pending ? SceneUpscalerBackend::Native : selection.effective)));
        std::string tooltip = std::string(LOC("status_bar.upscaler_backend")) + ": " +
                              name(sceneUpscalerDescriptor(requested));
        if (const auto preset = sceneUpscalerPreset(requested, settings.scene_upscaler_preset); preset && requested != SceneUpscalerBackend::Native)
            tooltip += " / " + std::string(LOC(preset->label_key));
        if (pending)
            tooltip += "\n" + std::string(LOC("status_bar.upscaler_pending"));
        else if (selection.fellBack())
            tooltip += "\n" + std::string(LOC(selection.fallback == SceneUpscalerFallback::UnsupportedMode
                                                  ? "status_bar.upscaler_unsupported"
                                                  : "status_bar.upscaler_unavailable"));
        setModelString("upscaler_tooltip", model_.upscaler_tooltip, std::move(tooltip));
        std::string menu;
        for (const auto& descriptor : sceneUpscalerDescriptors()) {
            menu += "<button class='upscaler-choice" + std::string(descriptor.backend == requested ? " selected" : "") +
                    "' data-event-click=\"choose_upscaler('" + std::string(descriptor.id) + "')\">" +
                    Rml::StringUtilities::EncodeRml(name(descriptor)) + "</button>";
        }
        const auto presets = sceneUpscalerDescriptor(requested).presets;
        if (presets.size() > 1 && sceneUpscalerBackendAvailable(requested)) {
            menu += "<div class='upscaler-presets-label'>" + Rml::StringUtilities::EncodeRml(LOC("preferences.scene_reconstruction_preset")) + "</div>";
            for (const auto& preset : presets)
                menu += "<button class='upscaler-choice" + std::string(preset.id == settings.scene_upscaler_preset ? " selected" : "") +
                        "' data-event-click=\"choose_upscaler_preset('" + std::string(sceneUpscalerBackendId(requested)) + "','" +
                        std::string(preset.id) + "')\">" + Rml::StringUtilities::EncodeRml(LOC(preset.label_key)) + "</button>";
        }
        setModelString("upscaler_menu", model_.upscaler_menu, std::move(menu));
    }

    void RmlStatusBar::resetTooltip() {
        tooltip_ = {};
        tooltip_target_ = nullptr;
        tooltip_text_.clear();
        tooltip_overlay_height_ = 0.0f;
        pointer_inside_ = false;
        updateTooltipScheduling();
    }

    void RmlStatusBar::updateTooltipScheduling() {
        if (!rml_manager_ || !rml_context_)
            return;
        rml_manager_->setContextNeedsPassiveMouseMoveFrames(rml_context_, tooltip_.hasActiveState());
        rml_manager_->setContextTooltipRevealDeadline(rml_context_, tooltip_.revealDeadline());
    }

    void RmlStatusBar::updateHoverTooltip() {
        auto* target = pointer_inside_ ? rml_context_->GetHoverElement() : nullptr;
        // Use the owner of the description as the target: moving between a
        // badge's letter and value must not restart the reveal delay.
        while (target && target->GetAttribute<Rml::String>("title", "").empty() &&
               target->GetAttribute<Rml::String>("data-tooltip", "").empty())
            target = target->GetParentNode();
        const auto text = resolveRmlTooltip(target);
        if (target != tooltip_target_ || text != tooltip_text_) {
            tooltip_target_ = target;
            tooltip_text_ = text;
            tooltip_.setHover(text, target);
            markModelDirty();
        }
        updateTooltipScheduling();
    }

    bool RmlStatusBar::applyHoverTooltip(const int doc_w, const int bar_h,
                                         const int maximum_overlay_height,
                                         const bool force_position) {
        if (!rml_context_ || !document_)
            return false;
        const float maximum = static_cast<float>(std::max(0, maximum_overlay_height));
        tooltip_max_overlay_height_ = maximum;
        bool changed = false;
        const auto resize_context = [&] {
            const int height = bar_h + static_cast<int>(std::ceil(overlayHeight()));
            const bool resized = rml_context_->GetDimensions() != Rml::Vector2i(doc_w, height);
            if (resized) {
                rml_context_->SetDimensions({doc_w, height});
                document_->SetProperty("height", std::format("{}px", height));
                rml_context_->Update();
                changed = true;
            }
            if (pointer_inside_) {
                rml_context_->ProcessMouseMove(last_mouse_x_,
                                               last_mouse_bar_y_ + static_cast<int>(std::ceil(overlayHeight())),
                                               last_mouse_modifiers_);
                updateHoverTooltip();
            }
            return resized;
        };

        bool reposition = resize_context() || force_position;
        auto* const body = document_->GetElementById("body");
        const auto apply = [&] {
            const auto dimensions = rml_context_->GetDimensions();
            // Anchor row tooltips above the row, so their border never
            // overlaps the badge itself. Popup controls keep their own position.
            return tooltip_.apply(body, last_mouse_x_,
                                  std::min(last_mouse_bar_y_, 0) + static_cast<int>(std::ceil(overlayHeight())),
                                  dimensions.x, dimensions.y, reposition);
        };
        if (apply()) {
            changed = true;
            rml_context_->Update();
        }
        float measured_height = 0.0f;
        if (auto* const element = document_->GetElementById("frame-tooltip");
            element && element->IsVisible())
            measured_height = std::min(std::ceil(element->GetOffsetHeight() + 14.0f), maximum);
        if (tooltip_overlay_height_ != measured_height) {
            tooltip_overlay_height_ = measured_height;
            reposition = resize_context();
            if (apply()) {
                changed = true;
                rml_context_->Update();
            }
        }
        updateTooltipScheduling();
        return changed;
    }

    void RmlStatusBar::processInput(const PanelInputState& input, const float bar_x, const float bar_y,
                                    const float bar_w, const float bar_h) {
        if (!rml_context_ || !document_)
            return;

        const float overlay_height = overlayHeight();
        trackContextFrame(bar_x - input.screen_x,
                          bar_y - overlay_height - input.screen_y);
        const float local_x = input.mouse_x - bar_x;
        const float bar_local_y = input.mouse_y - bar_y;
        const float local_y = bar_local_y + overlay_height;
        const bool is_inside =
            (local_x >= 0.0f && local_x < bar_w && bar_local_y >= 0.0f && bar_local_y < bar_h) ||
            isOverlayPoint(local_x, bar_local_y, bar_w);
        pointer_inside_ = is_inside;
        last_mouse_x_ = static_cast<int>(local_x);
        last_mouse_bar_y_ = static_cast<int>(bar_local_y);
        last_mouse_modifiers_ = sdlModsToRml(input.key_ctrl, input.key_shift,
                                             input.key_alt, input.key_super);
        if (!is_inside) {
            if (input.mouse_clicked[0] || input.mouse_clicked[1])
                setModelBool("upscaler_menu_expanded", model_.upscaler_menu_expanded, false);
            rml_context_->ProcessMouseLeave();
            updateHoverTooltip();
        }
        if (!is_inside && !input.mouse_released[0] && !input.mouse_released[1] &&
            !save_step_interaction_.dragging) {
            clearSaveStepHover();
            clearTooltip();
            return;
        }

        handleSaveStepInteraction(input, local_x, local_y);
        const int mods = last_mouse_modifiers_;
        if (is_inside) {
            rml_context_->ProcessMouseMove(static_cast<int>(local_x), static_cast<int>(local_y), mods);
            updateHoverTooltip();
        }
        if (is_inside && input.mouse_clicked[0])
            rml_context_->ProcessMouseButtonDown(0, mods);
        if (input.mouse_released[0])
            rml_context_->ProcessMouseButtonUp(0, mods);
        if (is_inside && input.mouse_clicked[1])
            rml_context_->ProcessMouseButtonDown(1, mods);
        if (input.mouse_released[1])
            rml_context_->ProcessMouseButtonUp(1, mods);
    }

    float RmlStatusBar::overlayHeight() const {
        float popup_height = 0.0f;
        if (model_.mcp_details_expanded) {
            const float dp_ratio = rml_context_
                                       ? rml_context_->GetDensityIndependentPixelRatio()
                                       : 1.0f;
            popup_height = 150.0f * dp_ratio;
            if (auto* const popup = document_ ? document_->GetElementById("mcp-popup") : nullptr;
                popup && popup->IsVisible())
                popup_height = std::max(popup_height, popup->GetOffsetHeight() + 20.0f * dp_ratio);
        }
        if (model_.upscaler_menu_expanded) {
            const float ratio = rml_context_ ? rml_context_->GetDensityIndependentPixelRatio() : 1.f;
            popup_height = std::max(popup_height, 240.f * ratio);
            if (auto* popup = document_ ? document_->GetElementById("upscaler-popup") : nullptr; popup && popup->IsVisible())
                popup_height = std::max(popup_height, popup->GetOffsetHeight() + 20.f * ratio);
        }
        // Only reserve the measured tooltip surface; it never captures input.
        float tooltip_height = 0.0f;
        if (tooltip_.hasActiveState() && document_) {
            if (auto* element = document_->GetElementById("frame-tooltip"); element && element->IsVisible())
                tooltip_height = std::min(tooltip_max_overlay_height_, std::ceil(element->GetOffsetHeight() + 14.0f));
        }
        return std::max(popup_height, tooltip_height);
    }

    bool RmlStatusBar::isOverlayPoint(const float local_x, const float local_y,
                                      const float bar_w) const {
        (void)bar_w;
        if (overlayHeight() <= 0.0f || !document_)
            return false;
        auto* const popup = document_->GetElementById(model_.upscaler_menu_expanded ? "upscaler-popup" : "mcp-popup");
        if (!popup || !popup->IsVisible())
            return false;
        const auto offset = popup->GetAbsoluteOffset(Rml::BoxArea::Border);
        const float width = popup->GetOffsetWidth();
        const float height = popup->GetOffsetHeight();
        const float context_y = local_y + overlayHeight();
        return local_x >= offset.x && local_x < offset.x + width &&
               context_y >= offset.y && context_y < offset.y + height;
    }

    void RmlStatusBar::trackContextFrame(const float window_x, const float window_y) {
        if (!rml_manager_ || !rml_context_)
            return;
        std::optional<RmlRect> popup_rect;
        if ((model_.mcp_details_expanded || model_.upscaler_menu_expanded) && document_) {
            if (auto* const popup = document_->GetElementById(model_.upscaler_menu_expanded ? "upscaler-popup" : "mcp-popup");
                popup && popup->IsVisible()) {
                const auto offset = popup->GetAbsoluteOffset(Rml::BoxArea::Border);
                popup_rect = RmlRect{
                    .x1 = offset.x,
                    .y1 = offset.y,
                    .x2 = offset.x + popup->GetOffsetWidth(),
                    .y2 = offset.y + popup->GetOffsetHeight(),
                };
            }
        }
        rml_manager_->trackContextFrame(rml_context_,
                                        static_cast<int>(std::lround(window_x)),
                                        static_cast<int>(std::lround(window_y)),
                                        popup_rect);
    }

    void RmlStatusBar::queueCachedContext(const float x, const float y,
                                          const float w_px, const float h_px,
                                          const int screen_w, const int screen_h,
                                          const int render_w, const int render_h,
                                          const bool refresh_cache) {
        if (!rml_manager_ || !rml_manager_->getUiRenderer())
            return;

        const auto blit_rect = toFramebufferBlitRect(rml_manager_->getWindow(),
                                                     x, y, w_px, h_px, screen_w, screen_h);
        rml_manager_->queueCachedContext({
            .context = rml_context_,
            .cache = &direct_cache_,
            .cache_width = render_w,
            .cache_height = render_h,
            .offset_x = blit_rect.x,
            .offset_y = blit_rect.y,
            .draw_width = blit_rect.w,
            .draw_height = blit_rect.h,
            .refresh = refresh_cache,
            .foreground = false,
            .clip_enabled = true,
            .clip = {
                .x1 = blit_rect.x,
                .y1 = blit_rect.y,
                .x2 = blit_rect.x + blit_rect.w,
                .y2 = blit_rect.y + blit_rect.h,
            },
        });
    }

    void RmlStatusBar::updateFpsReservedWidths() {
        // Reserve three digits in the actual font, rather than a fixed dp width.
        if (auto* engine = Rml::GetFontEngineInterface()) {
            for (const char* id : {"fps-value", "fps-view-value"}) {
                if (auto* value = document_->GetElementById(id)) {
                    const auto face = value->GetFontFaceHandle();
                    if (!face)
                        continue;
                    int width = 0;
                    const Rml::TextShapingContext shaping{Rml::String{}};
                    for (char digit = '0'; digit <= '9'; ++digit)
                        width = std::max(width, engine->GetStringWidth(face, std::string(3, digit), shaping));
                    value->SetProperty("min-width", std::format("{}px", width));
                }
            }
            rml_context_->Update();
        }
    }

    void RmlStatusBar::positionTooltip(const float previous_overlay, const float overlay_height,
                                       const bool place_above) {
        auto* const element = document_->GetElementById("frame-tooltip");
        if (!element || !element->IsVisible())
            return;
        // apply() has written the final position, but layout may still expose
        // the offscreen measurement position. Read the pending pixel property.
        const auto* const pending_top = element->GetLocalProperty(Rml::PropertyId::Top);
        const float current_top = pending_top ? pending_top->Get<float>() : element->GetOffsetTop();
        const float top = place_above
                              ? std::max(4.0f, overlay_height + last_mouse_bar_y_ -
                                                   10.0f - element->GetOffsetHeight())
                              : current_top + overlay_height - previous_overlay;
        element->SetProperty(Rml::PropertyId::Top, Rml::Property(top, Rml::Unit::PX));
    }

    void RmlStatusBar::render(const PanelDrawContext& ctx, const float x, const float y,
                              const float w_px, const float h_px,
                              const int screen_w, const int screen_h) {
        if (!rml_context_ || !document_) {
            rml_animation_active_ = false;
            animation_active_ = model_animation_active_;
            return;
        }

        if (!document_registered_) {
            lfs::python::register_rml_document("status_bar", document_);
            document_registered_ = true;
        }

        if (w_px <= 0.0f || h_px <= 0.0f || screen_w <= 0 || screen_h <= 0) {
            rml_animation_active_ = false;
            animation_active_ = model_animation_active_;
            return;
        }

        const auto* backend_manager = ctx.ui && ctx.ui->viewer ? ctx.ui->viewer->getRenderingManager() : nullptr;
        if (backend_manager)
            updateBackendContent(backend_manager->activeViewerBackend());
        else
            updateBackendContent();
        float overlay_height = overlayHeight();
        const int render_w = static_cast<int>(w_px);
        int render_h = static_cast<int>(std::ceil(h_px + overlay_height));
        const bool size_changed = (render_w != last_render_w_ || render_h != last_render_h_);
        const float dp_ratio = rml_context_->GetDensityIndependentPixelRatio();
        const bool dp_changed = dp_ratio != last_dp_ratio_;
        if (external_model_dirty_.exchange(false, std::memory_order_acq_rel))
            markModelDirty();
        const bool had_pending_model_dirty = model_dirty_;
        const bool theme_changed = updateTheme();
        const auto now = std::chrono::steady_clock::now();
        const bool refresh_due =
            size_changed || dp_changed || theme_changed || had_pending_model_dirty ||
            next_refresh_at_ == std::chrono::steady_clock::time_point{} ||
            now >= next_refresh_at_;
        const bool content_changed = refresh_due && updateContent(ctx);
        const bool section_signature_changed = section_signature_ != last_section_signature_;
        const bool needs_render = size_changed || dp_changed || theme_changed || had_pending_model_dirty ||
                                  content_changed || tooltip_.revealDue() ||
                                  (animation_active_ && refresh_due);
        if (!rml_manager_ || !rml_manager_->getUiRenderer()) {
            rml_animation_active_ = false;
            animation_active_ = model_animation_active_;
            return;
        }

        if (needs_render) {
            rml_context_->SetDimensions(Rml::Vector2i(render_w, render_h));
            if (render_h != last_document_h_) {
                document_->SetProperty("height", std::format("{}px", render_h));
                last_document_h_ = render_h;
            }
            rml_context_->Update();
            if (dp_changed || theme_changed)
                updateFpsReservedWidths();
            fitToAvailableWidth(render_w != last_render_w_ || dp_changed || theme_changed || section_signature_changed);
            (void)applyHoverTooltip(render_w, static_cast<int>(h_px),
                                    static_cast<int>(y), size_changed || dp_changed || theme_changed);
            overlay_height = overlayHeight();
            render_h = rml_context_->GetDimensions().y;
            last_document_h_ = render_h;
            rml_context_->Update();

            rml_animation_active_ = rml_context_->GetNextUpdateDelay() == 0;
            animation_active_ = model_animation_active_ || rml_animation_active_;
            if (rml_animation_active_)
                next_refresh_at_ = now;
            last_dp_ratio_ = dp_ratio;
            last_section_signature_ = section_signature_;
            last_render_w_ = render_w;
            last_render_h_ = render_h;
            model_dirty_ = false;
        }

        trackRenderedContextFrame(x, y, overlay_height);

        queueCachedContext(x, y - overlay_height, w_px, h_px + overlay_height,
                           screen_w, screen_h,
                           render_w, render_h, needs_render || direct_cache_.texture == 0);
    }

} // namespace lfs::vis::gui
