/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/gui_manager.hpp"
#include "control/command_api.hpp"
#include "core/camera.hpp"
#include "core/camera_lens_geometry.hpp"
#include "core/camera_views.hpp"
#include "core/cuda_error.hpp"
#include "core/environment.hpp"
#include "core/event_bridge/command_center_bridge.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/image_io.hpp"
#include "core/legacy_settings_migration.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/persisted_settings.hpp"
#include "core/resource_messages.hpp"
#include "core/tensor.hpp"
#include "core/user_paths.hpp"
#include "diagnostics/vram_ledger_model.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "gui/assisted_masking.hpp"
#include "gui/bounds_gizmo.hpp"
#include "gui/camera_thumbnail_batch.hpp"
#include "gui/camera_thumbnail_policy.hpp"
#include "gui/editor/python_editor.hpp"
#include "gui/error_event_bridge.hpp"
#include "gui/frustum_overlay_key.hpp"
#include "gui/guide_segment_clipping.hpp"
#include "gui/import_error.hpp"
#include "gui/layout_state.hpp"
#include "gui/line_renderer.hpp"
#include "gui/line_renderer_overlays.hpp"
#include "gui/native_panels.hpp"
#include "gui/overlay_font_atlas.hpp"
#include "gui/panel_input_utils.hpp"
#include "gui/panel_registry.hpp"
#include "gui/panels/python_console_panel.hpp"
#include "gui/rmlui/rml_panel_host.hpp"
#include "gui/rmlui/rml_theme.hpp"
#include "gui/rmlui/rmlui_system_interface.hpp"
#include "gui/rmlui/rmlui_vk_backend.hpp"
#include "gui/rotation_gizmo.hpp"
#include "gui/scale_gizmo.hpp"
#include "gui/scene_panel_native.hpp"
#include "gui/string_keys.hpp"
#include "gui/translation_gizmo.hpp"
#include "gui/ui_widgets.hpp"
#include "gui/utils/file_association.hpp"
#include "gui/utils/native_drag_scheduler.hpp"
#include "gui/utils/native_file_dialog.hpp"
#include "gui/video_drop_choice.hpp"
#include "gui/viewport_gizmo_geometry.hpp"
#include "gui/volume_guide_visibility.hpp"
#include "gui/vram_hud_sample_policy.hpp"
#include "gui/vulkan_ui_texture.hpp"
#include "operator/ops/model_alignment_ops.hpp"
#include "preferences.hpp"
#include "rendering/camera_frustum_style.hpp"
#include "scene/slam_viewport_overlay.hpp"
#include "tools/unified_tool_registry.hpp"
#include "window/vulkan_result.hpp"

#include "gui/gpu_memory_query.hpp"
#include "gui/gui_focus_state.hpp"
#include "gui/icon_cache.hpp"
#include "input/frame_input_buffer.hpp"
#include "input/input_controller.hpp"
#include "input/input_router.hpp"
#include "input/sdl_key_mapping.hpp"
#include "internal/resource_paths.hpp"
#include "tools/align_tool.hpp"
#include "tools/scale_distance_tool.hpp"

#include "core/events.hpp"
#include "core/parameters.hpp"
#include "core/scene.hpp"
#include "environment_math.hpp"
#include "gui/error_surface_types.hpp"
#include "operation/undo_history.hpp"
#include "python/gil.hpp"
#include "python/package_manager.hpp"
#include "python/python_runtime.hpp"
#include "python/runner.hpp"
#include "python/ui_hooks.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/image_layout.hpp"
#include "rendering/passes/vulkan_viewport_pass.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/screen_overlay_renderer.hpp"
#include "scene/scene_manager.hpp"
#include "scene/scene_render_state.hpp"
#include "theme/theme.hpp"
#include "tools/selection_tool.hpp"
#include "training/trainer.hpp"
#include "training/training_manager.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer/core/editor_context.hpp"
#include "visualizer/scene_coordinate_utils.hpp"
#include "visualizer_impl.hpp"
#include "window/vulkan_context.hpp"
#include "window/window_manager.hpp"
#include "window/window_state_utils.hpp"
#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <fstream>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string_view>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#if defined(__linux__)
#include <sys/resource.h>
#endif

namespace lfs::vis::gui {

    PreviewTextureStatus GuiManager::previewTextureStatus(const std::string& source, Rml::Context* context) const {
        const auto* renderer = rmlui_manager_.getVulkanRenderInterface(context);
        return renderer ? renderer->previewTextureStatus(source) : PreviewTextureStatus::Unknown;
    }
    RmlUIManager::InputDispatchResult GuiManager::dispatchInputEvent(const SDL_Event& event) {
        const bool startup_blocks_input =
            isStartupLoadPending() && !isModalWindowOpen() &&
            (!rml_modal_overlay_ || !rml_modal_overlay_->hasPendingRequest());
        if (auto* window = rmlui_manager_.mainWindow()) {
            const auto window_id = SDL_GetWindowID(window);
            rml_menu_bar_.onWindowPointerEvent(event, window_id);
            if (!startup_blocks_input || event.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
                rml_menu_bar_.cancelStartupWindowControlPress();
            } else if ((event.type == SDL_EVENT_MOUSE_BUTTON_DOWN || event.type == SDL_EVENT_MOUSE_BUTTON_UP) &&
                       event.button.windowID == window_id && event.button.button == SDL_BUTTON_LEFT) {
                const auto scale = input::windowPixelScale(window);
                if (rml_menu_bar_.handleStartupWindowControlPointer(
                        event.button.x * scale.x, event.button.y * scale.y,
                        event.type == SDL_EVENT_MOUSE_BUTTON_DOWN))
                    return {.consumed = true};
            }
        } else if (!startup_blocks_input) {
            rml_menu_bar_.cancelStartupWindowControlPress();
        }
        if (startup_blocks_input) {
            switch (event.type) {
            case SDL_EVENT_MOUSE_MOTION:
            case SDL_EVENT_MOUSE_BUTTON_DOWN:
            case SDL_EVENT_MOUSE_BUTTON_UP:
            case SDL_EVENT_MOUSE_WHEEL:
            case SDL_EVENT_KEY_DOWN:
            case SDL_EVENT_KEY_UP:
            case SDL_EVENT_TEXT_INPUT:
            case SDL_EVENT_TEXT_EDITING:
                return {.consumed = true};
            default:
                break;
            }
        }
        return rmlui_manager_.dispatchInputEvent(event);
    }

    namespace {
        std::mutex g_preferences_section_mutex;
        std::string g_preferences_section_request;
        // Focus by id: the tab label is translated.
        constexpr const char* TRAINING_PANEL_ID = "lfs.training";
    } // namespace

    void openPreferencesPanel(std::string section) {
        {
            std::lock_guard lock(g_preferences_section_mutex);
            g_preferences_section_request = std::move(section);
        }
        auto& panels = PanelRegistry::instance();
        panels.set_panel_enabled("lfs.preferences", true);
        panels.bring_panel_to_front("lfs.preferences");
    }

    std::string consumePreferencesSectionRequest() {
        std::lock_guard lock(g_preferences_section_mutex);
        return std::exchange(g_preferences_section_request, {});
    }

    GuiFocusState& guiFocusState() {
        static GuiFocusState state;
        return state;
    }

    namespace {
        const FrameInputBuffer* s_frame_input = nullptr;
        constexpr auto kInteractiveTransitionGuardDuration = std::chrono::milliseconds(50);
        constexpr auto kInteractiveIdleToggleMinInterval = std::chrono::milliseconds(100);
        constexpr auto kInteractiveTrainingToggleMinInterval = std::chrono::milliseconds(250);

        void setCursorIfChanged(SDL_Cursor* const cursor) {
            if (NativeDragScheduler::ownsNativeCursor())
                return;
            if (SDL_GetCursor() != cursor)
                SDL_SetCursor(cursor);
        }

        [[nodiscard]] std::string formatLodCount(const std::size_t value) {
            constexpr double kThousand = 1'000.0;
            constexpr double kMillion = 1'000'000.0;
            constexpr double kBillion = 1'000'000'000.0;
            const auto numeric = static_cast<double>(value);
            if (numeric >= kBillion)
                return std::format("{:.2f}B", numeric / kBillion);
            if (numeric >= kMillion)
                return std::format("{:.2f}M", numeric / kMillion);
            if (numeric >= kThousand)
                return std::format("{:.1f}K", numeric / kThousand);
            return std::format("{}", value);
        }

        [[nodiscard]] std::string formatLodFloat(const float value) {
            if (!std::isfinite(value))
                return "--";
            const float abs_value = std::abs(value);
            if (abs_value > 0.0f && abs_value < 0.001f)
                return std::format("{:.2e}", value);
            if (abs_value >= 1000.0f)
                return std::format("{:.1f}", value);
            return std::format("{:.4f}", value);
        }

        [[nodiscard]] std::string formatLodPercent(const std::size_t numerator,
                                                   const std::size_t denominator) {
            if (denominator == 0)
                return "";
            const double ratio =
                (static_cast<double>(numerator) / static_cast<double>(denominator)) * 100.0;
            return std::format(" ({:.1f}%)", ratio);
        }

        [[nodiscard]] RmlViewportOverlay::LodStatsOverlayState makeLodStatsOverlayState(
            const SparkLodController::Stats& stats) {
            RmlViewportOverlay::LodStatsOverlayState state;
            state.visible = stats.available || stats.has_tree || stats.enabled;
            if (!state.visible)
                return state;

            if (stats.full_quality_reference) {
                state.status_text = LOC("runtime.lod_full_quality_reference");
            } else if (stats.active && stats.gpu_selection) {
                state.status_text = LOC("runtime.lod_active_gpu_select");
            } else if (stats.active) {
                state.status_text = LOC(stats.async_result_ready ? "runtime.lod_active_async_ready"
                                                                 : "runtime.lod_active");
            } else if (stats.has_tree || stats.available) {
                state.status_text = LOC(stats.enabled ? "runtime.lod_waiting_for_frame"
                                                      : "runtime.lod_tree_loaded_off");
            } else {
                state.status_text = LOC(stats.enabled ? "runtime.lod_enabled_no_tree" : "runtime.lod_disabled");
            }

            const std::size_t selected = stats.selected_splats > 0 ? stats.selected_splats : stats.output_size;
            const std::size_t full_quality = stats.full_quality_splats > 0
                                                 ? stats.full_quality_splats
                                                 : stats.model_splats;
            state.selected_text = std::format("{} / {}{}",
                                              formatLodCount(selected),
                                              formatLodCount(full_quality),
                                              formatLodPercent(selected, full_quality));
            if (stats.full_quality_reference) {
                state.budget_text = "leaf set";
            } else if (stats.budget_repair_active &&
                       stats.selected_splats > stats.max_splats) {
                state.budget_text = std::format("{} repair | {} max",
                                                formatLodCount(stats.selected_splats),
                                                formatLodCount(stats.max_splats));
            } else if (stats.requested_max_splats > 0 &&
                       stats.max_splats != stats.requested_max_splats) {
                state.budget_text = std::format("{} result | {} requested",
                                                formatLodCount(stats.max_splats),
                                                formatLodCount(stats.requested_max_splats));
            } else {
                state.budget_text = std::format("{} max", formatLodCount(stats.max_splats));
            }
            state.model_text = std::format("{} splats", formatLodCount(stats.model_splats));
            state.tree_text = std::format("{} nodes | {} internal | {} leaves",
                                          formatLodCount(stats.tree_nodes),
                                          formatLodCount(stats.non_leaf_nodes),
                                          formatLodCount(stats.full_quality_splats));

            std::string stop_reason = "complete";
            if (stats.gpu_selection) {
                stop_reason = stats.budget_limited ? "capacity clamp" : "pixel threshold";
            } else if (stats.full_quality_reference) {
                stop_reason = "leaf complete";
            } else if (stats.output_limited && stats.budget_limited) {
                stop_reason = "budget and output cap";
            } else if (stats.budget_limited) {
                stop_reason = "budget before expansion";
            } else if (stats.output_limited) {
                stop_reason = "output cap";
            } else if (stats.budget_repair_active && stats.budget_limited) {
                stop_reason = "repair cap";
            } else if (stats.budget_repair_active) {
                stop_reason = "budget repair";
            } else if (stats.budget_fill_active && stats.threshold_limited) {
                stop_reason = "budget-fill threshold";
            } else if (stats.budget_fill_active) {
                stop_reason = "budget fill";
            } else if (stats.threshold_limited) {
                stop_reason = "pixel threshold";
            }
            state.traversal_text = stats.gpu_selection
                                       ? std::format("{} output | per-frame GPU cut",
                                                     formatLodCount(stats.output_size))
                                       : std::format("{} output | {} frontier | {} leaf",
                                                     formatLodCount(stats.output_size),
                                                     formatLodCount(stats.frontier_size),
                                                     formatLodCount(stats.leaf_count));
            state.stop_text = stop_reason;
            state.chunks_text = stats.chunk_count > 0
                                    ? std::format("{} touched | {} resident | {} total @ {} splats",
                                                  formatLodCount(stats.touched_chunks),
                                                  formatLodCount(stats.resident_chunks),
                                                  formatLodCount(stats.chunk_count),
                                                  formatLodCount(stats.chunk_splats))
                                    : "--";
            if (stats.pool_pages > 0 && stats.chunk_splats > 0) {
                const std::size_t pool_splats = stats.pool_pages * stats.chunk_splats;
                std::string streaming =
                    stats.streaming_jobs > 0
                        ? std::format("{} pages loading", stats.streaming_jobs)
                        : (stats.resident_chunks >= stats.chunk_count ? "fully resident"
                                                                      : "idle");
                if (stats.deferred_requests > 0) {
                    streaming += std::format(" | {} deferred", stats.deferred_requests);
                }
                if (stats.admission_frozen) {
                    streaming += " | FROZEN";
                }
                const std::size_t resident_pages = std::min(stats.resident_chunks, stats.pool_pages);
                std::string utilization;
                if (stats.gpu_selection && resident_pages > 0) {
                    utilization = std::format(
                        " | util {:.1f}%",
                        100.0 * static_cast<double>(stats.selected_splats) /
                            static_cast<double>(resident_pages * stats.chunk_splats));
                }
                state.cache_text = std::format("{}/{} pages | {} splat pool{} | {}",
                                               formatLodCount(resident_pages),
                                               formatLodCount(stats.pool_pages),
                                               formatLodCount(pool_splats),
                                               utilization,
                                               streaming);
            } else {
                state.cache_text = "--";
            }
            state.selector_text =
                stats.gpu_selection
                    ? std::format("cap {} | overflow {} | feedback x{:.2f}",
                                  formatLodCount(stats.gpu_output_capacity),
                                  formatLodCount(stats.gpu_overflow),
                                  stats.gpu_pixel_scale_feedback)
                    : "CPU traversal";
            // min_pixel_scale and the per-node view counters come from the CPU
            // traversal and are frozen at the bootstrap cut in GPU mode.
            state.pixel_text = stats.gpu_selection
                                   ? std::format("limit {}", formatLodFloat(stats.pixel_scale_limit))
                                   : std::format("limit {} | min {}",
                                                 formatLodFloat(stats.pixel_scale_limit),
                                                 formatLodFloat(stats.min_pixel_scale));
            state.render_text = stats.full_quality_reference
                                    ? LOC("runtime.lod_leaf_only_reference")
                                    : LOCF("runtime.lod_scale", stats.lod_render_scale);
            state.foveation_text = stats.gpu_selection
                                       ? std::format("cone {:.0f}/{:.0f} deg | edge x{:.2f} | behind x{:.2f}",
                                                     stats.cone_inner_degrees,
                                                     stats.cone_outer_degrees,
                                                     stats.cone_foveation,
                                                     stats.behind_camera_penalty)
                                       : std::format("cone {:.0f}/{:.0f} deg | edge x{:.2f} | behind x{:.2f} | view {}/{}",
                                                     stats.cone_inner_degrees,
                                                     stats.cone_outer_degrees,
                                                     stats.cone_foveation,
                                                     stats.behind_camera_penalty,
                                                     formatLodCount(stats.outside_view_nodes),
                                                     formatLodCount(stats.behind_view_nodes));
            state.hash_text = stats.gpu_selection
                                  ? "GPU selector"
                                  : std::format("CPU {:08x}",
                                                static_cast<std::uint32_t>(
                                                    stats.selection_hash & 0xffffffffull));
            return state;
        }

        void capturePressedKeysForRebinding(InputController& input_controller,
                                            const FrameInputBuffer& input) {
            auto& bindings = input_controller.getBindings();
            if (!bindings.isCapturing())
                return;

            const int mods = input::sdlModsToAppMods(input.key_mods);
            for (const SDL_Scancode scancode : input.keys_pressed) {
                const int physical_key = input::sdlScancodeToAppKey(scancode);
                const int logical_key = input::sdlShortcutKeyToAppKey(
                    scancode, SDL_GetKeyFromScancode(scancode, SDL_KMOD_NONE, false));

                bindings.captureKey(physical_key, logical_key, mods);
                if (!bindings.isCapturing())
                    return;
            }
        }

        [[nodiscard]] bool isTransformGizmoOverOrUsing() {
            return isBoundsGizmoHovered() ||
                   isBoundsGizmoActive() ||
                   isRotationGizmoHovered() ||
                   isRotationGizmoActive() ||
                   isScaleGizmoHovered() ||
                   isScaleGizmoActive() ||
                   isTranslationGizmoHovered() ||
                   isTranslationGizmoActive();
        }

        struct VulkanGuidePanelTarget {
            SplitViewPanelId panel = SplitViewPanelId::Left;
            const Viewport* viewport = nullptr;
            glm::vec2 pos{0.0f};
            glm::vec2 size{0.0f};
            glm::ivec2 render_size{0};
            std::optional<GTRenderCamera> camera_override{};

            [[nodiscard]] bool valid() const {
                return viewport != nullptr && size.x > 0.0f && size.y > 0.0f &&
                       render_size.x > 0 && render_size.y > 0;
            }
        };

        // Orthographic zoom of a panel in its render pixels. The stored zoom counts on-screen
        // pixels per world unit, so a projection sized to the render target rescales it.
        [[nodiscard]] float panelRenderOrthoScale(const VulkanGuidePanelTarget& panel, const RenderSettings& settings) {
            return panel.viewport->rasterOrthoScale(settings.ortho_scale, panel.render_size.y, panel.size.y);
        }

        [[nodiscard]] glm::vec4 guideColor(const ThemeColor& color, const float alpha) {
            return {color.x, color.y, color.z, std::clamp(alpha, 0.0f, 1.0f)};
        }

        [[nodiscard]] glm::vec2 screenToViewportNdc(const glm::vec2& screen,
                                                    const glm::vec2& viewport_pos,
                                                    const glm::vec2& viewport_size) {
            const float x = viewport_size.x > 0.0f
                                ? (screen.x - viewport_pos.x) / viewport_size.x
                                : 0.0f;
            const float y = viewport_size.y > 0.0f
                                ? (screen.y - viewport_pos.y) / viewport_size.y
                                : 0.0f;
            return {x * 2.0f - 1.0f, y * 2.0f - 1.0f};
        }

        [[nodiscard]] bool validClipRect(
            const lfs::rendering::OverlayClipRect& clip) {
            return clip.max.x > clip.min.x && clip.max.y > clip.min.y;
        }

        std::vector<glm::vec2> clipPolygonToRect(
            std::span<const glm::vec2> input,
            const lfs::rendering::OverlayClipRect& clip) {
            if (input.empty() || !validClipRect(clip))
                return {};

            std::vector<glm::vec2> polygon(input.begin(), input.end());
            std::vector<glm::vec2> output;
            output.reserve(input.size() + 4);
            constexpr float kClipDivisionEpsilon = 1.0e-6f;

            const auto clip_edge = [&](const auto inside,
                                       const auto intersection) {
                output.clear();
                if (polygon.empty())
                    return;

                glm::vec2 previous = polygon.back();
                bool previous_inside = inside(previous);
                for (const glm::vec2 current : polygon) {
                    const bool current_inside = inside(current);
                    if (current_inside != previous_inside)
                        output.push_back(intersection(previous, current));
                    if (current_inside)
                        output.push_back(current);
                    previous = current;
                    previous_inside = current_inside;
                }
                polygon.swap(output);
            };

            clip_edge(
                [&](const glm::vec2 p) { return p.x >= clip.min.x; },
                [&](const glm::vec2 a, const glm::vec2 b) {
                    const float delta = b.x - a.x;
                    if (!std::isfinite(delta) ||
                        std::fabs(delta) <= kClipDivisionEpsilon)
                        return glm::vec2{clip.min.x, 0.5f * (a.y + b.y)};
                    const float t = (clip.min.x - a.x) / delta;
                    return glm::vec2{clip.min.x, std::lerp(a.y, b.y, t)};
                });
            clip_edge(
                [&](const glm::vec2 p) { return p.x <= clip.max.x; },
                [&](const glm::vec2 a, const glm::vec2 b) {
                    const float delta = b.x - a.x;
                    if (!std::isfinite(delta) ||
                        std::fabs(delta) <= kClipDivisionEpsilon)
                        return glm::vec2{clip.max.x, 0.5f * (a.y + b.y)};
                    const float t = (clip.max.x - a.x) / delta;
                    return glm::vec2{clip.max.x, std::lerp(a.y, b.y, t)};
                });
            clip_edge(
                [&](const glm::vec2 p) { return p.y >= clip.min.y; },
                [&](const glm::vec2 a, const glm::vec2 b) {
                    const float delta = b.y - a.y;
                    if (!std::isfinite(delta) ||
                        std::fabs(delta) <= kClipDivisionEpsilon)
                        return glm::vec2{0.5f * (a.x + b.x), clip.min.y};
                    const float t = (clip.min.y - a.y) / delta;
                    return glm::vec2{std::lerp(a.x, b.x, t), clip.min.y};
                });
            clip_edge(
                [&](const glm::vec2 p) { return p.y <= clip.max.y; },
                [&](const glm::vec2 a, const glm::vec2 b) {
                    const float delta = b.y - a.y;
                    if (!std::isfinite(delta) ||
                        std::fabs(delta) <= kClipDivisionEpsilon)
                        return glm::vec2{0.5f * (a.x + b.x), clip.max.y};
                    const float t = (clip.max.y - a.y) / delta;
                    return glm::vec2{std::lerp(a.x, b.x, t), clip.max.y};
                });
            return polygon;
        }

        void appendShapeOverlayTriangle(std::vector<VulkanViewportShapeOverlayVertex>& out,
                                        const glm::vec2& viewport_pos,
                                        const glm::vec2& viewport_size,
                                        const glm::vec2& point,
                                        const glm::vec2& p0,
                                        const glm::vec2& p1,
                                        const glm::vec4& color,
                                        const glm::vec4& shape_params,
                                        const float view_depth = 0.0f,
                                        const bool depth_test = false) {
            out.push_back({
                .position = screenToViewportNdc(point, viewport_pos, viewport_size),
                .screen_position = point,
                .p0 = p0,
                .p1 = p1,
                .color = color,
                .params = shape_params,
                .view_depth = view_depth,
                .depth_test = depth_test ? 1.0f : 0.0f,
            });
        }

        void appendShapeOverlayPolygon(
            std::vector<VulkanViewportShapeOverlayVertex>& out,
            const VulkanViewportPassParams& params,
            std::span<const glm::vec2> points,
            const glm::vec2& p0,
            const glm::vec2& p1,
            const glm::vec4& color,
            const glm::vec4& shape_params) {
            if (points.size() < 3 || color.a <= 0.0f ||
                params.viewport_size.x <= 0.0f ||
                params.viewport_size.y <= 0.0f) {
                return;
            }

            for (std::size_t i = 1; i + 1 < points.size(); ++i) {
                appendShapeOverlayTriangle(
                    out, params.viewport_pos, params.viewport_size,
                    points[0], p0, p1, color, shape_params);
                appendShapeOverlayTriangle(
                    out, params.viewport_pos, params.viewport_size,
                    points[i], p0, p1, color, shape_params);
                appendShapeOverlayTriangle(
                    out, params.viewport_pos, params.viewport_size,
                    points[i + 1], p0, p1, color, shape_params);
            }
        }

        void appendShapeOverlayQuad(std::vector<VulkanViewportShapeOverlayVertex>& out,
                                    const glm::vec2& viewport_pos,
                                    const glm::vec2& viewport_size,
                                    const glm::vec2& a,
                                    const glm::vec2& b,
                                    const glm::vec2& c,
                                    const glm::vec2& d,
                                    const glm::vec2& p0,
                                    const glm::vec2& p1,
                                    const glm::vec4& color,
                                    const glm::vec4& shape_params,
                                    const float depth_a = 0.0f,
                                    const float depth_b = 0.0f,
                                    const float depth_c = 0.0f,
                                    const float depth_d = 0.0f,
                                    const bool depth_test = false) {
            if (color.a <= 0.0f || viewport_size.x <= 0.0f || viewport_size.y <= 0.0f) {
                return;
            }
            appendShapeOverlayTriangle(out, viewport_pos, viewport_size, a, p0, p1, color, shape_params, depth_a, depth_test);
            appendShapeOverlayTriangle(out, viewport_pos, viewport_size, b, p0, p1, color, shape_params, depth_b, depth_test);
            appendShapeOverlayTriangle(out, viewport_pos, viewport_size, c, p0, p1, color, shape_params, depth_c, depth_test);
            appendShapeOverlayTriangle(out, viewport_pos, viewport_size, a, p0, p1, color, shape_params, depth_a, depth_test);
            appendShapeOverlayTriangle(out, viewport_pos, viewport_size, c, p0, p1, color, shape_params, depth_c, depth_test);
            appendShapeOverlayTriangle(out, viewport_pos, viewport_size, d, p0, p1, color, shape_params, depth_d, depth_test);
        }

        void appendShapeOverlayLine(std::vector<VulkanViewportShapeOverlayVertex>& out,
                                    const VulkanViewportPassParams& params,
                                    const glm::vec2& p0,
                                    const glm::vec2& p1,
                                    const glm::vec4& color,
                                    const float thickness,
                                    const float view_depth_p0 = 0.0f,
                                    const float view_depth_p1 = 0.0f,
                                    const std::optional<lfs::rendering::OverlayClipRect>& clip = std::nullopt,
                                    const bool depth_test = false) {
            if (color.a <= 0.0f) {
                return;
            }
            const glm::vec2 delta = p1 - p0;
            const float len = glm::length(delta);
            if (!std::isfinite(len) || len <= 1e-4f) {
                return;
            }
            const glm::vec2 dir = delta / len;
            const glm::vec2 normal(-dir.y, dir.x);
            const float extent = std::max(thickness, 1.0f) * 0.5f + 2.0f;
            const glm::vec4 shape_params{0.0f, std::max(thickness, 1.0f), 0.0f, 1.0f};
            const std::array<glm::vec2, 4> corners{
                p0 - dir * extent + normal * extent,
                p1 + dir * extent + normal * extent,
                p1 + dir * extent - normal * extent,
                p0 - dir * extent - normal * extent,
            };
            // Most ribbon and frustum lines are entirely inside the panel.
            // Only edge crossings need polygon allocation and clipping.
            if (!clip || (validClipRect(*clip) && std::ranges::all_of(corners, [&](const glm::vec2& p) {
                              return p.x >= clip->min.x && p.x <= clip->max.x &&
                                     p.y >= clip->min.y && p.y <= clip->max.y;
                          }))) {
                appendShapeOverlayQuad(out,
                                       params.viewport_pos,
                                       params.viewport_size,
                                       corners[0],
                                       corners[1],
                                       corners[2],
                                       corners[3],
                                       p0,
                                       p1,
                                       color,
                                       shape_params,
                                       view_depth_p0,
                                       view_depth_p1,
                                       view_depth_p1,
                                       view_depth_p0,
                                       depth_test);
                return;
            }

            const auto clipped = clipPolygonToRect(corners, *clip);
            const auto depth_at = [&](const glm::vec2& point) {
                const float t = std::clamp(glm::dot(point - p0, dir) / len, 0.0f, 1.0f);
                return std::lerp(view_depth_p0, view_depth_p1, t);
            };
            for (size_t i = 1; i + 1 < clipped.size(); ++i) {
                for (const glm::vec2& point : {clipped[0], clipped[i], clipped[i + 1]}) {
                    appendShapeOverlayTriangle(out, params.viewport_pos, params.viewport_size,
                                               point, p0, p1, color, shape_params, depth_at(point), depth_test);
                }
            }
        }

        void appendShapeOverlayCircle(std::vector<VulkanViewportShapeOverlayVertex>& out,
                                      const VulkanViewportPassParams& params,
                                      const glm::vec2& center,
                                      const float radius,
                                      const glm::vec4& color) {
            if (radius <= 0.0f || color.a <= 0.0f) {
                return;
            }
            const float extent = radius + 2.0f;
            appendShapeOverlayQuad(out,
                                   params.viewport_pos,
                                   params.viewport_size,
                                   center + glm::vec2(-extent, -extent),
                                   center + glm::vec2(extent, -extent),
                                   center + glm::vec2(extent, extent),
                                   center + glm::vec2(-extent, extent),
                                   center,
                                   center,
                                   color,
                                   {1.0f, 0.0f, radius, 1.0f});
        }

        void appendShapeOverlayCircleOutline(std::vector<VulkanViewportShapeOverlayVertex>& out,
                                             const VulkanViewportPassParams& params,
                                             const glm::vec2& center,
                                             const float radius,
                                             const glm::vec4& color,
                                             const float thickness) {
            if (radius <= 0.0f || color.a <= 0.0f) {
                return;
            }
            const float extent = radius + std::max(thickness, 1.0f) * 0.5f + 2.0f;
            appendShapeOverlayQuad(out,
                                   params.viewport_pos,
                                   params.viewport_size,
                                   center + glm::vec2(-extent, -extent),
                                   center + glm::vec2(extent, -extent),
                                   center + glm::vec2(extent, extent),
                                   center + glm::vec2(-extent, extent),
                                   center,
                                   center,
                                   color,
                                   {2.0f, std::max(thickness, 1.0f), radius, 1.0f});
        }

        void appendScreenOverlayShapeQuad(
            std::vector<VulkanViewportShapeOverlayVertex>& out,
            const VulkanViewportPassParams& params,
            const std::array<glm::vec2, 4>& points,
            const glm::vec2& p0,
            const glm::vec2& p1,
            const glm::vec4& color,
            const glm::vec4& shape_params,
            const std::optional<lfs::rendering::OverlayClipRect>& clip) {
            if (!clip) {
                appendShapeOverlayQuad(
                    out, params.viewport_pos, params.viewport_size,
                    points[0], points[1], points[2], points[3],
                    p0, p1, color, shape_params);
                return;
            }

            const auto clipped = clipPolygonToRect(points, *clip);
            appendShapeOverlayPolygon(
                out, params, clipped, p0, p1, color, shape_params);
        }

        void appendScreenOverlayLine(
            std::vector<VulkanViewportShapeOverlayVertex>& out,
            const VulkanViewportPassParams& params,
            const lfs::rendering::OverlayCommand& command) {
            const glm::vec2 delta = command.p1 - command.p0;
            const float length = glm::length(delta);
            if (!std::isfinite(length) || length <= 1e-4f ||
                command.color_premul.a <= 0.0f) {
                return;
            }

            const glm::vec2 direction = delta / length;
            const glm::vec2 normal{-direction.y, direction.x};
            const float thickness = std::max(command.thickness, 1.0f);
            const float extent = thickness * 0.5f + 2.0f;
            const std::array<glm::vec2, 4> points = {
                command.p0 - direction * extent + normal * extent,
                command.p1 + direction * extent + normal * extent,
                command.p1 + direction * extent - normal * extent,
                command.p0 - direction * extent - normal * extent,
            };
            appendScreenOverlayShapeQuad(
                out, params, points, command.p0, command.p1,
                command.color_premul, {0.0f, thickness, 0.0f, 1.0f},
                command.clip);
        }

        void appendScreenOverlayCircle(
            std::vector<VulkanViewportShapeOverlayVertex>& out,
            const VulkanViewportPassParams& params,
            const lfs::rendering::OverlayCommand& command,
            const bool outline) {
            if (command.radius <= 0.0f ||
                command.color_premul.a <= 0.0f) {
                return;
            }

            const float thickness = std::max(command.thickness, 1.0f);
            const float extent =
                command.radius + (outline ? thickness * 0.5f : 0.0f) + 2.0f;
            const std::array<glm::vec2, 4> points = {
                command.p0 + glm::vec2{-extent, -extent},
                command.p0 + glm::vec2{extent, -extent},
                command.p0 + glm::vec2{extent, extent},
                command.p0 + glm::vec2{-extent, extent},
            };
            appendScreenOverlayShapeQuad(
                out, params, points, command.p0, command.p0,
                command.color_premul,
                {outline ? 2.0f : 1.0f,
                 outline ? thickness : 0.0f,
                 command.radius, 1.0f},
                command.clip);
        }

        void appendScreenOverlayFilledTriangle(
            std::vector<VulkanViewportShapeOverlayVertex>& out,
            const VulkanViewportPassParams& params,
            const lfs::rendering::OverlayCommand& command) {
            const std::array<glm::vec2, 3> triangle = {
                command.p0, command.p1, command.p2};
            if (command.clip) {
                const auto clipped =
                    clipPolygonToRect(triangle, *command.clip);
                appendShapeOverlayPolygon(
                    out, params, clipped, {}, {}, command.color_premul,
                    {3.0f, 1.0f, 0.0f, 1.0f});
                return;
            }
            appendShapeOverlayPolygon(
                out, params, triangle, {}, {}, command.color_premul,
                {3.0f, 1.0f, 0.0f, 1.0f});
        }

        void appendScreenOverlayTriangle(std::vector<VulkanViewportOverlayVertex>& out,
                                         const VulkanViewportPassParams& params,
                                         const glm::vec2& p0,
                                         const glm::vec2& p1,
                                         const glm::vec2& p2,
                                         const glm::vec4& color) {
            if (color.a <= 0.0f || params.viewport_size.x <= 0.0f || params.viewport_size.y <= 0.0f) {
                return;
            }
            out.push_back({.position = screenToViewportNdc(p0, params.viewport_pos, params.viewport_size),
                           .color = color});
            out.push_back({.position = screenToViewportNdc(p1, params.viewport_pos, params.viewport_size),
                           .color = color});
            out.push_back({.position = screenToViewportNdc(p2, params.viewport_pos, params.viewport_size),
                           .color = color});
        }

        void appendViewportDimOverlay(VulkanViewportPassParams& params) {
            if (params.viewport_size.x <= 0.0f || params.viewport_size.y <= 0.0f) {
                return;
            }

            constexpr std::uint32_t kDimOverlayVertexCount = 6;
            const glm::vec2 a = params.viewport_pos;
            const glm::vec2 b = params.viewport_pos + glm::vec2(params.viewport_size.x, 0.0f);
            const glm::vec2 c = params.viewport_pos + params.viewport_size;
            const glm::vec2 d = params.viewport_pos + glm::vec2(0.0f, params.viewport_size.y);
            const glm::vec4 dim_color{0.08f, 0.09f, 0.11f, 0.62f};
            appendScreenOverlayTriangle(params.overlay_triangles, params, a, b, c, dim_color);
            appendScreenOverlayTriangle(params.overlay_triangles, params, a, c, d, dim_color);
            params.post_ui_overlay_vertex_count += kDimOverlayVertexCount;
        }

        void appendLineRendererCommandOverlays(VulkanViewportPassParams& params) {
            const auto commands = consumeLineRendererCommands();
            for (const auto& command : commands) {
                // Draw-list clip rects keep gizmos inside their (split) viewport panel.
                std::optional<lfs::rendering::OverlayClipRect> clip;
                if (command.clip_rect) {
                    const auto& rect = *command.clip_rect;
                    clip = lfs::rendering::OverlayClipRect{
                        .min = {static_cast<float>(rect.x), static_cast<float>(rect.y)},
                        .max = {static_cast<float>(rect.x + rect.width), static_cast<float>(rect.y + rect.height)},
                    };
                }
                switch (command.type) {
                case LineRendererCommandType::Line:
                    appendShapeOverlayLine(params.ui_shape_overlay_triangles,
                                           params,
                                           command.p0,
                                           command.p1,
                                           command.color,
                                           command.thickness,
                                           0.0f,
                                           0.0f,
                                           clip);
                    break;
                case LineRendererCommandType::Triangle:
                    if (!clip) {
                        appendScreenOverlayTriangle(params.overlay_triangles,
                                                    params,
                                                    command.p0,
                                                    command.p1,
                                                    command.p2,
                                                    command.color);
                    } else {
                        const std::array<glm::vec2, 3> triangle{command.p0, command.p1, command.p2};
                        const auto clipped = clipPolygonToRect(triangle, *clip);
                        for (size_t i = 1; i + 1 < clipped.size(); ++i) {
                            appendScreenOverlayTriangle(params.overlay_triangles, params,
                                                        clipped[0], clipped[i], clipped[i + 1], command.color);
                        }
                    }
                    break;
                case LineRendererCommandType::Circle:
                    if (!clip) {
                        appendShapeOverlayCircle(params.ui_shape_overlay_triangles,
                                                 params,
                                                 command.p0,
                                                 command.thickness,
                                                 command.color);
                    } else if (command.thickness > 0.0f) {
                        const float extent = command.thickness + 2.0f;
                        appendScreenOverlayShapeQuad(
                            params.ui_shape_overlay_triangles, params,
                            {command.p0 + glm::vec2(-extent, -extent), command.p0 + glm::vec2(extent, -extent),
                             command.p0 + glm::vec2(extent, extent), command.p0 + glm::vec2(-extent, extent)},
                            command.p0, command.p0, command.color, {1.0f, 0.0f, command.thickness, 1.0f}, clip);
                    }
                    break;
                case LineRendererCommandType::CircleOutline:
                    if (!clip) {
                        appendShapeOverlayCircleOutline(params.ui_shape_overlay_triangles,
                                                        params,
                                                        command.p0,
                                                        command.radius,
                                                        command.color,
                                                        command.thickness);
                    } else if (command.radius > 0.0f) {
                        const float width = std::max(command.thickness, 1.0f);
                        const float extent = command.radius + width * 0.5f + 2.0f;
                        appendScreenOverlayShapeQuad(
                            params.ui_shape_overlay_triangles, params,
                            {command.p0 + glm::vec2(-extent, -extent), command.p0 + glm::vec2(extent, -extent),
                             command.p0 + glm::vec2(extent, extent), command.p0 + glm::vec2(-extent, extent)},
                            command.p0, command.p0, command.color, {2.0f, width, command.radius, 1.0f}, clip);
                    }
                    break;
                }
            }
        }

        void appendTexturedOverlayQuad(const VulkanViewportPassParams& params,
                                       std::vector<VulkanViewportTexturedOverlay>& out,
                                       std::uintptr_t texture_id,
                                       const std::array<glm::vec2, 4>& screen_points,
                                       const glm::vec2& uv_min,
                                       const glm::vec2& uv_max,
                                       const glm::vec4& tint_opacity,
                                       const glm::vec4& effects,
                                       const std::array<float, 4>& view_depths = {0.0f, 0.0f, 0.0f, 0.0f},
                                       bool depth_test = false);

        void appendScreenOverlayTexturedRect(
            const VulkanViewportPassParams& params,
            std::vector<VulkanViewportTexturedOverlay>& out,
            const std::uintptr_t texture_id,
            const glm::vec2& min_point,
            const glm::vec2& max_point,
            const glm::vec2& uv_min,
            const glm::vec2& uv_max,
            const glm::vec4& tint_opacity,
            const std::optional<lfs::rendering::OverlayClipRect>& clip) {
            glm::vec2 clipped_min = min_point;
            glm::vec2 clipped_max = max_point;
            if (clip) {
                if (!validClipRect(*clip))
                    return;
                clipped_min = glm::max(clipped_min, clip->min);
                clipped_max = glm::min(clipped_max, clip->max);
            }
            if (clipped_max.x <= clipped_min.x ||
                clipped_max.y <= clipped_min.y) {
                return;
            }

            const glm::vec2 size = max_point - min_point;
            if (size.x <= 0.0f || size.y <= 0.0f)
                return;
            const glm::vec2 t0 = (clipped_min - min_point) / size;
            const glm::vec2 t1 = (clipped_max - min_point) / size;
            const glm::vec2 clipped_uv_min = glm::mix(uv_min, uv_max, t0);
            const glm::vec2 clipped_uv_max = glm::mix(uv_min, uv_max, t1);
            const std::array<glm::vec2, 4> points = {
                glm::vec2{clipped_min.x, clipped_min.y},
                glm::vec2{clipped_max.x, clipped_min.y},
                glm::vec2{clipped_max.x, clipped_max.y},
                glm::vec2{clipped_min.x, clipped_max.y},
            };
            appendTexturedOverlayQuad(
                params, out, texture_id, points,
                clipped_uv_min, clipped_uv_max, tint_opacity,
                {1.0f, 0.0f, 0.0f, 0.0f});
        }

        OverlayFontAtlas g_overlay_atlas;
        VulkanUiTexture g_overlay_atlas_texture;

        glm::vec2 measureOverlayText(const std::string_view text, const float size_px) {
            return g_overlay_atlas.measure(text, size_px);
        }

        // Bakes and uploads whatever this frame's text needs before any quad refers to the
        // atlas. Returns 0 when text cannot be drawn.
        [[nodiscard]] std::uintptr_t syncOverlayAtlas(const std::span<const lfs::rendering::OverlayCommand> commands) {
            std::vector<std::string_view> texts;
            for (const auto& command : commands) {
                if (command.type == lfs::rendering::OverlayCommandType::Text)
                    texts.push_back(command.text);
            }
            if (texts.empty() || !g_overlay_atlas.valid())
                return 0;
            g_overlay_atlas.prepare(texts);

            const auto uploads = g_overlay_atlas.takeUploads();
            const int side = g_overlay_atlas.textureSize();
            bool uploaded = true;
            if (uploads.clear_texture) {
                const std::vector<std::uint8_t> blank(static_cast<std::size_t>(side) * side * 4u, 0);
                uploaded = g_overlay_atlas_texture.upload(blank.data(), side, side, 4);
            }
            if (uploaded && !uploads.glyphs.empty()) {
                std::vector<VulkanUiTexture::Region> regions;
                regions.reserve(uploads.glyphs.size());
                for (const auto& glyph : uploads.glyphs) {
                    regions.push_back({.pixels = glyph.rgba.data(),
                                       .texture_width = side,
                                       .texture_height = side,
                                       .x = glyph.pos_px.x,
                                       .y = glyph.pos_px.y,
                                       .width = glyph.size_px.x,
                                       .height = glyph.size_px.y,
                                       .channels = 4});
                }
                uploaded = g_overlay_atlas_texture.uploadRegions(regions);
            }
            if (!uploaded) {
                LOG_WARN("Overlay font atlas: Vulkan upload failed");
                g_overlay_atlas.restart();
                return 0;
            }
            return g_overlay_atlas_texture.textureId();
        }

        void appendTextOverlay(const VulkanViewportPassParams& params,
                               std::vector<VulkanViewportTexturedOverlay>& out,
                               const lfs::rendering::OverlayCommand& cmd,
                               const std::uintptr_t texture_id) {
            if (texture_id == 0 || cmd.text.empty() || cmd.font_size <= 0.0f ||
                cmd.color_premul.a <= 0.0f) {
                return;
            }
            const float scale = cmd.font_size / g_overlay_atlas.pixelSize();
            const float side = static_cast<float>(g_overlay_atlas.textureSize());
            const float baseline_y = cmd.p0.y + cmd.font_size; // top_left → baseline
            float pen_x = cmd.p0.x;

            g_overlay_atlas.forEachGlyph(cmd.text, [&](const OverlayFontAtlas::Glyph& g) {
                if (!g.unplaced && g.size_px.x > 0 && g.size_px.y > 0) {
                    const glm::vec2 size(g.size_px);
                    const glm::vec2 pos(g.pos_px);
                    const glm::vec2 top_left(pen_x + g.bearing_px.x * scale,
                                             baseline_y - g.bearing_px.y * scale);
                    appendScreenOverlayTexturedRect(
                        params, out, texture_id, top_left, top_left + size * scale,
                        pos / side, (pos + size) / side, cmd.color_premul, cmd.clip);
                }
                pen_x += g.advance_px * scale;
            });
        }

        void appendScreenOverlayCommandOverlays(VulkanViewportPassParams& params,
                                                lfs::rendering::ScreenOverlayRenderer* overlay) {
            if (!overlay) {
                return;
            }
            params.surface_hover = overlay->consumeSurfaceHover();
            const auto commands = overlay->consumeCommands();
            const std::uintptr_t text_atlas_id = syncOverlayAtlas(commands);
            for (const auto& command : commands) {
                switch (command.type) {
                case lfs::rendering::OverlayCommandType::Line:
                    appendScreenOverlayLine(
                        params.ui_shape_overlay_triangles, params, command);
                    break;
                case lfs::rendering::OverlayCommandType::Triangle:
                    appendScreenOverlayFilledTriangle(
                        params.ui_shape_overlay_triangles, params, command);
                    break;
                case lfs::rendering::OverlayCommandType::CircleFilled:
                    appendScreenOverlayCircle(
                        params.ui_shape_overlay_triangles, params, command, false);
                    break;
                case lfs::rendering::OverlayCommandType::CircleOutline:
                    appendScreenOverlayCircle(
                        params.ui_shape_overlay_triangles, params, command, true);
                    break;
                case lfs::rendering::OverlayCommandType::Text:
                    appendTextOverlay(params, params.ui_textured_overlays, command, text_atlas_id);
                    break;
                case lfs::rendering::OverlayCommandType::Image:
                    appendScreenOverlayTexturedRect(
                        params, params.ui_textured_overlays,
                        command.texture_id, command.p0, command.p1,
                        command.uv0, command.uv1,
                        command.color_premul, command.clip);
                    break;
                }
            }
        }

        void addResolvedVulkanPanel(std::vector<VulkanGuidePanelTarget>& panels,
                                    const std::optional<RenderingManager::ViewerPanelInfo>& info_opt) {
            if (!info_opt || !info_opt->valid()) {
                return;
            }
            const auto& info = *info_opt;
            panels.push_back({
                .panel = info.panel,
                .viewport = info.viewport,
                .pos = {info.x, info.y},
                .size = {info.width, info.height},
                .render_size = {info.render_width, info.render_height},
            });
        }

        [[nodiscard]] std::vector<VulkanGuidePanelTarget> collectVulkanGuidePanels(
            const VisualizerImpl& viewer,
            const ViewportLayout& viewport_layout,
            const RenderingManager& rendering_manager) {
            std::vector<VulkanGuidePanelTarget> panels;
            panels.reserve(2);

            const auto& viewport = viewer.getViewport();
            if (rendering_manager.isIndependentSplitViewActive()) {
                addResolvedVulkanPanel(panels, rendering_manager.resolveViewerPanel(
                                                   viewport, viewport_layout.pos, viewport_layout.size,
                                                   std::nullopt, SplitViewPanelId::Left));
                addResolvedVulkanPanel(panels, rendering_manager.resolveViewerPanel(
                                                   viewport, viewport_layout.pos, viewport_layout.size,
                                                   std::nullopt, SplitViewPanelId::Right));
            }

            if (!panels.empty()) {
                return panels;
            }

            const glm::ivec2 render_size(
                std::max(static_cast<int>(std::round(viewport_layout.size.x)), 1),
                std::max(static_cast<int>(std::round(viewport_layout.size.y)), 1));
            panels.push_back({
                .panel = SplitViewPanelId::Left,
                .viewport = &viewport,
                .pos = viewport_layout.pos,
                .size = viewport_layout.size,
                .render_size = render_size,
            });
            return panels;
        }

        [[nodiscard]] glm::vec2 renderToPanelScreen(const VulkanGuidePanelTarget& panel,
                                                    const glm::vec2& projected) {
            const float sx = panel.size.x / static_cast<float>(std::max(panel.render_size.x, 1));
            const float sy = panel.size.y / static_cast<float>(std::max(panel.render_size.y, 1));
            return glm::vec2(panel.pos.x + projected.x * sx, panel.pos.y + projected.y * sy);
        }

        struct ProjectedSegment {
            glm::vec2 a{0.0f};
            glm::vec2 b{0.0f};
            float depth_a = 0.0f;
            float depth_b = 0.0f;
            // Set when the segment crosses the panorama seam: b lies past the panel edge, and a
            // copy moved by this much draws the rest at the other edge.
            float seam_shift = 0.0f;
        };

        [[nodiscard]] std::optional<ProjectedSegment> projectSegmentToScreenClipped(
            const VulkanGuidePanelTarget& panel,
            const RenderSettings& settings,
            const glm::vec3& world_a,
            const glm::vec3& world_b,
            const float near_plane = 1e-4f) {
            const float ortho_scale = panelRenderOrthoScale(panel, settings);
            const auto& camera = panel.camera_override;
            const bool orthographic = !camera && settings.orthographic;
            const glm::mat3 rotation = camera ? camera->rotation : panel.viewport->getRotationMatrix();
            const glm::vec3 translation = camera ? camera->translation : panel.viewport->getTranslation();
            if (camera ? camera->equirectangular : settings.equirectangular) {
                struct EquirectProjected {
                    glm::vec2 screen;
                    float depth;
                };
                const auto project_equirect = [&](const glm::vec3& world) -> std::optional<EquirectProjected> {
                    const glm::vec3 view = glm::transpose(rotation) * (world - translation);
                    const float len = glm::length(view);
                    if (!std::isfinite(len) || len <= 1e-6f) {
                        return std::nullopt;
                    }
                    const glm::vec3 dir = view / len;
                    const auto uv = lfs::rendering::envmath::equirectUvForDirection(
                        {dir.x, dir.y, dir.z});
                    const float ndc_x = uv.u * 2.0f - 1.0f;
                    const float ndc_y = uv.v * 2.0f - 1.0f;
                    if (!std::isfinite(ndc_x) || !std::isfinite(ndc_y)) {
                        return std::nullopt;
                    }
                    return EquirectProjected{
                        .screen = panel.pos + glm::vec2((ndc_x * 0.5f + 0.5f) * panel.size.x,
                                                        (ndc_y * 0.5f + 0.5f) * panel.size.y),
                        .depth = len,
                    };
                };

                const auto pa = project_equirect(world_a);
                const auto pb = project_equirect(world_b);
                if (!pa || !pb) {
                    return std::nullopt;
                }
                ProjectedSegment segment{.a = pa->screen, .b = pb->screen, .depth_a = pa->depth, .depth_b = pb->depth};
                // A straight line spans less than half a turn, so a wider gap goes over the seam.
                if (const float dx = segment.b.x - segment.a.x; std::abs(dx) > 0.5f * panel.size.x) {
                    segment.seam_shift = std::copysign(panel.size.x, dx);
                    segment.b.x -= segment.seam_shift;
                }
                return segment;
            }

            const glm::vec3 view_a = glm::transpose(rotation) * (world_a - translation);
            const glm::vec3 view_b = glm::transpose(rotation) * (world_b - translation);

            const auto [focal_x, focal_y] = lfs::rendering::computePixelFocalLengths(
                panel.render_size, settings.focal_length_mm);
            const auto [fx, fy, cx, cy] = camera && camera->intrinsics
                                              ? *camera->intrinsics
                                              : lfs::rendering::CameraIntrinsics{focal_x, focal_y,
                                                                                 panel.render_size.x * 0.5f,
                                                                                 panel.render_size.y * 0.5f};
            if (orthographic && (!std::isfinite(ortho_scale) || ortho_scale <= 0.0f)) {
                return std::nullopt;
            }

            const std::array<GuideClipPlane, 5> clip_planes =
                orthographic
                    ? std::array<GuideClipPlane, 5>{{
                          {{0.0f, 0.0f, -1.0f}, -near_plane},
                          {{ortho_scale, 0.0f, 0.0f}, cx},
                          {{-ortho_scale, 0.0f, 0.0f}, cx},
                          {{0.0f, -ortho_scale, 0.0f}, cy},
                          {{0.0f, ortho_scale, 0.0f}, cy},
                      }}
                    : std::array<GuideClipPlane, 5>{{
                          {{0.0f, 0.0f, -1.0f}, -near_plane},
                          {{fx, 0.0f, -cx}, 0.0f},
                          {{-fx, 0.0f, cx - panel.render_size.x}, 0.0f},
                          {{0.0f, -fy, -cy}, 0.0f},
                          {{0.0f, fy, cy - panel.render_size.y}, 0.0f},
                      }};

            // A parallel projection has no eye to clip against: geometry at and behind the
            // camera position is drawn, and its guides with it. Only the screen edges bound it.
            const auto clipped = clipGuideSegment(
                view_a, view_b, std::span<const GuideClipPlane>(clip_planes).subspan(orthographic ? 1 : 0));
            if (!clipped) {
                return std::nullopt;
            }
            const auto& [clipped_a, clipped_b] = *clipped;

            const auto project_view = [&](const glm::vec3& view) -> std::optional<glm::vec2> {
                if (orthographic) {
                    return glm::vec2(cx + view.x * ortho_scale,
                                     cy - view.y * ortho_scale);
                }
                const float depth = -view.z;
                if (depth <= 0.0f) {
                    return std::nullopt;
                }
                return glm::vec2(cx + view.x * fx / depth,
                                 cy - view.y * fy / depth);
            };

            const auto pa = project_view(clipped_a);
            const auto pb = project_view(clipped_b);
            if (!pa || !pb) {
                return std::nullopt;
            }
            return ProjectedSegment{
                .a = renderToPanelScreen(panel, *pa),
                .b = renderToPanelScreen(panel, *pb),
                .depth_a = -clipped_a.z,
                .depth_b = -clipped_b.z,
            };
        }

        [[nodiscard]] bool projectedQuadVisible(const std::array<glm::vec2, 4>& points,
                                                const VulkanGuidePanelTarget& panel) {
            glm::vec2 min_point(std::numeric_limits<float>::max());
            glm::vec2 max_point(-std::numeric_limits<float>::max());
            float area_twice = 0.0f;
            for (size_t i = 0; i < points.size(); ++i) {
                const glm::vec2& p = points[i];
                if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
                    return false;
                }
                min_point = glm::min(min_point, p);
                max_point = glm::max(max_point, p);
                const glm::vec2& q = points[(i + 1) % points.size()];
                area_twice += p.x * q.y - q.x * p.y;
            }

            const glm::vec2 panel_min = panel.pos;
            const glm::vec2 panel_max = panel.pos + panel.size;
            if (max_point.x < panel_min.x || max_point.y < panel_min.y ||
                min_point.x > panel_max.x || min_point.y > panel_max.y) {
                return false;
            }

            const glm::vec2 extent = max_point - min_point;
            const float panel_limit = std::max(panel.size.x, panel.size.y) * 8.0f;
            return std::abs(area_twice) >= 2.0f &&
                   extent.x <= panel_limit &&
                   extent.y <= panel_limit;
        }

        void appendTexturedOverlayQuad(const VulkanViewportPassParams& params,
                                       std::vector<VulkanViewportTexturedOverlay>& out,
                                       const std::uintptr_t texture_id,
                                       const std::array<glm::vec2, 4>& screen_points,
                                       const glm::vec2& uv_min,
                                       const glm::vec2& uv_max,
                                       const glm::vec4& tint_opacity,
                                       const glm::vec4& effects,
                                       const std::array<float, 4>& view_depths,
                                       const bool depth_test) {
            if (texture_id == 0 || tint_opacity.a <= 0.0f ||
                params.viewport_size.x <= 0.0f || params.viewport_size.y <= 0.0f) {
                return;
            }

            const auto ndc = [&](const glm::vec2& screen) {
                return screenToViewportNdc(screen, params.viewport_pos, params.viewport_size);
            };
            const float depth_test_flag = depth_test ? 1.0f : 0.0f;

            VulkanViewportTexturedOverlay overlay{};
            overlay.texture_id = texture_id;
            overlay.tint_opacity = tint_opacity;
            overlay.effects = effects;
            overlay.vertices = {{
                {.position = ndc(screen_points[0]), .uv = {uv_min.x, uv_min.y}, .view_depth = view_depths[0], .depth_test = depth_test_flag},
                {.position = ndc(screen_points[1]), .uv = {uv_max.x, uv_min.y}, .view_depth = view_depths[1], .depth_test = depth_test_flag},
                {.position = ndc(screen_points[2]), .uv = {uv_max.x, uv_max.y}, .view_depth = view_depths[2], .depth_test = depth_test_flag},
                {.position = ndc(screen_points[0]), .uv = {uv_min.x, uv_min.y}, .view_depth = view_depths[0], .depth_test = depth_test_flag},
                {.position = ndc(screen_points[2]), .uv = {uv_max.x, uv_max.y}, .view_depth = view_depths[2], .depth_test = depth_test_flag},
                {.position = ndc(screen_points[3]), .uv = {uv_min.x, uv_max.y}, .view_depth = view_depths[3], .depth_test = depth_test_flag},
            }};
            out.push_back(overlay);
        }

        constexpr std::array<glm::vec3, 3> kViewportGizmoAxisColors = {
            glm::vec3{0.89f, 0.15f, 0.21f},
            glm::vec3{0.54f, 0.86f, 0.20f},
            glm::vec3{0.17f, 0.48f, 0.87f}};
        constexpr float kViewportGizmoHoverBrightness = 1.3f;
        constexpr float kViewportGizmoRingInnerRadius = 0.55f;

        [[nodiscard]] glm::vec4 viewportGizmoAxisColor(const int axis,
                                                       const float alpha,
                                                       const float brightness = 1.0f) {
            const glm::vec3 c = glm::clamp(kViewportGizmoAxisColors[static_cast<size_t>(axis)] * brightness,
                                           glm::vec3(0.0f), glm::vec3(1.0f));
            return {c.r, c.g, c.b, std::clamp(alpha, 0.0f, 1.0f)};
        }

        void appendViewportGizmoLabel(std::vector<VulkanViewportShapeOverlayVertex>& out,
                                      const VulkanViewportPassParams& params,
                                      const glm::vec2& center,
                                      const int axis,
                                      const float radius,
                                      const float ui_scale) {
            const glm::vec4 white(1.0f, 1.0f, 1.0f, 0.96f);
            const float s = std::max(radius * 0.42f, 3.0f * ui_scale);
            const float thickness = std::max(radius * 0.16f, 1.25f * ui_scale);
            if (axis == 0) {
                appendShapeOverlayLine(out, params, center + glm::vec2(-s, -s), center + glm::vec2(s, s),
                                       white, thickness);
                appendShapeOverlayLine(out, params, center + glm::vec2(-s, s), center + glm::vec2(s, -s),
                                       white, thickness);
            } else if (axis == 1) {
                appendShapeOverlayLine(out, params, center + glm::vec2(-s, -s), center, white, thickness);
                appendShapeOverlayLine(out, params, center + glm::vec2(s, -s), center, white, thickness);
                appendShapeOverlayLine(out, params, center, center + glm::vec2(0.0f, s), white, thickness);
            } else {
                appendShapeOverlayLine(out, params, center + glm::vec2(-s, -s), center + glm::vec2(s, -s),
                                       white, thickness);
                appendShapeOverlayLine(out, params, center + glm::vec2(s, -s), center + glm::vec2(-s, s),
                                       white, thickness);
                appendShapeOverlayLine(out, params, center + glm::vec2(-s, s), center + glm::vec2(s, s),
                                       white, thickness);
            }
        }

        void appendViewportGizmoLayout(std::vector<VulkanViewportShapeOverlayVertex>& out,
                                       const VulkanViewportPassParams& params,
                                       const ViewportGizmoLayout& layout,
                                       const int hovered_axis) {
            const auto& t = theme();
            const float ui_scale = std::max(layout.size / VIEWPORT_AXIS_WIDGET_SIZE, 0.01f);

            std::vector<const ViewportGizmoMarker*> draw_order;
            draw_order.reserve(layout.markers.size());
            for (const auto& marker : layout.markers) {
                if (marker.visible) {
                    draw_order.push_back(&marker);
                }
            }
            std::sort(draw_order.begin(), draw_order.end(),
                      [](const auto* a, const auto* b) {
                          return a->depth > b->depth;
                      });

            for (const auto& marker : layout.markers) {
                if (!marker.visible || marker.negative()) {
                    continue;
                }
                appendShapeOverlayLine(out, params, layout.center, marker.screen_pos,
                                       viewportGizmoAxisColor(marker.axis(), 0.72f), 3.0f * ui_scale);
            }

            for (const auto* const marker_ptr : draw_order) {
                const auto& marker = *marker_ptr;
                const bool hovered = hovered_axis == marker.encoded_axis;
                const float radius = marker.radius * (hovered ? VIEWPORT_AXIS_MARKER_HOVER_SCALE : 1.0f);
                const float brightness = hovered ? kViewportGizmoHoverBrightness : 1.0f;
                const glm::vec4 color = viewportGizmoAxisColor(marker.axis(),
                                                               marker.negative() ? 0.88f : 1.0f,
                                                               brightness);
                if (marker.negative()) {
                    const float ring_center_radius =
                        radius * (1.0f + kViewportGizmoRingInnerRadius) * 0.5f;
                    const float ring_thickness =
                        radius * (1.0f - kViewportGizmoRingInnerRadius);
                    appendShapeOverlayCircleOutline(out, params, marker.screen_pos, ring_center_radius,
                                                    color, ring_thickness);
                } else {
                    appendShapeOverlayCircle(out, params, marker.screen_pos, radius, color);
                    appendShapeOverlayCircleOutline(out, params, marker.screen_pos, radius,
                                                    guideColor(t.palette.background, 0.55f), 1.0f * ui_scale);
                    appendViewportGizmoLabel(out, params, marker.screen_pos, marker.axis(), radius, ui_scale);
                }
            }
        }

        void appendVulkanViewportGizmoOverlay(VulkanViewportPassParams& params,
                                              VisualizerImpl& viewer,
                                              const ViewportLayout& viewport_layout,
                                              RenderingManager& rendering_manager,
                                              const float ui_scale,
                                              const std::optional<GizmoManager::ViewportGizmoPress>& press) {
            if (params.viewport_size.x <= 0.0f || params.viewport_size.y <= 0.0f) {
                return;
            }

            const auto panels = collectVulkanGuidePanels(viewer, viewport_layout, rendering_manager);
            std::optional<glm::vec2> mouse;
            if (!press && !guiFocusState().want_capture_mouse) {
                if (auto* const window_manager = viewer.getWindowManager()) {
                    const auto& frame_input = window_manager->frameInput();
                    mouse = glm::vec2(frame_input.mouse_x, frame_input.mouse_y);
                }
            }

            const float top_clearance =
                (rendering_manager.isIndependentSplitViewActive() && viewer.getGuiManager())
                    ? viewer.getGuiManager()->splitTopBarClearance()
                    : 0.0f;
            bool hover_taken = false;
            for (const auto& panel : panels) {
                if (!panel.valid()) {
                    continue;
                }
                const glm::vec2 gizmo_pos{panel.pos.x, panel.pos.y + top_clearance};
                const glm::vec2 gizmo_size{panel.size.x, std::max(0.0f, panel.size.y - top_clearance)};
                const auto layout = buildViewportGizmoLayout(panel.viewport->getRotationMatrix(),
                                                             gizmo_pos, gizmo_size, ui_scale);
                if (!layout) {
                    continue;
                }
                // The sphere shows while the pointer is over it and while it is held,
                // and a hovered or pressed marker lights up.
                const bool held = press && press->panel == panel.panel;
                const bool hovered = !hover_taken && mouse && layout->discContains(*mouse);
                hover_taken = hover_taken || hovered;
                if (held || hovered) {
                    const auto& tone = theme().overlay.text_dim;
                    appendShapeOverlayCircle(params.ui_shape_overlay_triangles, params, layout->center,
                                             layout->discRadius(), guideColor(tone, held ? 0.24f : 0.16f));
                    appendShapeOverlayCircleOutline(params.ui_shape_overlay_triangles, params, layout->center,
                                                    layout->discRadius(), guideColor(tone, held ? 0.55f : 0.40f),
                                                    std::max(ui_scale, 1.0f));
                }
                const int highlighted_axis = held      ? press->axis
                                             : hovered ? hitTestViewportGizmoMarkers(layout->markers, *mouse)
                                                       : -1;
                appendViewportGizmoLayout(params.ui_shape_overlay_triangles, params, *layout, highlighted_axis);
            }
        }

        void appendProjectedSegment(VulkanViewportPassParams& params,
                                    const VulkanGuidePanelTarget& panel,
                                    const ProjectedSegment& segment,
                                    const glm::vec4& color,
                                    const float thickness,
                                    const bool depth_aware = false) {
            const lfs::rendering::OverlayClipRect clip{.min = panel.pos, .max = panel.pos + panel.size};
            const auto append = [&](const glm::vec2& shift) {
                appendShapeOverlayLine(params.shape_overlay_triangles, params,
                                       segment.a + shift, segment.b + shift, color, thickness,
                                       depth_aware ? segment.depth_a : 0.0f,
                                       depth_aware ? segment.depth_b : 0.0f,
                                       clip, depth_aware);
            };
            append({0.0f, 0.0f});
            if (segment.seam_shift != 0.0f)
                append({segment.seam_shift, 0.0f});
        }

        void addProjectedOverlayLine(VulkanViewportPassParams& params,
                                     const VulkanGuidePanelTarget& panel,
                                     const RenderSettings& settings,
                                     const glm::vec3& a,
                                     const glm::vec3& b,
                                     const glm::vec4& color,
                                     const float thickness,
                                     const bool depth_aware = false) {
            if (const auto projected = projectSegmentToScreenClipped(panel, settings, a, b))
                appendProjectedSegment(params, panel, *projected, color, thickness, depth_aware);
        }

        struct ProjectedWorldPoint {
            glm::vec2 screen{0.0f};
            float depth = 0.0f;
        };

        [[nodiscard]] std::optional<ProjectedWorldPoint> projectWorldPointToPanel(
            const VulkanGuidePanelTarget& panel,
            const RenderSettings& settings,
            const glm::vec3& world,
            const bool allow_outside_panel = false) {
            const auto& camera = panel.camera_override;
            const bool orthographic = !camera && settings.orthographic;
            const glm::mat3 rotation = camera ? camera->rotation : panel.viewport->getRotationMatrix();
            const glm::vec3 translation = camera ? camera->translation : panel.viewport->getTranslation();
            const glm::vec3 view = glm::transpose(rotation) * (world - translation);
            if (camera ? camera->equirectangular : settings.equirectangular) {
                const float len = glm::length(view);
                if (!std::isfinite(len) || len <= 1e-6f)
                    return std::nullopt;
                const glm::vec3 dir = view / len;
                const auto uv = lfs::rendering::envmath::equirectUvForDirection({dir.x, dir.y, dir.z});
                const glm::vec2 screen = panel.pos + glm::vec2(uv.u * panel.size.x, uv.v * panel.size.y);
                return ProjectedWorldPoint{.screen = screen, .depth = len};
            }
            const float depth = -view.z;
            if (!orthographic && depth <= 1e-3f)
                return std::nullopt;
            const auto [focal_x, focal_y] = lfs::rendering::computePixelFocalLengths(
                panel.render_size, settings.focal_length_mm);
            const auto [fx, fy, cx, cy] = camera && camera->intrinsics
                                              ? *camera->intrinsics
                                              : lfs::rendering::CameraIntrinsics{focal_x, focal_y,
                                                                                 panel.render_size.x * 0.5f,
                                                                                 panel.render_size.y * 0.5f};
            glm::vec2 proj;
            if (orthographic) {
                const float ortho_scale = panelRenderOrthoScale(panel, settings);
                if (!std::isfinite(ortho_scale) || ortho_scale <= 0.0f)
                    return std::nullopt;
                proj = glm::vec2(cx + view.x * ortho_scale, cy - view.y * ortho_scale);
            } else {
                proj = glm::vec2(cx + view.x * fx / depth, cy - view.y * fy / depth);
            }
            const glm::vec2 screen = renderToPanelScreen(panel, proj);
            if (!std::isfinite(screen.x) || !std::isfinite(screen.y))
                return std::nullopt;
            if (!allow_outside_panel) {
                const glm::vec2 pmin = panel.pos - glm::vec2(32.0f);
                const glm::vec2 pmax = panel.pos + panel.size + glm::vec2(32.0f);
                if (screen.x < pmin.x || screen.y < pmin.y || screen.x > pmax.x || screen.y > pmax.y)
                    return std::nullopt;
            }
            // Orthographic depth keeps its sign for depth-aware overlays.
            return ProjectedWorldPoint{.screen = screen, .depth = orthographic ? depth : std::max(depth, 1e-3f)};
        }

        void appendProjectedCircle(VulkanViewportPassParams& params,
                                   const VulkanGuidePanelTarget& panel,
                                   const RenderSettings& settings,
                                   const glm::vec3& world,
                                   const float radius,
                                   const glm::vec4& color,
                                   const bool depth_aware = true) {
            const auto p = projectWorldPointToPanel(panel, settings, world);
            if (!p || radius <= 0.0f || color.a <= 0.0f)
                return;
            if (p->screen.x < panel.pos.x || p->screen.y < panel.pos.y ||
                p->screen.x > panel.pos.x + panel.size.x || p->screen.y > panel.pos.y + panel.size.y) {
                return;
            }
            const float extent = radius + 2.0f;
            const float d = depth_aware ? p->depth : 0.0f;
            appendShapeOverlayQuad(params.shape_overlay_triangles,
                                   params.viewport_pos,
                                   params.viewport_size,
                                   p->screen + glm::vec2(-extent, -extent),
                                   p->screen + glm::vec2(extent, -extent),
                                   p->screen + glm::vec2(extent, extent),
                                   p->screen + glm::vec2(-extent, extent),
                                   p->screen,
                                   p->screen,
                                   color,
                                   {1.0f, 0.0f, radius, 1.0f},
                                   d, d, d, d,
                                   depth_aware);
        }

        void appendProjectedRing(VulkanViewportPassParams& params,
                                 const VulkanGuidePanelTarget& panel,
                                 const RenderSettings& settings,
                                 const glm::vec3& world,
                                 const float radius,
                                 const float thickness,
                                 const glm::vec4& color,
                                 const bool depth_aware = true) {
            const auto p = projectWorldPointToPanel(panel, settings, world);
            if (!p || radius <= 0.0f || thickness <= 0.0f || color.a <= 0.0f)
                return;
            if (p->screen.x < panel.pos.x || p->screen.y < panel.pos.y ||
                p->screen.x > panel.pos.x + panel.size.x || p->screen.y > panel.pos.y + panel.size.y) {
                return;
            }
            const float extent = radius + thickness * 0.5f + 2.0f;
            const float d = depth_aware ? p->depth : 0.0f;
            appendShapeOverlayQuad(params.shape_overlay_triangles,
                                   params.viewport_pos,
                                   params.viewport_size,
                                   p->screen + glm::vec2(-extent, -extent),
                                   p->screen + glm::vec2(extent, -extent),
                                   p->screen + glm::vec2(extent, extent),
                                   p->screen + glm::vec2(-extent, extent),
                                   p->screen,
                                   p->screen,
                                   color,
                                   {2.0f, thickness, radius, 1.0f},
                                   d, d, d, d,
                                   depth_aware);
        }

        void appendProjectedFilledTriangle(VulkanViewportPassParams& params,
                                           const VulkanGuidePanelTarget& panel,
                                           const RenderSettings& settings,
                                           const glm::vec3& wa,
                                           const glm::vec3& wb,
                                           const glm::vec3& wc,
                                           const glm::vec4& color_a,
                                           const glm::vec4& color_b,
                                           const glm::vec4& color_c,
                                           const bool depth_aware = true) {
            const auto& camera = panel.camera_override;
            const bool is_equirect = camera ? camera->equirectangular : settings.equirectangular;
            const bool orthographic = !camera && settings.orthographic;
            const glm::mat3 rotation = camera ? camera->rotation : panel.viewport->getRotationMatrix();
            const glm::vec3 translation = camera ? camera->translation : panel.viewport->getTranslation();
            const glm::mat3 rot_t = glm::transpose(rotation);

            struct WorldVert {
                glm::vec3 world;
                glm::vec4 color;
                float view_depth;
            };
            std::array<WorldVert, 4> near_poly{};
            size_t near_n = 0;
            const std::array<WorldVert, 3> tri = {{
                {wa, color_a, -(rot_t * (wa - translation)).z},
                {wb, color_b, -(rot_t * (wb - translation)).z},
                {wc, color_c, -(rot_t * (wc - translation)).z},
            }};

            if (!is_equirect && !orthographic) {
                constexpr float kNearClip = 1e-2f;
                for (size_t i = 0; i < 3; ++i) {
                    const WorldVert& cur = tri[i];
                    const WorldVert& nxt = tri[(i + 1) % 3];
                    const bool cur_in = cur.view_depth >= kNearClip;
                    const bool nxt_in = nxt.view_depth >= kNearClip;
                    if (cur_in && near_n < near_poly.size())
                        near_poly[near_n++] = cur;
                    if (cur_in != nxt_in && near_n < near_poly.size()) {
                        const float t = (kNearClip - cur.view_depth) / (nxt.view_depth - cur.view_depth);
                        near_poly[near_n++] = {
                            glm::mix(cur.world, nxt.world, t),
                            glm::mix(cur.color, nxt.color, t),
                            kNearClip,
                        };
                    }
                }
                if (near_n < 3)
                    return;
            } else {
                near_poly[0] = tri[0];
                near_poly[1] = tri[1];
                near_poly[2] = tri[2];
                near_n = 3;
            }

            struct ScreenVert {
                glm::vec2 screen;
                glm::vec4 color;
                float depth;
            };
            std::array<ScreenVert, 12> poly_a{};
            std::array<ScreenVert, 12> poly_b{};
            size_t n = 0;
            for (size_t i = 0; i < near_n; ++i) {
                const auto p = projectWorldPointToPanel(panel, settings, near_poly[i].world,
                                                        /*allow_outside_panel=*/!is_equirect);
                if (!p)
                    return;
                poly_a[n++] = {p->screen, near_poly[i].color, p->depth};
            }
            if (is_equirect) {
                // Skip triangles crossing the panoramic horizontal seam.
                for (size_t i = 0; i < n; ++i) {
                    if (std::abs(poly_a[i].screen.x - poly_a[(i + 1) % n].screen.x) > panel.size.x * 0.5f)
                        return;
                }
            } else {
                // Sutherland-Hodgman clip against panel bounds so wide scan cones never vanish at edges.
                const float x_min = panel.pos.x;
                const float x_max = panel.pos.x + panel.size.x;
                const float y_min = panel.pos.y;
                const float y_max = panel.pos.y + panel.size.y;
                const auto clip_plane = [&](const auto& inside, const auto& intersect) {
                    size_t out_n = 0;
                    for (size_t i = 0; i < n; ++i) {
                        const ScreenVert& cur = poly_a[i];
                        const ScreenVert& nxt = poly_a[(i + 1) % n];
                        const bool c_in = inside(cur.screen);
                        const bool n_in = inside(nxt.screen);
                        if (c_in && out_n < poly_b.size())
                            poly_b[out_n++] = cur;
                        if (c_in != n_in && out_n < poly_b.size()) {
                            const float t = std::clamp(intersect(cur.screen, nxt.screen), 0.0f, 1.0f);
                            poly_b[out_n++] = {
                                glm::mix(cur.screen, nxt.screen, t),
                                glm::mix(cur.color, nxt.color, t),
                                glm::mix(cur.depth, nxt.depth, t),
                            };
                        }
                    }
                    n = out_n;
                    for (size_t i = 0; i < n; ++i)
                        poly_a[i] = poly_b[i];
                };
                clip_plane([&](const glm::vec2& p) { return p.x >= x_min; },
                           [&](const glm::vec2& a, const glm::vec2& b) { return (x_min - a.x) / (b.x - a.x); });
                if (n < 3)
                    return;
                clip_plane([&](const glm::vec2& p) { return p.x <= x_max; },
                           [&](const glm::vec2& a, const glm::vec2& b) { return (x_max - a.x) / (b.x - a.x); });
                if (n < 3)
                    return;
                clip_plane([&](const glm::vec2& p) { return p.y >= y_min; },
                           [&](const glm::vec2& a, const glm::vec2& b) { return (y_min - a.y) / (b.y - a.y); });
                if (n < 3)
                    return;
                clip_plane([&](const glm::vec2& p) { return p.y <= y_max; },
                           [&](const glm::vec2& a, const glm::vec2& b) { return (y_max - a.y) / (b.y - a.y); });
                if (n < 3)
                    return;
            }

            const glm::vec4 sp{3.0f, 1.0f, 0.0f, 1.0f};
            for (size_t i = 1; i + 1 < n; ++i) {
                const ScreenVert& v0 = poly_a[0];
                const ScreenVert& v1 = poly_a[i];
                const ScreenVert& v2 = poly_a[i + 1];
                appendShapeOverlayTriangle(params.shape_overlay_triangles, params.viewport_pos, params.viewport_size,
                                           v0.screen, {}, {}, v0.color, sp, depth_aware ? v0.depth : 0.0f, depth_aware);
                appendShapeOverlayTriangle(params.shape_overlay_triangles, params.viewport_pos, params.viewport_size,
                                           v1.screen, {}, {}, v1.color, sp, depth_aware ? v1.depth : 0.0f, depth_aware);
                appendShapeOverlayTriangle(params.shape_overlay_triangles, params.viewport_pos, params.viewport_size,
                                           v2.screen, {}, {}, v2.color, sp, depth_aware ? v2.depth : 0.0f, depth_aware);
            }
        }

        void appendSlamLiveOverlays(VulkanViewportPassParams& params,
                                    const VulkanGuidePanelTarget& panel,
                                    const RenderSettings& settings,
                                    const SceneManager& scene_manager) {
            const auto overlay = getSlamLiveOverlayData(scene_manager.getScene());
            if (!overlay.active || !overlay.options.show_overlays)
                return;

            LOG_TIMER_THRESHOLD("gui_render.slam_overlays", 1.0);
            const float unit = std::max(0.15f, overlay.scale_unit);
            const float trans_alpha = std::clamp(overlay.transition_alpha, 0.0f, 1.0f);

            // 1. Adaptive trajectory ribbon: short fixed-length bright leading head + quieter thin
            //    historical trail (~1.4 px, no glow overdraw), amber-dashed trouble stretches,
            //    faint dotted tracking-gap bridges, and legend hover emphasis.
            if (overlay.options.show_trajectory_ribbon && !overlay.trajectory_segments.empty()) {
                size_t total_segs = 0;
                size_t last_non_gap_poly = overlay.trajectory_segments.size();
                for (size_t poly_idx = 0; poly_idx < overlay.trajectory_segments.size(); ++poly_idx) {
                    const auto& seg = overlay.trajectory_segments[poly_idx];
                    const bool is_gap = poly_idx < overlay.trajectory_segment_meta.size() &&
                                        overlay.trajectory_segment_meta[poly_idx].is_gap_bridge;
                    if (!is_gap && seg.size() >= 2) {
                        total_segs += seg.size() - 1;
                        last_non_gap_poly = poly_idx;
                    }
                }

                // Each ordinary ribbon edge emits a quad. Leave room for the
                // two landmark quads and the sighting rays in the same pass.
                const size_t quads = total_segs + 2 * overlay.active_landmarks.size() + overlay.sighting_rays.size();
                params.shape_overlay_triangles.reserve(params.shape_overlay_triangles.size() + 6 * quads);

                // Precompute backward arc length along the active trailing segment for a fixed-length leading head.
                std::vector<float> tail_dist_from_end;
                const float head_len = std::clamp(unit * 2.2f, 0.6f, 6.0f);
                if (last_non_gap_poly < overlay.trajectory_segments.size()) {
                    const auto& active_poly = overlay.trajectory_segments[last_non_gap_poly];
                    if (active_poly.size() >= 2) {
                        tail_dist_from_end.assign(active_poly.size(), 0.0f);
                        float acc = 0.0f;
                        for (size_t i = active_poly.size() - 1; i > 0; --i) {
                            acc += glm::length(active_poly[i] - active_poly[i - 1]);
                            tail_dist_from_end[i - 1] = acc;
                        }
                    }
                }

                const glm::vec3 kTroubleAmber(0.96f, 0.65f, 0.14f);
                const glm::vec3 kHeadHighlight(0.72f, 0.97f, 1.00f);
                const glm::vec3 kGapDotRgb(0.68f, 0.72f, 0.78f);
                const float inv_total = 1.0f / static_cast<float>(std::max<size_t>(1, total_segs));
                size_t seg_idx = 0;

                for (size_t poly_idx = 0; poly_idx < overlay.trajectory_segments.size(); ++poly_idx) {
                    const auto& poly = overlay.trajectory_segments[poly_idx];
                    if (poly.size() < 2)
                        continue;

                    const bool has_meta = poly_idx < overlay.trajectory_segment_meta.size();
                    const bool is_gap = has_meta && overlay.trajectory_segment_meta[poly_idx].is_gap_bridge;
                    const int seg_bucket = has_meta ? overlay.trajectory_segment_meta[poly_idx].color_bucket : -1;
                    const float color_blend = has_meta ? std::clamp(overlay.trajectory_segment_meta[poly_idx].color_blend, 0.0f, 1.0f) : 1.0f;
                    const std::optional<glm::vec3> override_rgb =
                        has_meta ? overlay.trajectory_segment_meta[poly_idx].color
                                 : ((poly_idx < overlay.trajectory_segment_colors.size())
                                        ? overlay.trajectory_segment_colors[poly_idx]
                                        : std::nullopt);

                    const bool hover_active = overlay.hovered_legend_bucket.has_value();
                    const bool hover_match = hover_active && (seg_bucket == *overlay.hovered_legend_bucket);
                    const bool hover_dim = hover_active && !hover_match;

                    if (is_gap) {
                        const glm::vec3& a = poly.front();
                        const glm::vec3& b = poly.back();
                        const float edge_len = glm::length(b - a);
                        const float dot_alpha = (hover_dim ? 0.12f : 0.36f) * trans_alpha;
                        const int dots = std::clamp(
                            static_cast<int>(std::round(edge_len / std::max(unit * 0.18f, 0.04f))), 2, 14);
                        for (int d = 1; d < dots; ++d) {
                            const float u = static_cast<float>(d) / static_cast<float>(dots);
                            appendProjectedCircle(params, panel, settings, glm::mix(a, b, u), 1.35f,
                                                  glm::vec4(kGapDotRgb, dot_alpha), true);
                        }
                        continue;
                    }

                    const bool has_edge_trouble =
                        poly_idx < overlay.trajectory_edge_trouble.size() &&
                        overlay.trajectory_edge_trouble[poly_idx].size() + 1 == poly.size();
                    const bool has_trouble_flags =
                        poly_idx < overlay.trajectory_vertex_trouble.size() &&
                        overlay.trajectory_vertex_trouble[poly_idx].size() == poly.size();

                    for (size_t i = 1; i < poly.size(); ++i, ++seg_idx) {
                        const float s = static_cast<float>(seg_idx + 1) * inv_total;
                        const glm::vec3 calm_rgb(
                            std::clamp(0.10f + 0.14f * s, 0.0f, 1.0f),
                            std::clamp(0.68f + 0.22f * s, 0.0f, 1.0f),
                            std::clamp(0.88f + 0.10f * s, 0.0f, 1.0f));
                        glm::vec3 rgb = override_rgb.has_value()
                                            ? glm::mix(calm_rgb, *override_rgb, color_blend)
                                            : calm_rgb;

                        float head_w = 0.0f;
                        if (poly_idx == last_non_gap_poly && i < tail_dist_from_end.size()) {
                            const float dist_end = 0.5f * (tail_dist_from_end[i - 1] + tail_dist_from_end[i]);
                            const float hu = std::clamp(1.0f - dist_end / head_len, 0.0f, 1.0f);
                            head_w = hu * hu * (3.0f - 2.0f * hu);
                        }

                        const bool is_trouble =
                            has_edge_trouble
                                ? (overlay.trajectory_edge_trouble[poly_idx][i - 1] != 0)
                                : (has_trouble_flags &&
                                   (overlay.trajectory_vertex_trouble[poly_idx][i] != 0 ||
                                    overlay.trajectory_vertex_trouble[poly_idx][i - 1] != 0));

                        if (is_trouble) {
                            const glm::vec3 trouble_rgb =
                                override_rgb.has_value() ? glm::mix(rgb, kTroubleAmber, 0.50f) : kTroubleAmber;
                            const float trouble_alpha = (hover_dim ? 0.20f : 0.92f) * trans_alpha;
                            const float trouble_width = hover_match ? 2.6f : (hover_dim ? 1.25f : 2.0f);
                            const glm::vec3& a = poly[i - 1];
                            const glm::vec3& b = poly[i];
                            const float elen = glm::length(b - a);
                            const float cycle = std::clamp(unit * 0.26f, 0.05f, 0.90f);
                            const int reps = std::clamp(static_cast<int>(std::ceil(elen / cycle)), 1, 8);
                            for (int r = 0; r < reps; ++r) {
                                const float u0 = static_cast<float>(r) / static_cast<float>(reps);
                                const float u1 = std::min(1.0f, (static_cast<float>(r) + 0.58f) / static_cast<float>(reps));
                                addProjectedOverlayLine(params, panel, settings, glm::mix(a, b, u0), glm::mix(a, b, u1),
                                                        glm::vec4(trouble_rgb, trouble_alpha), trouble_width, true);
                            }
                            continue;
                        }

                        if (!override_rgb.has_value() && head_w > 0.01f)
                            rgb = glm::mix(rgb, kHeadHighlight, 0.35f * head_w);

                        float core_width = glm::mix(1.4f, 2.5f, head_w);
                        float core_alpha = glm::mix(0.76f, 0.96f, head_w) * trans_alpha;
                        float glow_alpha = (head_w > 0.05f ? 0.20f * head_w : 0.0f) * trans_alpha;
                        float glow_width = 4.8f;

                        if (hover_match) {
                            core_width = std::max(core_width, 2.6f);
                            core_alpha = 0.98f * trans_alpha;
                            glow_alpha = 0.22f * trans_alpha;
                            glow_width = 5.0f;
                        } else if (hover_dim) {
                            core_width = 1.15f;
                            core_alpha *= 0.20f;
                            glow_alpha = 0.0f;
                        }

                        if (glow_alpha > 0.01f) {
                            addProjectedOverlayLine(params, panel, settings, poly[i - 1], poly[i],
                                                    glm::vec4(rgb, glow_alpha), glow_width, true);
                        }
                        addProjectedOverlayLine(params, panel, settings, poly[i - 1], poly[i],
                                                glm::vec4(rgb, core_alpha), core_width, true);
                    }
                }
            }

            // 2. Evidence-driven sighting rays + support-weighted glowing emerald landmarks.
            if (overlay.options.show_sighting_rays) {
                for (const auto& ray : overlay.sighting_rays) {
                    const float sup = std::clamp(ray.support, 0.0f, 1.0f);
                    const float alpha = (ray.tracked_association ? glm::mix(0.18f, 0.34f, sup)
                                                                 : glm::mix(0.16f, 0.28f, sup)) *
                                        trans_alpha;
                    const float thick = ray.tracked_association ? 1.15f : 1.05f;
                    const float lum = glm::mix(0.75f, 1.0f, sup);
                    addProjectedOverlayLine(params, panel, settings, ray.origin, ray.target,
                                            glm::vec4(0.16f * lum, 0.96f * lum, 0.62f * lum, alpha), thick, true);
                }
            }
            if (overlay.options.show_active_landmarks) {
                for (const auto& lm : overlay.active_landmarks) {
                    const float sup = std::clamp(lm.support, 0.0f, 1.0f);
                    const float lum = glm::mix(0.72f, 1.0f, sup);
                    const float halo_r = glm::mix(2.8f, 4.4f, sup);
                    const float halo_a = glm::mix(0.12f, 0.24f, sup) * trans_alpha;
                    const float core_r = glm::mix(1.4f, 2.2f, sup);
                    const float core_a = glm::mix(0.55f, 0.96f, sup) * trans_alpha;
                    appendProjectedCircle(params, panel, settings, lm.position, halo_r,
                                          glm::vec4(0.14f * lum, 0.96f * lum, 0.60f * lum, halo_a), true);
                    appendProjectedCircle(params, panel, settings, lm.position, core_r,
                                          glm::vec4(0.24f * lum, 1.00f * lum, 0.68f * lum, core_a), true);
                }
            }

            // 3. Live lens-accurate 3D camera / multi-lens rig representation.
            if ((overlay.options.show_scan_beam || overlay.options.show_camera_frustum) &&
                !overlay.live_frustums.empty()) {
                const float S = std::clamp(unit * 0.075f, 0.035f, 0.65f);
                const glm::vec3 view_pos = panel.viewport ? panel.viewport->getTranslation() : glm::vec3(0.0f);
                const double anim_t = std::chrono::duration<double>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count();
                const bool lost = overlay.tracking_lost;
                const bool ghost = overlay.live_camera_ghost;
                const float cam_alpha = trans_alpha * (ghost ? 0.36f : 1.0f);
                const bool show_body = overlay.options.show_camera_frustum;
                const bool show_wash = overlay.options.show_scan_beam && overlay.running && !lost && !ghost;
                const bool multi_lens = overlay.live_frustums.size() > 1;

                const glm::vec3 kBodyRgb = ghost ? glm::vec3(0.42f, 0.16f, 0.16f)
                                                 : glm::vec3(0.16f, 0.18f, 0.21f);
                const glm::vec3 kEdgeRgb = (lost || ghost) ? glm::vec3(0.92f, 0.36f, 0.32f)
                                                           : glm::vec3(0.56f, 0.60f, 0.65f);
                const glm::vec3 kBezelRgb = (lost || ghost) ? glm::vec3(0.92f, 0.36f, 0.32f)
                                                            : glm::vec3(0.80f, 0.83f, 0.86f);
                const glm::vec4 kSpecular(1.0f, 1.0f, 1.0f, 0.88f * cam_alpha);
                const glm::vec3 kAmber(0.91f, 0.66f, 0.29f);
                const glm::vec3 kCyan(0.36f, 0.78f, 0.88f);
                const glm::vec3 kNeutral(0.86f, 0.88f, 0.90f);

                const auto lens_tint = [&](const unsigned lens_index) -> glm::vec3 {
                    if (!multi_lens)
                        return kNeutral;
                    if (lens_index == 0)
                        return kAmber;
                    if (lens_index == 1)
                        return kCyan;
                    return kNeutral;
                };

                const auto beam_color_for = [&](const unsigned lens_index, const float scale) -> glm::vec4 {
                    const glm::vec3 rgb =
                        lens_index == 0 ? glm::vec3(0.14f, 0.92f, 1.00f) : glm::vec3(0.32f, 0.85f, 1.00f);
                    const float base_a = lens_index == 0 ? 0.21f : 0.16f;
                    return glm::vec4(rgb, base_a * scale * cam_alpha);
                };

                const auto safe_normalize = [](const glm::vec3& v, const glm::vec3& fallback) -> glm::vec3 {
                    const float len = glm::length(v);
                    return (std::isfinite(len) && len > 1e-5f) ? (v / len) : fallback;
                };

                const auto key_light_for = [&](const glm::vec3& r_ax, const glm::vec3& d_ax, const glm::vec3& f_ax) {
                    return safe_normalize(-0.45f * r_ax - 0.78f * d_ax + 0.42f * f_ax, glm::vec3(0.0f, 1.0f, 0.0f));
                };

                const auto emit_solid_tri = [&](const glm::vec3& a, const glm::vec3& b, const glm::vec3& c,
                                                const glm::vec3& interior_ref, const glm::vec3& light_dir,
                                                const glm::vec3& base_rgb, const float alpha) {
                    const glm::vec3 cross_n = glm::cross(b - a, c - a);
                    const float len = glm::length(cross_n);
                    if (!(len > 1e-8f))
                        return;
                    glm::vec3 n = cross_n / len;
                    const glm::vec3 tri_c = (a + b + c) * (1.0f / 3.0f);
                    if (glm::dot(n, tri_c - interior_ref) < 0.0f)
                        n = -n;
                    if (glm::dot(n, view_pos - tri_c) <= 0.0f)
                        return;
                    const float shade = 0.50f + 0.50f * std::max(0.0f, glm::dot(n, light_dir));
                    const glm::vec4 col(base_rgb * shade, alpha * cam_alpha);
                    appendProjectedFilledTriangle(params, panel, settings, a, b, c, col, col, col, true);
                };

                const auto emit_solid_quad = [&](const glm::vec3& a, const glm::vec3& b,
                                                 const glm::vec3& c, const glm::vec3& d,
                                                 const glm::vec3& interior_ref, const glm::vec3& light_dir,
                                                 const glm::vec3& base_rgb, const float alpha) {
                    emit_solid_tri(a, b, c, interior_ref, light_dir, base_rgb, alpha);
                    emit_solid_tri(a, c, d, interior_ref, light_dir, base_rgb, alpha);
                };

                const auto glass_color = [&](const glm::vec3& pos, const glm::vec3& normal,
                                             const glm::vec3& light_dir, const glm::vec3& tint,
                                             const float base_alpha) -> glm::vec4 {
                    const float ndl = 0.55f + 0.45f * std::max(0.0f, glm::dot(normal, light_dir));
                    const glm::vec3 vdir = safe_normalize(view_pos - pos, normal);
                    const float ndv = std::clamp(std::abs(glm::dot(normal, vdir)), 0.0f, 1.0f);
                    const float fresnel = std::pow(1.0f - ndv, 2.6f);
                    const glm::vec3 rgb = glm::mix(tint * 0.55f, tint * 0.92f + glm::vec3(0.08f), fresnel) * ndl;
                    const float a = std::clamp((base_alpha + 0.34f * fresnel) * (lost ? 0.5f : 1.0f) * cam_alpha, 0.04f, 0.88f);
                    return glm::vec4(rgb, a);
                };

                const auto draw_ring = [&](const glm::vec3& center, const glm::vec3& u_ax, const glm::vec3& v_ax,
                                           const float radius, const int segs, const glm::vec4& col,
                                           const float thick, const bool dashed = false) {
                    const glm::vec4 scaled_col(col.r, col.g, col.b, col.a * cam_alpha);
                    const float step = 2.0f * glm::pi<float>() / static_cast<float>(segs);
                    glm::vec3 prev = center + u_ax * radius;
                    for (int i = 1; i <= segs; ++i) {
                        const float a = static_cast<float>(i) * step;
                        const glm::vec3 cur = center + (u_ax * std::cos(a) + v_ax * std::sin(a)) * radius;
                        if (!dashed || (i % 2 == 1))
                            addProjectedOverlayLine(params, panel, settings, prev, cur, scaled_col, thick, true);
                        prev = cur;
                    }
                };

                const auto draw_glass_dome = [&](const glm::vec3& dome_center, const glm::vec3& f_ax,
                                                 const glm::vec3& r_ax, const glm::vec3& d_ax,
                                                 const float radius, const float theta_dome,
                                                 const glm::vec3& tint, const glm::vec3& light_dir) {
                    constexpr int kBands = 3;
                    constexpr int kAz = 20;
                    const auto dome_dir = [&](const float th, const float ph) {
                        const float st = std::sin(th);
                        return f_ax * std::cos(th) + (r_ax * std::cos(ph) + d_ax * std::sin(ph)) * st;
                    };
                    for (int b = 0; b < kBands; ++b) {
                        const float th0 = theta_dome * (static_cast<float>(b) / static_cast<float>(kBands));
                        const float th1 = theta_dome * (static_cast<float>(b + 1) / static_cast<float>(kBands));
                        const float a0 = glm::mix(0.46f, 0.12f, static_cast<float>(b) / static_cast<float>(kBands));
                        const float a1 = glm::mix(0.46f, 0.12f, static_cast<float>(b + 1) / static_cast<float>(kBands));
                        for (int i = 0; i < kAz; ++i) {
                            const float ph0 = static_cast<float>(i) * (2.0f * glm::pi<float>() / kAz);
                            const float ph1 = static_cast<float>(i + 1) * (2.0f * glm::pi<float>() / kAz);
                            const glm::vec3 n00 = dome_dir(th0, ph0);
                            const glm::vec3 n01 = dome_dir(th0, ph1);
                            const glm::vec3 n10 = dome_dir(th1, ph0);
                            const glm::vec3 n11 = dome_dir(th1, ph1);
                            const glm::vec3 p00 = dome_center + n00 * radius;
                            const glm::vec3 p01 = dome_center + n01 * radius;
                            const glm::vec3 p10 = dome_center + n10 * radius;
                            const glm::vec3 p11 = dome_center + n11 * radius;
                            const glm::vec3 mid = (p00 + p01 + p10 + p11) * 0.25f;
                            const glm::vec3 mid_n = safe_normalize(n00 + n01 + n10 + n11, f_ax);
                            if (glm::dot(mid_n, view_pos - mid) < -0.05f)
                                continue;
                            const glm::vec4 c00 = glass_color(p00, n00, light_dir, tint, a0);
                            const glm::vec4 c01 = glass_color(p01, n01, light_dir, tint, a0);
                            const glm::vec4 c10 = glass_color(p10, n10, light_dir, tint, a1);
                            const glm::vec4 c11 = glass_color(p11, n11, light_dir, tint, a1);
                            if (b == 0) {
                                appendProjectedFilledTriangle(params, panel, settings, p00, p10, p11, c00, c10, c11, true);
                            } else {
                                appendProjectedFilledTriangle(params, panel, settings, p00, p10, p11, c00, c10, c11, true);
                                appendProjectedFilledTriangle(params, panel, settings, p00, p11, p01, c00, c11, c01, true);
                            }
                        }
                    }
                    const glm::vec3 spec_n = dome_dir(std::min(theta_dome * 0.45f, 0.61f), 3.927f);
                    const glm::vec3 spec_p = dome_center + spec_n * radius;
                    if (glm::dot(spec_n, view_pos - spec_p) > 0.0f)
                        appendProjectedCircle(params, panel, settings, spec_p, 1.9f, kSpecular, true);
                };

                const auto draw_box_body = [&](const glm::vec3& box_center, const glm::vec3& ax_r,
                                               const glm::vec3& ax_d, const glm::vec3& ax_f,
                                               const float hw, const float hh, const float hd,
                                               const glm::vec3& light_dir) {
                    const glm::vec3 c[8] = {
                        box_center - ax_r * hw - ax_d * hh - ax_f * hd,
                        box_center + ax_r * hw - ax_d * hh - ax_f * hd,
                        box_center + ax_r * hw + ax_d * hh - ax_f * hd,
                        box_center - ax_r * hw + ax_d * hh - ax_f * hd,
                        box_center - ax_r * hw - ax_d * hh + ax_f * hd,
                        box_center + ax_r * hw - ax_d * hh + ax_f * hd,
                        box_center + ax_r * hw + ax_d * hh + ax_f * hd,
                        box_center - ax_r * hw + ax_d * hh + ax_f * hd,
                    };
                    emit_solid_quad(c[0], c[1], c[2], c[3], box_center, light_dir, kBodyRgb, 0.94f);
                    emit_solid_quad(c[4], c[5], c[6], c[7], box_center, light_dir, kBodyRgb, 0.94f);
                    emit_solid_quad(c[0], c[1], c[5], c[4], box_center, light_dir, kBodyRgb, 0.94f);
                    emit_solid_quad(c[2], c[3], c[7], c[6], box_center, light_dir, kBodyRgb, 0.94f);
                    emit_solid_quad(c[1], c[2], c[6], c[5], box_center, light_dir, kBodyRgb, 0.94f);
                    emit_solid_quad(c[3], c[0], c[4], c[7], box_center, light_dir, kBodyRgb, 0.94f);
                    const glm::vec4 edge_col(kEdgeRgb, 0.90f * cam_alpha);
                    constexpr std::array<std::pair<int, int>, 12> kBoxEdges = {{
                        {0, 1},
                        {1, 2},
                        {2, 3},
                        {3, 0},
                        {4, 5},
                        {5, 6},
                        {6, 7},
                        {7, 4},
                        {0, 4},
                        {1, 5},
                        {2, 6},
                        {3, 7},
                    }};
                    for (const auto& [i0, i1] : kBoxEdges)
                        addProjectedOverlayLine(params, panel, settings, c[i0], c[i1], edge_col, 1.35f, true);
                };

                const auto draw_cylinder_body = [&](const glm::vec3& back_c, const glm::vec3& front_c,
                                                    const glm::vec3& u_ax, const glm::vec3& v_ax,
                                                    const float radius, const int segs,
                                                    const glm::vec3& light_dir, const bool draw_bezel) {
                    const glm::vec3 mid = (back_c + front_c) * 0.5f;
                    const float step = 2.0f * glm::pi<float>() / static_cast<float>(segs);
                    for (int i = 0; i < segs; ++i) {
                        const float a0 = static_cast<float>(i) * step;
                        const float a1 = static_cast<float>(i + 1) * step;
                        const glm::vec3 d0 = (u_ax * std::cos(a0) + v_ax * std::sin(a0)) * radius;
                        const glm::vec3 d1 = (u_ax * std::cos(a1) + v_ax * std::sin(a1)) * radius;
                        emit_solid_quad(back_c + d0, back_c + d1, front_c + d1, front_c + d0,
                                        mid, light_dir, kBodyRgb, 0.94f);
                        emit_solid_tri(back_c, back_c + d0, back_c + d1, mid, light_dir, kBodyRgb, 0.94f);
                        emit_solid_tri(front_c, front_c + d0, front_c + d1, mid, light_dir, kBodyRgb, 0.94f);
                    }
                    draw_ring(back_c, u_ax, v_ax, radius, segs, glm::vec4(kEdgeRgb, 0.85f), 1.2f);
                    if (draw_bezel)
                        draw_ring(front_c, u_ax, v_ax, radius, std::max(segs, 20), glm::vec4(kBezelRgb, 0.95f), 1.45f);
                };

                const auto draw_single_lens_glyph = [&](const SlamLiveOverlayData::LiveFrustum& fr,
                                                        const float sc, const float wash_scale) {
                    const auto shape = lfs::core::cameraLensShapeForModel(fr.model_type);
                    const glm::vec3 tint = lens_tint(fr.lens_index);
                    const glm::vec3 light_dir = key_light_for(fr.right, fr.down, fr.forward);

                    if (shape == lfs::core::CameraLensShape::Fisheye) {
                        const float theta_max = std::clamp(
                            std::max(fr.theta_x_rad > 0.0f ? fr.theta_x_rad : 1.05f,
                                     fr.theta_y_rad > 0.0f ? fr.theta_y_rad : 1.05f),
                            0.25f, lfs::core::kFisheyeMaxHalfAngleRad);
                        const float theta_dome = std::min(theta_max, 0.5f * glm::pi<float>());
                        const float theta_wash = std::min(theta_max, 1.309f); // <= 75 deg, never flares backwards

                        if (show_wash && wash_scale > 0.0f) {
                            constexpr int kBeamSegs = 24;
                            const float beam_near = sc * 0.38f;
                            const float beam_far = std::max(sc * 8.0f, unit * 1.48f);
                            const float st = std::sin(theta_wash);
                            const float ct = std::cos(theta_wash);
                            const float st_mid = std::sin(theta_wash * 0.55f);
                            const float ct_mid = std::cos(theta_wash * 0.55f);
                            const glm::vec4 c_near = beam_color_for(fr.lens_index, wash_scale);
                            const glm::vec4 c_far(c_near.r, c_near.g, c_near.b, 0.0f);
                            const glm::vec4 dome_sheen(c_near.r, c_near.g, c_near.b, c_near.a * 0.55f);
                            const glm::vec4 dome_mid(c_near.r, c_near.g, c_near.b, c_near.a * 0.30f);
                            const glm::vec3 pole_near = fr.center + fr.forward * beam_near;
                            for (int i = 0; i < kBeamSegs; ++i) {
                                const float ph0 = static_cast<float>(i) * (2.0f * glm::pi<float>() / kBeamSegs);
                                const float ph1 = static_cast<float>(i + 1) * (2.0f * glm::pi<float>() / kBeamSegs);
                                const glm::vec3 d0 =
                                    fr.forward * ct + (fr.right * std::cos(ph0) + fr.down * std::sin(ph0)) * st;
                                const glm::vec3 d1 =
                                    fr.forward * ct + (fr.right * std::cos(ph1) + fr.down * std::sin(ph1)) * st;
                                const glm::vec3 m0 =
                                    fr.forward * ct_mid + (fr.right * std::cos(ph0) + fr.down * std::sin(ph0)) * st_mid;
                                const glm::vec3 m1 =
                                    fr.forward * ct_mid + (fr.right * std::cos(ph1) + fr.down * std::sin(ph1)) * st_mid;
                                const glm::vec3 n0 = fr.center + d0 * beam_near;
                                const glm::vec3 n1 = fr.center + d1 * beam_near;
                                const glm::vec3 f0 = fr.center + d0 * beam_far;
                                const glm::vec3 f1 = fr.center + d1 * beam_far;
                                appendProjectedFilledTriangle(params, panel, settings, n0, f0, f1,
                                                              c_near, c_far, c_far, true);
                                appendProjectedFilledTriangle(params, panel, settings, n0, f1, n1,
                                                              c_near, c_far, c_near, true);
                                appendProjectedFilledTriangle(params, panel, settings, pole_near,
                                                              fr.center + m0 * beam_near, fr.center + m1 * beam_near,
                                                              dome_sheen, dome_mid, dome_mid, true);
                            }
                        }

                        if (show_body) {
                            const float body_r = sc * 0.52f;
                            const float dome_r = sc * 0.42f;
                            draw_cylinder_body(fr.center - fr.forward * (sc * 0.48f), fr.center,
                                               fr.right, fr.down, body_r, 16, light_dir, true);
                            draw_glass_dome(fr.center, fr.forward, fr.right, fr.down,
                                            dome_r, theta_dome, tint, light_dir);
                            // Subtle dashed FOV horizon ring at exact calibrated theta_max.
                            const float fov_r = sc * 1.45f;
                            const glm::vec3 fov_c = fr.center + fr.forward * (fov_r * std::cos(theta_max));
                            const float fov_ring_r = fov_r * std::sin(theta_max);
                            if (fov_ring_r > 1e-4f)
                                draw_ring(fov_c, fr.right, fr.down, fov_ring_r, 32,
                                          glm::vec4(tint, lost ? 0.35f : 0.45f), 1.0f, true);
                        }
                    } else if (shape == lfs::core::CameraLensShape::Equirectangular) {
                        const float sphere_r = sc * 0.48f;
                        if (show_wash && wash_scale > 0.0f) {
                            constexpr int kHaloSegs = 24;
                            const float r_far = std::max(sc * 8.0f, unit * 1.20f);
                            const glm::vec4 c_near = beam_color_for(fr.lens_index, wash_scale * 0.90f);
                            const glm::vec4 c_far(c_near.r, c_near.g, c_near.b, 0.0f);
                            for (int i = 0; i < kHaloSegs; ++i) {
                                const float ph0 = static_cast<float>(i) * (2.0f * glm::pi<float>() / kHaloSegs);
                                const float ph1 = static_cast<float>(i + 1) * (2.0f * glm::pi<float>() / kHaloSegs);
                                const glm::vec3 d0 = fr.right * std::sin(ph0) + fr.forward * std::cos(ph0);
                                const glm::vec3 d1 = fr.right * std::sin(ph1) + fr.forward * std::cos(ph1);
                                appendProjectedFilledTriangle(params, panel, settings,
                                                              fr.center + d0 * sphere_r, fr.center + d0 * r_far,
                                                              fr.center + d1 * r_far, c_near, c_far, c_far, true);
                                appendProjectedFilledTriangle(params, panel, settings,
                                                              fr.center + d0 * sphere_r, fr.center + d1 * r_far,
                                                              fr.center + d1 * sphere_r, c_near, c_far, c_near, true);
                            }
                            if (overlay.running) {
                                const float k = static_cast<float>(std::fmod(anim_t / 1.8, 1.0));
                                const float pulse_r = glm::mix(sphere_r * 1.2f, r_far, k);
                                const float alpha = 0.24f * (1.0f - k) * (1.0f - k) * wash_scale;
                                draw_ring(fr.center, fr.right, fr.forward, pulse_r, 40,
                                          glm::vec4(c_near.r, c_near.g, c_near.b, alpha), 1.2f);
                            }
                        }
                        if (show_body) {
                            // Sleek Fresnel glass sphere (front-facing bands only).
                            constexpr int kLat = 6;
                            constexpr int kLon = 16;
                            for (int lat = 0; lat < kLat; ++lat) {
                                const float th0 = glm::pi<float>() * (static_cast<float>(lat) / kLat);
                                const float th1 = glm::pi<float>() * (static_cast<float>(lat + 1) / kLat);
                                for (int lon = 0; lon < kLon; ++lon) {
                                    const float ph0 = 2.0f * glm::pi<float>() * (static_cast<float>(lon) / kLon);
                                    const float ph1 = 2.0f * glm::pi<float>() * (static_cast<float>(lon + 1) / kLon);
                                    const auto sdir = [&](const float th, const float ph) {
                                        const float st = std::sin(th);
                                        return (fr.right * std::cos(ph) + fr.forward * std::sin(ph)) * st -
                                               fr.down * std::cos(th);
                                    };
                                    const glm::vec3 n00 = sdir(th0, ph0);
                                    const glm::vec3 n01 = sdir(th0, ph1);
                                    const glm::vec3 n10 = sdir(th1, ph0);
                                    const glm::vec3 n11 = sdir(th1, ph1);
                                    const glm::vec3 p00 = fr.center + n00 * sphere_r;
                                    const glm::vec3 p01 = fr.center + n01 * sphere_r;
                                    const glm::vec3 p10 = fr.center + n10 * sphere_r;
                                    const glm::vec3 p11 = fr.center + n11 * sphere_r;
                                    const glm::vec3 mid = (p00 + p01 + p10 + p11) * 0.25f;
                                    const glm::vec3 mid_n = safe_normalize(n00 + n01 + n10 + n11, fr.forward);
                                    if (glm::dot(mid_n, view_pos - mid) < -0.05f)
                                        continue;
                                    const glm::vec4 c00 = glass_color(p00, n00, light_dir, kNeutral, 0.30f);
                                    const glm::vec4 c01 = glass_color(p01, n01, light_dir, kNeutral, 0.30f);
                                    const glm::vec4 c10 = glass_color(p10, n10, light_dir, kNeutral, 0.30f);
                                    const glm::vec4 c11 = glass_color(p11, n11, light_dir, kNeutral, 0.30f);
                                    appendProjectedFilledTriangle(params, panel, settings, p00, p10, p11, c00, c10, c11, true);
                                    appendProjectedFilledTriangle(params, panel, settings, p00, p11, p01, c00, c11, c01, true);
                                }
                            }
                            draw_ring(fr.center, fr.right, fr.forward, sphere_r * 1.01f, 32,
                                      glm::vec4(kEdgeRgb, 0.92f), 1.45f);
                            // Amber heading chevron on the equator along forward + subtle up tick.
                            const glm::vec3 tip = fr.center + fr.forward * (sphere_r + sc * 0.20f);
                            const glm::vec3 base_l = fr.center + fr.forward * sphere_r - fr.right * (sc * 0.11f);
                            const glm::vec3 base_r = fr.center + fr.forward * sphere_r + fr.right * (sc * 0.11f);
                            const glm::vec4 chev_col(lost ? kEdgeRgb : kAmber, 0.95f * cam_alpha);
                            appendProjectedFilledTriangle(params, panel, settings, tip, base_l, base_r,
                                                          chev_col, chev_col, chev_col, true);
                            addProjectedOverlayLine(params, panel, settings,
                                                    fr.center - fr.down * sphere_r,
                                                    fr.center - fr.down * (sphere_r + sc * 0.20f),
                                                    glm::vec4(kEdgeRgb, 0.90f * cam_alpha), 1.1f, true);
                        }
                    } else if (shape == lfs::core::CameraLensShape::Orthographic) {
                        const float depth = sc * 1.6f;
                        const float hw = sc * std::clamp(fr.half_w_ratio, 0.35f, 1.1f);
                        const float hh = sc * std::clamp(fr.half_h_ratio, 0.25f, 0.9f);
                        const glm::vec3 b_tl = fr.center - fr.right * hw - fr.down * hh;
                        const glm::vec3 b_tr = fr.center + fr.right * hw - fr.down * hh;
                        const glm::vec3 b_br = fr.center + fr.right * hw + fr.down * hh;
                        const glm::vec3 b_bl = fr.center - fr.right * hw + fr.down * hh;
                        const glm::vec3 p_tl = b_tl + fr.forward * depth;
                        const glm::vec3 p_tr = b_tr + fr.forward * depth;
                        const glm::vec3 p_br = b_br + fr.forward * depth;
                        const glm::vec3 p_bl = b_bl + fr.forward * depth;

                        if (show_wash && wash_scale > 0.0f) {
                            const float wash_d = std::max(sc * 9.0f, unit * 1.65f);
                            const glm::vec3 f_tl = b_tl + fr.forward * wash_d;
                            const glm::vec3 f_tr = b_tr + fr.forward * wash_d;
                            const glm::vec3 f_br = b_br + fr.forward * wash_d;
                            const glm::vec3 f_bl = b_bl + fr.forward * wash_d;
                            const glm::vec4 c_near = beam_color_for(fr.lens_index, wash_scale * 0.90f);
                            const glm::vec4 c_far(c_near.r, c_near.g, c_near.b, 0.0f);
                            const auto emit_w = [&](const glm::vec3& a, const glm::vec3& b,
                                                    const glm::vec3& c, const glm::vec3& d) {
                                appendProjectedFilledTriangle(params, panel, settings, a, b, c, c_near, c_near, c_far, true);
                                appendProjectedFilledTriangle(params, panel, settings, a, c, d, c_near, c_far, c_far, true);
                            };
                            emit_w(p_tl, p_tr, f_tr, f_tl);
                            emit_w(p_tr, p_br, f_br, f_tr);
                            emit_w(p_br, p_bl, f_bl, f_br);
                            emit_w(p_bl, p_tl, f_tl, f_bl);
                        }
                        if (show_body) {
                            draw_box_body(fr.center - fr.forward * (sc * 0.15f), fr.right, fr.down, fr.forward,
                                          hw, hh, sc * 0.15f, light_dir);
                            const glm::vec4 rim_col(lost ? kEdgeRgb : tint, 0.88f * cam_alpha);
                            const glm::vec4 rib_col(lost ? kEdgeRgb : tint, 0.72f * cam_alpha);
                            addProjectedOverlayLine(params, panel, settings, b_tl, p_tl, rib_col, 1.0f, true);
                            addProjectedOverlayLine(params, panel, settings, b_tr, p_tr, rib_col, 1.0f, true);
                            addProjectedOverlayLine(params, panel, settings, b_br, p_br, rib_col, 1.0f, true);
                            addProjectedOverlayLine(params, panel, settings, b_bl, p_bl, rib_col, 1.0f, true);
                            addProjectedOverlayLine(params, panel, settings, p_tl, p_tr, rim_col, 1.45f, true);
                            addProjectedOverlayLine(params, panel, settings, p_tr, p_br, rim_col, 1.45f, true);
                            addProjectedOverlayLine(params, panel, settings, p_br, p_bl, rim_col, 1.45f, true);
                            addProjectedOverlayLine(params, panel, settings, p_bl, p_tl, rim_col, 1.45f, true);
                            const glm::vec3 up_mid = (p_tl + p_tr) * 0.5f;
                            const glm::vec4 up_col(lost ? kEdgeRgb : tint, 0.72f * cam_alpha);
                            appendProjectedFilledTriangle(params, panel, settings,
                                                          up_mid - fr.down * (sc * 0.24f),
                                                          up_mid - fr.right * (hw * 0.28f),
                                                          up_mid + fr.right * (hw * 0.28f),
                                                          up_col, up_col, up_col, true);
                        }
                    } else {
                        // Single Pinhole (compact body + lens barrel + crisp frustum + subtle forward wash).
                        const float fr_d = sc * 1.65f;
                        const float fw = fr_d * std::clamp(fr.half_w_ratio, 0.25f, 1.35f);
                        const float fh = fr_d * std::clamp(fr.half_h_ratio, 0.18f, 1.05f);
                        const glm::vec3 p_tl = fr.center + fr.forward * fr_d - fr.right * fw - fr.down * fh;
                        const glm::vec3 p_tr = fr.center + fr.forward * fr_d + fr.right * fw - fr.down * fh;
                        const glm::vec3 p_br = fr.center + fr.forward * fr_d + fr.right * fw + fr.down * fh;
                        const glm::vec3 p_bl = fr.center + fr.forward * fr_d - fr.right * fw + fr.down * fh;

                        if (show_wash && wash_scale > 0.0f) {
                            const float wash_d = std::max(sc * 10.0f, unit * 1.65f);
                            const float bw = wash_d * std::clamp(fr.half_w_ratio, 0.25f, 1.35f);
                            const float bh = wash_d * std::clamp(fr.half_h_ratio, 0.18f, 1.05f);
                            const glm::vec3 b_tl = fr.center + fr.forward * wash_d - fr.right * bw - fr.down * bh;
                            const glm::vec3 b_tr = fr.center + fr.forward * wash_d + fr.right * bw - fr.down * bh;
                            const glm::vec3 b_br = fr.center + fr.forward * wash_d + fr.right * bw + fr.down * bh;
                            const glm::vec3 b_bl = fr.center + fr.forward * wash_d - fr.right * bw + fr.down * bh;
                            const glm::vec4 c_near = beam_color_for(fr.lens_index, wash_scale);
                            const glm::vec4 c_far(c_near.r, c_near.g, c_near.b, 0.0f);
                            appendProjectedFilledTriangle(params, panel, settings, fr.center, b_tl, b_tr, c_near, c_far, c_far, true);
                            appendProjectedFilledTriangle(params, panel, settings, fr.center, b_tr, b_br, c_near, c_far, c_far, true);
                            appendProjectedFilledTriangle(params, panel, settings, fr.center, b_br, b_bl, c_near, c_far, c_far, true);
                            appendProjectedFilledTriangle(params, panel, settings, fr.center, b_bl, b_tl, c_near, c_far, c_far, true);
                        }
                        if (show_body) {
                            draw_box_body(fr.center - fr.forward * (sc * 0.28f), fr.right, fr.down, fr.forward,
                                          sc * 0.45f, sc * 0.30f, sc * 0.28f, light_dir);
                            // Lens barrel + tinted glass aperture + specular glint.
                            const glm::vec3 barrel_c = fr.center + fr.forward * (sc * 0.12f);
                            const float barrel_r = sc * 0.22f;
                            draw_ring(barrel_c, fr.right, fr.down, barrel_r, 16, glm::vec4(kBezelRgb, 0.95f), 1.15f);
                            const glm::vec4 glass_c = glass_color(barrel_c, fr.forward, light_dir, tint, 0.42f);
                            constexpr int kCapSegs = 16;
                            for (int i = 0; i < kCapSegs; ++i) {
                                const float a0 = static_cast<float>(i) * (2.0f * glm::pi<float>() / kCapSegs);
                                const float a1 = static_cast<float>(i + 1) * (2.0f * glm::pi<float>() / kCapSegs);
                                const glm::vec3 q0 = barrel_c + (fr.right * std::cos(a0) + fr.down * std::sin(a0)) * barrel_r;
                                const glm::vec3 q1 = barrel_c + (fr.right * std::cos(a1) + fr.down * std::sin(a1)) * barrel_r;
                                appendProjectedFilledTriangle(params, panel, settings, barrel_c, q0, q1,
                                                              glass_c, glass_c, glass_c, true);
                            }
                            if (glm::dot(fr.forward, view_pos - barrel_c) > 0.0f) {
                                appendProjectedCircle(params, panel, settings,
                                                      fr.center + fr.forward * (sc * 0.14f) - fr.right * (sc * 0.07f) - fr.down * (sc * 0.07f),
                                                      1.6f, kSpecular, true);
                            }
                            const glm::vec4 rib_col(lost ? kEdgeRgb : tint, 0.78f * cam_alpha);
                            const glm::vec4 rim_col(lost ? kEdgeRgb : tint, 0.92f * cam_alpha);
                            addProjectedOverlayLine(params, panel, settings, fr.center, p_tl, rib_col, 1.0f, true);
                            addProjectedOverlayLine(params, panel, settings, fr.center, p_tr, rib_col, 1.0f, true);
                            addProjectedOverlayLine(params, panel, settings, fr.center, p_br, rib_col, 1.0f, true);
                            addProjectedOverlayLine(params, panel, settings, fr.center, p_bl, rib_col, 1.0f, true);
                            addProjectedOverlayLine(params, panel, settings, p_tl, p_tr, rim_col, 1.45f, true);
                            addProjectedOverlayLine(params, panel, settings, p_tr, p_br, rim_col, 1.45f, true);
                            addProjectedOverlayLine(params, panel, settings, p_br, p_bl, rim_col, 1.45f, true);
                            addProjectedOverlayLine(params, panel, settings, p_bl, p_tl, rim_col, 1.45f, true);
                            const glm::vec3 up_mid = (p_tl + p_tr) * 0.5f;
                            const glm::vec4 up_col(lost ? kEdgeRgb : tint, 0.72f * cam_alpha);
                            appendProjectedFilledTriangle(params, panel, settings,
                                                          up_mid - fr.down * (sc * 0.24f),
                                                          up_mid - fr.right * (fw * 0.22f),
                                                          up_mid + fr.right * (fw * 0.22f),
                                                          up_col, up_col, up_col, true);
                        }
                    }
                };

                // Classify rig topology cleanly from the live lenses.
                const bool is_dual_back_to_back_fisheye =
                    overlay.live_frustums.size() == 2 &&
                    lfs::core::cameraLensShapeForModel(overlay.live_frustums[0].model_type) ==
                        lfs::core::CameraLensShape::Fisheye &&
                    lfs::core::cameraLensShapeForModel(overlay.live_frustums[1].model_type) ==
                        lfs::core::CameraLensShape::Fisheye &&
                    glm::dot(overlay.live_frustums[0].forward, overlay.live_frustums[1].forward) < -0.70f &&
                    glm::length(overlay.live_frustums[0].center - overlay.live_frustums[1].center) < unit * 0.50f;

                if (is_dual_back_to_back_fisheye) {
                    const auto& l0 = overlay.live_frustums[0];
                    const auto& l1 = overlay.live_frustums[1];
                    const glm::vec3 o = (l0.center + l1.center) * 0.5f;
                    const glm::vec3 x = safe_normalize(l0.forward - l1.forward, l0.forward);
                    const glm::vec3 raw_y = (l0.down + l1.down) - x * glm::dot(l0.down + l1.down, x);
                    const glm::vec3 y = safe_normalize(raw_y, safe_normalize(l0.down - x * glm::dot(l0.down, x), glm::vec3(0.0f, -1.0f, 0.0f)));
                    const glm::vec3 z = safe_normalize(glm::cross(x, y), l0.right);
                    const float baseline = glm::length(l0.center - l1.center);
                    const float t = std::clamp(baseline, S * 0.45f, S * 1.10f);
                    const glm::vec3 light_dir = key_light_for(z, y, x);

                    // 1. Translucent forward/rear cyan scanning cones (capped at 65 deg so they stay crisp).
                    if (show_wash) {
                        constexpr int kBeamSegs = 24;
                        constexpr float kBeamTheta = 1.1345f; // 65 deg
                        const float st = std::sin(kBeamTheta);
                        const float ct = std::cos(kBeamTheta);
                        const float st_mid = std::sin(kBeamTheta * 0.55f);
                        const float ct_mid = std::cos(kBeamTheta * 0.55f);
                        const float beam_near = S * 0.34f;
                        const float beam_far = std::max(S * 8.0f, unit * 1.35f);
                        const auto emit_face_beam = [&](const SlamLiveOverlayData::LiveFrustum& fr) {
                            const glm::vec4 c_near = beam_color_for(fr.lens_index, 1.0f);
                            const glm::vec4 c_far(c_near.r, c_near.g, c_near.b, 0.0f);
                            const glm::vec4 dome_sheen(c_near.r, c_near.g, c_near.b, c_near.a * 0.55f);
                            const glm::vec4 dome_mid(c_near.r, c_near.g, c_near.b, c_near.a * 0.30f);
                            const glm::vec3 pole_near = fr.center + fr.forward * beam_near;
                            for (int i = 0; i < kBeamSegs; ++i) {
                                const float ph0 = static_cast<float>(i) * (2.0f * glm::pi<float>() / kBeamSegs);
                                const float ph1 = static_cast<float>(i + 1) * (2.0f * glm::pi<float>() / kBeamSegs);
                                const glm::vec3 d0 =
                                    fr.forward * ct + (fr.right * std::cos(ph0) + fr.down * std::sin(ph0)) * st;
                                const glm::vec3 d1 =
                                    fr.forward * ct + (fr.right * std::cos(ph1) + fr.down * std::sin(ph1)) * st;
                                const glm::vec3 m0 =
                                    fr.forward * ct_mid + (fr.right * std::cos(ph0) + fr.down * std::sin(ph0)) * st_mid;
                                const glm::vec3 m1 =
                                    fr.forward * ct_mid + (fr.right * std::cos(ph1) + fr.down * std::sin(ph1)) * st_mid;
                                const glm::vec3 n0 = fr.center + d0 * beam_near;
                                const glm::vec3 n1 = fr.center + d1 * beam_near;
                                const glm::vec3 f0 = fr.center + d0 * beam_far;
                                const glm::vec3 f1 = fr.center + d1 * beam_far;
                                appendProjectedFilledTriangle(params, panel, settings, n0, f0, f1,
                                                              c_near, c_far, c_far, true);
                                appendProjectedFilledTriangle(params, panel, settings, n0, f1, n1,
                                                              c_near, c_far, c_near, true);
                                appendProjectedFilledTriangle(params, panel, settings, pole_near,
                                                              fr.center + m0 * beam_near, fr.center + m1 * beam_near,
                                                              dome_sheen, dome_mid, dome_mid, true);
                            }
                        };
                        emit_face_beam(l0);
                        emit_face_beam(l1);
                    }

                    // 2. Delicate optical-overlap stitch seam band on sphere 1.32*S.
                    if (show_body) {
                        const float th0 = std::clamp(std::max(l0.theta_x_rad, l0.theta_y_rad), 0.5f, lfs::core::kFisheyeMaxHalfAngleRad);
                        const float th1 = std::clamp(std::max(l1.theta_x_rad, l1.theta_y_rad), 0.5f, lfs::core::kFisheyeMaxHalfAngleRad);
                        const float overlap = std::clamp(th0 + th1 - glm::pi<float>(), 0.08f, 1.05f);
                        const float band_r = S * 1.32f;
                        const float half_ov = overlap * 0.5f;
                        const float x_off = band_r * std::sin(half_ov);
                        const float ring_r = band_r * std::cos(half_ov);
                        const float pulse = overlay.running && !lost
                                                ? (0.05f + 0.04f * (0.5f + 0.5f * static_cast<float>(std::sin(2.0 * glm::pi<double>() * 0.65 * anim_t))))
                                                : 0.045f;
                        const glm::vec3 c_a = o + x * x_off;
                        const glm::vec3 c_b = o - x * x_off;
                        constexpr int kBandSegs = 36;
                        const glm::vec4 ca(kAmber, pulse);
                        const glm::vec4 cb(kCyan, pulse);
                        for (int i = 0; i < kBandSegs; ++i) {
                            const float ph0 = static_cast<float>(i) * (2.0f * glm::pi<float>() / kBandSegs);
                            const float ph1 = static_cast<float>(i + 1) * (2.0f * glm::pi<float>() / kBandSegs);
                            const glm::vec3 u0 = (z * std::cos(ph0) + y * std::sin(ph0)) * ring_r;
                            const glm::vec3 u1 = (z * std::cos(ph1) + y * std::sin(ph1)) * ring_r;
                            appendProjectedFilledTriangle(params, panel, settings, c_a + u0, c_a + u1, c_b + u1, ca, ca, cb, true);
                            appendProjectedFilledTriangle(params, panel, settings, c_a + u0, c_b + u1, c_b + u0, ca, cb, cb, true);
                        }
                        draw_ring(c_a, z, y, ring_r, kBandSegs, glm::vec4(kAmber, lost ? 0.25f : 0.34f), 1.0f);
                        draw_ring(c_b, z, y, ring_r, kBandSegs, glm::vec4(kCyan, lost ? 0.25f : 0.34f), 1.0f);

                        // 3. Painter's order: farther dome -> solid chamfered 360 camera puck -> nearer dome!
                        const glm::vec3 face0 = o + x * (t * 0.5f);
                        const glm::vec3 face1 = o - x * (t * 0.5f);
                        const float dist0 = glm::dot(face0 - view_pos, face0 - view_pos);
                        const float dist1 = glm::dot(face1 - view_pos, face1 - view_pos);
                        const auto draw_face_lens = [&](const int idx) {
                            const glm::vec3 fc = idx == 0 ? face0 : face1;
                            const glm::vec3 fwd = idx == 0 ? x : -x;
                            const glm::vec3 r_ax = idx == 0 ? z : -z;
                            const glm::vec3 tint = idx == 0 ? kAmber : kCyan;
                            draw_ring(fc, r_ax, y, S * 0.40f, 24, glm::vec4(kBezelRgb, 0.95f), 1.45f);
                            draw_glass_dome(fc, fwd, r_ax, y, S * 0.36f, 0.5f * glm::pi<float>(), tint, light_dir);
                        };
                        const int far_idx = (dist0 >= dist1) ? 0 : 1;
                        const int near_idx = 1 - far_idx;
                        draw_face_lens(far_idx);

                        // Extruded chamfered octagon camera puck (width 1.0*S, top -0.55*S, grip bottom +1.70*S).
                        const float hw = S * 0.50f;
                        const float y_top = -S * 0.55f;
                        const float y_bot = S * 1.70f;
                        const float ch = S * 0.18f;
                        const std::array<glm::vec2, 8> prof = {{
                            {-hw + ch, y_top},
                            {hw - ch, y_top},
                            {hw, y_top + ch},
                            {hw, y_bot - ch},
                            {hw - ch, y_bot},
                            {-hw + ch, y_bot},
                            {-hw, y_bot - ch},
                            {-hw, y_top + ch},
                        }};
                        const glm::vec3 body_center = o + y * ((y_top + y_bot) * 0.5f);
                        std::array<glm::vec3, 8> f_pts{};
                        std::array<glm::vec3, 8> b_pts{};
                        for (size_t i = 0; i < 8; ++i) {
                            const glm::vec3 p2d = z * prof[i].x + y * prof[i].y;
                            f_pts[i] = face0 + p2d;
                            b_pts[i] = face1 + p2d;
                        }
                        const glm::vec3 f_cap_c = face0 + y * ((y_top + y_bot) * 0.5f);
                        const glm::vec3 b_cap_c = face1 + y * ((y_top + y_bot) * 0.5f);
                        const glm::vec4 edge_col(kEdgeRgb, 0.90f * cam_alpha);
                        for (size_t i = 0; i < 8; ++i) {
                            const size_t j = (i + 1) % 8;
                            emit_solid_tri(f_cap_c, f_pts[i], f_pts[j], body_center, light_dir, kBodyRgb, 0.95f);
                            emit_solid_tri(b_cap_c, b_pts[i], b_pts[j], body_center, light_dir, kBodyRgb, 0.95f);
                            emit_solid_quad(f_pts[i], f_pts[j], b_pts[j], b_pts[i], body_center, light_dir, kBodyRgb, 0.95f);
                            addProjectedOverlayLine(params, panel, settings, f_pts[i], f_pts[j], edge_col, 1.35f, true);
                            addProjectedOverlayLine(params, panel, settings, b_pts[i], b_pts[j], edge_col, 1.35f, true);
                            addProjectedOverlayLine(params, panel, settings, f_pts[i], b_pts[i], edge_col, 1.15f, true);
                        }
                        // Crisp top orientation tick (or LiDAR puck when a LiDAR rig uses back-to-back fisheyes).
                        if (overlay.has_lidar) {
                            const glm::vec3 lid_bot = o + y * y_top;
                            const glm::vec3 lid_top = lid_bot - y * (S * 0.38f);
                            const float lid_r = S * 0.30f;
                            draw_cylinder_body(lid_bot, lid_top, z, x, lid_r, 16, light_dir, true);
                            const glm::vec3 lid_mid = (lid_bot + lid_top) * 0.5f;
                            for (int i = 0; i < 12; ++i) {
                                const float a = static_cast<float>(i) * (2.0f * glm::pi<float>() / 12.0f);
                                const glm::vec3 p = lid_mid + (z * std::cos(a) + x * std::sin(a)) * (lid_r * 1.02f);
                                appendProjectedCircle(params, panel, settings, p, 1.3f,
                                                      glm::vec4(kNeutral, 0.65f * cam_alpha), true);
                            }
                        } else {
                            addProjectedOverlayLine(params, panel, settings,
                                                    o + y * y_top, o + y * (y_top - S * 0.22f),
                                                    glm::vec4(kEdgeRgb, 0.90f * cam_alpha), 1.1f, true);
                        }

                        draw_face_lens(near_idx);
                    }
                } else if (multi_lens) {
                    // Multi-lens rig: aligned stereo bar OR arbitrary hub + struts, plus optional LiDAR puck.
                    glm::vec3 centroid(0.0f);
                    glm::vec3 f_mean(0.0f);
                    glm::vec3 d_mean(0.0f);
                    for (const auto& fr : overlay.live_frustums) {
                        centroid += fr.center;
                        f_mean += fr.forward;
                        d_mean += fr.down;
                    }
                    centroid /= static_cast<float>(overlay.live_frustums.size());
                    f_mean = safe_normalize(f_mean, overlay.live_frustums.front().forward);
                    d_mean = safe_normalize(d_mean - f_mean * glm::dot(d_mean, f_mean), overlay.live_frustums.front().down);
                    float bmin = std::numeric_limits<float>::max();
                    bool all_aligned = true;
                    for (size_t i = 0; i < overlay.live_frustums.size(); ++i) {
                        if (glm::dot(overlay.live_frustums[i].forward, f_mean) <= 0.85f)
                            all_aligned = false;
                        for (size_t j = i + 1; j < overlay.live_frustums.size(); ++j)
                            bmin = std::min(bmin, glm::length(overlay.live_frustums[i].center - overlay.live_frustums[j].center));
                    }
                    const float s_lens = std::clamp(0.45f * bmin, S * 0.35f, S * 0.85f);
                    const glm::vec3 rig_r = safe_normalize(glm::cross(d_mean, f_mean), overlay.live_frustums.front().right);
                    const glm::vec3 light_dir = key_light_for(rig_r, d_mean, f_mean);

                    if (show_body) {
                        if (all_aligned && bmin < unit * 1.5f) {
                            const glm::vec3 b_axis = safe_normalize(
                                overlay.live_frustums.back().center - overlay.live_frustums.front().center, rig_r);
                            float min_proj = 0.0f, max_proj = 0.0f;
                            for (const auto& fr : overlay.live_frustums) {
                                const float p = glm::dot(fr.center - centroid, b_axis);
                                min_proj = std::min(min_proj, p);
                                max_proj = std::max(max_proj, p);
                            }
                            const float half_bar = 0.5f * (max_proj - min_proj) + S * 0.30f;
                            const glm::vec3 bar_c = centroid + b_axis * (0.5f * (min_proj + max_proj)) - f_mean * (S * 0.28f);
                            const glm::vec3 bar_d = safe_normalize(d_mean - b_axis * glm::dot(d_mean, b_axis), d_mean);
                            const glm::vec3 bar_f = safe_normalize(glm::cross(b_axis, bar_d), f_mean);
                            draw_box_body(bar_c, b_axis, bar_d, bar_f, half_bar, S * 0.22f, S * 0.17f, light_dir);
                            addProjectedOverlayLine(params, panel, settings,
                                                    overlay.live_frustums.front().center,
                                                    overlay.live_frustums.back().center,
                                                    glm::vec4(kEdgeRgb, 0.55f * cam_alpha), 1.0f, true);
                        } else {
                            // Compact graphite octahedron hub + struts to each lens back.
                            const float hr = S * 0.22f;
                            const glm::vec3 v[6] = {
                                centroid + rig_r * hr,
                                centroid - rig_r * hr,
                                centroid - d_mean * hr,
                                centroid + d_mean * hr,
                                centroid + f_mean * hr,
                                centroid - f_mean * hr,
                            };
                            constexpr std::array<std::array<int, 3>, 8> kOct = {{
                                {0, 2, 4},
                                {4, 2, 1},
                                {1, 2, 5},
                                {5, 2, 0},
                                {4, 3, 0},
                                {1, 3, 4},
                                {5, 3, 1},
                                {0, 3, 5},
                            }};
                            for (const auto& f : kOct)
                                emit_solid_tri(v[f[0]], v[f[1]], v[f[2]], centroid, light_dir, kBodyRgb, 0.94f);
                            for (const auto& fr : overlay.live_frustums) {
                                addProjectedOverlayLine(params, panel, settings,
                                                        centroid, fr.center - fr.forward * (s_lens * 0.45f),
                                                        glm::vec4(kEdgeRgb, 0.85f * cam_alpha), 1.1f, true);
                            }
                        }

                        if (overlay.has_lidar) {
                            const glm::vec3 lid_bot = centroid - d_mean * (S * 0.24f);
                            const glm::vec3 lid_top = centroid - d_mean * (S * 0.58f);
                            const float lid_r = S * 0.30f;
                            draw_cylinder_body(lid_bot, lid_top, rig_r, f_mean, lid_r, 16, light_dir, true);
                            const glm::vec3 lid_mid = (lid_bot + lid_top) * 0.5f;
                            for (int i = 0; i < 12; ++i) {
                                const float a = static_cast<float>(i) * (2.0f * glm::pi<float>() / 12.0f);
                                const glm::vec3 p = lid_mid + (rig_r * std::cos(a) + f_mean * std::sin(a)) * (lid_r * 1.02f);
                                appendProjectedCircle(params, panel, settings, p, 1.3f, glm::vec4(kNeutral, 0.65f * cam_alpha), true);
                            }
                        }
                    }

                    // Sort lenses back-to-front so nearer lenses cleanly occlude farther ones.
                    std::vector<size_t> order(overlay.live_frustums.size());
                    std::iota(order.begin(), order.end(), 0);
                    std::sort(order.begin(), order.end(), [&](const size_t a, const size_t b) {
                        const glm::vec3 da = overlay.live_frustums[a].center - view_pos;
                        const glm::vec3 db = overlay.live_frustums[b].center - view_pos;
                        return glm::dot(da, da) > glm::dot(db, db);
                    });
                    for (const size_t idx : order) {
                        const auto& fr = overlay.live_frustums[idx];
                        draw_single_lens_glyph(fr, s_lens, fr.lens_index == 0 ? 1.0f : 0.78f);
                    }
                } else {
                    const auto& fr = overlay.live_frustums.front();
                    draw_single_lens_glyph(fr, S, 1.0f);
                    if (overlay.has_lidar && show_body) {
                        const glm::vec3 light_dir = key_light_for(fr.right, fr.down, fr.forward);
                        const glm::vec3 lid_bot = fr.center - fr.down * (S * 0.36f);
                        const glm::vec3 lid_top = fr.center - fr.down * (S * 0.70f);
                        const float lid_r = S * 0.30f;
                        draw_cylinder_body(lid_bot, lid_top, fr.right, fr.forward, lid_r, 16, light_dir, true);
                        const glm::vec3 lid_mid = (lid_bot + lid_top) * 0.5f;
                        for (int i = 0; i < 12; ++i) {
                            const float a = static_cast<float>(i) * (2.0f * glm::pi<float>() / 12.0f);
                            const glm::vec3 p =
                                lid_mid + (fr.right * std::cos(a) + fr.forward * std::sin(a)) * (lid_r * 1.02f);
                            appendProjectedCircle(params, panel, settings, p, 1.3f,
                                                  glm::vec4(kNeutral, 0.65f * cam_alpha), true);
                        }
                    }
                }
            }

            // 4. Paired emerald loop-closure endpoint cues + fleeting thin connecting line (~1.05 s fade).
            if (overlay.options.show_loop_rings && !overlay.loop_cues.empty()) {
                const double now_s = std::chrono::duration<double>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count();
                const auto draw_endpoint_pulse = [&](const glm::vec3& pos, const float progress, const bool steady) {
                    const float fade = steady ? 0.92f : std::pow(std::clamp(1.0f - progress, 0.0f, 1.0f), 1.35f);
                    if (fade <= 0.02f)
                        return;
                    const float ring_r = steady ? 9.5f : glm::mix(5.0f, 14.5f, progress);
                    const float core_r = steady ? 3.2f : glm::mix(3.6f, 1.8f, progress);
                    const float alpha = fade * trans_alpha;
                    appendProjectedRing(params, panel, settings, pos, ring_r, 1.8f,
                                        glm::vec4(0.20f, 0.96f, 0.64f, 0.88f * alpha), true);
                    appendProjectedCircle(params, panel, settings, pos, core_r,
                                          glm::vec4(0.55f, 1.00f, 0.80f, 0.95f * alpha), true);
                };

                for (const auto& cue : overlay.loop_cues) {
                    if (cue.persistent_hover) {
                        if (cue.has_paired_endpoints) {
                            addProjectedOverlayLine(params, panel, settings, cue.earlier_pos, cue.current_pos,
                                                    glm::vec4(0.22f, 0.96f, 0.64f, 0.72f * trans_alpha), 1.6f, true);
                            draw_endpoint_pulse(cue.earlier_pos, 0.25f, true);
                        }
                        draw_endpoint_pulse(cue.current_pos, 0.25f, true);
                        continue;
                    }
                    const double dt = now_s - cue.start_sec;
                    const double dur = std::max(0.25, static_cast<double>(cue.duration_sec));
                    if (dt < 0.0 || dt > dur)
                        continue;
                    const float p_early = static_cast<float>(std::clamp(dt / dur, 0.0, 1.0));
                    const float p_curr = static_cast<float>(std::clamp((dt - 0.12) / std::max(0.2, dur - 0.12), 0.0, 1.0));
                    if (cue.has_paired_endpoints) {
                        const float line_fade = std::pow(1.0f - p_early, 1.4f) * trans_alpha;
                        if (line_fade > 0.02f) {
                            addProjectedOverlayLine(params, panel, settings, cue.earlier_pos, cue.current_pos,
                                                    glm::vec4(0.20f, 0.96f, 0.64f, 0.56f * line_fade), 1.35f, true);
                        }
                        draw_endpoint_pulse(cue.earlier_pos, p_early, false);
                        if (dt >= 0.10)
                            draw_endpoint_pulse(cue.current_pos, p_curr, false);
                    } else {
                        draw_endpoint_pulse(cue.current_pos, p_early, false);
                    }
                }
            }

            // 5. Crisp timeline hover marker ring on the 3D trajectory.
            if (overlay.timeline_hover_point.has_value()) {
                const glm::vec3& hp = *overlay.timeline_hover_point;
                appendProjectedRing(params, panel, settings, hp, 6.8f, 1.7f,
                                    glm::vec4(0.82f, 0.95f, 1.00f, 0.94f * trans_alpha), true);
                appendProjectedCircle(params, panel, settings, hp, 2.2f,
                                      glm::vec4(1.00f, 1.00f, 1.00f, 0.96f * trans_alpha), true);
            }
        }

        [[nodiscard]] std::array<glm::vec3, 8> boxCorners(const glm::vec3& min,
                                                          const glm::vec3& max,
                                                          const glm::mat4& box_to_world) {
            const std::array local{
                glm::vec3(min.x, min.y, min.z),
                glm::vec3(max.x, min.y, min.z),
                glm::vec3(max.x, max.y, min.z),
                glm::vec3(min.x, max.y, min.z),
                glm::vec3(min.x, min.y, max.z),
                glm::vec3(max.x, min.y, max.z),
                glm::vec3(max.x, max.y, max.z),
                glm::vec3(min.x, max.y, max.z),
            };
            std::array<glm::vec3, 8> world{};
            for (size_t i = 0; i < local.size(); ++i) {
                world[i] = glm::vec3(box_to_world * glm::vec4(local[i], 1.0f));
            }
            return world;
        }

        void appendProjectedBox(VulkanViewportPassParams& params,
                                const VulkanGuidePanelTarget& panel,
                                const RenderSettings& settings,
                                const glm::vec3& min,
                                const glm::vec3& max,
                                const glm::mat4& box_to_world,
                                const glm::vec4& color,
                                const float thickness) {
            constexpr std::array<std::pair<int, int>, 12> edges{{
                {0, 1},
                {1, 2},
                {2, 3},
                {3, 0},
                {4, 5},
                {5, 6},
                {6, 7},
                {7, 4},
                {0, 4},
                {1, 5},
                {2, 6},
                {3, 7},
            }};

            const auto corners = boxCorners(min, max, box_to_world);
            for (const auto& [a, b] : edges) {
                addProjectedOverlayLine(params, panel, settings,
                                        corners[static_cast<size_t>(a)],
                                        corners[static_cast<size_t>(b)],
                                        color, thickness);
            }
        }

        [[nodiscard]] glm::vec4 cropGuideColor(const glm::vec3& base_color,
                                               const bool inverse,
                                               const float flash) {
            const glm::vec3 inverse_color(1.0f, 0.2f, 0.2f);
            const glm::vec3 color = glm::mix(inverse ? inverse_color : base_color,
                                             glm::vec3(1.0f),
                                             std::clamp(flash, 0.0f, 1.0f));
            return glm::vec4(color, 0.95f);
        }

        struct ThumbnailPlacement {
            std::uintptr_t texture_id = 0;
            glm::vec2 uv_min{0.0f};
            glm::vec2 uv_max{1.0f};
        };

        class CameraThumbnailCache {
        public:
            static constexpr int kThumbnailSize = 128;

            void beginFrame() {
                std::lock_guard lock(mutex_);
                ++frame_counter_;
            }

            void beginDataset(const void* scene_identity, const std::uint64_t camera_generation) {
                std::lock_guard lock(mutex_);
                if (dataset_scene_identity_ == scene_identity &&
                    dataset_camera_generation_ == camera_generation) {
                    return;
                }
                clearLocked();
                dataset_scene_identity_ = scene_identity;
                dataset_camera_generation_ = camera_generation;
            }

            void clear() {
                std::lock_guard lock(mutex_);
                clearLocked();
                dataset_scene_identity_ = nullptr;
                dataset_camera_generation_ = 0;
            }

            void maybeLogDecodeSummary() {
                std::uint64_t exif_count = 0;
                std::uint64_t decoded_count = 0;
                {
                    std::lock_guard lock(mutex_);
                    if (summary_logged_ || decoded_count_ == 0 || !load_queue_.empty() ||
                        !ready_queue_.empty()) {
                        return;
                    }
                    for (const auto& [_, entry] : entries_) {
                        if (entry.state == State::Queued || entry.state == State::Loading ||
                            entry.state == State::UploadReady) {
                            return;
                        }
                    }
                    summary_logged_ = true;
                    exif_count = exif_count_;
                    decoded_count = decoded_count_;
                }
                LOG_DEBUG("Camera thumbnail decode summary: {} from EXIF thumbnails, {} from image decode",
                          exif_count, decoded_count - exif_count);
            }

            void clearLocked() {
                ++atlas_generation_;
                load_queue_.clear();
                ready_queue_.clear();
                entries_.clear();
                pages_.clear();
                exif_count_ = 0;
                decoded_count_ = 0;
                summary_logged_ = false;
                cv_.notify_all();
            }

            bool request(const lfs::core::Camera& camera) {
                const int uid = camera.uid();
                if (uid < 0) {
                    return false;
                }

                const std::filesystem::path path = camera.image_path();
                const std::string path_key = lfs::core::path_to_utf8(path);
                if (path_key.empty()) {
                    markFailed(uid, path_key, std::numeric_limits<uint64_t>::max());
                    return false;
                }

                {
                    std::lock_guard lock(mutex_);
                    ensureWorkersLocked();

                    Entry& entry = entries_[uid];
                    if (entry.path_key != path_key) {
                        releaseSlotLocked(entry);
                        entry = Entry{};
                        entry.path_key = path_key;
                    }
                    const bool waiting = entry.state == State::Queued ||
                                         entry.state == State::Loading ||
                                         entry.state == State::UploadReady;
                    if (entry.state == State::Ready || waiting) {
                        return false;
                    }
                    if (entry.state == State::Failed &&
                        entry.retry_frame > frame_counter_) {
                        return false;
                    }
                }

                std::lock_guard lock(mutex_);
                Entry& entry = entries_[uid];
                if (entry.path_key != path_key) {
                    releaseSlotLocked(entry);
                    entry = Entry{};
                    entry.path_key = path_key;
                }
                const bool waiting = entry.state == State::Queued ||
                                     entry.state == State::Loading ||
                                     entry.state == State::UploadReady;
                if (entry.state == State::Ready || waiting ||
                    (entry.state == State::Failed && entry.retry_frame > frame_counter_)) {
                    return false;
                }
                entry.state = State::Queued;
                // Keep generations unique even if pruneTo erases an entry and
                // the same UID re-enters the visible window before its old
                // worker finishes.
                entry.generation = ++generation_serial_;
                const Task task{
                    .uid = uid,
                    .path = path,
                    .path_key = path_key,
                    .generation = entry.generation,
                };
                load_queue_.push_back(task);
                cv_.notify_one();
                return true;
            }

            void reprioritize(const std::vector<int>& ordered_uids) {
                std::lock_guard lock(mutex_);
                std::unordered_map<int, size_t> rank;
                rank.reserve(ordered_uids.size());
                for (size_t index = 0; index < ordered_uids.size(); ++index)
                    rank.emplace(ordered_uids[index], index);
                std::stable_sort(load_queue_.begin(), load_queue_.end(), [&](const Task& lhs, const Task& rhs) {
                    const auto lhs_rank = rank.find(lhs.uid);
                    const auto rhs_rank = rank.find(rhs.uid);
                    const size_t lhs_value = lhs_rank == rank.end() ? ordered_uids.size() : lhs_rank->second;
                    const size_t rhs_value = rhs_rank == rank.end() ? ordered_uids.size() : rhs_rank->second;
                    return lhs_value < rhs_value;
                });
                cv_.notify_all();
            }

            std::optional<ThumbnailPlacement> placement(const int uid) {
                std::lock_guard lock(mutex_);
                const auto it = entries_.find(uid);
                if (it == entries_.end() ||
                    it->second.state != State::Ready ||
                    it->second.page_index < 0 ||
                    it->second.slot < 0 ||
                    static_cast<size_t>(it->second.page_index) >= pages_.size()) {
                    return std::nullopt;
                }
                const AtlasPage& page = pages_[static_cast<size_t>(it->second.page_index)];
                const std::uintptr_t texture_id = page.texture.textureId();
                if (texture_id == 0) {
                    return std::nullopt;
                }
                auto [uv_min, uv_max] = slotUv(it->second.slot);
                return ThumbnailPlacement{
                    .texture_id = texture_id,
                    .uv_min = uv_min,
                    .uv_max = uv_max,
                };
            }

            bool processReadyUploads() {
                constexpr auto kUploadTimeBudget = std::chrono::milliseconds(2);
                constexpr size_t kUploadByteBudget = 8u * 1024u * 1024u;
                const auto upload_started = std::chrono::steady_clock::now();
                struct PendingUpload {
                    Decoded decoded;
                    int page_index = -1;
                    int slot = -1;
                };

                std::vector<PendingUpload> pending;
                std::vector<CameraThumbnailUploadCandidate> candidates;
                size_t upload_bytes = 0;
                bool progressed = false;
                while (true) {
                    if (!pending.empty() &&
                        std::chrono::steady_clock::now() - upload_started >= kUploadTimeBudget) {
                        break;
                    }
                    Decoded decoded;
                    int page_index = -1;
                    int slot = -1;
                    {
                        std::lock_guard lock(mutex_);
                        if (ready_queue_.empty()) {
                            break;
                        }
                        const Decoded& next = ready_queue_.front();
                        const size_t next_bytes = static_cast<size_t>(next.width) *
                                                  static_cast<size_t>(next.height) * 4u;
                        if (next_bytes == 0 || next_bytes > kUploadByteBudget) {
                            decoded = std::move(ready_queue_.front());
                            ready_queue_.pop_front();
                            cv_.notify_all();
                            const auto it = entries_.find(decoded.uid);
                            if (it != entries_.end() &&
                                it->second.path_key == decoded.path_key &&
                                it->second.generation == decoded.generation &&
                                it->second.state == State::UploadReady) {
                                it->second.state = State::Failed;
                                it->second.retry_frame = frame_counter_ + kUploadRetryFrames;
                            }
                            progressed = true;
                            continue;
                        }
                        if (!pending.empty() && next_bytes > kUploadByteBudget - upload_bytes) {
                            break;
                        }
                        decoded = std::move(ready_queue_.front());
                        ready_queue_.pop_front();
                        cv_.notify_all();
                        const auto it = entries_.find(decoded.uid);
                        if (it == entries_.end() ||
                            it->second.path_key != decoded.path_key ||
                            it->second.generation != decoded.generation ||
                            it->second.state != State::UploadReady) {
                            progressed = true;
                            continue;
                        }
                        Entry& entry = it->second;
                        if (!allocateSlotLocked(entry)) {
                            entry.state = State::Failed;
                            entry.retry_frame = frame_counter_ + kUploadRetryFrames;
                            progressed = true;
                            continue;
                        }
                        page_index = entry.page_index;
                        slot = entry.slot;
                    }
                    upload_bytes += static_cast<size_t>(decoded.width) *
                                    static_cast<size_t>(decoded.height) * 4u;
                    candidates.push_back(CameraThumbnailUploadCandidate{
                        .page_index = page_index,
                        .byte_size = static_cast<size_t>(decoded.width) *
                                     static_cast<size_t>(decoded.height) * 4u,
                    });
                    pending.push_back(PendingUpload{
                        .decoded = std::move(decoded),
                        .page_index = page_index,
                        .slot = slot,
                    });
                    progressed = true;
                }

                const auto batches = batchCameraThumbnailUploads(candidates, kUploadByteBudget);
                const auto requeueUnprocessed = [&](const size_t first_batch) {
                    std::lock_guard lock(mutex_);
                    for (size_t batch_index = batches.size(); batch_index-- > first_batch;) {
                        const auto& batch = batches[batch_index];
                        for (size_t candidate_index = batch.candidate_indices.size(); candidate_index-- > 0;) {
                            Decoded& decoded = pending[batch.candidate_indices[candidate_index]].decoded;
                            const auto it = entries_.find(decoded.uid);
                            if (it == entries_.end() ||
                                it->second.path_key != decoded.path_key ||
                                it->second.generation != decoded.generation) {
                                continue;
                            }
                            releaseSlotLocked(it->second);
                            ready_queue_.push_front(std::move(decoded));
                        }
                    }
                    cv_.notify_all();
                };

                for (size_t batch_index = 0; batch_index < batches.size(); ++batch_index) {
                    const auto& batch = batches[batch_index];
                    std::vector<VulkanUiTexture::Region> regions;
                    regions.reserve(batch.candidate_indices.size());
                    for (const size_t candidate_index : batch.candidate_indices) {
                        const PendingUpload& upload = pending[candidate_index];
                        const int slot_x = (upload.slot % kAtlasSlotsPerAxis) * kThumbnailSize;
                        const int slot_y = (upload.slot / kAtlasSlotsPerAxis) * kThumbnailSize;
                        regions.push_back(VulkanUiTexture::Region{
                            .pixels = upload.decoded.pixels.data(),
                            .texture_width = kAtlasTextureSize,
                            .texture_height = kAtlasTextureSize,
                            .x = slot_x,
                            .y = slot_y,
                            .width = upload.decoded.width,
                            .height = upload.decoded.height,
                            .channels = upload.decoded.channels,
                        });
                    }

                    const bool uploaded =
                        pages_[static_cast<size_t>(batch.page_index)].texture.uploadRegions(regions);
                    {
                        std::lock_guard lock(mutex_);
                        for (const size_t candidate_index : batch.candidate_indices) {
                            const Decoded& decoded = pending[candidate_index].decoded;
                            const auto it = entries_.find(decoded.uid);
                            if (it == entries_.end() ||
                                it->second.path_key != decoded.path_key ||
                                it->second.generation != decoded.generation) {
                                continue;
                            }
                            if (uploaded) {
                                it->second.state = State::Ready;
                                it->second.retry_frame = 0;
                            } else {
                                releaseSlotLocked(it->second);
                                it->second.state = State::Failed;
                                it->second.retry_frame = frame_counter_ + kUploadRetryFrames;
                            }
                        }
                        if (uploaded)
                            ++atlas_generation_;
                    }
                    const bool time_budget_reached =
                        std::chrono::steady_clock::now() - upload_started >= kUploadTimeBudget;
                    if (time_budget_reached)
                        requeueUnprocessed(batch_index + 1);
                    if (time_budget_reached)
                        break;
                }
                return progressed;
            }

            bool hasReadyUploads() const {
                std::lock_guard lock(mutex_);
                return !ready_queue_.empty();
            }

            bool hasPendingWork() const {
                std::lock_guard lock(mutex_);
                if (!load_queue_.empty() || !ready_queue_.empty()) {
                    return true;
                }
                for (const auto& [_, entry] : entries_) {
                    if (entry.state == State::Queued ||
                        entry.state == State::Loading ||
                        entry.state == State::UploadReady) {
                        return true;
                    }
                }
                return false;
            }

            void pruneTo(const std::unordered_set<int>& active_uids) {
                {
                    std::lock_guard lock(mutex_);
                    bool changed = false;
                    for (auto it = entries_.begin(); it != entries_.end();) {
                        if (active_uids.contains(it->first)) {
                            ++it;
                            continue;
                        }
                        changed = true;
                        releaseSlotLocked(it->second);
                        it = entries_.erase(it);
                    }
                    for (size_t page_index = 0; page_index < pages_.size();) {
                        if (pages_[page_index].live_slots != 0) {
                            ++page_index;
                            continue;
                        }
                        const size_t last_index = pages_.size() - 1;
                        if (page_index != last_index) {
                            pages_[page_index] = std::move(pages_.back());
                            for (auto& [_, entry] : entries_) {
                                if (entry.page_index == static_cast<int>(last_index))
                                    entry.page_index = static_cast<int>(page_index);
                            }
                        }
                        pages_.pop_back();
                        changed = true;
                    }
                    if (changed)
                        ++atlas_generation_;
                    cv_.notify_all();
                }
            }

            [[nodiscard]] std::uint64_t atlasGeneration() const {
                std::lock_guard lock(mutex_);
                return atlas_generation_;
            }

            void resolvePlacements(const std::vector<int>& uids,
                                   std::vector<int>& indices,
                                   std::vector<ThumbnailPlacement>& placements) const {
                std::lock_guard lock(mutex_);
                indices.assign(uids.size(), -1);
                placements.resize(uids.size());
                for (size_t i = 0; i < uids.size(); ++i) {
                    const auto it = entries_.find(uids[i]);
                    if (it == entries_.end() ||
                        it->second.state != State::Ready ||
                        it->second.page_index < 0 ||
                        it->second.slot < 0 ||
                        static_cast<size_t>(it->second.page_index) >= pages_.size()) {
                        continue;
                    }
                    const AtlasPage& page = pages_[static_cast<size_t>(it->second.page_index)];
                    const std::uintptr_t texture_id = page.texture.textureId();
                    if (texture_id == 0)
                        continue;
                    const auto [uv_min, uv_max] = slotUv(it->second.slot);
                    placements[i] = ThumbnailPlacement{
                        .texture_id = texture_id,
                        .uv_min = uv_min,
                        .uv_max = uv_max,
                    };
                    indices[i] = static_cast<int>(i);
                }
            }

        private:
            enum class State {
                Empty,
                Queued,
                Loading,
                UploadReady,
                Ready,
                Failed,
            };

            struct Entry {
                std::string path_key;
                State state = State::Empty;
                uint64_t generation = 0;
                uint64_t retry_frame = 0;
                int page_index = -1;
                int slot = -1;
            };

            struct AtlasPage {
                VulkanUiTexture texture;
                std::vector<int> free_slots;
                int next_slot = 0;
                int live_slots = 0;
            };

            struct Task {
                int uid = -1;
                std::filesystem::path path;
                std::string path_key;
                uint64_t generation = 0;
            };

            struct Decoded {
                int uid = -1;
                std::string path_key;
                uint64_t generation = 0;
                std::vector<std::uint8_t> pixels;
                int width = 0;
                int height = 0;
                int channels = 0;
                bool used_exif = false;
            };

            static size_t workerCount() {
                const size_t hardware = std::thread::hardware_concurrency();
                return std::clamp(hardware / 4u, size_t{1}, size_t{4});
            }
            static constexpr uint64_t kDecodeRetryFrames = 180;
            static constexpr uint64_t kUploadRetryFrames = 60;
            static constexpr size_t kMaxPendingUploads = 32;
            static constexpr int kAtlasSlotsPerAxis = 8;
            static constexpr int kAtlasSlotsPerPage = kAtlasSlotsPerAxis * kAtlasSlotsPerAxis;
            static constexpr int kAtlasTextureSize = kThumbnailSize * kAtlasSlotsPerAxis;

            void ensureWorkersLocked() {
                if (workers_started_) {
                    return;
                }
                workers_started_ = true;
                for (size_t i = 0; i < workerCount(); ++i) {
                    std::thread([this] {
                        workerLoop();
                    }).detach();
                }
            }

            void markFailed(const int uid, const std::string& path_key, const uint64_t retry_frames) {
                std::lock_guard lock(mutex_);
                Entry& entry = entries_[uid];
                if (entry.path_key != path_key) {
                    releaseSlotLocked(entry);
                    entry = Entry{};
                    entry.path_key = path_key;
                }
                entry.state = State::Failed;
                entry.retry_frame = retry_frames == std::numeric_limits<uint64_t>::max()
                                        ? std::numeric_limits<uint64_t>::max()
                                        : frame_counter_ + retry_frames;
            }

            [[nodiscard]] bool allocateSlotLocked(Entry& entry) {
                if (entry.page_index >= 0 && entry.slot >= 0) {
                    return true;
                }

                for (size_t i = 0; i < pages_.size(); ++i) {
                    AtlasPage& page = pages_[i];
                    if (!page.free_slots.empty()) {
                        entry.page_index = static_cast<int>(i);
                        entry.slot = page.free_slots.back();
                        page.free_slots.pop_back();
                        ++page.live_slots;
                        return true;
                    }
                    if (page.next_slot < kAtlasSlotsPerPage) {
                        entry.page_index = static_cast<int>(i);
                        entry.slot = page.next_slot++;
                        ++page.live_slots;
                        return true;
                    }
                }

                pages_.emplace_back();
                AtlasPage& page = pages_.back();
                entry.page_index = static_cast<int>(pages_.size() - 1);
                entry.slot = page.next_slot++;
                page.live_slots = 1;
                return true;
            }

            void releaseSlotLocked(Entry& entry) {
                if (entry.page_index < 0 ||
                    entry.slot < 0 ||
                    static_cast<size_t>(entry.page_index) >= pages_.size()) {
                    entry.page_index = -1;
                    entry.slot = -1;
                    return;
                }
                AtlasPage& page = pages_[static_cast<size_t>(entry.page_index)];
                page.free_slots.push_back(entry.slot);
                page.live_slots = std::max(0, page.live_slots - 1);
                entry.page_index = -1;
                entry.slot = -1;
            }

            [[nodiscard]] static std::pair<glm::vec2, glm::vec2> slotUv(const int slot) {
                const int slot_x = (slot % kAtlasSlotsPerAxis) * kThumbnailSize;
                const int slot_y = (slot / kAtlasSlotsPerAxis) * kThumbnailSize;
                constexpr float kInset = 0.5f;
                const float atlas = static_cast<float>(kAtlasTextureSize);
                return {
                    glm::vec2((static_cast<float>(slot_x) + kInset) / atlas,
                              (static_cast<float>(slot_y) + kInset) / atlas),
                    glm::vec2((static_cast<float>(slot_x + kThumbnailSize) - kInset) / atlas,
                              (static_cast<float>(slot_y + kThumbnailSize) - kInset) / atlas),
                };
            }

            [[nodiscard]] static std::vector<std::uint8_t> resizeToThumbnail(
                const unsigned char* pixels,
                const int width,
                const int height,
                const int channels) {
                std::vector<std::uint8_t> resized(kThumbnailSize * kThumbnailSize * 3u);
                if (!pixels || width <= 0 || height <= 0 || channels <= 0) {
                    return {};
                }
                for (int y = 0; y < kThumbnailSize; ++y) {
                    const int src_y_unflipped =
                        std::min(static_cast<int>((static_cast<int64_t>(y) * height) / kThumbnailSize),
                                 height - 1);
                    const int src_y = height - 1 - src_y_unflipped;
                    for (int x = 0; x < kThumbnailSize; ++x) {
                        const int src_x =
                            std::min(static_cast<int>((static_cast<int64_t>(x) * width) / kThumbnailSize),
                                     width - 1);
                        const size_t src = (static_cast<size_t>(src_y) * static_cast<size_t>(width) +
                                            static_cast<size_t>(src_x)) *
                                           static_cast<size_t>(channels);
                        const size_t dst = (static_cast<size_t>(y) * kThumbnailSize +
                                            static_cast<size_t>(x)) *
                                           3u;
                        if (channels == 1) {
                            resized[dst + 0] = pixels[src];
                            resized[dst + 1] = pixels[src];
                            resized[dst + 2] = pixels[src];
                        } else {
                            resized[dst + 0] = pixels[src + 0];
                            resized[dst + 1] = pixels[src + 1];
                            resized[dst + 2] = pixels[src + 2];
                        }
                    }
                }
                return resized;
            }

            bool claimTask(Task& task) {
                std::unique_lock lock(mutex_);
                ensureWorkersLocked();
                cv_.wait(lock, [&] {
                    return !load_queue_.empty();
                });
                task = std::move(load_queue_.front());
                load_queue_.pop_front();

                const auto it = entries_.find(task.uid);
                if (it == entries_.end() ||
                    it->second.path_key != task.path_key ||
                    it->second.generation != task.generation ||
                    it->second.state != State::Queued) {
                    return false;
                }
                it->second.state = State::Loading;
                return true;
            }

            [[nodiscard]] bool taskIsStaleLocked(const Task& task) const {
                const auto it = entries_.find(task.uid);
                return it == entries_.end() ||
                       it->second.path_key != task.path_key ||
                       it->second.generation != task.generation;
            }

            static void lowerThreadPriority() noexcept {
#if defined(__linux__)
                // Linux applies this to the calling thread when the id is 0.
                (void)setpriority(PRIO_PROCESS, 0, 10);
#endif
            }

            void workerLoop() {
                lowerThreadPriority();
                while (true) {
                    Task task;
                    if (!claimTask(task)) {
                        continue;
                    }

                    Decoded decoded;
                    decoded.uid = task.uid;
                    decoded.path_key = task.path_key;
                    decoded.generation = task.generation;

                    try {
                        bool used_exif = false;
                        auto [raw_pixels, width, height, channels] =
                            lfs::core::load_image_thumbnail(task.path, kThumbnailSize, &used_exif);
                        std::unique_ptr<unsigned char, decltype(&lfs::core::free_image)> pixels(
                            raw_pixels, &lfs::core::free_image);
                        if (!pixels || width <= 0 || height <= 0 || channels <= 0) {
                            throw std::runtime_error("decoded empty image");
                        }

                        decoded.pixels = resizeToThumbnail(pixels.get(), width, height, channels);
                        if (decoded.pixels.empty()) {
                            throw std::runtime_error("thumbnail resize failed");
                        }
                        decoded.width = kThumbnailSize;
                        decoded.height = kThumbnailSize;
                        decoded.channels = 3;
                        decoded.used_exif = used_exif;

                        std::unique_lock lock(mutex_);
                        cv_.wait(lock, [&] {
                            return ready_queue_.size() < kMaxPendingUploads ||
                                   taskIsStaleLocked(task);
                        });
                        if (taskIsStaleLocked(task)) {
                            continue;
                        }
                        const auto it = entries_.find(task.uid);
                        it->second.state = State::UploadReady;
                        ++decoded_count_;
                        if (decoded.used_exif)
                            ++exif_count_;
                        ready_queue_.push_back(std::move(decoded));
                        if (auto* const gui = services().guiOrNull())
                            gui->notifyCameraThumbnailReady();
                    } catch (const std::exception& e) {
                        std::lock_guard lock(mutex_);
                        const auto it = entries_.find(task.uid);
                        if (it != entries_.end() &&
                            it->second.path_key == task.path_key &&
                            it->second.generation == task.generation) {
                            it->second.state = State::Failed;
                            it->second.retry_frame = frame_counter_ + kDecodeRetryFrames;
                            LOG_DEBUG("Camera thumbnail load failed for '{}': {}", task.path_key, e.what());
                        }
                    }
                }
            }

            mutable std::mutex mutex_;
            std::condition_variable cv_;
            std::deque<Task> load_queue_;
            std::deque<Decoded> ready_queue_;
            std::unordered_map<int, Entry> entries_;
            std::vector<AtlasPage> pages_;
            uint64_t frame_counter_ = 0;
            uint64_t generation_serial_ = 0;
            uint64_t atlas_generation_ = 0;
            const void* dataset_scene_identity_ = nullptr;
            std::uint64_t dataset_camera_generation_ = 0;
            std::uint64_t exif_count_ = 0;
            std::uint64_t decoded_count_ = 0;
            bool summary_logged_ = false;
            bool workers_started_ = false;
        };

        CameraThumbnailCache& cameraThumbnailCache() {
            static auto* const cache = new CameraThumbnailCache();
            return *cache;
        }

        [[nodiscard]] std::optional<glm::mat4> cameraVisualizerTransform(
            const lfs::core::Camera& camera,
            const glm::mat4& scene_transform) {
            const auto& rotation_tensor = camera.R();
            const auto& translation_tensor = camera.T();
            if (!rotation_tensor.is_valid() || !translation_tensor.is_valid()) {
                return std::nullopt;
            }
            if (rotation_tensor.dtype() != lfs::core::DataType::Float32 ||
                translation_tensor.dtype() != lfs::core::DataType::Float32 ||
                rotation_tensor.numel() < 9 || translation_tensor.numel() < 3) {
                return std::nullopt;
            }

            const auto host_data = [](const core::Tensor& tensor, std::optional<core::Tensor>& host) -> const float* {
                if (tensor.device() == core::Device::CPU)
                    return tensor.ptr<float>();
                host.emplace(tensor.cpu());
                return host->ptr<float>();
            };
            std::optional<core::Tensor> rotation_host, translation_host;
            const float* const rotation = host_data(rotation_tensor, rotation_host);
            const float* const translation = host_data(translation_tensor, translation_host);
            if (!rotation || !translation) {
                return std::nullopt;
            }

            glm::mat4 world_to_camera(1.0f);
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 3; ++col) {
                    world_to_camera[col][row] = rotation[row * 3 + col];
                }
                world_to_camera[3][row] = translation[row];
            }

            return scene_transform * glm::inverse(world_to_camera) *
                   lfs::rendering::DATA_TO_VISUALIZER_CAMERA_AXES_4;
        }

        [[nodiscard]] std::span<const glm::mat4> resolveCameraSceneTransforms(
            const SceneManager& scene_manager,
            const SceneRenderState* scene_state,
            const size_t camera_count,
            std::vector<glm::mat4>& transforms) {
            if (scene_state && scene_state->camera_scene_transforms.size() == camera_count) {
                return scene_state->camera_scene_transforms;
            }

            transforms = scene_manager.getScene().getVisibleCameraSceneTransforms();
            if (transforms.size() != camera_count) {
                transforms.assign(camera_count, glm::mat4(1.0f));
            }
            for (auto& transform : transforms) {
                transform = lfs::rendering::dataWorldTransformToVisualizerWorld(transform);
            }
            return transforms;
        }

        // Frustums close to the eye fade out so they do not fill the view. A parallel
        // projection draws them at one size wherever its eye sits on the view axis, so
        // there the distance says nothing and they stay opaque.
        [[nodiscard]] float cameraFrustumVisibilityAlpha(const glm::vec3& camera_position,
                                                         const glm::vec3& view_position,
                                                         const float scale,
                                                         const bool disabled,
                                                         const bool orthographic) {
            if (orthographic)
                return disabled ? 0.4f : 1.0f;
            constexpr float kFadeStartMultiplier = 5.0f;
            constexpr float kFadeEndMultiplier = 0.2f;
            constexpr float kMinVisibleMultiplier = 0.1f;
            constexpr float kMinVisibleAlpha = 0.05f;

            const float safe_scale = std::max(scale, 0.0f);
            const float fade_start = kFadeStartMultiplier * safe_scale;
            const float fade_end = kFadeEndMultiplier * safe_scale;
            const float min_visible = kMinVisibleMultiplier * safe_scale;
            const float distance = glm::length(camera_position - view_position);

            float alpha = 1.0f;
            if (distance < min_visible) {
                alpha = 0.0f;
            } else if (distance < fade_end) {
                alpha = kMinVisibleAlpha;
            } else if (distance < fade_start && fade_start > fade_end) {
                const float t = (distance - fade_end) / (fade_start - fade_end);
                alpha = kMinVisibleAlpha + (1.0f - kMinVisibleAlpha) * (t * t * (3.0f - 2.0f * t));
            }
            if (disabled) {
                alpha *= 0.4f;
            }
            return alpha;
        }

        [[nodiscard]] float cameraThumbnailOpacity(const glm::vec4& wire_color, const bool disabled) {
            // Training-disabled wires are faded twice (0.4 * 0.5). Keep the
            // photograph readable; training state is still shown by the outline.
            return std::clamp(wire_color.a * (disabled ? 5.0f : 1.0f) * 0.8f, 0.0f, 0.8f);
        }

        [[nodiscard]] std::optional<glm::mat4> cameraFrustumModelMatrix(
            const lfs::core::Camera& camera,
            const lfs::core::CameraLensSpec& spec,
            const glm::mat4& visualizer_camera_to_world,
            const float scale) {
            // The camera representation reflects the calibrated lens model rather
            // than the resolution selected for loading training images. Undistortion
            // updates these calibration dimensions and FoVy together, while
            // training downscaling only changes operational decode dimensions.
            const int calibration_width = camera.camera_width();
            const int calibration_height = camera.camera_height();
            if (calibration_width <= 0 || calibration_height <= 0 || scale <= 0.0f) {
                return std::nullopt;
            }

            const auto model_type = camera.camera_model_type();
            const bool requires_fov =
                model_type != lfs::core::CameraModelType::EQUIRECTANGULAR &&
                model_type != lfs::core::CameraModelType::ORTHO;
            if (requires_fov && camera.FoVy() <= 0.0f) {
                return std::nullopt;
            }

            return lfs::core::cameraLensModelMatrix(spec, visualizer_camera_to_world, scale);
        }

        struct CachedCameraFrustum {
            std::optional<glm::mat4> visualizer_camera_to_world;
            std::optional<glm::mat4> model;
            lfs::core::CameraLensSpec lens_spec{};
            std::array<double, 12> fisheye_distortion{};
            int fisheye_distortion_count = 0;
        };

        class CameraFrustumCache {
        public:
            void begin(const lfs::core::Scene& scene, const std::uint64_t scene_generation,
                       const float frustum_scale) {
                if (scene_ == &scene && scene_generation_ == scene_generation &&
                    scale_ == frustum_scale) {
                    return;
                }
                scene_ = &scene;
                scene_generation_ = scene_generation;
                scale_ = frustum_scale;
                entries_.clear();
            }

            void clear() {
                scene_ = nullptr;
                scene_generation_ = 0;
                scale_ = 0.0f;
                entries_.clear();
            }

            [[nodiscard]] bool contains(const int uid) const {
                return entries_.contains(uid);
            }

            [[nodiscard]] const CachedCameraFrustum& getOrBuild(
                const lfs::core::Camera& camera,
                const glm::mat4& scene_transform) {
                const auto [it, inserted] = entries_.try_emplace(camera.uid());
                if (inserted) {
                    it->second.visualizer_camera_to_world =
                        cameraVisualizerTransform(camera, scene_transform);
                    if (it->second.visualizer_camera_to_world) {
                        const auto model = camera.camera_model_type();
                        std::array<float, 12> dist_f{};
                        if (lfs::core::cameraLensShapeForModel(model) == lfs::core::CameraLensShape::Fisheye) {
                            it->second.fisheye_distortion_count = lfs::core::packCameraDistortionFromTensors(
                                camera.camera_model_type(),
                                camera.radial_distortion(),
                                camera.tangential_distortion(),
                                dist_f);
                            for (int d = 0; d < 12; ++d) {
                                it->second.fisheye_distortion[static_cast<std::size_t>(d)] =
                                    static_cast<double>(dist_f[static_cast<std::size_t>(d)]);
                            }
                        }
                        it->second.lens_spec = lfs::core::computeCameraLensSpec(
                            model, camera.camera_width(), camera.camera_height(),
                            camera.focal_x(), camera.focal_y(), camera.center_x(), camera.center_y(),
                            dist_f.data(), it->second.fisheye_distortion_count, camera.FoVx(), camera.FoVy());
                        it->second.model = cameraFrustumModelMatrix(
                            camera, it->second.lens_spec, *it->second.visualizer_camera_to_world,
                            cameraFrustumStyle(camera).displayScale(scale_));
                    }
                }
                return it->second;
            }

        private:
            const lfs::core::Scene* scene_ = nullptr;
            std::uint64_t scene_generation_ = 0;
            float scale_ = 0.0f;
            std::unordered_map<int, CachedCameraFrustum> entries_;
        };

        CameraFrustumCache& cameraFrustumCache() {
            // Scene::renderGeneration() increments for node transforms and
            // visibility mutations, which are the invalidation signal used by
            // the scene's transform/selection caches. Camera calibration is
            // immutable for the lifetime of a scene camera.
            static auto* const cache = new CameraFrustumCache();
            return *cache;
        }

        enum class FrustumEmit : std::uint8_t {
            None,
            Instance,
        };

        struct CachedFrustumOverlay {
            FrustumOverlayInputKey key{};
            bool valid = false;
            const lfs::core::Scene* scene = nullptr;
            std::uint64_t camera_list_generation = 0;
            std::uint64_t scene_render_generation = 0;
            std::uint64_t thumbnail_atlas_generation = 0;
            std::uint64_t training_loss_color_generation = 0;
            float frustum_scale = 0.0f;
            const lfs::training::Trainer* loss_trainer = nullptr;

            std::vector<std::shared_ptr<const lfs::core::Camera>> cameras;
            std::vector<int> uids;
            std::vector<int> all_uid_list;
            std::array<std::unordered_map<std::string, int>, 2> recent_temporal_uids;
            std::unordered_map<std::string, int> displayed_thumbnail_by_view;
            std::vector<glm::mat4> models;
            std::vector<glm::vec3> positions;
            std::vector<CameraFrustumStyle> styles;
            std::vector<lfs::core::CameraLensSpec> lens_specs;
            std::vector<std::array<double, 12>> fisheye_distortions;
            std::vector<int> fisheye_distortion_counts;
            std::vector<std::uint8_t> valid_cameras;
            std::vector<std::uint8_t> validation_cameras;
            std::vector<std::uint8_t> disabled_cameras;
            std::vector<std::uint8_t> emphasized_cameras;
            std::vector<int> thumbnail_indices;
            std::vector<ThumbnailPlacement> thumbnail_placements;
            std::vector<glm::vec3> loss_colors;

            std::vector<std::array<glm::vec2, 4>> projected_points;
            std::vector<std::array<float, 4>> projected_depths;
            std::vector<std::uint8_t> projected_visible;
            std::vector<glm::vec4> camera_colors;
            std::vector<std::uint32_t> instance_camera_indices;
            std::vector<std::uint32_t> textured_camera_indices;
            std::vector<FrustumEmit> emitted;
            std::shared_ptr<VulkanViewportFrustumOverlayData> data =
                std::make_shared<VulkanViewportFrustumOverlayData>();
            std::chrono::steady_clock::time_point last_rebuild_log_at{};
        };

        CachedFrustumOverlay& cachedFrustumOverlay() {
            static auto* const cache = new CachedFrustumOverlay();
            return *cache;
        }

        void hashCombine(std::uint64_t& hash, const std::uint64_t value) {
            hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
        }

        [[nodiscard]] std::uint64_t hashFloat(const float value) {
            return std::bit_cast<std::uint32_t>(value);
        }

        [[nodiscard]] std::uint64_t hashQuantizedFloat(const float value,
                                                       const float quantum) {
            if (!std::isfinite(value))
                return std::bit_cast<std::uint32_t>(value);
            return static_cast<std::uint64_t>(std::llround(value / quantum));
        }

        [[nodiscard]] std::uint64_t hashViewportPose(const Viewport& viewport) {
            // The overlay is projected from the unjittered viewport pose below.
            // Hashing derived view/projection matrix bytes made this cache depend
            // on matrix reconstruction details (and on any temporal projection
            // jitter applied by the scene renderer), although that jitter is not
            // part of the CPU overlay geometry.
            std::uint64_t hash = 0;
            const glm::mat3 rotation = viewport.getRotationMatrix();
            const glm::vec3 translation = viewport.getTranslation();
            for (int i = 0; i < 9; ++i)
                hashCombine(hash, hashQuantizedFloat(rotation[i / 3][i % 3], 1.0e-6f));
            for (int i = 0; i < 3; ++i)
                hashCombine(hash, hashQuantizedFloat(translation[i], 1.0e-6f));
            return hash;
        }

        [[nodiscard]] std::uint64_t frustumOverlaySettingsHash(const RenderSettings& settings) {
            std::uint64_t hash = 0;
            hashCombine(hash, settings.show_camera_frustums);
            hashCombine(hash, hashFloat(settings.camera_frustum_scale));
            hashCombine(hash, settings.hide_disabled_camera_frustums);
            hashCombine(hash, hashFloat(settings.focal_length_mm));
            hashCombine(hash, settings.orthographic);
            hashCombine(hash, settings.equirectangular);
            for (int i = 0; i < 3; ++i) {
                hashCombine(hash, hashFloat(settings.train_camera_color[i]));
                hashCombine(hash, hashFloat(settings.eval_camera_color[i]));
            }
            return hash;
        }

        [[nodiscard]] glm::vec4 cachedCameraFrustumColor(
            const bool validation,
            const std::span<const glm::vec3> loss_colors,
            const std::size_t camera_index,
            const RenderSettings& settings,
            const float alpha,
            const bool focused,
            const bool disabled,
            const bool emphasized) {
            glm::vec3 color = validation ? settings.eval_camera_color : settings.train_camera_color;
            if (camera_index < loss_colors.size()) {
                const auto& override_color = loss_colors[camera_index];
                if (std::isfinite(override_color.x) &&
                    std::isfinite(override_color.y) &&
                    std::isfinite(override_color.z)) {
                    color = override_color;
                }
            }
            float final_alpha = alpha;
            if (emphasized) {
                color = glm::vec3(1.0f, 0.55f, 0.0f);
                final_alpha = std::min(1.0f, final_alpha + 0.4f);
            }
            if (focused) {
                color = validation ? glm::vec3(0.9f, 0.75f, 0.0f)
                                   : glm::vec3(1.0f, 0.55f, 0.0f);
                final_alpha = std::min(1.0f, final_alpha + 0.3f);
            }
            if (disabled) {
                color = glm::mix(color, glm::vec3(0.5f), 0.5f);
                final_alpha *= 0.5f;
            }
            return glm::vec4(color, std::clamp(final_alpha, 0.0f, 1.0f));
        }

        [[maybe_unused]] void appendEquirectangularCameraFrustum(VulkanViewportPassParams& params,
                                                                 const VulkanGuidePanelTarget& panel,
                                                                 const RenderSettings& settings,
                                                                 const glm::mat4& model,
                                                                 const glm::vec4& color) {
            const lfs::core::CameraLensSpec spec{
                .shape = lfs::core::CameraLensShape::Equirectangular,
                .half_width = lfs::core::kEquirectSphereRadius,
                .half_height = lfs::core::kEquirectSphereRadius,
                .radius = lfs::core::kEquirectSphereRadius,
            };
            const std::uint32_t edge_count = lfs::core::cameraLensEdgeCount(spec.shape);
            for (std::uint32_t edge = 0; edge < edge_count; ++edge) {
                glm::vec3 local_a(0.0f);
                glm::vec3 local_b(0.0f);
                bool is_arrow = false;
                if (!lfs::core::cameraLensEdgeLocal(spec, edge, local_a, local_b, is_arrow))
                    break;
                const glm::vec4 edge_color = is_arrow ? glm::vec4(0.15f, 0.8f, 1.0f, color.a) : color;
                addProjectedOverlayLine(params,
                                        panel,
                                        settings,
                                        glm::vec3(model * glm::vec4(local_a, 1.0f)),
                                        glm::vec3(model * glm::vec4(local_b, 1.0f)),
                                        edge_color,
                                        1.5f,
                                        true);
            }
        }

        [[nodiscard]] bool appendCurvedCameraThumbnail(
            const VulkanViewportPassParams& params,
            const VulkanGuidePanelTarget& panel,
            const RenderSettings& settings,
            const lfs::core::Camera& camera,
            const lfs::core::CameraLensSpec& spec,
            const std::array<double, 12>& fisheye_dist,
            const int fisheye_dist_count,
            const glm::mat4& model,
            const ThumbnailPlacement& placement,
            const glm::vec4& tint_opacity,
            const glm::vec4& effects,
            std::vector<VulkanViewportTexturedOverlay>& out_overlays,
            std::vector<VulkanViewportTexturedOverlayVertex>& out_mesh_vertices) {
            if (placement.texture_id == 0 || tint_opacity.a <= 0.0f ||
                params.viewport_size.x <= 0.0f || params.viewport_size.y <= 0.0f ||
                !panel.valid()) {
                return false;
            }

            const float ortho_scale = panelRenderOrthoScale(panel, settings);
            const glm::mat3 rotation = panel.viewport->getRotationMatrix();
            const glm::vec3 translation = panel.viewport->getTranslation();
            const glm::mat3 world_to_panel_rotation = glm::transpose(rotation);
            const float width = static_cast<float>(std::max(panel.render_size.x, 1));
            const float height = static_cast<float>(std::max(panel.render_size.y, 1));
            const float cx = width * 0.5f;
            const float cy = height * 0.5f;
            const auto [fx, fy] = lfs::rendering::computePixelFocalLengths(
                panel.render_size, settings.focal_length_mm);

            struct ProjectedVertex {
                glm::vec2 ndc{0.0f};
                glm::vec2 screen{0.0f};
                glm::vec2 uv{0.0f};
                float depth = 0.0f;
                bool valid = false;
            };

            const auto project_vertex = [&](const glm::vec3& local_pos,
                                            const glm::vec2& tex_uv) -> ProjectedVertex {
                ProjectedVertex v{};
                const glm::vec3 world = glm::vec3(model * glm::vec4(local_pos, 1.0f));
                const glm::vec3 view = world_to_panel_rotation * (world - translation);
                if (settings.equirectangular) {
                    const float len = glm::length(view);
                    if (!std::isfinite(len) || len <= 1e-6f)
                        return v;
                    const glm::vec3 dir = view / len;
                    const auto eq_uv = lfs::rendering::envmath::equirectUvForDirection(
                        {dir.x, dir.y, dir.z});
                    v.screen = panel.pos + glm::vec2(eq_uv.u * panel.size.x, eq_uv.v * panel.size.y);
                    v.depth = len;
                } else {
                    // Only a perspective eye has geometry behind it to reject.
                    if (!settings.orthographic && view.z >= -1e-4f)
                        return v;
                    const glm::vec2 projected = settings.orthographic
                                                    ? glm::vec2(cx + view.x * ortho_scale,
                                                                cy - view.y * ortho_scale)
                                                    : glm::vec2(cx + view.x * fx / -view.z,
                                                                cy - view.y * fy / -view.z);
                    v.screen = renderToPanelScreen(panel, projected);
                    v.depth = -view.z;
                }
                if (!std::isfinite(v.screen.x) || !std::isfinite(v.screen.y))
                    return v;
                v.ndc = screenToViewportNdc(v.screen, params.viewport_pos, params.viewport_size);
                v.uv = glm::mix(placement.uv_min, placement.uv_max, glm::clamp(tex_uv, glm::vec2(0.0f), glm::vec2(1.0f)));
                v.valid = true;
                return v;
            };

            const auto emit_triangle = [&](const ProjectedVertex& a,
                                           const ProjectedVertex& b,
                                           const ProjectedVertex& c) {
                if (!a.valid || !b.valid || !c.valid)
                    return;
                if (settings.equirectangular) {
                    const float max_x = std::max({a.screen.x, b.screen.x, c.screen.x});
                    const float min_x = std::min({a.screen.x, b.screen.x, c.screen.x});
                    if (max_x - min_x > panel.size.x * 0.5f)
                        return;
                }
                const float panel_limit = std::max(panel.size.x, panel.size.y) * 8.0f;
                const glm::vec2 smin = glm::min(glm::min(a.screen, b.screen), c.screen);
                const glm::vec2 smax = glm::max(glm::max(a.screen, b.screen), c.screen);
                if (smax.x < panel.pos.x || smax.y < panel.pos.y ||
                    smin.x > panel.pos.x + panel.size.x || smin.y > panel.pos.y + panel.size.y ||
                    smax.x - smin.x > panel_limit || smax.y - smin.y > panel_limit) {
                    return;
                }
                out_mesh_vertices.push_back({.position = a.ndc, .uv = a.uv, .view_depth = a.depth, .depth_test = 1.0f});
                out_mesh_vertices.push_back({.position = b.ndc, .uv = b.uv, .view_depth = b.depth, .depth_test = 1.0f});
                out_mesh_vertices.push_back({.position = c.ndc, .uv = c.uv, .view_depth = c.depth, .depth_test = 1.0f});
            };

            const std::uint32_t start_offset = static_cast<std::uint32_t>(out_mesh_vertices.size());

            if (spec.shape == lfs::core::CameraLensShape::Fisheye) {
                constexpr int kRings = 5;
                constexpr int kSectors = 12;
                const float r_mesh = spec.radius * 0.985f;
                const float cal_w = static_cast<float>(std::max(camera.camera_width(), 1));
                const float cal_h = static_cast<float>(std::max(camera.camera_height(), 1));
                const float cam_fx = camera.focal_x();
                const float cam_fy = camera.focal_y();
                const float cam_cx = (camera.center_x() > 0.0f && camera.center_x() < cal_w)
                                         ? camera.center_x()
                                         : cal_w * 0.5f;
                const float cam_cy = (camera.center_y() > 0.0f && camera.center_y() < cal_h)
                                         ? camera.center_y()
                                         : cal_h * 0.5f;
                const bool use_optical_uv = cam_fx > 1e-4f && cam_fy > 1e-4f;
                const auto cam_model = camera.camera_model_type();

                const auto fisheye_uv = [&](const glm::vec3& local_pt,
                                            const float s_frac,
                                            const float phi) -> glm::vec2 {
                    if (use_optical_uv) {
                        const glm::vec3 dir = glm::normalize(local_pt);
                        // Convert visualizer camera axes (+X right, +Y up, -Z forward) to OpenCV (+X right, +Y down, +Z forward).
                        double dx = 0.0;
                        double dy = 0.0;
                        lfs::core::detail::project_fisheye_ray(
                            static_cast<double>(dir.x),
                            static_cast<double>(-dir.y),
                            static_cast<double>(-dir.z),
                            cam_model,
                            fisheye_dist.data(),
                            fisheye_dist_count,
                            dx,
                            dy);
                        const float u = (cam_fx * static_cast<float>(dx) + cam_cx) / cal_w;
                        const float v = 1.0f - (cam_fy * static_cast<float>(dy) + cam_cy) / cal_h;
                        if (std::isfinite(u) && std::isfinite(v))
                            return {std::clamp(u, 0.0f, 1.0f), std::clamp(v, 0.0f, 1.0f)};
                    }
                    return {0.5f + 0.5f * s_frac * std::cos(phi), 0.5f + 0.5f * s_frac * std::sin(phi)};
                };

                const glm::vec3 center_local(0.0f, 0.0f, -r_mesh);
                const ProjectedVertex center_v = project_vertex(center_local, fisheye_uv(center_local, 0.0f, 0.0f));
                std::array<std::array<ProjectedVertex, kSectors + 1>, kRings> grid{};
                for (int ring = 0; ring < kRings; ++ring) {
                    const float s_frac = static_cast<float>(ring + 1) / static_cast<float>(kRings);
                    for (int sec = 0; sec <= kSectors; ++sec) {
                        const float phi = static_cast<float>(sec) * (2.0f * glm::pi<float>() / static_cast<float>(kSectors));
                        const glm::vec3 local = lfs::core::fisheyeDomePointLocal(
                            s_frac, phi, spec.theta_x, spec.theta_y, r_mesh);
                        grid[static_cast<std::size_t>(ring)][static_cast<std::size_t>(sec)] =
                            project_vertex(local, fisheye_uv(local, s_frac, phi));
                    }
                }
                for (int sec = 0; sec < kSectors; ++sec) {
                    emit_triangle(center_v, grid[0][static_cast<std::size_t>(sec)],
                                  grid[0][static_cast<std::size_t>(sec + 1)]);
                }
                for (int ring = 0; ring + 1 < kRings; ++ring) {
                    for (int sec = 0; sec < kSectors; ++sec) {
                        const auto& p00 = grid[static_cast<std::size_t>(ring)][static_cast<std::size_t>(sec)];
                        const auto& p01 = grid[static_cast<std::size_t>(ring)][static_cast<std::size_t>(sec + 1)];
                        const auto& p10 = grid[static_cast<std::size_t>(ring + 1)][static_cast<std::size_t>(sec)];
                        const auto& p11 = grid[static_cast<std::size_t>(ring + 1)][static_cast<std::size_t>(sec + 1)];
                        emit_triangle(p00, p10, p11);
                        emit_triangle(p00, p11, p01);
                    }
                }
            } else if (spec.shape == lfs::core::CameraLensShape::Equirectangular) {
                constexpr int kLat = 6;
                constexpr int kLon = 12;
                const float r_mesh = spec.radius * 0.97f;
                const glm::vec3 sphere_center = glm::vec3(model[3]);
                const glm::mat3 model_linear(model);

                std::array<std::array<ProjectedVertex, kLon + 1>, kLat + 1> grid{};
                std::array<std::array<glm::vec3, kLon + 1>, kLat + 1> world_dirs{};
                for (int lat = 0; lat <= kLat; ++lat) {
                    const float lat_frac = static_cast<float>(lat) / static_cast<float>(kLat);
                    const float latitude = (0.5f - lat_frac) * glm::pi<float>();
                    const float cos_lat = std::cos(latitude);
                    const float sin_lat = std::sin(latitude);
                    for (int lon = 0; lon <= kLon; ++lon) {
                        const float lon_frac = static_cast<float>(lon) / static_cast<float>(kLon);
                        const float longitude = (lon_frac - 0.5f) * 2.0f * glm::pi<float>();
                        const glm::vec3 local_dir(
                            cos_lat * std::sin(longitude),
                            sin_lat,
                            -cos_lat * std::cos(longitude));
                        world_dirs[static_cast<std::size_t>(lat)][static_cast<std::size_t>(lon)] =
                            glm::normalize(model_linear * local_dir);
                        grid[static_cast<std::size_t>(lat)][static_cast<std::size_t>(lon)] =
                            project_vertex(local_dir * r_mesh, {lon_frac, 1.0f - lat_frac});
                    }
                }

                const glm::vec3 to_viewer = glm::normalize(translation - sphere_center);
                for (int lat = 0; lat < kLat; ++lat) {
                    for (int lon = 0; lon < kLon; ++lon) {
                        const glm::vec3 cell_normal = glm::normalize(
                            world_dirs[static_cast<std::size_t>(lat)][static_cast<std::size_t>(lon)] +
                            world_dirs[static_cast<std::size_t>(lat)][static_cast<std::size_t>(lon + 1)] +
                            world_dirs[static_cast<std::size_t>(lat + 1)][static_cast<std::size_t>(lon)] +
                            world_dirs[static_cast<std::size_t>(lat + 1)][static_cast<std::size_t>(lon + 1)]);
                        // Render only the front-facing hemisphere so semi-transparent 360 previews stay crisp.
                        if (glm::dot(cell_normal, to_viewer) <= -0.15f)
                            continue;
                        const auto& p00 = grid[static_cast<std::size_t>(lat)][static_cast<std::size_t>(lon)];
                        const auto& p01 = grid[static_cast<std::size_t>(lat)][static_cast<std::size_t>(lon + 1)];
                        const auto& p10 = grid[static_cast<std::size_t>(lat + 1)][static_cast<std::size_t>(lon)];
                        const auto& p11 = grid[static_cast<std::size_t>(lat + 1)][static_cast<std::size_t>(lon + 1)];
                        if (lat > 0)
                            emit_triangle(p00, p10, p01);
                        if (lat + 1 < kLat)
                            emit_triangle(p01, p10, p11);
                    }
                }
            }

            const std::uint32_t emitted_count =
                static_cast<std::uint32_t>(out_mesh_vertices.size()) - start_offset;
            if (emitted_count == 0) {
                return false;
            }
            VulkanViewportTexturedOverlay overlay{};
            overlay.texture_id = placement.texture_id;
            overlay.tint_opacity = tint_opacity;
            overlay.effects = effects;
            overlay.mesh_vertex_offset = start_offset;
            overlay.mesh_vertex_count = emitted_count;
            out_overlays.push_back(overlay);
            return true;
        }

        void appendCameraFrustumOverlays(VulkanViewportPassParams& params,
                                         const std::vector<VulkanGuidePanelTarget>& panels,
                                         const RenderSettings& settings,
                                         RenderingManager& rendering_manager,
                                         const SceneManager& scene_manager,
                                         const SceneRenderState* scene_state) {
            const auto& scene = scene_manager.getScene();
            auto& cache = cachedFrustumOverlay();
            const std::uint64_t camera_list_generation = scene.cameraListGeneration();
            const std::uint64_t scene_render_generation = scene.renderGeneration();
            const auto temporal_camera_frame = scene.temporalCameraFrame();
            const bool dataset_changed = cache.scene != &scene ||
                                         cache.camera_list_generation != camera_list_generation;
            const bool temporal_frame_changed = cache.key.temporal_camera_frame != temporal_camera_frame;
            const bool camera_data_changed = dataset_changed || temporal_frame_changed ||
                                             cache.scene_render_generation != scene_render_generation ||
                                             cache.frustum_scale != settings.camera_frustum_scale;
            auto& thumbnail_cache = cameraThumbnailCache();
            auto& frustum_cache = cameraFrustumCache();
            // Live lenses have a dedicated overlay and zero regular frustum scale.
            // Always retire the previous dataset's camera references and thumbnails on a
            // generation change before applying visibility-based early returns.
            if (dataset_changed) {
                thumbnail_cache.beginDataset(&scene, camera_list_generation);
                frustum_cache.clear();
                cache.cameras.clear();
                cache.uids.clear();
                cache.all_uid_list.clear();
                cache.displayed_thumbnail_by_view.clear();
                for (auto& recent : cache.recent_temporal_uids)
                    recent.clear();
                cache.valid = false;
                cache.scene = &scene;
                cache.camera_list_generation = camera_list_generation;
                cache.scene_render_generation = std::numeric_limits<std::uint64_t>::max();
                cache.frustum_scale = -1.0f;
            }
            const bool hidden = !settings.show_camera_frustums || settings.camera_frustum_scale <= 0.0f;
            const auto cameras_snapshot = (hidden || camera_data_changed) ? scene.getVisibleCamerasCached() : nullptr;
            if ((hidden || camera_data_changed) && !cameras_snapshot)
                return;
            if (hidden || (camera_data_changed && !dataset_changed)) {
                const auto drawable = [&](const auto& camera) {
                    if (!camera)
                        return false;
                    const auto style = cameraFrustumStyle(*camera);
                    return (!hidden || style.always_visible) &&
                           style.displayScale(settings.camera_frustum_scale) > 0.0f;
                };
                if (std::ranges::none_of(*cameras_snapshot, drawable))
                    return;
            }
            thumbnail_cache.beginFrame();
            const int hovered_camera_id = rendering_manager.getHoveredCameraId();
            const auto selection_generation = static_cast<std::uint64_t>(scene_manager.selectionState().generation());
            const auto* trainer = scene_manager.getTrainerManager()
                                      ? scene_manager.getTrainerManager()->getTrainer()
                                      : nullptr;
            const std::uint64_t loss_generation = trainer ? trainer->cameraLossColorGeneration() : 0;

            if (camera_data_changed) {
                core::ScopedTimer timer("Camera frustum cache refresh", 100.0,
                                        core::LogLevel::Info, LFS_SOURCE_SITE_CURRENT());
                const auto& cameras = *cameras_snapshot;
                frustum_cache.begin(scene, scene_render_generation, settings.camera_frustum_scale);
                std::vector<glm::mat4> fallback_transforms;
                const auto scene_transforms = resolveCameraSceneTransforms(
                    scene_manager, scene_state, cameras.size(), fallback_transforms);
                const auto disabled_uids = scene.getTrainingDisabledCameraUids();
                cache.cameras = cameras;
                cache.uids.resize(cameras.size(), -1);
                cache.all_uid_list.clear();
                cache.all_uid_list.reserve(cameras.size());
                cache.models.resize(cameras.size(), glm::mat4(1.0f));
                cache.positions.resize(cameras.size(), glm::vec3(0.0f));
                cache.styles.resize(cameras.size());
                cache.lens_specs.resize(cameras.size());
                cache.fisheye_distortions.assign(cameras.size(), {});
                cache.fisheye_distortion_counts.assign(cameras.size(), 0);
                cache.valid_cameras.assign(cameras.size(), 0);
                cache.validation_cameras.assign(cameras.size(), 0);
                cache.disabled_cameras.assign(cameras.size(), 0);
                cache.emphasized_cameras.assign(cameras.size(), 0);
                for (size_t i = 0; i < cameras.size(); ++i) {
                    const auto& camera = cameras[i];
                    if (!camera || camera->uid() < 0)
                        continue;
                    cache.styles[i] = cameraFrustumStyle(*camera);
                    cache.uids[i] = camera->uid();
                    cache.all_uid_list.push_back(cache.uids[i]);
                    cache.validation_cameras[i] = camera->image_name().find("test") != std::string::npos;
                    cache.disabled_cameras[i] = disabled_uids.contains(camera->uid());
                    if (cache.styles[i].displayScale(settings.camera_frustum_scale) <= 0.0f)
                        continue;
                    const auto& cached_frustum = frustum_cache.getOrBuild(*camera, scene_transforms[i]);
                    if (!cached_frustum.visualizer_camera_to_world || !cached_frustum.model)
                        continue;
                    cache.models[i] = *cached_frustum.model;
                    cache.positions[i] = glm::vec3((*cached_frustum.visualizer_camera_to_world)[3]);
                    cache.lens_specs[i] = cached_frustum.lens_spec;
                    cache.fisheye_distortions[i] = cached_frustum.fisheye_distortion;
                    cache.fisheye_distortion_counts[i] = cached_frustum.fisheye_distortion_count;
                    cache.valid_cameras[i] = 1;
                }
                cache.scene = &scene;
                cache.camera_list_generation = camera_list_generation;
                cache.scene_render_generation = scene_render_generation;
                cache.frustum_scale = settings.camera_frustum_scale;
            }

            const bool priority_changed = camera_data_changed || !cache.valid ||
                                          cache.key.selected_set_generation != selection_generation;
            std::unordered_set<int> selected_uids;
            for (const auto& name : scene_manager.getSelectedNodeNames()) {
                const auto* node = scene.getNode(name);
                if (node && node->type == lfs::core::NodeType::CAMERA && node->camera_uid >= 0)
                    selected_uids.insert(node->camera_uid);
            }
            if (priority_changed) {
                if (cache.emphasized_cameras.size() != cache.uids.size())
                    cache.emphasized_cameras.resize(cache.uids.size(), 0);
                for (size_t i = 0; i < cache.uids.size(); ++i)
                    cache.emphasized_cameras[i] = selected_uids.contains(cache.uids[i]);
            }
            thumbnail_cache.processReadyUploads();
            if (thumbnail_cache.hasReadyUploads()) {
                if (auto* const gui = services().guiOrNull())
                    gui->notifyCameraThumbnailBatchReady();
            }
            thumbnail_cache.maybeLogDecodeSummary();

            if (camera_data_changed || cache.loss_trainer != trainer ||
                cache.loss_colors.size() != cache.cameras.size() ||
                cache.training_loss_color_generation != loss_generation) {
                std::vector<std::array<float, 3>> loss_colors;
                if (trainer)
                    trainer->fillCameraLossColors(cache.cameras, loss_colors);
                cache.loss_colors.assign(
                    cache.cameras.size(), glm::vec3(std::numeric_limits<float>::quiet_NaN()));
                for (size_t i = 0; i < loss_colors.size(); ++i)
                    cache.loss_colors[i] = glm::vec3(loss_colors[i][0], loss_colors[i][1], loss_colors[i][2]);
                cache.training_loss_color_generation = loss_generation;
                cache.loss_trainer = trainer;
            }

            const std::uint64_t thumbnail_atlas_generation = thumbnail_cache.atlasGeneration();
            if (cache.thumbnail_atlas_generation != thumbnail_atlas_generation || camera_data_changed) {
                thumbnail_cache.resolvePlacements(cache.uids,
                                                  cache.thumbnail_indices,
                                                  cache.thumbnail_placements);
                if (temporal_camera_frame) {
                    for (size_t i = 0; i < cache.cameras.size(); ++i) {
                        const auto& camera = cache.cameras[i];
                        if (!camera || !camera->capture_seconds())
                            continue;
                        if (cache.thumbnail_indices[i] >= 0) {
                            cache.displayed_thumbnail_by_view.insert_or_assign(camera->image_name(), camera->uid());
                            continue;
                        }
                        // Keep sampling the last uploaded image of this view until
                        // the current observation is available in the atlas.
                        const auto use_ready_thumbnail = [&](const int uid) {
                            if (const auto placement = thumbnail_cache.placement(uid)) {
                                cache.thumbnail_placements[i] = *placement;
                                cache.thumbnail_indices[i] = static_cast<int>(i);
                                cache.displayed_thumbnail_by_view.insert_or_assign(camera->image_name(), uid);
                                return true;
                            }
                            return false;
                        };
                        for (const auto& recent : cache.recent_temporal_uids) {
                            const auto previous = recent.find(camera->image_name());
                            if (previous != recent.end() && use_ready_thumbnail(previous->second))
                                break;
                        }
                        if (cache.thumbnail_indices[i] < 0) {
                            const auto previous = cache.displayed_thumbnail_by_view.find(camera->image_name());
                            if (previous != cache.displayed_thumbnail_by_view.end())
                                (void)use_ready_thumbnail(previous->second);
                        }
                    }
                }
                cache.thumbnail_atlas_generation = thumbnail_atlas_generation;
            }

            FrustumOverlayInputKey key{
                .scene_identity = reinterpret_cast<std::uintptr_t>(&scene),
                .camera_list_generation = camera_list_generation,
                .scene_render_generation = scene_render_generation,
                .temporal_camera_frame = temporal_camera_frame,
                .view_projection_hash = 0,
                .hovered_camera_id = hovered_camera_id,
                .selected_set_generation = selection_generation,
                .training_loss_color_generation = loss_generation,
                .thumbnail_atlas_generation = thumbnail_atlas_generation,
                .overlay_settings_hash = frustumOverlaySettingsHash(settings),
            };
            for (const auto& panel : panels) {
                if (!panel.valid())
                    continue;
                hashCombine(key.view_projection_hash, hashViewportPose(*panel.viewport));
                if (settings.orthographic && !settings.equirectangular) {
                    // Quantize relative scale so tiny valid overrides still track meaningful zoom.
                    const float ortho_scale = panelRenderOrthoScale(panel, settings);
                    hashCombine(key.view_projection_hash,
                                hashQuantizedFloat(std::log2(ortho_scale), 1.0e-5f));
                }
                // The overlay is rasterized in screen space. Quantizing layout
                // values removes sub-pixel churn from repeated UI layout solves
                // without hiding a meaningful viewport-size change.
                hashCombine(key.view_projection_hash, hashQuantizedFloat(panel.pos.x, 1.0e-4f));
                hashCombine(key.view_projection_hash, hashQuantizedFloat(panel.pos.y, 1.0e-4f));
                hashCombine(key.view_projection_hash, hashQuantizedFloat(panel.size.x, 1.0e-4f));
                hashCombine(key.view_projection_hash, hashQuantizedFloat(panel.size.y, 1.0e-4f));
                hashCombine(key.view_projection_hash, static_cast<std::uint64_t>(panel.render_size.x));
                hashCombine(key.view_projection_hash, static_cast<std::uint64_t>(panel.render_size.y));
            }

            FrustumOverlayInputKey geometry_key = key;
            geometry_key.training_loss_color_generation = 0;
            geometry_key.thumbnail_atlas_generation = 0;
            FrustumOverlayInputKey previous_geometry_key = cache.key;
            previous_geometry_key.training_loss_color_generation = 0;
            previous_geometry_key.thumbnail_atlas_generation = 0;
            const bool loss_changed = cache.training_loss_color_generation == loss_generation &&
                                      cache.key.training_loss_color_generation != loss_generation;
            const bool atlas_changed = cache.thumbnail_atlas_generation == thumbnail_atlas_generation &&
                                       cache.key.thumbnail_atlas_generation != thumbnail_atlas_generation;
            const bool geometry_changed = !cache.valid ||
                                          frustumOverlayNeedsRebuild(previous_geometry_key, geometry_key);
            const bool output_rebuild = geometry_changed || loss_changed || atlas_changed;
            if (output_rebuild) {
                const auto now = std::chrono::steady_clock::now();
                if (cache.last_rebuild_log_at == std::chrono::steady_clock::time_point{} ||
                    now - cache.last_rebuild_log_at >= std::chrono::seconds(1)) {
                    const std::string differences = cache.valid
                                                        ? frustumOverlayKeyDifferenceNames(cache.key, key)
                                                        : "initial";
                    LOG_DEBUG("Frustum overlay rebuild: key components changed: {}", differences);
                    cache.last_rebuild_log_at = now;
                }
            }
            if (!geometry_changed && !loss_changed && !atlas_changed && cache.valid) {
                params.frustum_overlay_data = cache.data;
                params.overlay_triangles.insert(params.overlay_triangles.end(),
                                                cache.data->overlay_triangles.begin(),
                                                cache.data->overlay_triangles.end());
                params.shape_overlay_triangles.insert(params.shape_overlay_triangles.end(),
                                                      cache.data->shape_overlay_triangles.begin(),
                                                      cache.data->shape_overlay_triangles.end());
                return;
            }

            const size_t camera_count = cache.cameras.size();
            const size_t panel_count = panels.size();
            const auto emit_camera_thumbnail = [&](const size_t panel_index,
                                                   const size_t camera_index,
                                                   const size_t projected_index,
                                                   const glm::vec4& color) {
                const auto& placement = cache.thumbnail_placements[camera_index];
                const glm::vec4 tint_opacity{
                    color.r, color.g, color.b,
                    cameraThumbnailOpacity(color, cache.disabled_cameras[camera_index] != 0)};
                const glm::vec4 effects{
                    cache.emphasized_cameras[camera_index] != 0 ? 0.18f : 0.0f,
                    0.0f, 0.0f, 0.0f};
                const auto& spec = cache.lens_specs[camera_index];
                if (spec.shape == lfs::core::CameraLensShape::Fisheye ||
                    spec.shape == lfs::core::CameraLensShape::Equirectangular) {
                    if (panel_index < panel_count && cache.cameras[camera_index] &&
                        appendCurvedCameraThumbnail(
                            params,
                            panels[panel_index],
                            settings,
                            *cache.cameras[camera_index],
                            spec,
                            cache.fisheye_distortions[camera_index],
                            cache.fisheye_distortion_counts[camera_index],
                            cache.models[camera_index],
                            placement,
                            tint_opacity,
                            effects,
                            cache.data->textured_overlays,
                            cache.data->textured_mesh_vertices)) {
                        cache.textured_camera_indices.push_back(static_cast<std::uint32_t>(projected_index));
                    }
                } else {
                    appendTexturedOverlayQuad(
                        params,
                        cache.data->textured_overlays,
                        placement.texture_id,
                        cache.projected_points[projected_index],
                        placement.uv_min,
                        placement.uv_max,
                        tint_opacity,
                        effects,
                        cache.projected_depths[projected_index],
                        /*depth_test=*/true);
                    cache.textured_camera_indices.push_back(static_cast<std::uint32_t>(projected_index));
                }
            };

            if (geometry_changed) {
                cache.data->overlay_triangles.clear();
                cache.data->shape_overlay_triangles.clear();
                cache.data->textured_overlays.clear();
                cache.data->textured_mesh_vertices.clear();
                cache.data->frustum_instances.clear();
                cache.data->frustum_batches.clear();
                cache.instance_camera_indices.clear();
                cache.textured_camera_indices.clear();
                cache.data->textured_overlays.reserve(camera_count * panel_count);
                cache.data->frustum_instances.reserve(camera_count * panel_count);
                cache.data->frustum_batches.reserve(panel_count * 4);
                cache.instance_camera_indices.reserve(camera_count * panel_count);
                cache.textured_camera_indices.reserve(camera_count * panel_count);
                cache.projected_points.resize(panel_count * camera_count);
                cache.projected_depths.resize(panel_count * camera_count);
                cache.projected_visible.assign(panel_count * camera_count, 0);
                cache.camera_colors.resize(panel_count * camera_count);

                for (size_t panel_index = 0; panel_index < panel_count; ++panel_index) {
                    const auto& panel = panels[panel_index];
                    if (!panel.valid())
                        continue;
                    const float ortho_scale = panelRenderOrthoScale(panel, settings);
                    const glm::mat3 rotation = panel.viewport->getRotationMatrix();
                    const glm::vec3 translation = panel.viewport->getTranslation();
                    const glm::mat3 world_to_panel_rotation = glm::transpose(rotation);
                    const float width = static_cast<float>(std::max(panel.render_size.x, 1));
                    const float height = static_cast<float>(std::max(panel.render_size.y, 1));
                    const float cx = width * 0.5f;
                    const float cy = height * 0.5f;
                    const auto [fx, fy] = lfs::rendering::computePixelFocalLengths(
                        panel.render_size, settings.focal_length_mm);
                    const auto project_camera = [&](const size_t camera_index) {
                        if (!cache.valid_cameras[camera_index])
                            return FrustumEmit::None;
                        const auto& style = cache.styles[camera_index];
                        if (!style.visible(settings.show_camera_frustums) ||
                            style.displayScale(settings.camera_frustum_scale) <= 0.0f) {
                            return FrustumEmit::None;
                        }
                        const bool disabled = cache.disabled_cameras[camera_index] != 0 && !style.color;
                        if (settings.hide_disabled_camera_frustums && !style.always_visible && disabled)
                            return FrustumEmit::None;
                        const float alpha = style.always_visible
                                                ? 1.0f
                                                : cameraFrustumVisibilityAlpha(
                                                      cache.positions[camera_index], translation,
                                                      style.displayScale(settings.camera_frustum_scale), disabled,
                                                      settings.orthographic && !settings.equirectangular);
                        if (alpha <= 0.01f)
                            return FrustumEmit::None;
                        const bool emphasized = cache.emphasized_cameras[camera_index] != 0;
                        const bool focused = cache.uids[camera_index] == hovered_camera_id;
                        glm::vec4 color = cachedCameraFrustumColor(
                            cache.validation_cameras[camera_index] != 0,
                            cache.loss_colors,
                            camera_index,
                            settings,
                            alpha,
                            focused,
                            disabled,
                            emphasized);
                        if (style.color) {
                            glm::vec3 styled_rgb = glm::vec3(*style.color);
                            float styled_alpha = style.color->a * (style.always_visible ? 1.0f : alpha);
                            if (emphasized) {
                                styled_rgb = glm::mix(styled_rgb, glm::vec3(1.0f), 0.28f);
                                styled_alpha = std::min(1.0f, styled_alpha + 0.35f);
                            }
                            if (focused) {
                                styled_rgb = glm::mix(styled_rgb, glm::vec3(1.0f, 0.92f, 0.65f), 0.45f);
                                styled_alpha = std::min(1.0f, styled_alpha + 0.35f);
                            }
                            color = glm::vec4(styled_rgb, std::clamp(styled_alpha, 0.0f, 1.0f));
                        }
                        if (color.a <= 0.01f)
                            return FrustumEmit::None;
                        const size_t projected_index = panel_index * camera_count + camera_index;
                        cache.camera_colors[projected_index] = color;

                        const auto& spec = cache.lens_specs[camera_index];
                        const bool curved_lens =
                            spec.shape == lfs::core::CameraLensShape::Fisheye ||
                            spec.shape == lfs::core::CameraLensShape::Equirectangular;

                        const glm::vec3 center = curved_lens
                                                     ? glm::vec3(cache.models[camera_index][3])
                                                     : glm::vec3(cache.models[camera_index] * glm::vec4(0.0f, 0.0f, -0.5f, 1.0f));
                        const float radius = curved_lens
                                                 ? glm::length(glm::vec3(cache.models[camera_index][2])) *
                                                       spec.radius * 1.55f
                                                 : 0.5f * std::sqrt(
                                                              glm::dot(glm::vec3(cache.models[camera_index][0]), glm::vec3(cache.models[camera_index][0])) +
                                                              glm::dot(glm::vec3(cache.models[camera_index][1]), glm::vec3(cache.models[camera_index][1])) +
                                                              glm::dot(glm::vec3(cache.models[camera_index][2]), glm::vec3(cache.models[camera_index][2])));
                        const glm::vec3 center_view = world_to_panel_rotation * (center - translation);
                        if (!settings.equirectangular && center_view.z - radius >= -1e-4f) {
                            return FrustumEmit::None;
                        }
                        if (!settings.equirectangular && center_view.z + radius < -1e-4f) {
                            if (settings.orthographic &&
                                std::isfinite(ortho_scale) && ortho_scale > 0.0f) {
                                const float projected_radius = radius * ortho_scale;
                                const float projected_x = cx + center_view.x * ortho_scale;
                                const float projected_y = cy - center_view.y * ortho_scale;
                                if (projected_x + projected_radius < 0.0f ||
                                    projected_x - projected_radius > width ||
                                    projected_y + projected_radius < 0.0f ||
                                    projected_y - projected_radius > height) {
                                    return FrustumEmit::None;
                                }
                            } else if (!settings.orthographic && fx > 0.0f && fy > 0.0f) {
                                const float depth = -center_view.z;
                                const float distance = glm::length(center_view);
                                const float angular_radius = std::asin(std::clamp(radius / distance, 0.0f, 1.0f));
                                const float horizontal_angle = std::atan2(center_view.x, depth);
                                const float vertical_angle = std::atan2(center_view.y, depth);
                                const float horizontal_limit = std::atan2(cx, fx);
                                const float vertical_limit = std::atan2(cy, fy);
                                if (std::abs(horizontal_angle) - angular_radius > horizontal_limit ||
                                    std::abs(vertical_angle) - angular_radius > vertical_limit) {
                                    return FrustumEmit::None;
                                }
                            }
                        }

                        if (curved_lens) {
                            cache.projected_visible[projected_index] = 1;
                            return FrustumEmit::Instance;
                        }

                        constexpr std::array image_corners{
                            glm::vec3(-0.5f, -0.5f, -1.0f),
                            glm::vec3(0.5f, -0.5f, -1.0f),
                            glm::vec3(0.5f, 0.5f, -1.0f),
                            glm::vec3(-0.5f, 0.5f, -1.0f),
                        };
                        std::array<glm::vec2, 4> screen_points{};
                        std::array<float, 4> depths{};
                        bool quad_visible = true;
                        for (size_t corner = 0; corner < image_corners.size(); ++corner) {
                            const glm::vec3 world_point = glm::vec3(
                                cache.models[camera_index] * glm::vec4(image_corners[corner], 1.0f));
                            const glm::vec3 view = world_to_panel_rotation * (world_point - translation);
                            if (settings.equirectangular) {
                                const float len = glm::length(view);
                                if (!std::isfinite(len) || len <= 1e-6f) {
                                    quad_visible = false;
                                    break;
                                }
                                const glm::vec3 direction = view / len;
                                const auto uv = lfs::rendering::envmath::equirectUvForDirection(
                                    {direction.x, direction.y, direction.z});
                                const float ndc_x = uv.u * 2.0f - 1.0f;
                                const float ndc_y = uv.v * 2.0f - 1.0f;
                                screen_points[corner] = panel.pos + glm::vec2(
                                                                        (ndc_x * 0.5f + 0.5f) * panel.size.x,
                                                                        (ndc_y * 0.5f + 0.5f) * panel.size.y);
                                depths[corner] = len;
                            } else {
                                // Only a perspective eye has geometry behind it to reject.
                                if (!settings.orthographic && view.z >= -1e-4f) {
                                    quad_visible = false;
                                    break;
                                }
                                const glm::vec2 projected = settings.orthographic
                                                                ? glm::vec2(cx + view.x * ortho_scale,
                                                                            cy - view.y * ortho_scale)
                                                                : glm::vec2(cx + view.x * fx / -view.z,
                                                                            cy - view.y * fy / -view.z);
                                screen_points[corner] = renderToPanelScreen(panel, projected);
                                depths[corner] = -view.z;
                            }
                        }
                        quad_visible = quad_visible && projectedQuadVisible(screen_points, panel);
                        cache.projected_points[projected_index] = screen_points;
                        cache.projected_depths[projected_index] = depths;
                        cache.projected_visible[projected_index] = quad_visible;
                        return FrustumEmit::Instance;
                    };
                    // Cameras are culled and projected in parallel, each into its own slots; appending runs in camera
                    // order below, grouped by lens shape so each shape draws at its exact GPU edge count.
                    cache.emitted.resize(camera_count);
                    tbb::parallel_for(tbb::blocked_range<size_t>(0, camera_count, 512), [&](const tbb::blocked_range<size_t>& range) {
                        for (size_t camera_index = range.begin(); camera_index != range.end(); ++camera_index)
                            cache.emitted[camera_index] = project_camera(camera_index);
                    });

                    std::array<std::vector<size_t>, 4> shape_buckets{};
                    for (size_t camera_index = 0; camera_index < camera_count; ++camera_index) {
                        if (cache.emitted[camera_index] != FrustumEmit::Instance)
                            continue;
                        const size_t projected_index = panel_index * camera_count + camera_index;
                        const glm::vec4 color = cache.camera_colors[projected_index];
                        if (cache.projected_visible[projected_index] && cache.thumbnail_indices[camera_index] >= 0) {
                            emit_camera_thumbnail(panel_index, camera_index, projected_index, color);
                        }
                        const auto shape_idx = static_cast<std::size_t>(cache.lens_specs[camera_index].shape);
                        if (shape_idx < shape_buckets.size()) {
                            shape_buckets[shape_idx].push_back(camera_index);
                        }
                    }

                    const glm::mat4 view = lfs::rendering::makeViewMatrix(rotation, translation);
                    for (std::size_t s = 0; s < shape_buckets.size(); ++s) {
                        const auto& bucket = shape_buckets[s];
                        if (bucket.empty())
                            continue;
                        const std::uint32_t first_instance =
                            static_cast<std::uint32_t>(cache.data->frustum_instances.size());
                        for (const size_t camera_index : bucket) {
                            const size_t projected_index = panel_index * camera_count + camera_index;
                            cache.data->frustum_instances.push_back({
                                .model = cache.models[camera_index],
                                .color = cache.camera_colors[projected_index],
                                .lens_params = lfs::core::cameraLensParamsVec(cache.lens_specs[camera_index]),
                            });
                            cache.instance_camera_indices.push_back(static_cast<std::uint32_t>(projected_index));
                        }
                        const auto instance_count = static_cast<std::uint32_t>(
                                                        cache.data->frustum_instances.size()) -
                                                    first_instance;
                        cache.data->frustum_batches.push_back({
                            .panel = panel.panel,
                            .view = view,
                            .viewport_pos = panel.pos,
                            .viewport_size = panel.size,
                            .render_size = glm::vec2(panel.render_size),
                            .focal_x = settings.orthographic ? ortho_scale : fx,
                            .focal_y = settings.orthographic ? ortho_scale : fy,
                            .orthographic = settings.orthographic,
                            .equirectangular = settings.equirectangular,
                            .first_instance = first_instance,
                            .instance_count = instance_count,
                            .edge_count = lfs::core::cameraLensEdgeCount(
                                static_cast<lfs::core::CameraLensShape>(s)),
                        });
                    }
                }
            } else if (loss_changed) {
                for (size_t panel_index = 0; panel_index < panel_count; ++panel_index) {
                    const auto& panel = panels[panel_index];
                    if (!panel.valid())
                        continue;
                    const glm::vec3 view_position = panel.viewport->getTranslation();
                    for (size_t camera_index = 0; camera_index < camera_count; ++camera_index) {
                        if (!cache.valid_cameras[camera_index])
                            continue;
                        const auto& style = cache.styles[camera_index];
                        if (!style.visible(settings.show_camera_frustums) ||
                            style.displayScale(settings.camera_frustum_scale) <= 0.0f) {
                            continue;
                        }
                        const bool disabled = cache.disabled_cameras[camera_index] != 0 && !style.color;
                        if (settings.hide_disabled_camera_frustums && !style.always_visible && disabled) {
                            cache.camera_colors[panel_index * camera_count + camera_index] = glm::vec4(0.0f);
                            continue;
                        }
                        const float alpha = style.always_visible
                                                ? 1.0f
                                                : cameraFrustumVisibilityAlpha(
                                                      cache.positions[camera_index], view_position,
                                                      style.displayScale(settings.camera_frustum_scale), disabled,
                                                      settings.orthographic && !settings.equirectangular);
                        const bool cam_focused = cache.uids[camera_index] == hovered_camera_id;
                        const bool cam_emphasized = cache.emphasized_cameras[camera_index] != 0;
                        cache.camera_colors[panel_index * camera_count + camera_index] =
                            cachedCameraFrustumColor(
                                cache.validation_cameras[camera_index] != 0,
                                cache.loss_colors,
                                camera_index,
                                settings,
                                alpha,
                                cam_focused,
                                disabled,
                                cam_emphasized);
                        if (style.color) {
                            glm::vec3 styled_rgb = glm::vec3(*style.color);
                            float styled_alpha = style.color->a * (style.always_visible ? 1.0f : alpha);
                            if (cam_emphasized) {
                                styled_rgb = glm::mix(styled_rgb, glm::vec3(1.0f), 0.28f);
                                styled_alpha = std::min(1.0f, styled_alpha + 0.35f);
                            }
                            if (cam_focused) {
                                styled_rgb = glm::mix(styled_rgb, glm::vec3(1.0f, 0.92f, 0.65f), 0.45f);
                                styled_alpha = std::min(1.0f, styled_alpha + 0.35f);
                            }
                            cache.camera_colors[panel_index * camera_count + camera_index] =
                                glm::vec4(styled_rgb, std::clamp(styled_alpha, 0.0f, 1.0f));
                        }
                    }
                }
                for (size_t i = 0; i < cache.data->frustum_instances.size(); ++i)
                    cache.data->frustum_instances[i].color = cache.camera_colors[cache.instance_camera_indices[i]];
                for (size_t i = 0; i < cache.data->textured_overlays.size(); ++i) {
                    const glm::vec4 color = cache.camera_colors[cache.textured_camera_indices[i]];
                    cache.data->textured_overlays[i].tint_opacity = {
                        color.r, color.g, color.b,
                        cameraThumbnailOpacity(
                            color, cache.disabled_cameras[cache.textured_camera_indices[i] % camera_count] != 0)};
                }
            }
            if (!geometry_changed && atlas_changed) {
                cache.data->textured_overlays.clear();
                cache.data->textured_mesh_vertices.clear();
                cache.textured_camera_indices.clear();
                if (camera_count > 0) {
                    for (size_t projected_index = 0; projected_index < cache.projected_visible.size(); ++projected_index) {
                        if (!cache.projected_visible[projected_index])
                            continue;
                        const size_t panel_index = projected_index / camera_count;
                        const size_t camera_index = projected_index % camera_count;
                        if (camera_index >= cache.thumbnail_indices.size() ||
                            cache.thumbnail_indices[camera_index] < 0)
                            continue;
                        emit_camera_thumbnail(panel_index, camera_index, projected_index,
                                              cache.camera_colors[projected_index]);
                    }
                }
            }

            if (geometry_changed || loss_changed || atlas_changed)
                ++cache.data->generation;
            if (geometry_changed || priority_changed) {
                std::unordered_set<int> needed_uids = selected_uids;
                std::vector<int> drawable_uids;
                drawable_uids.reserve(cache.uids.size());
                for (size_t projected_index = 0; projected_index < cache.projected_visible.size(); ++projected_index) {
                    if (cache.projected_visible[projected_index]) {
                        const int uid = cache.uids[projected_index % cache.uids.size()];
                        if (uid >= 0) {
                            needed_uids.insert(uid);
                            drawable_uids.push_back(uid);
                        }
                    }
                }
                auto retained_uids = needed_uids;
                if (temporal_camera_frame) {
                    for (const auto& [_, uid] : cache.displayed_thumbnail_by_view)
                        retained_uids.insert(uid);
                    for (const auto& recent : cache.recent_temporal_uids) {
                        for (const auto& [_, uid] : recent)
                            retained_uids.insert(uid);
                    }
                    if (temporal_frame_changed) {
                        cache.recent_temporal_uids[1] = std::move(cache.recent_temporal_uids[0]);
                        auto& current = cache.recent_temporal_uids[0];
                        current.clear();
                        for (const auto& camera : cache.cameras) {
                            if (camera && camera->capture_seconds())
                                current.emplace(camera->image_name(), camera->uid());
                        }
                    }
                }
                thumbnail_cache.pruneTo(retained_uids);
                const std::vector<int> selected_uid_list(selected_uids.begin(), selected_uids.end());
                const std::vector<int> needed_uid_list(needed_uids.begin(), needed_uids.end());
                const auto thumbnail_order = cameraThumbnailRequestOrder(
                    needed_uid_list, drawable_uids, selected_uid_list);
                std::unordered_map<int, std::shared_ptr<const lfs::core::Camera>> cameras_by_uid;
                cameras_by_uid.reserve(cache.cameras.size());
                for (const auto& camera : cache.cameras) {
                    if (camera && camera->uid() >= 0)
                        cameras_by_uid.emplace(camera->uid(), camera);
                }
                for (const int uid : thumbnail_order) {
                    const auto camera_it = cameras_by_uid.find(uid);
                    if (camera_it != cameras_by_uid.end() && camera_it->second->has_image())
                        thumbnail_cache.request(*camera_it->second);
                }
                thumbnail_cache.reprioritize(thumbnail_order);
            }
            cache.key = key;
            cache.valid = true;
            params.frustum_overlay_data = cache.data;
        }

        void appendProjectedEllipsoid(VulkanViewportPassParams& params,
                                      const VulkanGuidePanelTarget& panel,
                                      const RenderSettings& settings,
                                      const glm::vec3& radii,
                                      const glm::mat4& ellipsoid_to_world,
                                      const glm::vec4& color,
                                      const float thickness) {
            constexpr int lat_segments = 24;
            constexpr int lon_segments = 32;

            const auto point = [&](const int lat, const int lon) {
                const float theta = static_cast<float>(lat) /
                                    static_cast<float>(lat_segments) * glm::pi<float>();
                const float phi = static_cast<float>(lon) /
                                  static_cast<float>(lon_segments) * 2.0f * glm::pi<float>();
                const float sin_theta = std::sin(theta);
                const glm::vec3 local(
                    sin_theta * std::cos(phi) * radii.x,
                    std::cos(theta) * radii.y,
                    sin_theta * std::sin(phi) * radii.z);
                return glm::vec3(ellipsoid_to_world * glm::vec4(local, 1.0f));
            };

            for (int lat = 0; lat < lat_segments; lat += 2) {
                glm::vec3 previous = point(lat, 0);
                for (int lon = 1; lon <= lon_segments; ++lon) {
                    const glm::vec3 current = point(lat, lon % lon_segments);
                    addProjectedOverlayLine(params, panel, settings, previous, current, color, thickness);
                    previous = current;
                }
            }
            for (int lon = 0; lon < lon_segments; lon += 2) {
                glm::vec3 previous = point(0, lon);
                for (int lat = 1; lat <= lat_segments; ++lat) {
                    const glm::vec3 current = point(lat, lon);
                    addProjectedOverlayLine(params, panel, settings, previous, current, color, thickness);
                    previous = current;
                }
            }
        }

        // Prism outline: the polygon at both caps plus one edge per vertex.
        void appendProjectedCropPolygon(VulkanViewportPassParams& params,
                                        const VulkanGuidePanelTarget& panel,
                                        const RenderSettings& settings,
                                        const std::vector<glm::vec2>& vertices,
                                        const float half_depth,
                                        const glm::mat4& polygon_to_world,
                                        const glm::vec4& color,
                                        const float thickness) {
            const auto point = [&](const glm::vec2& vertex, const float z) {
                return glm::vec3(polygon_to_world * glm::vec4(vertex, z, 1.0f));
            };
            for (size_t i = 0; i < vertices.size(); ++i) {
                const glm::vec2& a = vertices[i];
                const glm::vec2& b = vertices[(i + 1) % vertices.size()];
                addProjectedOverlayLine(params, panel, settings, point(a, -half_depth), point(b, -half_depth), color, thickness);
                addProjectedOverlayLine(params, panel, settings, point(a, half_depth), point(b, half_depth), color, thickness);
                addProjectedOverlayLine(params, panel, settings, point(a, -half_depth), point(a, half_depth), color, thickness);
            }
        }

        void appendDepthFilterViewportBorder(VulkanViewportPassParams& params,
                                             const VulkanGuidePanelTarget& panel,
                                             const glm::vec4& color) {
            if (panel.size.x <= 0.0f || panel.size.y <= 0.0f) {
                return;
            }
            constexpr float kInsetPx = 3.0f;
            const glm::vec2 lo = panel.pos + glm::vec2(kInsetPx);
            const glm::vec2 hi = panel.pos + panel.size - glm::vec2(kInsetPx);
            if (hi.x <= lo.x || hi.y <= lo.y)
                return;
            const std::array corners{lo, glm::vec2(hi.x, lo.y), hi, glm::vec2(lo.x, hi.y)};
            const lfs::rendering::OverlayClipRect clip{.min = panel.pos, .max = panel.pos + panel.size};
            for (size_t i = 0; i < corners.size(); ++i) {
                const auto& a = corners[i];
                const auto& b = corners[(i + 1) % corners.size()];
                appendShapeOverlayLine(params.shape_overlay_triangles, params, a, b,
                                       glm::vec4(0.0f, 0.0f, 0.0f, 0.75f), 4.0f, 0.0f, 0.0f, clip);
                appendShapeOverlayLine(params.shape_overlay_triangles, params, a, b,
                                       color, 2.0f, 0.0f, 0.0f, clip);
            }
        }

        // The finite depth box. The near and far faces carry the colors of the Near and Far
        // labels in the toolbar, so any view tells which end is which. All halos go below all
        // edges, and the near face on top, so crossing edges never cut each other.
        // Returns true if at least one clipped edge survived projection into the panel.
        [[nodiscard]] bool appendDepthFilterBox(VulkanViewportPassParams& params,
                                                const VulkanGuidePanelTarget& panel,
                                                const RenderSettings& settings) {
            struct Edge {
                size_t a, b;
                glm::vec4 color;
                float thickness;
            };
            const auto& palette = theme().palette;
            const glm::vec4 near_color = guideColor(palette.info, 1.0f);
            const glm::vec4 far_color = guideColor(palette.warning, 1.0f);
            constexpr glm::vec4 kSideColor{1.0f, 1.0f, 1.0f, 0.75f};
            constexpr glm::vec4 kHaloColor{0.0f, 0.0f, 0.0f, 0.8f};
            // boxCorners lists the min-z face first, which is the far one: the box looks down -Z.
            const std::array<Edge, 12> edges{{
                {0, 1, far_color, 3.0f},
                {1, 2, far_color, 3.0f},
                {2, 3, far_color, 3.0f},
                {3, 0, far_color, 3.0f},
                {0, 4, kSideColor, 2.0f},
                {1, 5, kSideColor, 2.0f},
                {2, 6, kSideColor, 2.0f},
                {3, 7, kSideColor, 2.0f},
                {4, 5, near_color, 3.0f},
                {5, 6, near_color, 3.0f},
                {6, 7, near_color, 3.0f},
                {7, 4, near_color, 3.0f},
            }};
            const auto corners = boxCorners(settings.depth_filter_min, settings.depth_filter_max,
                                            settings.depth_filter_transform.toMat4());

            // Straight edges bend in an equirectangular view.
            const bool equirectangular =
                panel.camera_override ? panel.camera_override->equirectangular : settings.equirectangular;
            const int pieces = equirectangular ? 24 : 1;
            std::vector<std::pair<const Edge*, ProjectedSegment>> segments;
            segments.reserve(edges.size() * static_cast<size_t>(pieces));
            constexpr float kDepthBoxNearPlane = 1.0e-3f;
            for (const auto& edge : edges) {
                glm::vec3 previous = corners[edge.a];
                for (int i = 1; i <= pieces; ++i) {
                    const glm::vec3 current = glm::mix(corners[edge.a], corners[edge.b],
                                                       static_cast<float>(i) / static_cast<float>(pieces));
                    if (const auto segment = projectSegmentToScreenClipped(
                            panel, settings, previous, current, kDepthBoxNearPlane))
                        segments.emplace_back(&edge, *segment);
                    previous = current;
                }
            }
            if (segments.empty()) {
                return false;
            }
            for (const auto& [edge, segment] : segments)
                appendProjectedSegment(params, panel, segment, kHaloColor, edge->thickness + 3.0f);
            for (const auto& [edge, segment] : segments)
                appendProjectedSegment(params, panel, segment, edge->color, edge->thickness);
            return true;
        }

        // Depth filter guide. A finite box (including the GUI's automatic depth box) draws the
        // exact 8 stored corners in every panel so outline, dimming, and selection match 1:1.
        // If a surrounding finite box has all 12 edges clipped outside the owner frustum (e.g.
        // very close Far), fall back to an orange owner border so the active filter stays visible.
        // An explicit whole-viewport slab draws a crisp white border on its owning panel.
        void appendDepthFilterGuide(VulkanViewportPassParams& params,
                                    const VulkanGuidePanelTarget& panel,
                                    const RenderSettings& settings,
                                    const VulkanGuidePanelTarget* const owner) {
            if (!depthFilterSpansViewport(settings.depth_filter_min, settings.depth_filter_max)) {
                if (appendDepthFilterBox(params, panel, settings)) {
                    return;
                }
                const bool panel_equirect =
                    panel.camera_override ? panel.camera_override->equirectangular : settings.equirectangular;
                const bool panel_ortho = !panel.camera_override && settings.orthographic && !panel_equirect;
                const bool wraps_owner_view =
                    owner == &panel &&
                    settings.depth_filter_min.x < 0.0f && settings.depth_filter_max.x > 0.0f &&
                    settings.depth_filter_min.y < 0.0f && settings.depth_filter_max.y > 0.0f &&
                    (panel_ortho || settings.depth_filter_min.z < -1.0e-3f);
                if (wraps_owner_view) {
                    appendDepthFilterViewportBorder(params, panel, guideColor(theme().palette.warning, 0.90f));
                }
                return;
            }

            if (owner != &panel) {
                return;
            }

            appendDepthFilterViewportBorder(params, panel, glm::vec4(1.0f, 1.0f, 1.0f, 0.90f));
        }

        void appendCropAndFilterOverlays(VulkanViewportPassParams& params,
                                         const VulkanGuidePanelTarget& panel,
                                         const RenderSettings& settings,
                                         const SceneRenderState* scene_state,
                                         const SceneManager* scene_manager,
                                         const GizmoState& gizmo,
                                         const VulkanGuidePanelTarget* const depth_filter_owner) {
            if (settings.depth_filter_enabled)
                appendDepthFilterGuide(params, panel, settings, depth_filter_owner);

            // The dataset point cloud's ROI and Crop, and the training ROI, are always drawn in their role colour.
            const auto point_crop = [&](const core::NodeId id) -> const core::SceneNode* {
                if (!scene_manager)
                    return nullptr;
                const auto& scene = scene_manager->getScene();
                const auto* node = scene.getNodeById(id);
                const auto* parent = node ? scene.getNodeById(node->parent_id) : nullptr;
                return node && ((parent && isPreTrainingPointCloud(scene, *parent)) ||
                                isTrainingRoi(scene, *node))
                           ? node
                           : nullptr;
            };
            const auto role_color = [](const core::CropRole role) {
                return role == core::CropRole::Primary ? glm::vec3(0.7f, 0.3f, 1.0f)
                                                       : glm::vec3(1.0f, 1.0f, 0.0f);
            };
            const auto crop_color = [&](const core::NodeId id, const glm::vec3& legacy_color) {
                const auto* node = point_crop(id);
                return node ? role_color(node->cropRole().value_or(core::CropRole::Primary)) : legacy_color;
            };
            const auto pending_belongs_to = [&](const core::NodeId id) {
                if (!point_crop(id))
                    return true;
                const auto* gui = services().guiOrNull();
                return gui && gui->gizmo().cropToolVolumeNodeId() == id;
            };
            // The pending outline belongs to the previewed volume, which need not be the selected one.
            const auto previewed = [](const core::NodeId published, const core::NodeId selected) {
                return published != core::NULL_NODE ? published : selected;
            };
            const core::NodeId previewed_cropbox_id = previewed(
                gizmo.cropbox_node_id, scene_manager ? scene_manager->getSelectedNodeCropBoxId() : core::NULL_NODE);
            const core::NodeId previewed_ellipsoid_id = previewed(
                gizmo.ellipsoid_node_id, scene_manager ? scene_manager->getSelectedNodeEllipsoidId() : core::NULL_NODE);
            const core::NodeId previewed_polygon_id = previewed(
                gizmo.crop_polygon_node_id,
                scene_manager ? scene_manager->getSelectedNodeCropPolygonId() : core::NULL_NODE);
            const auto previewed_cropbox_is_visible = [&]() {
                if (!scene_state || !scene_manager)
                    return true;
                return activeVolumeGuideVisible(gizmo.cropbox_affects_render, previewed_cropbox_id,
                                                scene_state->cropboxes);
            };
            const auto previewed_ellipsoid_is_visible = [&]() {
                if (!scene_state || !scene_manager)
                    return true;
                return activeVolumeGuideVisible(gizmo.ellipsoid_affects_render, previewed_ellipsoid_id,
                                                scene_state->ellipsoids);
            };

            if (gizmo.cropbox_active && previewed_cropbox_is_visible() && !point_crop(previewed_cropbox_id)) {
                appendProjectedBox(params, panel, settings,
                                   gizmo.cropbox_min,
                                   gizmo.cropbox_max,
                                   gizmo.cropbox_transform,
                                   cropGuideColor(glm::vec3(1.0f, 1.0f, 0.0f), false, 0.0f),
                                   2.0f);
            }

            if (gizmo.ellipsoid_active && previewed_ellipsoid_is_visible() && !point_crop(previewed_ellipsoid_id)) {
                appendProjectedEllipsoid(params, panel, settings,
                                         gizmo.ellipsoid_radii,
                                         gizmo.ellipsoid_transform,
                                         cropGuideColor(glm::vec3(0.5f, 0.85f, 1.0f), false, 0.0f),
                                         2.0f);
            }

            const auto selected_polygon_id = scene_manager ? scene_manager->getSelectedNodeCropPolygonId()
                                                           : core::NULL_NODE;
            if (gizmo.crop_polygon_active && !point_crop(previewed_polygon_id) &&
                (!scene_state || activeVolumeGuideVisible(gizmo.crop_polygon_affects_render, previewed_polygon_id,
                                                          scene_state->crop_polygons))) {
                appendProjectedCropPolygon(params, panel, settings,
                                           gizmo.crop_polygon_vertices,
                                           gizmo.crop_polygon_half_depth,
                                           gizmo.crop_polygon_transform,
                                           cropGuideColor(glm::vec3(1.0f, 1.0f, 0.0f), false, 0.0f),
                                           2.0f);
            }

            // Outline being drawn: placed vertices and a rubber band to the cursor on the plane.
            if (!gizmo.crop_polygon_draft.empty()) {
                glm::vec3 draft_base(1.0f, 1.0f, 0.0f);
                if (scene_manager) {
                    const auto selected = scene_manager->getSelectedNodeIds();
                    const auto& scene = scene_manager->getScene();
                    const auto* node = selected.size() == 1 ? scene.getNodeById(selected.front()) : nullptr;
                    if (node && node->type != core::NodeType::POINTCLOUD)
                        node = scene.getNodeById(node->parent_id);
                    if (node && isPreTrainingPointCloud(scene, *node))
                        draft_base = role_color(activeCropRole(node));
                }
                const glm::vec4 draft_color = cropGuideColor(draft_base, false, 0.0f);
                const auto& draft = gizmo.crop_polygon_draft;
                for (size_t i = 0; i + 1 < draft.size(); ++i)
                    addProjectedOverlayLine(params, panel, settings, draft[i], draft[i + 1], draft_color, 2.0f);
                if (gizmo.crop_polygon_draft_cursor)
                    addProjectedOverlayLine(params, panel, settings, draft.back(), *gizmo.crop_polygon_draft_cursor,
                                            glm::vec4(glm::vec3(draft_color), 0.6f), 1.5f);
            }

            if (!scene_state || !scene_manager) {
                return;
            }

            const core::NodeId selected_cropbox_id = scene_manager->getSelectedNodeCropBoxId();
            for (const auto& cb : scene_state->cropboxes) {
                if (!cb.data || !cb.effectively_visible || (cb.node_id != selected_cropbox_id && !point_crop(cb.node_id))) {
                    continue;
                }
                const bool use_pending = gizmo.cropbox_active && cb.node_id == previewed_cropbox_id && pending_belongs_to(cb.node_id);
                const glm::vec3 box_min = use_pending ? gizmo.cropbox_min : cb.data->min;
                const glm::vec3 box_max = use_pending ? gizmo.cropbox_max : cb.data->max;
                const glm::mat4 world_transform = use_pending ? gizmo.cropbox_transform : cb.world_transform;
                const float flash = std::clamp(cb.data->flash_intensity, 0.0f, 1.0f);
                appendProjectedBox(params, panel, settings,
                                   box_min,
                                   box_max,
                                   world_transform,
                                   cropGuideColor(crop_color(cb.node_id, cb.data->color), point_crop(cb.node_id) ? false : cb.data->inverse, flash),
                                   cb.data->line_width + flash * 4.0f);
            }

            const core::NodeId selected_ellipsoid_id = scene_manager->getSelectedNodeEllipsoidId();
            for (const auto& el : scene_state->ellipsoids) {
                if (!el.data || !el.effectively_visible || (el.node_id != selected_ellipsoid_id && !point_crop(el.node_id))) {
                    continue;
                }
                const bool use_pending = gizmo.ellipsoid_active && el.node_id == previewed_ellipsoid_id && pending_belongs_to(el.node_id);
                const glm::vec3 radii = use_pending ? gizmo.ellipsoid_radii : el.data->radii;
                const glm::mat4 world_transform = use_pending ? gizmo.ellipsoid_transform : el.world_transform;
                const float flash = std::clamp(el.data->flash_intensity, 0.0f, 1.0f);
                appendProjectedEllipsoid(params, panel, settings,
                                         radii,
                                         world_transform,
                                         cropGuideColor(crop_color(el.node_id, el.data->color), point_crop(el.node_id) ? false : el.data->inverse, flash),
                                         el.data->line_width + flash * 4.0f);
            }

            for (const auto& polygon : scene_state->crop_polygons) {
                if (!polygon.data || !polygon.effectively_visible || (polygon.node_id != selected_polygon_id && !point_crop(polygon.node_id))) {
                    continue;
                }
                const float flash = std::clamp(polygon.data->flash_intensity, 0.0f, 1.0f);
                const bool use_pending = gizmo.crop_polygon_active && polygon.node_id == previewed_polygon_id && pending_belongs_to(polygon.node_id);
                appendProjectedCropPolygon(params, panel, settings,
                                           use_pending ? gizmo.crop_polygon_vertices : polygon.data->vertices,
                                           use_pending ? gizmo.crop_polygon_half_depth : polygon.data->half_depth,
                                           use_pending ? gizmo.crop_polygon_transform : polygon.world_transform,
                                           cropGuideColor(crop_color(polygon.node_id, polygon.data->color), point_crop(polygon.node_id) ? false : polygon.data->inverse, flash),
                                           polygon.data->line_width + flash * 4.0f);
            }
        }

        void appendPivotShaderOverlay(VulkanViewportPassParams& params,
                                      const VulkanGuidePanelTarget& panel,
                                      const RenderSettings& settings,
                                      const glm::vec3& pivot_world,
                                      const float opacity) {
            constexpr float kPivotSizePx = 50.0f;
            constexpr glm::vec3 kPivotColor{0.26f, 0.59f, 0.98f};

            const glm::mat4 view =
                lfs::rendering::makeViewMatrix(panel.viewport->getRotationMatrix(), panel.viewport->getTranslation());
            const glm::mat4 projection = lfs::rendering::createProjectionMatrixFromFocal(
                panel.render_size,
                settings.focal_length_mm,
                settings.orthographic,
                panelRenderOrthoScale(panel, settings),
                lfs::rendering::DEFAULT_NEAR_PLANE,
                settings.depth_clip_enabled ? settings.depth_clip_far : lfs::rendering::DEFAULT_FAR_PLANE);
            const glm::vec4 clip = projection * view * glm::vec4(pivot_world, 1.0f);
            if (!std::isfinite(clip.x) || !std::isfinite(clip.y) || !std::isfinite(clip.w) ||
                std::abs(clip.w) <= 1e-6f) {
                return;
            }

            const glm::vec2 gl_ndc = glm::vec2(clip) / clip.w;
            const glm::vec2 screen = panel.pos + glm::vec2(
                                                     (gl_ndc.x * 0.5f + 0.5f) * panel.size.x,
                                                     (1.0f - (gl_ndc.y * 0.5f + 0.5f)) * panel.size.y);
            const glm::vec2 framebuffer_scale(
                params.framebuffer_scale.x > 0.0f ? params.framebuffer_scale.x : 1.0f,
                params.framebuffer_scale.y > 0.0f ? params.framebuffer_scale.y : 1.0f);
            const glm::vec2 framebuffer_size = glm::max(params.viewport_size * framebuffer_scale,
                                                        glm::vec2(1.0f));
            params.pivot_overlays.push_back({
                .center_ndc = screenToViewportNdc(screen, params.viewport_pos, params.viewport_size),
                .size_ndc = (glm::vec2(kPivotSizePx) / framebuffer_size) * 2.0f,
                .color = kPivotColor,
                .opacity = std::clamp(opacity, 0.0f, 1.0f),
            });
        }

        void appendVulkanSceneGuideOverlays(VulkanViewportPassParams& params,
                                            const VisualizerImpl& viewer,
                                            const ViewportLayout& viewport_layout,
                                            const RenderSettings& settings,
                                            RenderingManager& rendering_manager,
                                            SceneManager* scene_manager,
                                            const SceneRenderState* scene_state,
                                            const GizmoState& gizmo) {
            if (params.viewport_size.x <= 0.0f || params.viewport_size.y <= 0.0f) {
                return;
            }

            auto panels = collectVulkanGuidePanels(viewer, viewport_layout, rendering_manager);
            const bool gt_compare = rendering_manager.isGTComparisonActive();
            if (gt_compare) {
                auto& panel = panels.front();
                const auto gt = rendering_manager.resolveGTComparisonGuideCamera(panel.render_size);
                if (!gt)
                    return;
                const auto bounds = rendering_manager.resolveGTComparisonContentBounds(*gt, panel.render_size);
                panel.pos = viewport_layout.pos + glm::vec2(bounds.x, bounds.y);
                panel.size = {bounds.width, bounds.height};
                panel.render_size = gt->render_size;
                panel.camera_override = gt->camera;
            }

            constexpr std::array axis_colors{
                glm::vec4(1.0f, 0.0f, 0.0f, 1.0f),
                glm::vec4(0.0f, 1.0f, 0.0f, 1.0f),
                glm::vec4(0.0f, 0.0f, 1.0f, 1.0f),
            };
            constexpr std::array axes{
                glm::vec3(1.0f, 0.0f, 0.0f),
                glm::vec3(0.0f, 1.0f, 0.0f),
                glm::vec3(0.0f, 0.0f, 1.0f),
            };

            // The panel that explicitly owns the selection depth filter. Using explicit
            // panel identity avoids colliding when independent panels share a pose with
            // different orthographic zoom.
            const VulkanGuidePanelTarget* depth_filter_owner = nullptr;
            if (settings.depth_filter_enabled) {
                const auto* const selection_tool = viewer.getSelectionTool();
                const SplitViewPanelId filter_panel =
                    selection_tool ? selection_tool->getFilterPanel() : settings.depth_filter_panel;
                std::vector<DepthFilterGuidePanel> guide_panels;
                std::vector<const VulkanGuidePanelTarget*> valid_panels;
                guide_panels.reserve(panels.size());
                valid_panels.reserve(panels.size());
                for (const auto& panel : panels) {
                    if (!panel.valid())
                        continue;
                    guide_panels.push_back({.panel = panel.panel,
                                            .has_camera_override = panel.camera_override.has_value()});
                    valid_panels.push_back(&panel);
                }
                if (const auto owner_idx = resolveDepthFilterGuideOwnerIndex(filter_panel, guide_panels)) {
                    depth_filter_owner = valid_panels[*owner_idx];
                }
            }

            for (const auto& panel : panels) {
                if (!panel.valid()) {
                    continue;
                }

                appendCropAndFilterOverlays(params, panel, settings, scene_state, scene_manager, gizmo,
                                            depth_filter_owner);
                if (settings.show_coord_axes) {
                    for (size_t axis = 0; axis < axes.size(); ++axis) {
                        if (settings.axes_visibility[axis]) {
                            addProjectedOverlayLine(params, panel, settings,
                                                    glm::vec3(0.0f),
                                                    axes[axis] * settings.axes_size,
                                                    axis_colors[axis], 3.0f,
                                                    /*depth_aware=*/true);
                        }
                    }
                }

                if (gt_compare) {
                    continue;
                }

                if (scene_manager) {
                    appendSlamLiveOverlays(params, panel, settings, *scene_manager);
                }

                constexpr float kPivotDurationSec = 0.5f;
                const float time_since_set = panel.viewport->camera.getSecondsSincePivotSet();
                const bool pivot_animation_active = time_since_set < kPivotDurationSec;
                if (pivot_animation_active) {
                    const auto remaining_ms = static_cast<int>(
                        (kPivotDurationSec - time_since_set) * 1000.0f);
                    rendering_manager.setPivotAnimationEndTime(
                        std::chrono::steady_clock::now() + std::chrono::milliseconds(remaining_ms));
                }
                if (scene_manager && settings.focus_point_locked && settings.show_focus_point &&
                    RenderingManager::viewportDepthOfFieldActive(settings, scene_manager) &&
                    (settings.orthographic || (panel.viewport->getViewMatrix() * glm::vec4(settings.focus_point, 1.0f)).z < 0.0f)) {
                    appendPivotShaderOverlay(params, panel, settings, settings.focus_point, 1.0f);
                }
                if (settings.show_pivot || pivot_animation_active) {
                    const float opacity = settings.show_pivot
                                              ? 1.0f
                                              : 1.0f - std::clamp(time_since_set / kPivotDurationSec, 0.0f, 1.0f);
                    appendPivotShaderOverlay(params, panel, settings, panel.viewport->camera.getPivot(), opacity);
                }
            }

            if (scene_manager && !gt_compare) {
                appendCameraFrustumOverlays(params,
                                            panels,
                                            settings,
                                            rendering_manager,
                                            *scene_manager,
                                            scene_state);
            }
        }

        enum class DevResourceKind {
            None,
            Rml,
            Locale
        };

        [[nodiscard]] DevResourceKind devResourceKindForPath(const std::filesystem::path& path) {
            std::string ext = lfs::core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) {
                return static_cast<char>(std::tolower(ch));
            });

            if (ext == ".json")
                return DevResourceKind::Locale;
            if (ext == ".rml" || ext == ".rcss")
                return DevResourceKind::Rml;
            return DevResourceKind::None;
        }

        std::string makeRmlTabDomId(const std::string& id) {
            std::string result = "rp-tab-";
            result.reserve(result.size() + id.size());
            for (const char ch : id) {
                const bool keep = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                                  (ch >= '0' && ch <= '9') || ch == '-' || ch == '_';
                result.push_back(keep ? ch : '-');
            }
            return result;
        }

        PanelInputState maskPointerInputForUnderlay(PanelInputState input) {
            input.mouse_x = -1.0e9f;
            input.mouse_y = -1.0e9f;
            for (auto& value : input.mouse_down)
                value = false;
            for (auto& value : input.mouse_clicked)
                value = false;
            for (auto& value : input.mouse_released)
                value = false;
            input.mouse_wheel = 0.0f;
            input.mouse_wheel_x = 0.0f;
            input.mouse_button_events.clear();
            return input;
        }

        PanelInputState maskInputForBlockedUi(PanelInputState input) {
            input = maskPointerInputForUnderlay(std::move(input));
            input.key_ctrl = false;
            input.key_shift = false;
            input.key_alt = false;
            input.key_super = false;
            input.viewport_keyboard_focus = false;
            input.input_events.clear();
            input.keys_pressed.clear();

            return input;
        }

        [[nodiscard]] bool hasPointerActivity(const FrameInputBuffer& input) {
            return input.mouse_moved || input.mouse_wheel != 0.0f ||
                   input.mouse_down[0] || input.mouse_down[1] || input.mouse_down[2] ||
                   input.mouse_clicked[0] || input.mouse_clicked[1] || input.mouse_clicked[2] ||
                   input.mouse_released[0] || input.mouse_released[1] || input.mouse_released[2];
        }

        [[nodiscard]] bool hasKeyboardActivity(const FrameInputBuffer& input) {
            return !input.keys_pressed.empty() || !input.input_events.empty();
        }

        [[nodiscard]] bool hasMouseButtonDown(const FrameInputBuffer& input) {
            return input.mouse_down[0] || input.mouse_down[1] || input.mouse_down[2];
        }

        [[nodiscard]] bool hasMouseButtonClicked(const FrameInputBuffer& input) {
            return input.mouse_clicked[0] || input.mouse_clicked[1] || input.mouse_clicked[2];
        }

        [[nodiscard]] bool pointInRect(const float x, const float y,
                                       const glm::vec2 pos, const glm::vec2 size,
                                       const float extra = 0.0f) {
            return x >= pos.x - extra &&
                   x < pos.x + size.x + extra &&
                   y >= pos.y - extra &&
                   y < pos.y + size.y + extra;
        }

        void applyFrameInputCapture(RmlRightPanel* right_panel = nullptr,
                                    RmlBottomDock* bottom_dock = nullptr) {
            const bool panel_hosts_want_keyboard = RmlPanelHost::consumeFrameWantsKeyboard();
            const bool panel_hosts_want_text_input = RmlPanelHost::consumeFrameWantsTextInput();
            if (panel_hosts_want_keyboard || panel_hosts_want_text_input) {
                if (right_panel)
                    right_panel->blurFocus();
                if (bottom_dock)
                    bottom_dock->blurFocus();
            }

            auto& focus = guiFocusState();
            if (panel_hosts_want_keyboard)
                focus.want_capture_keyboard = true;
            if (panel_hosts_want_text_input)
                focus.want_text_input = true;
        }

        SDL_Cursor* systemCursorForRequest(const RmlCursorRequest cursor) {
            switch (cursor) {
            case RmlCursorRequest::TextInput: {
                static SDL_Cursor* const value = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_TEXT);
                return value;
            }
            case RmlCursorRequest::Hand: {
                static SDL_Cursor* const value = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_POINTER);
                return value;
            }
            case RmlCursorRequest::ResizeEW: {
                static SDL_Cursor* const value = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_EW_RESIZE);
                return value;
            }
            case RmlCursorRequest::ResizeNS: {
                static SDL_Cursor* const value = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_NS_RESIZE);
                return value;
            }
            case RmlCursorRequest::ResizeNWSE: {
                static SDL_Cursor* const value = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_NWSE_RESIZE);
                return value;
            }
            case RmlCursorRequest::ResizeNESW: {
                static SDL_Cursor* const value = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_NESW_RESIZE);
                return value;
            }
            case RmlCursorRequest::ResizeAll: {
                static SDL_Cursor* const value = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_MOVE);
                return value;
            }
            case RmlCursorRequest::NotAllowed: {
                static SDL_Cursor* const value = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_NOT_ALLOWED);
                return value;
            }
            default:
                return nullptr;
            }
        }

        struct ColorCursorAsset {
            std::vector<uint8_t> rgba;
            int width = 0;
            int height = 0;
        };

        std::optional<ColorCursorAsset> loadColorCursorAsset(const std::string& asset_name) {
            try {
                const auto path = lfs::vis::getAssetPath(asset_name);
                auto [rgba_pixels, width, height, channels] = lfs::core::load_image_with_alpha(path);
                if (!rgba_pixels || width <= 0 || height <= 0 || channels != 4) {
                    lfs::core::free_image(rgba_pixels);
                    return std::nullopt;
                }

                ColorCursorAsset asset;
                asset.rgba.assign(rgba_pixels, rgba_pixels + static_cast<size_t>(width) * height * 4);
                asset.width = width;
                asset.height = height;
                lfs::core::free_image(rgba_pixels);
                return asset;
            } catch (const std::exception& e) {
                LOG_WARN("Could not load cursor asset '{}': {}", asset_name, e.what());
                return std::nullopt;
            }
        }

        SDL_Cursor* createColorCursorFromAsset(const ColorCursorAsset& asset, const int hot_x, const int hot_y) {
            SDL_Surface* surface = SDL_CreateSurfaceFrom(asset.width, asset.height, SDL_PIXELFORMAT_RGBA32,
                                                         const_cast<uint8_t*>(asset.rgba.data()), asset.width * 4);
            if (!surface) {
                return nullptr;
            }

            SDL_Cursor* cursor = SDL_CreateColorCursor(surface, hot_x, hot_y);
            SDL_DestroySurface(surface);
            return cursor;
        }

        SDL_Cursor* loadColorCursorFromAsset(const std::string& asset_name, const int hot_x, const int hot_y) {
            const auto asset = loadColorCursorAsset(asset_name);
            if (!asset) {
                return nullptr;
            }
            return createColorCursorFromAsset(*asset, hot_x, hot_y);
        }

        void applyDefaultWindowStates(std::unordered_map<std::string, bool>& states) {
            states = {
                {"scene_panel", true},
                {"system_console", false},
                {"training_tab", false},
                {"export_dialog", false},
                {"python_console", false},
            };
        }

        std::optional<WindowManager::PersistentWindowState> loadWindowState() {
            if (!automaticWindowStatePersistenceEnabled())
                return std::nullopt;
            const auto paths = lfs::core::UserPaths::resolve();
            if (!paths) {
                LOG_WARN("Unable to resolve window state path: {}",
                         lfs::format_for_developer(paths.error()));
                return std::nullopt;
            }
            std::error_code filesystem_error;
            if (!lfs::core::native_fs::is_regular_file(paths->windowStateFile(), filesystem_error)) {
                if (filesystem_error == std::make_error_code(std::errc::no_such_file_or_directory))
                    LOG_DEBUG("Unable to inspect window state: {}", filesystem_error.message());
                else if (filesystem_error)
                    LOG_WARN("Unable to inspect window state: {}", filesystem_error.message());
                return std::nullopt;
            }
            try {
                const auto json = lfs::core::persisted_settings::readObject(paths->windowStateFile());
                WindowManager::PersistentWindowState state;
                const WindowManager::PersistentWindowState defaults;
                state.x = lfs::core::persisted_settings::field(json, "x", state.x);
                state.y = lfs::core::persisted_settings::field(json, "y", state.y);
                state.width = lfs::core::persisted_settings::field(json, "width", state.width);
                state.height = lfs::core::persisted_settings::field(json, "height", state.height);
                state.maximized = lfs::core::persisted_settings::field(json, "maximized", state.maximized);
                if (state.width <= 0) {
                    LOG_WARN("Invalid saved window width; using its default");
                    state.width = defaults.width;
                }
                if (state.height <= 0) {
                    LOG_WARN("Invalid saved window height; using its default");
                    state.height = defaults.height;
                }
                return state;
            } catch (const std::exception& error) {
                LOG_WARN("Unable to load window state: {}", error.what());
                return std::nullopt;
            }
        }

        void saveWindowState(const WindowManager::PersistentWindowState& state) {
            if (!automaticWindowStatePersistenceEnabled())
                return;
            const auto paths = lfs::core::UserPaths::resolve();
            if (!paths) {
                LOG_WARN("Unable to resolve window state path: {}",
                         lfs::format_for_developer(paths.error()));
                return;
            }
            const nlohmann::json updates = {
                {"x", state.x},
                {"y", state.y},
                {"width", state.width},
                {"height", state.height},
                {"maximized", state.maximized},
            };
            try {
                const auto path = paths->windowStateFile();
                std::error_code error;
                if (lfs::core::native_fs::exists(path, error)) {
                    std::optional<nlohmann::json> old;
                    try {
                        old = lfs::core::persisted_settings::readObject(path);
                    } catch (const std::exception&) {
                        // LFS-CENSUS-OK(empty-catch): mergeForWrite backs up unreadable files.
                    }
                    if (old) {
                        const auto invalid_range = [&old](const char* key, bool positive) {
                            if (!old->contains(key) || !(*old)[key].is_number_integer())
                                return false;
                            try {
                                if ((*old)[key].is_number_unsigned() &&
                                    (*old)[key].get<std::uint64_t>() > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
                                    return true;
                                if (!(*old)[key].is_number_unsigned()) {
                                    const auto number = (*old)[key].get<std::int64_t>();
                                    if (number < std::numeric_limits<int>::min() ||
                                        number > std::numeric_limits<int>::max())
                                        return true;
                                }
                                return positive && (*old)[key].get<int>() <= 0;
                            } catch (const std::exception&) {
                                // LFS-CENSUS-OK(empty-catch): an out-of-range coordinate needs a backup.
                                return true;
                            }
                        };
                        if (invalid_range("x", false) || invalid_range("y", false) ||
                            invalid_range("width", true) || invalid_range("height", true))
                            lfs::core::persisted_settings::backupDamaged(path, paths->backupDir());
                    }
                }
                const auto json = lfs::core::persisted_settings::mergeForWrite(
                    path, updates, "schema_version", 1, nullptr, {}, paths->backupDir());
                if (const auto result = paths->writeWindowStateAtomically(json.dump(2) + '\n'); !result)
                    LOG_WARN("Unable to save window state: {}",
                             lfs::format_for_developer(result.error()));
            } catch (const std::exception& error) {
                LOG_WARN("Unable to save window state: {}", error.what());
            }
        }
    } // namespace

    void detail::appendLineRendererOverlays(VulkanViewportPassParams& params) {
        appendLineRendererCommandOverlays(params);
    }

    GuiManager::GuiManager(VisualizerImpl* viewer)
        : viewer_(viewer),
          sequencer_ui_(viewer, sequencer_ui_state_, &rmlui_manager_),
          gizmo_manager_(viewer),
          async_tasks_(viewer) {

        panel_layout_.loadState();
        syncUndoWorkspace();
        if (const auto saved_window = loadWindowState()) {
            if (auto* const window_manager = viewer_ ? viewer_->getWindowManager() : nullptr)
                window_manager->setInitialWindowState(*saved_window);
        }
        {
            LayoutState state;
            state.load();
            show_vram_hud_ = state.perf_hud_visible;
            perf_hud_expanded_ = state.perf_hud_expanded;
        }

        // Create components
        menu_bar_ = std::make_unique<MenuBar>();
        rml_modal_overlay_ = std::make_unique<RmlModalOverlay>(&rmlui_manager_);
        rml_toast_overlay_ = std::make_unique<RmlToastOverlay>(&rmlui_manager_);
        global_context_menu_ = std::make_unique<GlobalContextMenu>(&rmlui_manager_);
        lfs::python::set_global_context_menu(global_context_menu_.get());
        video_widget_ = lfs::gui::createVideoWidget();
        native_thumbnailer_ = std::make_unique<NativeThumbnailerController>();
        setActiveNativeThumbnailerController(native_thumbnailer_.get());

        // Initialize window states
        applyDefaultWindowStates(window_states_);

        lfs::python::set_modal_enqueue_callback(
            [this](lfs::core::ModalRequest req) { enqueueModal(std::move(req)); });

        setupEventHandlers();
        async_tasks_.setupEvents();
        sequencer_ui_.setupEvents();
        gizmo_manager_.setupEvents();
    }

    bool GuiManager::shouldDeferFileAssociationPrompt() const {
        if (startup_overlay_.isVisible())
            return true;
        if (viewer_ && (viewer_->isPreparingStartupGpu() || viewer_->startupLoadPending()))
            return true;
        if (rml_modal_overlay_ && (rml_modal_overlay_->isOpen() || rml_modal_overlay_->hasPendingRequest()))
            return true;
        return false;
    }

    void GuiManager::promptFileAssociation() {
        if (file_association_checked_ || shouldDeferFileAssociationPrompt())
            return;
        file_association_checked_ = true;
#ifdef _WIN32

        LayoutState state;
        state.load();
        if (state.file_association == "declined")
            return;
        ensureProjectFileAssociation();
        if (areFileAssociationsRegistered())
            return;

        using namespace lichtfeld::Strings;
        lfs::core::ModalRequest req;
        req.title = LOC(FileAssociation::TITLE);
        req.body_rml = "<p>" + std::string(LOC(FileAssociation::MESSAGE)) + "</p>";
        req.style = lfs::core::ModalStyle::Info;
        req.buttons = {
            {LOC(FileAssociation::YES), "primary"},
            {LOC(FileAssociation::NOT_NOW), "secondary"},
            {LOC(FileAssociation::DONT_ASK), "secondary"},
        };
        req.on_result = [](const lfs::core::ModalResult& result) {
            LayoutState ls;
            ls.load();

            if (result.button_label == LOC(FileAssociation::YES)) {
                registerFileAssociations();
                openFileAssociationSettings();
                return;
            } else if (result.button_label == LOC(FileAssociation::DONT_ASK)) {
                ls.file_association = "declined";
            } else {
                return;
            }
            ls.saveUserPreferences();
        };

        enqueueModal(std::move(req));
#endif
    }

    void GuiManager::syncNativeThumbnailerOnStartup() {
        if (native_thumbnailer_started_ || shouldDeferFileAssociationPrompt())
            return;
        native_thumbnailer_started_ = true;
        if (native_thumbnailer_)
            native_thumbnailer_->scheduleStartupSync();
    }

    GuiManager::~GuiManager() {
        setActiveNativeThumbnailerController(nullptr);
        if (native_thumbnailer_)
            native_thumbnailer_->shutdown();
        SDL_ShowCursor();
    }

    std::unordered_set<int> GuiManager::visibleCameraUids() const {
        return native_scene_panel_ ? native_scene_panel_->visibleCameraUids()
                                   : std::unordered_set<int>{};
    }

    void GuiManager::notifyCameraThumbnailReady(const bool defer) {
        const auto now = std::chrono::steady_clock::now();
        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                now.time_since_epoch())
                                .count();
        constexpr std::int64_t kRefreshIntervalNs = 100000000LL;
        const auto last_refresh_ns = camera_thumbnail_last_refresh_ns_.load(std::memory_order_acquire);
        const auto paced_ns = std::max(now_ns, last_refresh_ns + kRefreshIntervalNs);
        const auto requested_ns = defer ? std::max(paced_ns, now_ns + kRefreshIntervalNs) : paced_ns;
        const bool was_pending = camera_thumbnail_refresh_pending_.exchange(true, std::memory_order_acq_rel);

        if (!was_pending) {
            auto due_ns = camera_thumbnail_refresh_due_ns_.load(std::memory_order_acquire);
            while (due_ns < requested_ns) {
                if (camera_thumbnail_refresh_due_ns_.compare_exchange_weak(
                        due_ns, requested_ns, std::memory_order_acq_rel))
                    break;
            }
        }

        // The first completion wakes a sleeping event loop. Once a refresh is
        // pending, the loop already has either a current frame or a timer for
        // the next 100 ms deadline; waking once per decoded JPEG defeats the
        // coalescing and produces a frame per completion.
        if (!defer && !was_pending && viewer_ && viewer_->getWindowManager())
            viewer_->getWindowManager()->wakeEventLoop();
    }

    void GuiManager::notifyCameraThumbnailBatchReady() {
        const auto now = std::chrono::steady_clock::now();
        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                now.time_since_epoch())
                                .count();
        camera_thumbnail_refresh_pending_.store(true, std::memory_order_release);
        camera_thumbnail_refresh_due_ns_.store(now_ns, std::memory_order_release);
        if (viewer_ && viewer_->getWindowManager())
            viewer_->getWindowManager()->wakeEventLoop();
    }

    bool GuiManager::cameraThumbnailRefreshDue(
        const std::chrono::steady_clock::time_point now) const {
        if (!camera_thumbnail_refresh_pending_.load(std::memory_order_acquire))
            return false;
        const auto due_ns = camera_thumbnail_refresh_due_ns_.load(std::memory_order_acquire);
        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                now.time_since_epoch())
                                .count();
        return due_ns == 0 || now_ns >= due_ns;
    }

    bool GuiManager::consumeCameraThumbnailRefresh() {
        if (!cameraThumbnailRefreshDue(std::chrono::steady_clock::now()))
            return false;
        const bool consumed = camera_thumbnail_refresh_pending_.exchange(false, std::memory_order_acq_rel);
        if (consumed) {
            const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch())
                                    .count();
            camera_thumbnail_last_refresh_ns_.store(now_ns, std::memory_order_release);
        }
        return consumed;
    }

    bool GuiManager::selectAllSceneNodesIfFocused() {
        return native_scene_panel_ && native_scene_panel_->selectAllIfFocused();
    }

    bool GuiManager::toggleSceneSelectionVisibilityIfFocused() {
        return native_scene_panel_ && native_scene_panel_->toggleSelectionVisibilityIfFocused();
    }

    bool GuiManager::toggleSceneSelectionTrainingIfFocused() {
        return native_scene_panel_ && native_scene_panel_->toggleSelectionTrainingIfFocused();
    }

    bool GuiManager::groupSelectedSceneNodesIfFocused() {
        return native_scene_panel_ && native_scene_panel_->groupSelectedNodesIfFocused();
    }

    bool GuiManager::ungroupSelectedSceneNodeIfFocused() {
        return native_scene_panel_ && native_scene_panel_->ungroupSelectedNodeIfFocused();
    }

    bool GuiManager::requestDeleteSceneSelectionIfAvailable() {
        return native_scene_panel_ && native_scene_panel_->requestDeleteSelectionIfAvailable();
    }

    SceneTreeSessionChrome GuiManager::captureSceneTreeChrome(
        const lfs::core::Scene& scene) const {
        if (native_scene_panel_)
            return native_scene_panel_->captureTreeChrome(scene);
        return pending_scene_tree_chrome_;
    }

    void GuiManager::applySceneTreeChrome(
        const SceneTreeSessionChrome& chrome) {
        pending_scene_tree_chrome_ = chrome;
        if (native_scene_panel_)
            native_scene_panel_->applyTreeChrome(chrome);
    }

    void GuiManager::resetSceneTreeChrome() {
        pending_scene_tree_chrome_ = {};
        if (native_scene_panel_)
            native_scene_panel_->resetTreeChrome();
    }

    float GuiManager::tabStripScroll() const {
        return rml_right_panel_.tabStripScroll();
    }

    void GuiManager::setTabStripScroll(const float value) {
        rml_right_panel_.setTabStripScroll(value);
    }

    void GuiManager::initCustomCursors() {
        if (!pipette_cursor_) {
            // The tip of the dropper sits near the lower-left corner in the 24x24 Tabler asset.
            pipette_cursor_ = loadColorCursorFromAsset("icon/color-picker.png", 4, 19);
            if (!pipette_cursor_)
                LOG_WARN("Could not create pipette cursor from icon/color-picker.png");
        }

        const auto init_selection_badge = [&](const std::string& asset_name,
                                              SDL_Cursor*& cursor,
                                              std::vector<uint8_t>& pixels) {
            if (cursor || !pixels.empty()) {
                return;
            }
            const auto asset = loadColorCursorAsset(asset_name);
            if (!asset) {
                LOG_WARN("Could not load selection cursor asset {}", asset_name);
                return;
            }
            if (selection_badge_width_ == 0) {
                selection_badge_width_ = asset->width;
                selection_badge_height_ = asset->height;
            }
            pixels = asset->rgba;
            cursor = createColorCursorFromAsset(*asset, 2, 2);
            if (!cursor)
                LOG_WARN("Could not create selection cursor from {}", asset_name);
        };

        init_selection_badge("icon/cursor/select-add.png", selection_add_cursor_, selection_add_badge_pixels_);
        init_selection_badge("icon/cursor/select-remove.png", selection_remove_cursor_, selection_remove_badge_pixels_);
        init_selection_badge("icon/cursor/select-intersect.png", selection_intersect_cursor_, selection_intersect_badge_pixels_);
    }

    void GuiManager::destroyCustomCursors() {
        setCursorIfChanged(SDL_GetDefaultCursor());
        last_selection_cursor_ = nullptr;
        if (pipette_cursor_) {
            SDL_DestroyCursor(pipette_cursor_);
            pipette_cursor_ = nullptr;
        }
        if (selection_add_cursor_) {
            SDL_DestroyCursor(selection_add_cursor_);
            selection_add_cursor_ = nullptr;
        }
        if (selection_remove_cursor_) {
            SDL_DestroyCursor(selection_remove_cursor_);
            selection_remove_cursor_ = nullptr;
        }
        if (selection_intersect_cursor_) {
            SDL_DestroyCursor(selection_intersect_cursor_);
            selection_intersect_cursor_ = nullptr;
        }
        SDL_Cursor* const ring_cursor = selection_ring_cursor_;
        SDL_Cursor* const pending_ring_cursor = selection_ring_cursor_pending_destroy_;
        selection_ring_cursor_ = nullptr;
        selection_ring_cursor_pending_destroy_ = nullptr;
        if (ring_cursor)
            SDL_DestroyCursor(ring_cursor);
        if (pending_ring_cursor && pending_ring_cursor != ring_cursor)
            SDL_DestroyCursor(pending_ring_cursor);
        selection_ring_cursor_key_ = {};
        selection_ring_cursor_attempted_ = false;
        selection_ring_theme_signature_valid_ = false;
        selection_add_badge_pixels_.clear();
        selection_remove_badge_pixels_.clear();
        selection_intersect_badge_pixels_.clear();
        selection_badge_width_ = 0;
        selection_badge_height_ = 0;
    }

    void GuiManager::updateFloatingPanelCursorVisibility() {
        bool should_hide = false;
        if (viewer_ && !ui_hidden_) {
            if (auto* const window = viewer_->getWindow()) {
                const auto flags = SDL_GetWindowFlags(window);
                should_hide = (flags & SDL_WINDOW_INPUT_FOCUS) != 0 &&
                              (flags & SDL_WINDOW_MOUSE_FOCUS) != 0 &&
                              PanelRegistry::instance().has_active_floating_drag();
            }
        }

        if (should_hide) {
            if (!floating_panel_cursor_hidden_) {
                SDL_HideCursor();
                floating_panel_cursor_hidden_ = true;
            }
        } else if (floating_panel_cursor_hidden_) {
            SDL_ShowCursor();
            floating_panel_cursor_hidden_ = false;
        }
    }

    void GuiManager::renderFloatingPanelDragCursor() {
        if (!floating_panel_cursor_hidden_ || !s_frame_input)
            return;

        const float dp = std::max(current_ui_scale_, 1.0f);
        if (!vulkan_gui_) {
            auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr;
            auto* const overlay = rendering ? rendering->getScreenOverlayRenderer() : nullptr;
            if (!overlay || !overlay->isFrameActive())
                return;

            const glm::vec2 tip{s_frame_input->mouse_x, s_frame_input->mouse_y};
            const std::array<glm::vec2, 7> points = {
                tip + glm::vec2{0.0f, 0.0f},
                tip + glm::vec2{0.0f, 14.0f * dp},
                tip + glm::vec2{4.0f * dp, 10.0f * dp},
                tip + glm::vec2{7.5f * dp, 19.0f * dp},
                tip + glm::vec2{10.5f * dp, 17.0f * dp},
                tip + glm::vec2{7.0f * dp, 9.0f * dp},
                tip + glm::vec2{12.0f * dp, 9.0f * dp},
            };
            const std::array<glm::vec2, 3> head = {points[0], points[1], points[6]};
            const std::array<glm::vec2, 4> shaft = {points[2], points[3], points[4], points[5]};
            overlay->addConvexPolyFilled(head, {1.0f, 1.0f, 1.0f, 1.0f});
            overlay->addConvexPolyFilled(shaft, {1.0f, 1.0f, 1.0f, 1.0f});
            overlay->addPolyline(points, {0.0f, 0.0f, 0.0f, 1.0f}, true, dp);
            return;
        }

        auto* const render_interface = rmlui_manager_.getVulkanRenderInterface();
        if (!render_interface)
            return;

        if (floating_panel_drag_cursor_geometry_ == 0 ||
            floating_panel_drag_cursor_geometry_scale_ != dp) {
            destroyFloatingPanelDragCursorGeometry();

            const std::array<glm::vec2, 7> points = {
                glm::vec2{0.0f, 0.0f},
                glm::vec2{0.0f, 14.0f * dp},
                glm::vec2{4.0f * dp, 10.0f * dp},
                glm::vec2{7.5f * dp, 19.0f * dp},
                glm::vec2{10.5f * dp, 17.0f * dp},
                glm::vec2{7.0f * dp, 9.0f * dp},
                glm::vec2{12.0f * dp, 9.0f * dp},
            };
            std::vector<Rml::Vertex> vertices;
            std::vector<int> indices;
            const Rml::ColourbPremultiplied white(255, 255, 255, 255);
            const Rml::ColourbPremultiplied black(0, 0, 0, 255);
            const auto add_triangle = [&](const glm::vec2 a, const glm::vec2 b,
                                          const glm::vec2 c, const Rml::ColourbPremultiplied color) {
                const int first = static_cast<int>(vertices.size());
                vertices.push_back({Rml::Vector2f(a.x, a.y), color, {}});
                vertices.push_back({Rml::Vector2f(b.x, b.y), color, {}});
                vertices.push_back({Rml::Vector2f(c.x, c.y), color, {}});
                indices.insert(indices.end(), {first, first + 1, first + 2});
            };
            const auto add_segment = [&](const glm::vec2 a, const glm::vec2 b,
                                         const Rml::ColourbPremultiplied color) {
                const glm::vec2 direction = b - a;
                const float length = glm::length(direction);
                if (length <= 0.0f)
                    return;
                const glm::vec2 normal{-direction.y / length * dp * 0.5f,
                                       direction.x / length * dp * 0.5f};
                const int first = static_cast<int>(vertices.size());
                const std::array<glm::vec2, 4> quad = {
                    a + normal, a - normal, b - normal, b + normal};
                for (const auto point : quad)
                    vertices.push_back({Rml::Vector2f(point.x, point.y), color, {}});
                indices.insert(indices.end(), {first, first + 1, first + 2,
                                               first, first + 2, first + 3});
            };

            add_triangle(points[0], points[1], points[6], white);
            add_triangle(points[2], points[3], points[4], white);
            add_triangle(points[2], points[4], points[5], white);
            for (std::size_t i = 0; i < points.size(); ++i)
                add_segment(points[i], points[(i + 1) % points.size()], black);

            floating_panel_drag_cursor_geometry_ = render_interface->CompileGeometry(
                {vertices.data(), vertices.size()}, {indices.data(), indices.size()});
            if (floating_panel_drag_cursor_geometry_ != 0)
                floating_panel_drag_cursor_geometry_scale_ = dp;
        }

        if (floating_panel_drag_cursor_geometry_ != 0) {
            render_interface->ResetContextRenderState();
            render_interface->RenderGeometry(
                floating_panel_drag_cursor_geometry_,
                {s_frame_input->mouse_x, s_frame_input->mouse_y}, {});
        }
    }

    void GuiManager::destroyFloatingPanelDragCursorGeometry() {
        if (floating_panel_drag_cursor_geometry_ == 0)
            return;
        if (auto* const render_interface = rmlui_manager_.getVulkanRenderInterface())
            render_interface->ReleaseGeometry(floating_panel_drag_cursor_geometry_);
        floating_panel_drag_cursor_geometry_ = 0;
        floating_panel_drag_cursor_geometry_scale_ = 0.0f;
    }

    std::optional<GuiManager::SelectionRingCursorParameters>
    GuiManager::computeSelectionRingCursorParameters(const float mouse_x, const float mouse_y) const {
        if (!viewer_ || guiFocusState().want_capture_mouse ||
            !isPositionInViewport(mouse_x, mouse_y)) {
            return std::nullopt;
        }

        // Some Wayland compositors independently present the custom SDL cursor
        // and the Vulkan selection-brush fallback. SDL may use XWayland inside a
        // Wayland desktop, so consult the session markers as well as its active
        // video driver. The fallback has identical selection semantics, so keep
        // hardware brush cursors off in these sessions to avoid a duplicate ring.
        const char* const video_driver = SDL_GetCurrentVideoDriver();
        const char* const session_type = std::getenv("XDG_SESSION_TYPE");
        if ((video_driver && std::strcmp(video_driver, "wayland") == 0) ||
            (session_type && std::strcmp(session_type, "wayland") == 0) ||
            std::getenv("WAYLAND_DISPLAY")) {
            return std::nullopt;
        }

        const auto* const selection_tool = viewer_->getSelectionTool();
        if (!selection_tool || !selection_tool->isEnabled() ||
            viewer_->getEditorContext().getActiveTool() != ToolType::Selection) {
            return std::nullopt;
        }

        auto* const rendering = viewer_->getRenderingManager();
        if (!rendering || rendering->getSelectionPreviewMode() != SelectionPreviewMode::Centers ||
            !rendering->isCursorPreviewActive()) {
            return std::nullopt;
        }

        float render_radius = 0.0f;
        bool add_mode = true;
        [[maybe_unused]] float cursor_x = 0.0f;
        [[maybe_unused]] float cursor_y = 0.0f;
        rendering->getCursorPreviewState(cursor_x, cursor_y, render_radius, add_mode);
        const auto panel = rendering->resolveViewerPanel(
            viewer_->getViewport(),
            viewport_layout_.pos,
            viewport_layout_.size,
            std::nullopt,
            rendering->getCursorPreviewPanel());
        if (!panel || !panel->valid()) {
            return std::nullopt;
        }
        if (mouse_x < panel->x || mouse_x >= panel->x + panel->width ||
            mouse_y < panel->y || mouse_y >= panel->y + panel->height) {
            return std::nullopt;
        }

        const auto pointer_hit = hitTestPointer(mouse_x, mouse_y);
        if (pointer_hit.blocks_pointer || pointer_hit.blocks_mouse_button ||
            gizmo_manager_.isViewportGizmoDragging() ||
            gizmo_manager_.isPositionInViewportGizmo(mouse_x, mouse_y)) {
            return std::nullopt;
        }
        if (const auto* const input_controller = viewer_->getInputController();
            input_controller && input_controller->hasViewportCursorOverride()) {
            return std::nullopt;
        }

        const float screen_radius = render_radius *
                                    (panel->width / static_cast<float>(panel->render_width));
        const int radius_px = std::lround(screen_radius);
        if (!useHardwareSelectionRing(true, SelectionPreviewMode::Centers, radius_px)) {
            return std::nullopt;
        }

        std::optional<input::SelectionOp> selection_op;
        if (auto* const input_controller = viewer_->getInputController()) {
            selection_op = input_controller->selectionDragOperation();
            if (!selection_op) {
                selection_op = input::selectionOpForModifiers(
                    input_controller->getBindings(),
                    input::ToolMode::SELECTION,
                    input_controller->currentModifierKeys());
            }
        }

        SelectionCursorOperation operation = SelectionCursorOperation::Replace;
        if (selection_op == input::SelectionOp::Add) {
            operation = SelectionCursorOperation::Add;
        } else if (selection_op == input::SelectionOp::Remove) {
            operation = SelectionCursorOperation::Remove;
        } else if (selection_op == input::SelectionOp::Intersect) {
            operation = SelectionCursorOperation::Intersect;
        }

        const auto& theme_palette = theme().palette;
        const auto& ring_color = (operation == SelectionCursorOperation::Remove ||
                                  (!selection_op && !add_mode))
                                     ? theme_palette.error
                                     : theme_palette.success;
        const auto to_byte = [](const float value) {
            return static_cast<uint8_t>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
        };
        const SelectionCursorColor color{
            to_byte(ring_color.x), to_byte(ring_color.y), to_byte(ring_color.z), to_byte(0.8f)};

        if (!selection_ring_theme_signature_valid_) {
            selection_ring_theme_signature_ = rml_theme::currentThemeSignature();
            selection_ring_theme_signature_valid_ = true;
        }
        return SelectionRingCursorParameters{
            .key = SelectionRingCursorKey{
                .radius_px = radius_px,
                .theme_signature = selection_ring_theme_signature_,
                .color = color,
                .operation = operation,
            },
            .operation = operation,
        };
    }

    std::optional<GuiManager::SelectionRingCursorParameters>
    GuiManager::selectionRingCursorParameters(const float mouse_x, const float mouse_y) const {
        const auto frame_serial = viewer_ && viewer_->getWindowManager()
                                      ? viewer_->getWindowManager()->frameInput().serial
                                      : 0;
        if (selection_ring_cursor_cache_.valid &&
            selection_ring_cursor_cache_.frame_serial == frame_serial) {
            return selection_ring_cursor_cache_.parameters;
        }

        selection_ring_cursor_cache_.valid = true;
        selection_ring_cursor_cache_.frame_serial = frame_serial;
        selection_ring_cursor_cache_.parameters =
            computeSelectionRingCursorParameters(mouse_x, mouse_y);
        return selection_ring_cursor_cache_.parameters;
    }

    bool GuiManager::isHardwareSelectionRingActive() const {
        // Eligibility decides which cursor to install, not whether an installed
        // ring still suppresses the software fallback (including during replacement).
        return isSelectionRingCursorCurrent(SDL_GetCursor(), selection_ring_cursor_,
                                            selection_ring_cursor_pending_destroy_);
    }

    bool GuiManager::selectionCursorNeedsRender(const float mouse_x, const float mouse_y) const {
        // A current ring suppresses overlays, but leaving its eligible region
        // must still wake the GUI so it can install the appropriate cursor.
        return !isHardwareSelectionRingActive() ||
               !selectionRingCursorParameters(mouse_x, mouse_y).has_value();
    }

    void GuiManager::prepareSelectionRingCursor(const float mouse_x, const float mouse_y) {
        if (selection_ring_cursor_pending_destroy_ &&
            selection_ring_cursor_pending_destroy_ != SDL_GetCursor()) {
            SDL_DestroyCursor(selection_ring_cursor_pending_destroy_);
            selection_ring_cursor_pending_destroy_ = nullptr;
        }

        const auto parameters = selectionRingCursorParameters(mouse_x, mouse_y);
        if (!parameters) {
            return;
        }
        if (selection_ring_cursor_attempted_ &&
            selection_ring_cursor_key_ == parameters->key) {
            return;
        }

        selection_ring_cursor_key_ = parameters->key;
        selection_ring_cursor_attempted_ = true;
        const std::vector<uint8_t>* badge_pixels = nullptr;
        switch (parameters->operation) {
        case SelectionCursorOperation::Add:
            badge_pixels = &selection_add_badge_pixels_;
            break;
        case SelectionCursorOperation::Remove:
            badge_pixels = &selection_remove_badge_pixels_;
            break;
        case SelectionCursorOperation::Intersect:
            badge_pixels = &selection_intersect_badge_pixels_;
            break;
        case SelectionCursorOperation::Replace:
            break;
        }

        auto image = makeSelectionCursorImage(
            parameters->key.radius_px,
            parameters->key.color,
            badge_pixels ? std::span<const uint8_t>(*badge_pixels) : std::span<const uint8_t>{},
            badge_pixels ? selection_badge_width_ : 0,
            badge_pixels ? selection_badge_height_ : 0);
        if (!image.valid()) {
            return;
        }

        const ColorCursorAsset asset{
            .rgba = std::move(image.rgba),
            .width = image.size,
            .height = image.size,
        };
        SDL_Cursor* const cursor = createColorCursorFromAsset(asset, image.hotspot, image.hotspot);
        if (!cursor) {
            if (selection_ring_cursor_ == SDL_GetCursor())
                setCursorIfChanged(SDL_GetDefaultCursor());
            SDL_Cursor* const failed_cursor = selection_ring_cursor_;
            selection_ring_cursor_ = nullptr;
            if (failed_cursor == selection_ring_cursor_pending_destroy_)
                selection_ring_cursor_pending_destroy_ = nullptr;
            if (failed_cursor && failed_cursor != selection_ring_cursor_pending_destroy_)
                SDL_DestroyCursor(failed_cursor);
            last_selection_cursor_ = nullptr;
            return;
        }

        if (selection_ring_cursor_) {
            selection_ring_cursor_pending_destroy_ = selection_ring_cursor_;
        }
        selection_ring_cursor_ = cursor;
    }

    void GuiManager::applyRmlCursorRequest(const RmlCursorRequest req) {
        SDL_Cursor* cursor = nullptr;
        if (req != RmlCursorRequest::Pipette && pipette_cursor_)
            cursor = SDL_GetDefaultCursor();

        switch (req) {
        case RmlCursorRequest::Arrow:
            cursor = SDL_GetDefaultCursor();
            break;
        case RmlCursorRequest::TextInput:
        case RmlCursorRequest::Hand:
        case RmlCursorRequest::ResizeEW:
        case RmlCursorRequest::ResizeNS:
        case RmlCursorRequest::ResizeNWSE:
        case RmlCursorRequest::ResizeNESW:
        case RmlCursorRequest::ResizeAll:
        case RmlCursorRequest::NotAllowed:
            cursor = systemCursorForRequest(req);
            break;
        case RmlCursorRequest::Pipette:
            cursor = pipette_cursor_ ? pipette_cursor_ : SDL_GetDefaultCursor();
            break;
        case RmlCursorRequest::None:
            break;
        }
        if (cursor)
            setCursorIfChanged(cursor);
    }

    void GuiManager::initMenuBar() {
        menu_bar_->setOnShowPythonConsole([this]() {
            window_states_["python_console"] = !window_states_["python_console"];
        });
    }

    FontSet GuiManager::buildFontSet() const {
        FontSet fs{font_regular_, font_bold_, font_heading_, font_small_, font_section_, font_monospace_};
        for (int i = 0; i < FontSet::MONO_SIZE_COUNT; ++i) {
            fs.monospace_sized[i] = mono_fonts_[i];
            fs.monospace_sizes[i] = mono_font_scales_[i];
        }
        return fs;
    }

    void GuiManager::rebuildFonts(float scale) {
        font_regular_ = nullptr;
        font_bold_ = nullptr;
        font_heading_ = nullptr;
        font_small_ = nullptr;
        font_section_ = nullptr;
        font_monospace_ = nullptr;
        std::fill(std::begin(mono_fonts_), std::end(mono_fonts_), nullptr);
        std::fill(std::begin(mono_font_scales_), std::end(mono_font_scales_), 0.0f);

        const auto& t = theme();
        try {
            // Same chain as the RmlUi panels, so both show the same characters.
            std::vector fonts{lfs::vis::getAssetPath("fonts/" + t.fonts.regular_path)};
            for (const char* const fallback : {"fonts/NotoSansJP-Regular.ttf", "fonts/NotoSansKR-Regular.ttf"}) {
                try {
                    fonts.push_back(lfs::vis::getAssetPath(fallback));
                } catch (const std::exception& e) {
                    LOG_WARN("Overlay font atlas: fallback font unavailable: {}", e.what());
                }
            }
            const float atlas_size_px = std::round(t.fonts.large_size * scale);
            if (!g_overlay_atlas.load(fonts, atlas_size_px)) {
                LOG_WARN("Overlay font atlas not built; selection/tool labels won't render");
            }
        } catch (const std::exception& e) {
            LOG_WARN("Overlay font atlas: failed to resolve regular font path: {}", e.what());
        }
        // The Python extension and the visualizer both link the renderer statically.
        // Store the metric provider on the same renderer used to draw the text.
        if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr) {
            rendering->getScreenOverlayRenderer()->setTextMeasureFn(&measureOverlayText);
        }
    }

    void GuiManager::applyUiScale(float scale) {
        scale = std::clamp(scale, 1.0f, 4.0f);
        const float previous_scale = current_ui_scale_;

        rmlui_manager_.setDpRatio(scale);
        lfs::vis::setThemeDpiScale(scale);
        lfs::python::set_shared_dpi_scale(scale);
        PanelRegistry::instance().rescale_floating_panels(previous_scale, scale);
        applyDefaultStyle();
        rebuildFonts(scale);
        current_ui_scale_ = scale;
        lfs::python::request_redraw();
    }

    void GuiManager::init() {
        vulkan_gui_ = viewer_ && viewer_->getWindowManager() && viewer_->getWindowManager()->isVulkan();
        deferred_startup_work_pending_ = true;
        first_render_completed_ = false;

        lfs::python::set_ui_texture_service(
            [](const unsigned char*, int, int, int) -> lfs::python::TextureResult {
                return {0, 0, 0};
            },
            [](uint64_t) {},
            []() -> int {
                constexpr int FALLBACK_MAX_TEXTURE_SIZE = 4096;
                return FALLBACK_MAX_TEXTURE_SIZE;
            });

        auto* vulkan_context = viewer_->getWindowManager()->getVulkanContext();
        if (!vulkan_context) {
            throw std::runtime_error("Failed to initialize Vulkan UI context");
        }
        setVulkanUiTextureContext(vulkan_context);

        // Initialize localization system
        auto& loc = lfs::event::LocalizationManager::getInstance();
        std::filesystem::path locale_dir = lfs::core::getLocalesDir();
#ifdef LFS_DEV_LOCALE_SOURCE_DIR
        {
            const auto source_locale_dir = lfs::core::utf8_to_path(LFS_DEV_LOCALE_SOURCE_DIR);
            if (lfs::core::native_fs::exists(source_locale_dir) &&
                lfs::core::native_fs::is_directory(source_locale_dir)) {
                locale_dir = source_locale_dir;
            }
        }
#endif
        const std::string locale_path = lfs::core::path_to_utf8(locale_dir);
        if (!loc.initialize(locale_path)) {
            LOG_WARN("Failed to initialize localization system, using default strings");
        } else {
            if (!viewer_->options_.safe_mode) {
                const std::string saved_language = lfs::vis::loadLanguagePreference();
                if (!saved_language.empty() && !loc.setLanguage(saved_language)) {
                    LOG_WARN("Saved language preference '{}' is unavailable; using {}",
                             saved_language,
                             loc.getCurrentLanguage());
                    lfs::vis::clearLanguagePreference();
                }
            }
        }

        if (LayoutState::takeLegacyLayoutBackupNotice())
            enqueueToast(ToastRequest{
                .title = LOC("preferences.ui_preferences_backup_title"),
                .message = LOC("preferences.legacy_layout_backup_message"),
                .level = ErrorNoticeLevel::Warning,
            });
        if (lfs::core::takeLegacySettingsMigrationNotice())
            enqueueToast(ToastRequest{
                .title = LOC("preferences.legacy_settings_conflict_title"),
                .message = LOC("preferences.legacy_settings_conflict_message"),
                .level = ErrorNoticeLevel::Warning,
            });

        float saved_scale = lfs::vis::loadUiScalePreference();
        if (saved_scale <= 0.0f)
            saved_scale = SDL_GetWindowDisplayScale(viewer_->getWindow());
        current_ui_scale_ = std::clamp(saved_scale, 1.0f, 4.0f);

        lfs::python::set_shared_dpi_scale(current_ui_scale_);
        lfs::vis::setThemeDpiScale(current_ui_scale_);
        initCustomCursors();

        // Set application icon
        try {
            const auto icon_path = lfs::vis::getAssetPath("lichtfeld-icon.png");
            const auto [data, width, height, channels] = lfs::core::load_image_with_alpha(icon_path);

            SDL_Surface* icon_surface = SDL_CreateSurfaceFrom(width, height, SDL_PIXELFORMAT_RGBA32, data, width * 4);
            if (icon_surface) {
                SDL_SetWindowIcon(viewer_->getWindow(), icon_surface);
                SDL_DestroySurface(icon_surface);
            }
            lfs::core::free_image(data);
        } catch (const std::exception& e) {
            LOG_WARN("Could not load application icon: {}", e.what());
        }

        applyDefaultStyle();
        rebuildFonts(current_ui_scale_);

        initMenuBar();

        if (!drag_drop_.init(viewer_->getWindow())) {
            LOG_WARN("Native drag-drop initialization failed, drag-drop will use SDL events only");
        }
        drag_drop_.setFileDropCallback([this](const std::vector<std::string>& paths) {
            LOG_INFO("Files dropped via native drag-drop: {} file(s)", paths.size());
            if (auto* const ic = viewer_->getInputController()) {
                ic->handleFileDrop(paths);
            } else {
                LOG_ERROR("InputController not available for file drop handling");
            }
        });

        {
            auto* rml_vulkan_context = viewer_->getWindowManager()->getVulkanContext();
            if (!rml_vulkan_context || !rmlui_manager_.initVulkan(viewer_->getWindow(), *rml_vulkan_context, current_ui_scale_, viewer_->options_.safe_mode)) {
                throw std::runtime_error("Failed to initialize RmlUI Vulkan backend");
            }
        }
        lfs::vis::setThemeChangeCallback([this](const std::string& theme_id) {
            rmlui_manager_.activateTheme(theme_id);
            selection_ring_cursor_key_ = {};
            selection_ring_cursor_attempted_ = false;
            selection_ring_theme_signature_valid_ = false;
            if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr) {
                rendering->markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
            }
        });
        lfs::python::set_rml_manager(&rmlui_manager_);
        rmlui_manager_.setPreviewMemoryProvider([this](std::string_view key) {
            return async_tasks_.assistedMasking().sequencePreview(key);
        });
        rmlui_manager_.setPreviewCameraUndistortResolver(
            [this](const int cam_uid, const int view_index, const bool undistort)
                -> std::optional<lfs::core::UndistortParams> {
                auto* const scene_mgr = viewer_ ? viewer_->getSceneManager() : nullptr;
                if (!scene_mgr)
                    return std::nullopt;
                const auto cam = scene_mgr->getScene().getCameraByUid(cam_uid);
                if (!cam)
                    return std::nullopt;
                if (view_index >= 0) {
                    const auto plan = lfs::core::plan_camera_views_default(*cam);
                    if (static_cast<size_t>(view_index) < plan.size())
                        return plan[static_cast<size_t>(view_index)].params;
                    return std::nullopt;
                }
                if (view_index == lfs::core::events::cmd::kRawCameraViewIndex)
                    return std::nullopt;
                if (undistort) {
                    const auto plan = lfs::core::plan_camera_views_default(*cam);
                    if (!plan.empty())
                        return plan[0].params;
                    if (cam->is_undistort_precomputed())
                        return cam->undistort_params();
                }
                return std::nullopt;
            });
        initDevResourceHotReload();

        startup_overlay_.init(&rmlui_manager_);
        const bool startup_overlay_enabled = viewer_->options_.show_startup_overlay;
        if (!startup_overlay_enabled) {
            startup_overlay_.dismiss();
        }
        rml_shell_frame_.init(&rmlui_manager_);
        rml_right_panel_.init(&rmlui_manager_);
        rml_right_panel_.on_tab_changed = [this](const std::string& id) {
            if (panel_layout_.getActiveTab() != id && viewer_) {
                viewer_->projectMarkSessionChapterCommitted("GUIL");
            }
            panel_layout_.setActiveTab(id);
            auto& panels = PanelRegistry::instance();
            const auto selected = panels.get_panel(id);
            if (!selected || selected->companions.dock.empty())
                return;
            const auto active_dock = panel_layout_.getBottomDockActiveTab();
            for (const auto& tab : panels.get_panels_for_space(PanelSpace::MainPanelTab)) {
                if (tab.id == id)
                    continue;
                const auto other = panels.get_panel(tab.id);
                if (!other || other->companions.dock.empty())
                    continue;
                if (!other->companions.preview.empty())
                    panels.set_panel_enabled(other->companions.preview, false);
                if (active_dock != other->companions.dock)
                    continue;
                if (panels.is_panel_enabled(selected->companions.dock)) {
                    panel_layout_.setBottomDockActiveTab(selected->companions.dock);
                } else if (other->companions.hide_on_close) {
                    panel_layout_.setBottomDockActiveTab({});
                }
                return;
            }
            if (selected->companions.hide_on_close && panels.is_panel_enabled(selected->companions.dock))
                panel_layout_.setBottomDockActiveTab(selected->companions.dock);
        };
        rml_right_panel_.on_tab_closed = [this](const std::string& id) {
            closed_plugin_tab_ = id;
        };
        rml_right_panel_.on_splitter_height = [this](float height, float panel_height) {
            viewer_->getRenderingManager()->setViewportResizeActive(true);
            panel_layout_.setScenePanelHeight(height, panel_height);
        };
        rml_right_panel_.on_splitter_end = [this]() {
            viewer_->getRenderingManager()->setViewportResizeActive(false);
            viewer_->projectMarkSessionChapterCommitted("GUIL");
        };
        rml_right_panel_.on_resize_width = [this](float width) {
            viewer_->getRenderingManager()->setViewportResizeActive(true);
            int ww = 0;
            int wh = 0;
            SDL_GetWindowSizeInPixels(viewer_->getWindow(), &ww, &wh);
            ScreenState ss;
            ss.work_pos = {0.0f, 0.0f};
            ss.work_size = {static_cast<float>(ww), static_cast<float>(wh)};
            panel_layout_.setRightPanelWidth(width, ss);
        };
        rml_right_panel_.on_resize_end = [this]() {
            viewer_->getRenderingManager()->setViewportResizeActive(false);
            viewer_->projectMarkSessionChapterCommitted("GUIL");
        };
        rml_bottom_dock_.init(&rmlui_manager_);
        rml_bottom_dock_.on_tab_changed = [this](const std::string& id) {
            if (panel_layout_.getBottomDockActiveTab() != id && viewer_) {
                viewer_->projectMarkSessionChapterCommitted("GUIL");
            }
            auto& panels = PanelRegistry::instance();
            const auto active_rail = panels.get_panel(panel_layout_.getActiveTab());
            if (active_rail && !active_rail->companions.dock.empty() && active_rail->companions.dock != id) {
                for (const auto& tab : panels.get_panels_for_space(PanelSpace::MainPanelTab)) {
                    const auto candidate = panels.get_panel(tab.id);
                    if (candidate && candidate->companions.dock == id) {
                        rml_right_panel_.on_tab_changed(tab.id);
                        break;
                    }
                }
            }
            panel_layout_.setBottomDockActiveTab(id);
        };
        rml_bottom_dock_.on_tab_closed = [this](const std::string& id) {
            if (viewer_) {
                viewer_->projectMarkSessionChapterCommitted("GUIL");
            }
            hideBottomDockPanel(id);
        };
        rml_viewport_overlay_.init(&rmlui_manager_);
        rml_menu_bar_.init(&rmlui_manager_);
        rml_status_bar_.init(&rmlui_manager_, viewer_->options_.safe_mode,
                             viewer_->options_.mcp_status_provider);
        lfs::python::RmlPanelHostOps ops{};
        ops.create = [](void* mgr, const char* name, const char* rml,
                        const char* inline_rcss) -> void* {
            return new RmlPanelHost(static_cast<RmlUIManager*>(mgr),
                                    std::string(name), std::string(rml),
                                    inline_rcss ? std::string(inline_rcss) : std::string{});
        };
        ops.suspend_input = [](void* host) { static_cast<RmlPanelHost*>(host)->suspendInput(); };
        ops.destroy = [](void* host) {
            if (lfs::python::on_graphics_thread()) {
                delete static_cast<RmlPanelHost*>(host);
            } else {
                lfs::python::schedule_graphics_callback([host]() {
                    delete static_cast<RmlPanelHost*>(host);
                });
            }
        };
        ops.draw = [](void* host, const void* ctx) {
            auto* h = static_cast<RmlPanelHost*>(host);
            const auto& draw_ctx = *static_cast<const PanelDrawContext*>(ctx);
            PanelInputState fallback;
            if (!h->hasInput() && s_frame_input) {
                fallback = buildPanelInputFromSDL(*s_frame_input);
                h->setInput(&fallback);
            }

            PanelDrawBounds bounds;
            if (draw_ctx.bounds && draw_ctx.bounds->valid()) {
                bounds = *draw_ctx.bounds;
            } else if (draw_ctx.viewport &&
                       draw_ctx.viewport->size.x > 0.0f &&
                       draw_ctx.viewport->size.y > 0.0f) {
                bounds = {
                    .x = draw_ctx.viewport->pos.x,
                    .y = draw_ctx.viewport->pos.y,
                    .width = draw_ctx.viewport->size.x,
                    .height = draw_ctx.viewport->size.y,
                };
            } else if (s_frame_input && s_frame_input->window_w > 0 &&
                       s_frame_input->window_h > 0) {
                bounds = {
                    .width = static_cast<float>(s_frame_input->window_w),
                    .height = static_cast<float>(s_frame_input->window_h),
                };
            }

            assert(bounds.valid());
            if (bounds.valid()) {
                h->draw(draw_ctx, bounds.width, bounds.height, bounds.x, bounds.y);
            }
            h->setInput(nullptr);
        };
        ops.draw_direct = [](void* host, float x, float y, float w, float h) {
            auto* hp = static_cast<RmlPanelHost*>(host);
            PanelInputState fallback;
            if (!hp->hasInput() && s_frame_input) {
                fallback = buildPanelInputFromSDL(*s_frame_input);
                hp->setInput(&fallback);
            }
            hp->drawDirect(x, y, w, h);
            hp->setInput(nullptr);
        };
        ops.draw_direct_cached = [](void* host, float x, float y, float w, float h) -> bool {
            return static_cast<RmlPanelHost*>(host)->drawDirectCached(x, y, w, h);
        };
        ops.prepare_direct = [](void* host, float w, float h) {
            auto* hp = static_cast<RmlPanelHost*>(host);
            PanelInputState fallback;
            if (!hp->hasInput() && s_frame_input) {
                fallback = buildPanelInputFromSDL(*s_frame_input);
                hp->setInput(&fallback);
            }
            hp->prepareDirect(w, h);
            hp->setInput(nullptr);
        };
        ops.prepare_layout = [](void* host, float w, float h) {
            static_cast<RmlPanelHost*>(host)->syncDirectLayout(w, h);
        };
        ops.get_document = [](void* host) -> void* {
            return static_cast<RmlPanelHost*>(host)->getDocument();
        };
        ops.is_loaded = [](void* host) -> bool {
            return static_cast<RmlPanelHost*>(host)->isDocumentLoaded();
        };
        ops.set_height_mode = [](void* host, int mode) {
            static_cast<RmlPanelHost*>(host)->setHeightMode(
                static_cast<PanelHeightMode>(mode));
        };
        ops.get_content_height = [](void* host) -> float {
            return static_cast<RmlPanelHost*>(host)->getContentHeight();
        };
        ops.ensure_context = [](void* host) -> bool {
            return static_cast<RmlPanelHost*>(host)->ensureContext();
        };
        ops.ensure_document = [](void* host) -> bool {
            return static_cast<RmlPanelHost*>(host)->ensureDocumentLoaded();
        };
        ops.reload_document = [](void* host) -> bool {
            return static_cast<RmlPanelHost*>(host)->reloadDocument();
        };
        ops.get_context = [](void* host) -> void* {
            return static_cast<RmlPanelHost*>(host)->getContext();
        };
        ops.set_foreground = [](void* host, bool fg) {
            static_cast<RmlPanelHost*>(host)->setForeground(fg);
        };
        ops.set_panel_id = [](void* host, const char* panel_id) {
            static_cast<RmlPanelHost*>(host)->setPanelId(panel_id);
        };
        ops.set_floating = [](void* host, bool floating) {
            static_cast<RmlPanelHost*>(host)->setFloating(floating);
        };
        ops.set_window_presentation = [](void* host, int state) {
            static_cast<RmlPanelHost*>(host)->setWindowPresentation(state < 0 ? std::nullopt : std::optional(static_cast<FloatingWindowState>(state)));
        };
        ops.title_controls_bounds = [](void* host, float* bounds) {
            const auto box = static_cast<RmlPanelHost*>(host)->titleControlsBounds();
            if (!box)
                return false;
            bounds[0] = box->x;
            bounds[1] = box->y;
            bounds[2] = box->width;
            bounds[3] = box->height;
            return true;
        };
        ops.native_window = [](void* host) -> void* {
            return static_cast<RmlPanelHost*>(host)->nativeWindow();
        };
        ops.native_graphics = [](void* host) -> void* {
            return static_cast<RmlPanelHost*>(host)->nativeGraphics();
        };
        ops.external_allowed = [](void* host) { return static_cast<RmlPanelHost*>(host)->externalAllowed(); };
        ops.restored_external_bounds = [](void* host, float* bounds) { return static_cast<RmlPanelHost*>(host)->restoredExternalBounds(bounds); };
        ops.configure_external = [](void* host, float x, float y, float w, float h, bool desktop) {
            return static_cast<RmlPanelHost*>(host)->configureExternal(x, y, w, h, desktop);
        };
        ops.mark_content_dirty = [](void* host) {
            static_cast<RmlPanelHost*>(host)->markContentDirty();
        };
        ops.set_input_clip_y = [](void* host, float y_min, float y_max) {
            static_cast<RmlPanelHost*>(host)->setInputClipY(y_min, y_max);
        };
        ops.set_input = [](void* host, const void* input) {
            static_cast<RmlPanelHost*>(host)->setInput(
                static_cast<const PanelInputState*>(input));
        };
        ops.set_forced_height = [](void* host, float h) {
            static_cast<RmlPanelHost*>(host)->setForcedHeight(h);
        };
        ops.needs_animation = [](void* host) -> bool {
            return static_cast<RmlPanelHost*>(host)->needsAnimationFrame();
        };
        ops.needs_immediate_animation = [](void* host) -> bool {
            return static_cast<RmlPanelHost*>(host)->needsImmediateAnimationFrame();
        };
        ops.animation_demand_description = [](void* host) {
            return static_cast<RmlPanelHost*>(host)->animationDemandDescription();
        };
        ops.next_scheduled_update_delay = [](void* host, double* out_seconds) -> bool {
            const auto delay =
                static_cast<RmlPanelHost*>(host)->nextScheduledUpdateDelay();
            if (!delay || !out_seconds)
                return false;
            *out_seconds = *delay;
            return true;
        };
        lfs::python::set_rml_panel_host_ops(ops);

        registerNativePanels();
    }

    void GuiManager::initDevResourceHotReload() {
        dev_resource_watch_ = {};

#if !defined(LFS_BUILD_PORTABLE) && (defined(LFS_DEV_RMLUI_SOURCE_DIR) || defined(LFS_DEV_LOCALE_SOURCE_DIR))
        if (!lfs::core::environment::flag("LFS_DEV_HOT_RELOAD", true))
            return;

#ifdef LFS_DEV_RMLUI_SOURCE_DIR
        {
            const auto dir = lfs::core::utf8_to_path(LFS_DEV_RMLUI_SOURCE_DIR);
            if (lfs::core::native_fs::exists(dir) && lfs::core::native_fs::is_directory(dir))
                dev_resource_watch_.rml_dir = dir;
        }
#endif
#ifdef LFS_DEV_LOCALE_SOURCE_DIR
        {
            const auto dir = lfs::core::utf8_to_path(LFS_DEV_LOCALE_SOURCE_DIR);
            if (lfs::core::native_fs::exists(dir) && lfs::core::native_fs::is_directory(dir))
                dev_resource_watch_.locale_dir = dir;
        }
#endif

        dev_resource_watch_.enabled =
            !dev_resource_watch_.rml_dir.empty() || !dev_resource_watch_.locale_dir.empty();
        if (!dev_resource_watch_.enabled)
            return;

        // The baseline is only used by later change detection. Building it in
        // the init call needlessly blocks the first paint, so use the existing
        // worker and adopt its result from the normal render tick.
        launchDevResourceScan();
        dev_resource_watch_.next_scan = std::chrono::steady_clock::now() + std::chrono::seconds(1);
#endif
    }

    GuiManager::DevResourceScanResult GuiManager::scanDevResourceFilesSnapshot(
        std::filesystem::path rml_dir,
        std::filesystem::path locale_dir,
        std::unordered_map<std::string, std::filesystem::file_time_type> previous_times,
        const bool detect_changes) {
        DevResourceScanResult result;
        std::unordered_map<std::string, std::filesystem::file_time_type> next_times;

        const auto scan_dir =
            [&](const std::filesystem::path& dir, const bool is_locale_dir) {
                if (dir.empty())
                    return;

                std::error_code ec;
                if (!lfs::core::native_fs::exists(dir, ec) || ec ||
                    !lfs::core::native_fs::is_directory(dir, ec) || ec) {
                    if (ec)
                        result.scan_failed = true;
                    return;
                }

                try {
                    std::filesystem::recursive_directory_iterator it(lfs::core::native_fs::traversal_path(dir), std::filesystem::directory_options::skip_permission_denied, ec);
                    const std::filesystem::recursive_directory_iterator end;
                    if (ec) {
                        result.scan_failed = true;
                        return;
                    }
                    for (; !ec && it != end; it.increment(ec)) {
                        std::error_code entry_ec;
                        if (!it->is_regular_file(entry_ec) || entry_ec)
                            continue;

                        const auto kind = devResourceKindForPath(it->path());
                        const bool watched = is_locale_dir
                                                 ? kind == DevResourceKind::Locale
                                                 : kind == DevResourceKind::Rml;
                        if (!watched)
                            continue;

                        const auto mtime = lfs::core::native_fs::last_write_time(it->path(), entry_ec);
                        if (entry_ec)
                            continue;

                        const std::string key = lfs::core::path_to_utf8(lfs::core::native_fs::entry_path(dir, it->path()).lexically_normal());
                        next_times[key] = mtime;

                        if (!detect_changes)
                            continue;

                        const auto old = previous_times.find(key);
                        if (old == previous_times.end() || old->second != mtime) {
                            if (is_locale_dir)
                                result.locale_changed = true;
                            else
                                result.rml_changed = true;
                        }
                    }
                    if (ec)
                        result.scan_failed = true;
                } catch (const std::filesystem::filesystem_error& e) {
                    result.scan_failed = true;
                    LOG_WARN("Resource hot reload scan skipped for '{}': {}",
                             lfs::core::path_to_utf8(dir), e.what());
                }
            };

        scan_dir(rml_dir, false);
        scan_dir(locale_dir, true);

        if (result.scan_failed)
            return result;

        if (detect_changes) {
            for (const auto& [key, unused] : previous_times) {
                (void)unused;
                if (next_times.contains(key))
                    continue;

                const auto kind = devResourceKindForPath(lfs::core::utf8_to_path(key));
                if (kind == DevResourceKind::Locale)
                    result.locale_changed = true;
                else if (kind == DevResourceKind::Rml)
                    result.rml_changed = true;
            }
        }

        result.file_times = std::move(next_times);
        return result;
    }

    GuiManager::DevResourceScanResult GuiManager::scanDevResourceFiles(const bool detect_changes) {
        auto result = scanDevResourceFilesSnapshot(dev_resource_watch_.rml_dir,
                                                   dev_resource_watch_.locale_dir,
                                                   dev_resource_watch_.file_times,
                                                   detect_changes);
        if (!result.scan_failed)
            dev_resource_watch_.file_times = result.file_times;
        return result;
    }

    void GuiManager::launchDevResourceScan() {
        if (dev_resource_watch_.scan_future.valid())
            return;

        auto rml_dir = dev_resource_watch_.rml_dir;
        auto locale_dir = dev_resource_watch_.locale_dir;
        auto previous_times = dev_resource_watch_.file_times;
        try {
            dev_resource_watch_.scan_future =
                std::async(std::launch::async,
                           [rml_dir = std::move(rml_dir),
                            locale_dir = std::move(locale_dir),
                            previous_times = std::move(previous_times)]() mutable {
                               return GuiManager::scanDevResourceFilesSnapshot(
                                   std::move(rml_dir),
                                   std::move(locale_dir),
                                   std::move(previous_times),
                                   true);
                           });
        } catch (const std::exception& e) {
            LOG_WARN("Resource hot reload async scan could not start: {}", e.what());
        }
    }

    bool GuiManager::consumeDevResourceScanResult() {
        if (!dev_resource_watch_.scan_future.valid())
            return false;

        using namespace std::chrono_literals;
        if (dev_resource_watch_.scan_future.wait_for(0ms) != std::future_status::ready)
            return false;

        DevResourceScanResult result;
        try {
            result = dev_resource_watch_.scan_future.get();
        } catch (const std::exception& e) {
            LOG_WARN("Resource hot reload async scan failed: {}", e.what());
            return true;
        }
        if (!result.scan_failed) {
            dev_resource_watch_.file_times = std::move(result.file_times);
            dev_resource_watch_.pending_rml_reload |= result.rml_changed;
            dev_resource_watch_.pending_locale_reload |= result.locale_changed;
        }
        return true;
    }

    bool GuiManager::reloadLocalizationResources() {
        if (dev_resource_watch_.locale_dir.empty())
            return false;

        auto& loc = lfs::event::LocalizationManager::getInstance();
        const std::string current_language = loc.getCurrentLanguage();
        const std::string locale_path = lfs::core::path_to_utf8(dev_resource_watch_.locale_dir);
        if (!loc.initialize(locale_path)) {
            LOG_WARN("Failed to reload localization resources from {}", locale_path);
            return false;
        }

        if (!current_language.empty() && current_language != loc.getCurrentLanguage()) {
            const auto available = loc.getAvailableLanguages();
            if (std::find(available.begin(), available.end(), current_language) != available.end()) {
                loc.setLanguage(current_language);
            }
        }

        lfs::vis::publish_language_generation();
        return true;
    }

    void GuiManager::reloadRmlResources() {
        rml_theme::invalidateBaseRcssCache();
        rml_theme::invalidateThemeMediaCache();

        std::optional<lfs::python::GilAcquire> gil;
        if (lfs::python::can_acquire_gil())
            gil.emplace();

        startup_overlay_.reloadResources();
        rml_shell_frame_.reloadResources();
        rml_right_panel_.reloadResources();
        rml_bottom_dock_.reloadResources();
        rml_viewport_overlay_.reloadResources();
        rml_menu_bar_.reloadResources();
        rml_status_bar_.reloadResources();
        sequencer_ui_.reloadRmlResources();
        PanelRegistry::instance().reload_rml_resources();

        if (rml_modal_overlay_)
            rml_modal_overlay_->reloadResources();
        if (rml_toast_overlay_)
            rml_toast_overlay_->reloadResources();
        if (global_context_menu_)
            global_context_menu_->reloadResources();

        if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr)
            rendering->markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
    }

    void GuiManager::requestLocalizationUiRefresh() {
        pending_localization_ui_refresh_ = true;
    }

    bool GuiManager::shouldDeferDevResourceHotReload() const {
        if (rmlui_manager_.wantsTextInput() || rmlui_manager_.anyItemActive())
            return true;

        if (rml_menu_bar_.isOpen())
            return true;
        if (global_context_menu_ && global_context_menu_->isOpen())
            return true;
        if (rml_modal_overlay_ && rml_modal_overlay_->isOpen())
            return true;

        return false;
    }

    void GuiManager::pollDevResourceHotReload() {
        if (!dev_resource_watch_.enabled)
            return;

        consumeDevResourceScanResult();

        if (dev_resource_watch_.pending_rml_reload ||
            dev_resource_watch_.pending_locale_reload) {
            if (shouldDeferDevResourceHotReload())
                return;

            const bool reload_rml = dev_resource_watch_.pending_rml_reload;
            const bool reload_locale = dev_resource_watch_.pending_locale_reload;
            dev_resource_watch_.pending_rml_reload = false;
            dev_resource_watch_.pending_locale_reload = false;

            if (reload_locale)
                reloadLocalizationResources();
            if (reload_rml || reload_locale)
                reloadRmlResources();
        }

        if (dev_resource_watch_.scan_future.valid())
            return;

        const auto now = std::chrono::steady_clock::now();
        if (dev_resource_watch_.next_scan != std::chrono::steady_clock::time_point{} &&
            now < dev_resource_watch_.next_scan) {
            return;
        }
        dev_resource_watch_.next_scan = now + std::chrono::seconds(1);
        launchDevResourceScan();
    }

    void GuiManager::shutdown() {
        undo_workspace_layout_.reset();
        op::undoHistory().setActiveWorkspace(std::nullopt);
        SDL_ShowCursor();
        floating_panel_cursor_hidden_ = false;
        destroyFloatingPanelDragCursorGeometry();
        if (ui_visibility_resize_active_) {
            ui_visibility_resize_active_ = false;
            ui_visibility_layout_committed_ = false;
            ui_visibility_target_ready_ = false;
            if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr) {
                rendering->setViewportResizeActive(false);
            }
        }
        endInteractiveTransitionGuard();
        interactive_transition_pause_pending_ = false;
        ui_toggle_pending_ = false;
        side_dock_toggle_pending_.reset();
        fullscreen_toggle_pending_ = false;
        interactive_transition_guard_until_ = {};

        if (dev_resource_watch_.scan_future.valid())
            dev_resource_watch_.scan_future.wait();

        if (auto* const window_manager = viewer_ ? viewer_->getWindowManager() : nullptr)
            saveWindowState(window_manager->persistentWindowState());

        if (video_widget_)
            video_widget_->shutdown();

        setActiveNativeThumbnailerController(nullptr);
        if (native_thumbnailer_)
            native_thumbnailer_->shutdown();

        rmlui_manager_.setPreviewMemoryProvider({});
        rmlui_manager_.setPreviewCameraUndistortResolver({});
        async_tasks_.shutdown();

        const bool need_gil = lfs::python::get_main_thread_state() != nullptr;
        if (need_gil)
            lfs::python::acquire_gil_main_thread();

        lfs::python::shutdown_python_ui_resources();
        lfs::python::invoke_python_cleanup();
        lfs::python::set_modal_enqueue_callback({});
        lfs::python::set_global_context_menu(nullptr);

        rml_modal_overlay_.reset();
        rml_toast_overlay_.reset();
        global_context_menu_.reset();
        panels::ShutdownPythonConsoleRml();
        rml_status_bar_.shutdown();
        rml_menu_bar_.shutdown();
        rml_viewport_overlay_.shutdown();
        rml_right_panel_.shutdown();
        rml_bottom_dock_.shutdown();
        rml_shell_frame_.shutdown();
        startup_overlay_.shutdown();
        sequencer_ui_.destroyGraphicsResources();
        for (const auto& panel : native_panel_storage_) {
            if (panel)
                panel->releaseRendererResources();
        }
        PanelRegistry::instance().unregister_all();
        native_scene_panel_.reset();
        native_panel_storage_.clear();
        lfs::python::set_rml_manager(nullptr);
        lfs::vis::setThemeChangeCallback({});
        lfs::event::LocalizationManager::getInstance().reset();
        UnifiedToolRegistry::instance().clearActiveTool();
        UnifiedToolRegistry::instance().clearActiveSubmode();
        rmlui_manager_.shutdown();

        if (need_gil)
            lfs::python::release_gil_main_thread();

        drag_drop_.shutdown();
        destroyCustomCursors();
        if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr) {
            rendering->getScreenOverlayRenderer()->setTextMeasureFn({});
        }
        g_overlay_atlas.unload();
        g_overlay_atlas_texture = {};
        // The process-wide camera cache owns device-local atlas pages. Dataset
        // camera thumbnails can span several pages, so release all of them while
        // the Vulkan context and its allocator are still alive.
        cameraThumbnailCache().clear();
        // IconCache is process-global, but its Vulkan textures belong to this
        // device. Release them while the context and allocator are still alive;
        // static destruction happens after VulkanContext::shutdown().
        IconCache::instance().clear();
        setVulkanUiTextureContext(nullptr);
        shutdownVulkanViewportPass();
        vulkan_gui_ = false;
    }

    void GuiManager::shutdownVulkanViewportPass() {
        vulkan_viewport_pass_.reset();
    }

    void GuiManager::hideBottomDockPanel(const std::string& id) {
        if (id.empty())
            return;
        if (id == native_panels::SEQUENCER_PANEL_ID) {
            panel_layout_.setShowSequencer(false);
            sequencer_ui_.setSequencerEnabled(false);
        } else {
            PanelRegistry::instance().set_panel_enabled(id, false);
        }
        if (panel_layout_.getBottomDockActiveTab() == id)
            panel_layout_.setBottomDockActiveTab({});
        if (focus_panel_name_ == id)
            focus_panel_name_.clear();
    }

    void GuiManager::registerNativePanels() {
        using namespace native_panels;
        auto& reg = PanelRegistry::instance();

        auto make_panel = [this](auto panel) -> std::shared_ptr<IPanel> {
            auto ptr = std::make_shared<decltype(panel)>(std::move(panel));
            native_panel_storage_.push_back(ptr);
            return ptr;
        };

        auto reg_panel = [&](const std::string& id, const std::string& label,
                             std::shared_ptr<IPanel> panel, PanelSpace space, int order,
                             uint32_t options = 0, float initial_width = 0, float initial_height = 0) {
            PanelInfo info;
            info.panel = std::move(panel);
            info.label = label;
            info.id = id;
            info.space = space;
            info.order = order;
            info.options = options;
            info.is_native = true;
            info.initial_width = initial_width;
            info.initial_height = initial_height;
            reg.register_panel(std::move(info));
        };

        // Floating panels (self-managed windows)
        {
            native_scene_panel_ =
                std::make_shared<NativeScenePanel>(&rmlui_manager_);
            auto panel =
                std::static_pointer_cast<IPanel>(native_scene_panel_);
            native_panel_storage_.push_back(panel);
            reg_panel("lfs.scene", "Scene", panel, PanelSpace::SceneHeader, 0);
        }

        reg_panel("native.video_extractor", "Video Extractor",
                  make_panel(VideoExtractorPanel(video_widget_.get())),
                  PanelSpace::Floating, 11,
                  static_cast<uint32_t>(PanelOption::DEFAULT_CLOSED),
                  1082.0f, 920.0f);

        // Viewport overlays (ordered by draw priority)
        reg_panel("native.selection_overlay", "Selection Overlay",
                  make_panel(SelectionOverlayPanel(this)),
                  PanelSpace::ViewportOverlay, 200);

        reg_panel("native.node_transform_gizmo", "Node Transform",
                  make_panel(NodeTransformGizmoPanel(&gizmo_manager_)),
                  PanelSpace::ViewportOverlay, 300);

        reg_panel("native.cropbox_gizmo", "Crop Box",
                  make_panel(CropBoxGizmoPanel(&gizmo_manager_)),
                  PanelSpace::ViewportOverlay, 301);

        reg_panel("native.ellipsoid_gizmo", "Ellipsoid",
                  make_panel(EllipsoidGizmoPanel(&gizmo_manager_)),
                  PanelSpace::ViewportOverlay, 302);

        reg_panel(std::string(native_panels::SEQUENCER_PANEL_ID), "Sequencer",
                  make_panel(SequencerPanel(&sequencer_ui_, &panel_layout_)),
                  PanelSpace::BottomDock, 500,
                  static_cast<uint32_t>(PanelOption::FLOAT_IN_VIEWPORT),
                  8192.0f);

        reg_panel("native.python_overlay", "Python Overlay",
                  make_panel(PythonOverlayPanel(this)),
                  PanelSpace::ViewportOverlay, 500);

        reg_panel("native.viewport_decorations", "Viewport Decorations",
                  make_panel(ViewportDecorationsPanel(this)),
                  PanelSpace::ViewportOverlay, 800);

        reg_panel("native.viewport_gizmo", "Viewport Gizmo",
                  make_panel(ViewportGizmoPanel(&gizmo_manager_)),
                  PanelSpace::ViewportOverlay, 900);

        reg_panel("native.pie_menu", "Pie Menu",
                  make_panel(PieMenuPanel(&gizmo_manager_)),
                  PanelSpace::ViewportOverlay, 950);
    }

    static CameraDepthOfField viewportOptics(const RenderSettings& settings, const glm::mat4& view,
                                             const float ortho_extent_world = 0.0f,
                                             const glm::vec2 ortho_shear = {0.0f, 0.0f}) {
        const bool orthographic = settings.orthographic;
        CameraDepthOfField effects{.lens = {.focus_distance = settings.focusDistanceForView(view),
                                            .pupil_radius = orthographic
                                                                ? settings.depthOfFieldOrthoSlope(ortho_extent_world)
                                                                : settings.depthOfFieldPupilRadius(),
                                            .orthographic = orthographic},
                                   .focal_length_mm = settings.focal_length_mm,
                                   .ortho_extent_world = ortho_extent_world,
                                   .ortho_shear = ortho_shear,
                                   .near_plane = lfs::rendering::defaultNearPlane(orthographic),
                                   .far_plane = lfs::rendering::effectiveFarPlane(settings.depth_clip_enabled,
                                                                                  settings.depth_clip_far),
                                   .chromatic = hasChromaticAberration(settings)
                                                    ? glm::vec2(settings.chromatic_shift * (settings.chromatic_reverse ? -0.01f : 0.01f),
                                                                settings.chromatic_edge_bias * 0.01f)
                                                    : glm::vec2(0.0f)};
        if (hasCameraAtmosphere(settings)) {
            const bool fog = settings.haze_mode == 1;
            const auto pose = glm::inverse(view);
            const auto rotation = glm::quat_cast(glm::mat3(pose));
            const glm::vec3 wind{settings.haze_offset_x, 0.0, settings.haze_offset_z};
            effects.air = {settings.haze_color, settings.haze_strength * (fog ? 0.01f : 0.0035f)};
            effects.atmosphere = {settings.haze_start, (fog ? -1.0f : 1.0f) / settings.haze_visibility,
                                  settings.haze_scale * 0.01f, settings.haze_turbulence * 0.01f};
            effects.camera_rotation = {rotation.x, rotation.y, rotation.z, rotation.w};
            effects.atmosphere_origin = {glm::vec3(pose[3]) / settings.haze_visibility - wind,
                                         settings.haze_variation * 0.01f};
        }
        return effects;
    }

    static void bindViewportSceneLayers(VulkanViewportPassParams& params,
                                        RenderingManager::VulkanMeshFrame& mesh_frame) {
        params.mesh_view_projection = mesh_frame.view_projection;
        params.mesh_camera_position = mesh_frame.camera_position;
        params.mesh_camera_backward = mesh_frame.camera_backward;
        params.mesh_orthographic = mesh_frame.orthographic;
        params.mesh_depth_view = mesh_frame.depth_view;
        params.mesh_depth_view_min = mesh_frame.depth_view_min;
        params.mesh_depth_view_max = mesh_frame.depth_view_max;
        params.mesh_depth_grayscale = mesh_frame.depth_grayscale;
        params.mesh_items = std::move(mesh_frame.items);
        params.mesh_panels = std::move(mesh_frame.panels);
        params.environment = std::move(mesh_frame.environment);
        params.depth_blit = mesh_frame.depth_blit;
        params.split_view = std::move(mesh_frame.split_view);
    }

    static void matchViewportOpticsDepth(VulkanViewportPassParams& params,
                                         const RenderingManager::VulkanMeshFrame& mesh_frame) {
        const bool has_scene_image = params.external_scene_image_view != VK_NULL_HANDLE ||
                                     params.scene_image;
        const bool matched_color = mesh_frame.dof_color_generation != 0 &&
                                   (mesh_frame.dof_color_view != VK_NULL_HANDLE
                                        ? params.external_scene_image_view == mesh_frame.dof_color_view &&
                                              params.external_scene_image_generation == mesh_frame.dof_color_generation
                                        : params.scene_image &&
                                              params.scene_source_generation == mesh_frame.dof_color_generation);
        const bool matched_depth = params.depth_blit.external_image_view != VK_NULL_HANDLE &&
                                   !params.depth_blit.depth_is_ndc &&
                                   params.depth_blit.external_image_view == mesh_frame.depth_blit.external_image_view &&
                                   params.depth_blit.external_image_generation == mesh_frame.depth_blit.external_image_generation;
        // The scene capture still reads the composed frame if depth is missing.
        params.camera_dof_depth_ready = has_scene_image
                                            ? matched_color && matched_depth
                                            : params.depth_blit.external_image_view == VK_NULL_HANDLE;
    }

    void GuiManager::bindViewportScene(VulkanViewportPassParams& params, RenderingManager& rendering,
                                       std::size_t frame_slot, bool export_locked) const {
        auto mesh_frame = rendering.getVulkanMeshFrame();
        bindViewportSceneLayers(params, mesh_frame);
        // Bind interop after scene layers because split stitching reads split_view.
        rendering.bindViewportInteropParams(params, frame_slot, export_locked);
        matchViewportOpticsDepth(params, mesh_frame);
    }

    VulkanViewportPassParams GuiManager::buildVulkanViewportParams(const VkExtent2D extent,
                                                                   const std::size_t frame_slot) const {
        const bool has_viewport_layout =
            viewport_layout_.size.x > 0.0f && viewport_layout_.size.y > 0.0f;
        const bool export_locked = isViewportExportLocked();

        VulkanViewportPassParams params{};
        params.frame_slot = frame_slot;
        params.viewport_pos = has_viewport_layout ? viewport_layout_.pos : glm::vec2(0.0f, 0.0f);
        params.viewport_size = has_viewport_layout
                                   ? viewport_layout_.size
                                   : glm::vec2(static_cast<float>(extent.width), static_cast<float>(extent.height));
        params.framebuffer_scale = {1.0f, 1.0f};

        if (auto* const rendering_manager = viewer_ ? viewer_->getRenderingManager() : nullptr) {
            const auto settings = rendering_manager->getSettings();
            params.scene_upscaler = sceneUpscalerBackendFromId(settings.scene_upscaler)
                                        .value_or(SceneUpscalerBackend::Native);
            const auto* const scene = viewer_->getSceneManager();
            params.camera_effects_enabled = RenderingManager::viewportCameraEffectsActive(settings, scene);
            if (!export_locked && params.camera_effects_enabled) {
                const auto& vp = viewer_->getViewport();
                const float ref_height = vp.windowSize.y > 0 ? static_cast<float>(vp.windowSize.y) : params.viewport_size.y;
                const float ortho_extent =
                    settings.orthographic && ref_height > 0.0f
                        ? ref_height / vp.effectiveOrthoScale(settings.ortho_scale)
                        : 0.0f;
                params.camera_dof = viewportOptics(settings, vp.getViewMatrix(), ortho_extent);
            }
            params.background_color = settings.background_color;
            params.grid_enabled =
                settings.show_grid &&
                !splitViewUsesComparisonPanels(settings.split_view_mode) &&
                !settings.equirectangular &&
                settings.grid_opacity > 0.0f;
            params.grid_plane = std::clamp(settings.grid_plane, 0, 2);
            params.grid_opacity = std::clamp(settings.grid_opacity, 0.0f, 1.0f);

            if (params.grid_enabled && viewer_) {
                const auto panels = collectVulkanGuidePanels(*viewer_, viewport_layout_, *rendering_manager);
                params.grid_overlays.reserve(panels.size());
                for (const auto& panel : panels) {
                    if (!panel.valid()) {
                        continue;
                    }
                    const glm::mat4 view =
                        lfs::rendering::makeViewMatrix(panel.viewport->getRotationMatrix(),
                                                       panel.viewport->getTranslation());
                    const glm::mat4 proj = lfs::rendering::createProjectionMatrixFromFocal(
                        panel.render_size,
                        settings.focal_length_mm,
                        settings.orthographic,
                        panelRenderOrthoScale(panel, settings),
                        lfs::rendering::defaultNearPlane(settings.orthographic),
                        settings.depth_clip_enabled ? settings.depth_clip_far : lfs::rendering::DEFAULT_FAR_PLANE);
                    VulkanViewportGridOverlay grid{};
                    grid.panel = panel.panel;
                    grid.viewport_pos = panel.pos;
                    grid.viewport_size = panel.size;
                    grid.render_size = panel.render_size;
                    grid.view = view;
                    grid.projection = proj;
                    grid.view_projection = proj * view;
                    grid.view_position = panel.viewport->getTranslation();
                    grid.pivot = panel.viewport->camera.getPivot();
                    grid.plane = rendering_manager->getGridPlaneForPanel(panel.panel);
                    grid.opacity = params.grid_opacity;
                    grid.orthographic = settings.orthographic;
                    params.grid_overlays.push_back(grid);
                }
                if (!params.grid_overlays.empty()) {
                    const auto& first_grid = params.grid_overlays.front();
                    params.grid_plane = first_grid.plane;
                    params.grid_view = first_grid.view;
                    params.grid_projection = first_grid.projection;
                    params.grid_view_projection = first_grid.view_projection;
                    params.grid_view_position = first_grid.view_position;
                    params.grid_pivot = first_grid.pivot;
                    params.grid_orthographic = first_grid.orthographic;
                }
            }

            if (viewer_) {
                SceneManager* const scene_manager = viewer_->getSceneManager();
                std::optional<SceneRenderState> overlay_scene_state;
                // Polygons have no render setting; their outline follows the selection. Role volumes
                // of the dataset point cloud and the training ROI are drawn whenever they exist.
                const auto has_role_volume = [scene_manager](const core::SceneNode* owner) {
                    const auto& scene = scene_manager->getScene();
                    return owner && std::ranges::any_of(owner->children, [&scene](const core::NodeId id) {
                               const auto* child = scene.getNodeById(id);
                               return child && child->cropRole();
                           });
                };
                if (scene_manager && (settings.show_crop_box || settings.show_ellipsoid ||
                                      scene_manager->getSelectedNodeCropPolygonId() != core::NULL_NODE ||
                                      has_role_volume(scene_manager->getScene().getDatasetPointCloudNode()) ||
                                      has_role_volume(scene_manager->getScene().getNodeById(
                                          scene_manager->getScene().getTrainingModelNodeId())))) {
                    overlay_scene_state =
                        scene_manager->buildRenderState({.metadata_only = true});
                }
                const GizmoState gizmo_state = rendering_manager->getGizmoState();
                appendVulkanSceneGuideOverlays(params,
                                               *viewer_,
                                               viewport_layout_,
                                               settings,
                                               *rendering_manager,
                                               scene_manager,
                                               overlay_scene_state ? &*overlay_scene_state : nullptr,
                                               gizmo_state);
                appendVulkanViewportGizmoOverlay(params,
                                                 *viewer_,
                                                 viewport_layout_,
                                                 *rendering_manager,
                                                 current_ui_scale_,
                                                 gizmo_manager_.viewportGizmoPress());
            }
        }

        appendLineRendererCommandOverlays(params);

        if (auto* const rendering_manager = viewer_ ? viewer_->getRenderingManager() : nullptr) {
            appendScreenOverlayCommandOverlays(params, rendering_manager->getScreenOverlayRenderer());
            if (export_locked)
                params.surface_hover.reset();

            bindViewportScene(params, *rendering_manager, frame_slot, export_locked);
        }

        // Use the same window-relative snapshot as cursor selection and hit tests.
        // Wayland global coordinates are synthesized, not a late pointer sample.
        if (viewer_ && !guiFocusState().want_capture_mouse) {
            if (auto* const sel = viewer_->getSelectionTool(); sel && sel->isEnabled()) {
                const auto& input = viewer_->getWindowManager()->frameInput();
                const glm::vec2 mp{input.mouse_x, input.mouse_y};
                if (isPositionInViewport(mp.x, mp.y)) {
                    auto* const rm = viewer_->getRenderingManager();
                    const auto mode = rm ? rm->getSelectionPreviewMode()
                                         : lfs::vis::SelectionPreviewMode::Centers;
                    const bool hardware_selection_ring =
                        isHardwareSelectionRingActive();
                    const auto& palette = lfs::vis::theme().palette;
                    const auto& base = (SDL_GetModState() & SDL_KMOD_CTRL) ? palette.error : palette.primary;
                    const glm::vec4 color{base.x * 0.85f, base.y * 0.85f, base.z * 0.85f, 0.85f};
                    auto line = [&](const glm::vec2 a, const glm::vec2 b, const float thickness = 2.0f) {
                        appendShapeOverlayLine(params.ui_shape_overlay_triangles, params, a, b, color, thickness);
                    };
                    auto rect = [&](const glm::vec2 mn, const glm::vec2 mx, const float thickness = 2.0f) {
                        line({mn.x, mn.y}, {mx.x, mn.y}, thickness);
                        line({mx.x, mn.y}, {mx.x, mx.y}, thickness);
                        line({mx.x, mx.y}, {mn.x, mx.y}, thickness);
                        line({mn.x, mx.y}, {mn.x, mn.y}, thickness);
                    };
                    auto polyline = [&](const auto& pts, const bool closed, const float thickness = 2.0f) {
                        for (std::size_t i = 1; i < pts.size(); ++i) {
                            line(pts[i - 1], pts[i], thickness);
                        }
                        if (closed && pts.size() > 1) {
                            line(pts.back(), pts.front(), thickness);
                        }
                    };

                    switch (mode) {
                    case lfs::vis::SelectionPreviewMode::Centers:
                        if (!hardware_selection_ring) {
                            appendShapeOverlayCircleOutline(params.ui_shape_overlay_triangles, params,
                                                            mp, sel->getBrushRadius(), color, 2.0f);
                            appendShapeOverlayCircle(params.ui_shape_overlay_triangles, params,
                                                     mp, 3.0f, color);
                        }
                        break;
                    case lfs::vis::SelectionPreviewMode::Rings:
                        appendShapeOverlayCircleOutline(params.ui_shape_overlay_triangles, params,
                                                        mp, 10.0f, color, 2.0f);
                        line({mp.x - 14.0f, mp.y}, {mp.x - 5.0f, mp.y}, 1.5f);
                        line({mp.x + 5.0f, mp.y}, {mp.x + 14.0f, mp.y}, 1.5f);
                        line({mp.x, mp.y - 14.0f}, {mp.x, mp.y - 5.0f}, 1.5f);
                        line({mp.x, mp.y + 5.0f}, {mp.x, mp.y + 14.0f}, 1.5f);
                        break;
                    case lfs::vis::SelectionPreviewMode::Rectangle:
                        rect({mp.x - 12.0f, mp.y - 9.0f}, {mp.x + 12.0f, mp.y + 9.0f});
                        break;
                    case lfs::vis::SelectionPreviewMode::Box:
                        rect({mp.x - 11.0f, mp.y - 11.0f}, {mp.x + 11.0f, mp.y + 11.0f});
                        line({mp.x - 11.0f, mp.y - 11.0f}, {mp.x - 5.0f, mp.y - 17.0f}, 1.5f);
                        line({mp.x + 11.0f, mp.y - 11.0f}, {mp.x + 17.0f, mp.y - 17.0f}, 1.5f);
                        line({mp.x + 11.0f, mp.y + 11.0f}, {mp.x + 17.0f, mp.y + 5.0f}, 1.5f);
                        line({mp.x - 5.0f, mp.y - 17.0f}, {mp.x + 17.0f, mp.y - 17.0f}, 1.5f);
                        line({mp.x + 17.0f, mp.y - 17.0f}, {mp.x + 17.0f, mp.y + 5.0f}, 1.5f);
                        break;
                    case lfs::vis::SelectionPreviewMode::Sphere:
                        appendShapeOverlayCircleOutline(params.ui_shape_overlay_triangles, params,
                                                        mp, 12.0f, color, 2.0f);
                        appendShapeOverlayCircleOutline(params.ui_shape_overlay_triangles, params,
                                                        mp, 7.0f, color, 1.5f);
                        line({mp.x - 12.0f, mp.y}, {mp.x + 12.0f, mp.y}, 1.5f);
                        break;
                    case lfs::vis::SelectionPreviewMode::Polygon: {
                        const std::array<glm::vec2, 3> pts{{
                            {mp.x, mp.y - 13.0f},
                            {mp.x + 12.0f, mp.y + 8.0f},
                            {mp.x - 12.0f, mp.y + 8.0f},
                        }};
                        polyline(pts, true);
                        break;
                    }
                    case lfs::vis::SelectionPreviewMode::Lasso: {
                        const std::array<glm::vec2, 6> pts{{
                            {mp.x - 13.0f, mp.y - 2.0f},
                            {mp.x - 8.0f, mp.y - 11.0f},
                            {mp.x + 5.0f, mp.y - 12.0f},
                            {mp.x + 13.0f, mp.y - 3.0f},
                            {mp.x + 9.0f, mp.y + 9.0f},
                            {mp.x - 7.0f, mp.y + 11.0f},
                        }};
                        polyline(pts, true);
                        break;
                    }
                    case lfs::vis::SelectionPreviewMode::Color:
                        appendShapeOverlayCircleOutline(params.ui_shape_overlay_triangles, params,
                                                        mp, 8.0f, color, 2.0f);
                        line({mp.x - 10.0f, mp.y + 10.0f}, {mp.x + 10.0f, mp.y - 10.0f});
                        break;
                    }
                }
            }
        }

        const auto& vignette = lfs::vis::theme().vignette;
        params.vignette_enabled = vignette.enabled && vignette.intensity > 0.0f;
        params.vignette_intensity = vignette.intensity;
        params.vignette_radius = vignette.radius;
        params.vignette_softness = vignette.softness;

        if (export_locked) {
            appendViewportDimOverlay(params);
        }

        return params;
    }

    namespace {
        bool bindViewportFrameInterop(VulkanContext& context, const VulkanContext::Frame& frame,
                                      ViewportInteropService& interop) {
            // Interop image barriers must be recorded outside dynamic rendering (#1575).
            const bool finished = context.finishActiveRendering(frame.command_buffer);
            if (finished)
                interop.recordFrameBarriers(frame.command_buffer, context);
            const bool restarted = finished && context.restartActiveRendering(frame.command_buffer, frame);
            const auto completion = interop.frameCompletion();
            LOG_TIMER_THRESHOLD("gui_render.vksplat_completion_wait_submit", 0.25);
            const bool synchronized = completion.semaphore == VK_NULL_HANDLE || completion.value == 0 ||
                                      context.addFrameTimelineWait(completion.semaphore, completion.value,
                                                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            return restarted && synchronized;
        }
    } // namespace

    bool GuiManager::recordOffscreenViewport(VulkanContext& context, const VulkanContext::Frame& frame,
                                             ViewportInteropService& interop, RenderingManager::VulkanMeshFrame mesh,
                                             const RenderSettings& settings, const glm::mat4& view,
                                             const CameraOptics& lens, const glm::vec2 aperture_half_extent,
                                             const glm::vec2 ortho_shear) {
        if (!bindViewportFrameInterop(context, frame, interop))
            return false;
        VulkanViewportPassParams params{};
        params.frame_slot = frame.frame_slot;
        params.viewport_size = {frame.extent.width, frame.extent.height};
        params.framebuffer_scale = {1.f, 1.f};
        params.background_color = settings.background_color;
        params.camera_effects_frame = &frame;
        params.camera_effects_enabled = cameraEffectsNeedDepth(settings) || hasChromaticAberration(settings);
        const float ortho_extent =
            lens.orthographic && lens.intrinsics.focal_y > 0.0f
                ? static_cast<float>(frame.extent.height) / lens.intrinsics.focal_y
                : 0.0f;
        params.camera_dof = viewportOptics(settings, view, ortho_extent, ortho_shear);
        params.camera_dof.lens = lens;
        params.camera_dof.half_extent = aperture_half_extent;
        bindViewportSceneLayers(params, mesh);
        interop.bindViewportParams(params, frame.frame_slot, false, false);
        matchViewportOpticsDepth(params, mesh);
        if (params.camera_dof.needsDepth() && (!params.camera_dof_depth_ready || !context.sceneDepthSampleView(frame)))
            return false;
        if (!vulkan_viewport_pass_)
            vulkan_viewport_pass_ = std::make_unique<VulkanViewportPass>();
        if (!vulkan_viewport_pass_->init(context))
            return false;
        bool recorded = false;
        params.camera_effects_recorded = &recorded;
        vulkan_viewport_pass_->prepare(context, params);
        vulkan_viewport_pass_->record(frame.command_buffer, frame.extent, params);
        return recorded;
    }

    void GuiManager::releaseOffscreenViewportScratch(const std::size_t frame_slot) {
        if (vulkan_viewport_pass_)
            vulkan_viewport_pass_->releaseOffscreenResources(frame_slot);
    }

    void GuiManager::recordVulkanViewport(VkCommandBuffer command_buffer,
                                          VkExtent2D extent,
                                          const VulkanViewportPassParams& params) {
        if (!vulkan_viewport_pass_ || command_buffer == VK_NULL_HANDLE ||
            extent.width == 0 || extent.height == 0) {
            return;
        }
        vulkan_viewport_pass_->record(command_buffer, extent, params);
    }

    bool GuiManager::drainVulkanFramesForInteractiveTransition(
        WindowManager& window_manager,
        const char* const transition_name) {
        auto* const vulkan_context = window_manager.getVulkanContext();
        if (!vulkan_context) {
            return true;
        }

        const auto drain_start = std::chrono::steady_clock::now();
        if (vulkan_context->waitForSubmittedFrames()) {
            LOG_DEBUG("Vulkan frame drain before {} transition complete: elapsed_ms={:.1f}",
                      transition_name,
                      std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - drain_start)
                          .count());
            return true;
        }

        LOG_WARN("Skipping {} transition because Vulkan frame drain failed after {:.1f} ms: {}",
                 transition_name,
                 std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - drain_start)
                     .count(),
                 vulkan_context->lastError());
        return false;
    }

    void GuiManager::applyInteractiveTransitionCooldown(
        std::chrono::steady_clock::time_point& next_allowed_at,
        const std::chrono::steady_clock::time_point now,
        const bool training_active) {
        next_allowed_at =
            now + (training_active ? kInteractiveTrainingToggleMinInterval
                                   : kInteractiveIdleToggleMinInterval);
        interactive_transition_guard_until_ =
            std::max(interactive_transition_guard_until_,
                     now + kInteractiveTransitionGuardDuration);
    }

    void GuiManager::queueUiVisibilityToggle() {
        if (!viewer_) {
            return;
        }

        if (viewer_->isOnViewerThread()) {
            requestUiVisibilityToggle();
            return;
        }

        const bool posted = viewer_->postWork(VisualizerImpl::WorkItem{
            .run = [this] {
                requestUiVisibilityToggle();
            },
            .cancel = {},
        });
        if (!posted) {
            LOG_DEBUG("Dropping UI visibility transition request because the viewer is shutting down");
        }
    }

    void GuiManager::syncUndoWorkspace() {
        auto& panels = PanelRegistry::instance();
        const bool visible = show_main_panel_ && !ui_hidden_;
        const std::string_view rail_id = visible && !panel_layout_.isRightDockCollapsed()
                                             ? panel_layout_.getActiveTab()
                                             : std::string_view{};
        const std::string_view dock_id = visible && panel_layout_.isBottomDockExpanded()
                                             ? panel_layout_.getBottomDockActiveTab()
                                             : std::string_view{};
        const auto revision = panels.visibility_revision();
        if (undo_workspace_layout_ && *undo_workspace_layout_ == std::tuple{rail_id, dock_id, revision})
            return;
        undo_workspace_layout_.emplace(rail_id, dock_id, revision);

        if (!rail_id.empty()) {
            const auto rail = panels.get_panel(std::string(rail_id));
            if (rail && rail->enabled && !rail->companions.dock.empty()) {
                op::undoHistory().setActiveWorkspace(rail->id);
                return;
            }
        }
        if (!dock_id.empty() && panels.is_panel_enabled(std::string(dock_id))) {
            for (const auto& tab : panels.get_panels_for_space(PanelSpace::MainPanelTab)) {
                if (const auto rail = panels.get_panel(tab.id); rail && rail->companions.dock == dock_id) {
                    op::undoHistory().setActiveWorkspace(tab.id);
                    return;
                }
            }
        }
        op::undoHistory().setActiveWorkspace(std::string{});
    }

    void GuiManager::revealPanel(const std::string& id, const std::optional<PanelSpace> space) {
        if (!viewer_)
            return;
        if (!viewer_->isOnViewerThread()) {
            viewer_->postWork(VisualizerImpl::WorkItem{.run = [this, id, space] { revealPanel(id, space); }, .cancel = {}});
            return;
        }
        const auto panel = PanelRegistry::instance().get_panel(id);
        if (!panel || !panel->enabled || (space && panel->space != *space))
            return;

        using lfs::core::SideDock;
        SideDock side;
        bool collapsed;
        switch (panel->space) {
        case PanelSpace::MainPanelTab:
            focus_panel_name_ = id;
            [[fallthrough]];
        case PanelSpace::SceneHeader:
            side = SideDock::Right;
            collapsed = ui_visibility_resize_active_ ? ui_target_right_collapsed_ : panel_layout_.isRightDockCollapsed();
            break;
        case PanelSpace::LeftDock:
            side = SideDock::Left;
            collapsed = ui_visibility_resize_active_ ? ui_target_left_collapsed_ : panel_layout_.isLeftDockCollapsed();
            break;
        case PanelSpace::BottomDock:
            // Enabling a plugin panel emits RevealPanel even during background setup.
            if (space != PanelSpace::BottomDock)
                return;
            if (rml_bottom_dock_.on_tab_changed)
                rml_bottom_dock_.on_tab_changed(id);
            else
                panel_layout_.setBottomDockActiveTab(id);
            side = SideDock::Bottom;
            collapsed = ui_visibility_resize_active_ ? ui_target_bottom_collapsed_ : panel_layout_.isBottomDockCollapsed();
            break;
        default:
            return;
        }
        side_dock_toggle_pending_.set(std::to_underlying(side), collapsed);
        lfs::python::request_redraw();
    }

    void GuiManager::setBottomDockCollapsed(const bool collapsed) {
        const bool current_target =
            ui_visibility_resize_active_
                ? ui_target_bottom_collapsed_
                : (panel_layout_.isBottomDockCollapsed() !=
                   side_dock_toggle_pending_.test(std::to_underlying(lfs::core::SideDock::Bottom)));
        if (collapsed) {
            rml_bottom_dock_.setVisible(false);
        }
        panel_layout_.setSideDockCollapsed(lfs::core::SideDock::Bottom, collapsed);
        side_dock_toggle_pending_.reset(std::to_underlying(lfs::core::SideDock::Bottom));
        if (ui_visibility_resize_active_)
            ui_target_bottom_collapsed_ = collapsed;
        if (current_target != collapsed) {
            if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr) {
                rendering->markDirty(DirtyFlag::VIEWPORT, FrameReason::ViewportResize,
                                     "bottom_dock_collapse");
            }
        }
        lfs::python::request_redraw();
    }

    void GuiManager::setBottomDockHeight(const float height, const int animate_ms) {
        panel_layout_.setBottomDockHeight(height, animate_ms);
        if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr) {
            rendering->markDirty(DirtyFlag::VIEWPORT, FrameReason::ViewportResize,
                                 "bottom_dock_height");
        }
        lfs::python::request_redraw();
    }

    void GuiManager::queueSideDockToggle(const lfs::core::SideDock side) {
        if (!viewer_)
            return;
        const auto request = [this, side] {
            if (side == lfs::core::SideDock::Bottom && !panel_layout_.isBottomDockVisible())
                return;
            side_dock_toggle_pending_.set(std::to_underlying(side));
            if (auto* wm = viewer_->getWindowManager())
                wm->wakeEventLoop();
        };
        if (viewer_->isOnViewerThread())
            request();
        else
            viewer_->postWork(VisualizerImpl::WorkItem{.run = request, .cancel = {}});
    }

    void GuiManager::requestUiVisibilityToggle() {
        auto* const wm = viewer_ ? viewer_->getWindowManager() : nullptr;
        if (!wm) {
            return;
        }

        LOG_DEBUG("Request UI visibility transition: pending={}, ui_hidden={}",
                  ui_toggle_pending_,
                  ui_hidden_);
        if (ui_toggle_pending_) {
            wm->wakeEventLoop();
            return;
        }

        ui_toggle_pending_ = true;
        wm->wakeEventLoop();
    }

    void GuiManager::updateUiVisibilityTransition() {
        if ((!ui_toggle_pending_ && !side_dock_toggle_pending_.any()) || ui_visibility_resize_active_) {
            return;
        }

        auto* const wm = viewer_ ? viewer_->getWindowManager() : nullptr;
        if (!wm) {
            ui_toggle_pending_ = false;
            side_dock_toggle_pending_.reset();
            return;
        }

        const auto now = std::chrono::steady_clock::now();
        ui_visibility_target_hidden_ = ui_toggle_pending_ ? !ui_hidden_ : ui_hidden_;
        ui_target_left_collapsed_ = panel_layout_.isLeftDockCollapsed() != side_dock_toggle_pending_.test(std::to_underlying(lfs::core::SideDock::Left));
        ui_target_bottom_collapsed_ = panel_layout_.isBottomDockCollapsed() != side_dock_toggle_pending_.test(std::to_underlying(lfs::core::SideDock::Bottom));
        ui_target_right_collapsed_ = panel_layout_.isRightDockCollapsed() != side_dock_toggle_pending_.test(std::to_underlying(lfs::core::SideDock::Right));
        ui_toggle_pending_ = false;
        side_dock_toggle_pending_.reset();
        // UI visibility only resizes renderer output. Each renderer already
        // retires its image consumers before replacing that output, so do not
        // drain all GUI frames or inherit fullscreen's training/cooldown guard.
        ui_visibility_deadline_ = now + kInteractiveTransitionGuardDuration;
        ui_visibility_target_ready_ = false;
        if (auto* const rendering = viewer_->getRenderingManager()) {
            // Hiding the editor chrome changes the viewport extent without an SDL
            // window-resize event. Use the same begin/end resize contract as dock
            // splitters so cached single and dual-view output is retired only after
            // the guarded layout transition has settled.
            rendering->setViewportResizeActive(
                true, ViewportResizeRenderPolicy::FullResolution);
            ui_visibility_resize_active_ = true;
            ui_visibility_layout_committed_ = false;
            ui_visibility_target_ready_ = false;

            // The scene render runs before the GUI layout pass. Prepare the target
            // rectangle without publishing it to presentation yet. The main loop
            // commits target layout and fresh scene image atomically; until then the
            // previous layout continues to display the matching previous image.
            if (last_ui_layout_work_size_.x > 0.0f &&
                last_ui_layout_work_size_.y > 0.0f) {
                ScreenState transition_screen;
                transition_screen.work_pos = last_ui_layout_work_pos_;
                transition_screen.work_size = last_ui_layout_work_size_;
                auto target_layout = panel_layout_;
                target_layout.setSideDockCollapsed(lfs::core::SideDock::Left, ui_target_left_collapsed_);
                target_layout.setSideDockCollapsed(lfs::core::SideDock::Right, ui_target_right_collapsed_);
                target_layout.setSideDockCollapsed(lfs::core::SideDock::Bottom, ui_target_bottom_collapsed_);
                target_layout.enforceWidthConstraints(
                    show_main_panel_, ui_visibility_target_hidden_, transition_screen);
                ui_visibility_target_console_width_ = show_main_panel_ && !ui_visibility_target_hidden_ && window_states_["python_console"]
                                                          ? target_layout.resolvePythonConsoleWidth(transition_screen)
                                                          : target_layout.getPythonConsoleWidth();
                ui_visibility_target_layout_ = target_layout.computeViewportLayout(
                    show_main_panel_, ui_visibility_target_hidden_, window_states_["python_console"],
                    transition_screen);
                ui_visibility_target_ready_ =
                    ui_visibility_target_layout_.size.x > 0.0f &&
                    ui_visibility_target_layout_.size.y > 0.0f;
            }
            // Publishing a target extent alone does not request a scene frame.
            // An idle viewer must render it immediately, before the GUI can
            // atomically commit the new chrome layout and matching image.
            rendering->markDirty(DirtyFlag::VIEWPORT, FrameReason::ViewportResize,
                                 "ui_visibility");
        }

        if (!ui_visibility_target_ready_) {
            // Startup/no-layout fallback: there is no prior scene rectangle to
            // preserve, so commit directly and let the normal layout pass resolve it.
            panel_layout_.setSideDockCollapsed(lfs::core::SideDock::Left, ui_target_left_collapsed_);
            panel_layout_.setSideDockCollapsed(lfs::core::SideDock::Right, ui_target_right_collapsed_);
            panel_layout_.setSideDockCollapsed(lfs::core::SideDock::Bottom, ui_target_bottom_collapsed_);
            ui_hidden_ = ui_visibility_target_hidden_;
            ui_visibility_layout_committed_ = true;
            viewer_->projectMarkSessionChapterCommitted("GUIL");
        }

        LOG_DEBUG("UI visibility transition prepared: target_hidden={}, committed={}",
                  ui_visibility_target_hidden_,
                  ui_visibility_layout_committed_);
    }

    void GuiManager::queueFullscreenToggle() {
        if (!viewer_) {
            return;
        }

        if (viewer_->isOnViewerThread()) {
            requestFullscreenToggle();
            return;
        }

        const bool posted = viewer_->postWork(VisualizerImpl::WorkItem{
            .run = [this] {
                requestFullscreenToggle();
            },
            .cancel = {},
        });
        if (!posted) {
            LOG_DEBUG("Dropping fullscreen transition request because the viewer is shutting down");
        }
    }

    void GuiManager::requestFullscreenToggle() {
        auto* const wm = viewer_ ? viewer_->getWindowManager() : nullptr;
        if (!wm) {
            return;
        }

        const auto now = std::chrono::steady_clock::now();
        const auto cooldown_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                fullscreen_toggle_next_allowed_at_ > now ? fullscreen_toggle_next_allowed_at_ - now
                                                         : std::chrono::steady_clock::duration::zero())
                .count();
        LOG_DEBUG("Request fullscreen transition: pending={}, current={}, target={}, cooldown_remaining_ms={}",
                  fullscreen_toggle_pending_,
                  wm->isFullscreen(),
                  !wm->isFullscreen(),
                  cooldown_ms);
        if (fullscreen_toggle_pending_) {
            wm->wakeEventLoop();
            return;
        }

        fullscreen_target_state_ = !wm->isFullscreen();
        fullscreen_toggle_pending_ = true;
        wm->wakeEventLoop();
    }

    void GuiManager::updateFullscreenTransition() {
        if (!fullscreen_toggle_pending_) {
            return;
        }

        auto* const wm = viewer_ ? viewer_->getWindowManager() : nullptr;
        if (!wm) {
            fullscreen_toggle_pending_ = false;
            return;
        }

        const auto now = std::chrono::steady_clock::now();
        if (now < fullscreen_toggle_next_allowed_at_) {
            return;
        }

        fullscreen_toggle_pending_ = false;
        if (wm->isFullscreen() == fullscreen_target_state_) {
            LOG_DEBUG("Fullscreen transition already satisfied: target={}", fullscreen_target_state_);
            return;
        }

        beginInteractiveTransitionGuard(InteractiveTransitionTrainingPolicy::PauseAndResume);
        auto* const trainer = viewer_ ? viewer_->getTrainerManager() : nullptr;
        if (interactive_transition_pause_pending_) {
            if (!trainer || !trainer->isRunning()) {
                interactive_transition_pause_pending_ = false;
            } else if (!trainer->isPaused()) {
                // The pause request is consumed at the trainer's next safe
                // point. Leave the transition pending and let a later frame
                // observe the paused state; never wait on the viewer thread.
                fullscreen_toggle_pending_ = true;
                return;
            } else {
                interactive_transition_pause_pending_ = false;
            }
        }
        if (!drainVulkanFramesForInteractiveTransition(*wm, "fullscreen")) {
            fullscreen_toggle_pending_ = true;
            fullscreen_toggle_next_allowed_at_ = now + kInteractiveTrainingToggleMinInterval;
            LOG_WARN("Fullscreen transition deferred after Vulkan drain failure: target={}, next_retry_ms={}, guard_kept_active=true, guard_remaining_ms={}",
                     fullscreen_target_state_,
                     kInteractiveTrainingToggleMinInterval.count(),
                     std::chrono::duration_cast<std::chrono::milliseconds>(
                         interactive_transition_guard_until_ > std::chrono::steady_clock::now()
                             ? interactive_transition_guard_until_ - std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::duration::zero())
                         .count());
            return;
        }

        const bool training_active = trainer && trainer->isRunning();
        wm->setFullscreen(fullscreen_target_state_);

        applyInteractiveTransitionCooldown(fullscreen_toggle_next_allowed_at_,
                                           std::chrono::steady_clock::now(),
                                           training_active);
        LOG_DEBUG("Fullscreen transition applied: target={}, training_active={}, next_allowed_in_ms={}",
                  fullscreen_target_state_,
                  training_active,
                  (training_active ? kInteractiveTrainingToggleMinInterval
                                   : kInteractiveIdleToggleMinInterval)
                      .count());
    }

    void GuiManager::beginInteractiveTransitionGuard(
        const InteractiveTransitionTrainingPolicy training_policy) {
        const auto now = std::chrono::steady_clock::now();
        interactive_transition_guard_until_ =
            now + kInteractiveTransitionGuardDuration;

        if (training_policy == InteractiveTransitionTrainingPolicy::KeepRunning ||
            interactive_transition_resume_training_) {
            return;
        }

        auto* const trainer = viewer_ ? viewer_->getTrainerManager() : nullptr;
        if (!trainer || !trainer->isRunning()) {
            return;
        }

        interactive_transition_resume_training_ = true;
        interactive_transition_pause_pending_ = !trainer->isPaused();
        trainer->pauseTrainingTemporary();
        LOG_DEBUG("Training pause requested asynchronously for interactive transition: paused={}",
                  !interactive_transition_pause_pending_);
    }

    void GuiManager::updateInteractiveTransitionGuard() {
        const auto now = std::chrono::steady_clock::now();
        if (ui_visibility_resize_active_ &&
            (ui_visibility_layout_committed_ || now >= ui_visibility_deadline_)) {
            if (ui_visibility_target_ready_ && !ui_visibility_layout_committed_) {
                // Preserve the user's request even if training cannot supply a
                // matching frame before the independent UI resize deadline.
                commitUiVisibilityTransition(false);
            }
            ui_visibility_resize_active_ = false;
            ui_visibility_layout_committed_ = false;
            if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr) {
                rendering->setViewportResizeActive(false);
            }
        }
        if (interactive_transition_pause_pending_) {
            auto* const trainer = viewer_ ? viewer_->getTrainerManager() : nullptr;
            if (trainer && trainer->isRunning() && !trainer->isPaused()) {
                interactive_transition_guard_until_ = now + kInteractiveTransitionGuardDuration;
                return;
            }
            interactive_transition_pause_pending_ = false;
        }
        if (now < interactive_transition_guard_until_) {
            return;
        }

        endInteractiveTransitionGuard();
    }

    void GuiManager::endInteractiveTransitionGuard() {
        if (!interactive_transition_resume_training_) {
            return;
        }

        interactive_transition_resume_training_ = false;
        auto* const trainer = viewer_ ? viewer_->getTrainerManager() : nullptr;
        if (trainer) {
            trainer->resumeTrainingTemporary();
            LOG_TRACE("Training resumed after Vulkan UI transition guard");
        }
    }

    void GuiManager::updateInteractiveTransitions() {
        updateFullscreenTransition();
        updateUiVisibilityTransition();
        updateInteractiveTransitionGuard();
    }

    bool GuiManager::isInteractiveTransitionSettling() const {
        const bool guard_active = std::chrono::steady_clock::now() < interactive_transition_guard_until_;
        const bool ui_resize_ready = ui_visibility_resize_active_ &&
                                     (ui_visibility_target_ready_ ||
                                      ui_visibility_layout_committed_);
        return guard_active && !ui_resize_ready;
    }

    bool GuiManager::render() {
        std::optional<core::ScopedTimer> training_frame_timer;
        if (const auto* manager = viewer_ ? viewer_->getTrainerManager() : nullptr;
            manager && (viewer_->isTrainingStartPending() || manager->getState() == TrainingState::Starting)) {
            training_frame_timer.emplace("GUI render during training startup", 100.0,
                                         core::LogLevel::Info, LFS_SOURCE_SITE_CURRENT());
        }
        auto* window_manager = viewer_ ? viewer_->getWindowManager() : nullptr;

        auto* vulkan_context = (vulkan_gui_ && window_manager) ? window_manager->getVulkanContext() : nullptr;
        if (vulkan_gui_ && !vulkan_context) {
            if (floating_panel_cursor_hidden_) {
                SDL_ShowCursor();
                floating_panel_cursor_hidden_ = false;
            }
            updateInteractiveTransitionGuard();
            return false;
        }

        if (first_render_completed_ && deferred_startup_work_pending_) {
            deferred_startup_work_pending_ = false;
            if (global_context_menu_)
                global_context_menu_->preload();
            if (rml_modal_overlay_)
                rml_modal_overlay_->preload();
            {
                LOG_TIMER_THRESHOLD("gui_render.panel_setup.preferences_preload", 2.0);
                PanelRegistry::instance().preload_panel("lfs.preferences");
            }
        }

        std::optional<::lfs::core::ScopedTimer> cpu_ui_before_vulkan_timer;
        bool presented = false;
        if (vulkan_gui_) {
            cpu_ui_before_vulkan_timer.emplace("gui_render.cpu_ui_before_vulkan_begin",
                                               ::lfs::core::LogLevel::Performance,
                                               LFS_SOURCE_SITE_CURRENT());
        }

        if (!cuda_unavailable_notified_ && lfs::core::cuda_is_unavailable()) {
            cuda_unavailable_notified_ = true;
            lfs::core::events::state::CudaUnavailable{
                .message = LOC("runtime.cuda_unavailable_message")}
                .emit();
        }

        promptFileAssociation();
        syncNativeThumbnailerOnStartup();

        drag_drop_.pollEvents();
        drag_drop_hovering_ = drag_drop_.isDragHovering();

        if (auto* input_controller = viewer_->getInputController()) {
            input_controller->getBindings().updateCapture();
        }

        updateFloatingPanelCursorVisibility();
        if (!floating_panel_cursor_hidden_) {
            if (auto* input_controller = viewer_->getInputController())
                input_controller->applySplitterCursorOverride();
        }
        rmlui_manager_.clearVulkanQueue();
        const auto& sdl_input = viewer_->getWindowManager()->frameInput();
        if (python::bridge().begin_ui_frame)
            python::bridge().begin_ui_frame();
        if (auto* input_controller = viewer_->getInputController()) {
            capturePressedKeysForRebinding(*input_controller, sdl_input);
        }

        const bool mouse_in_viewport = isPositionInViewport(sdl_input.mouse_x, sdl_input.mouse_y);

        std::optional<::lfs::core::ScopedTimer> panel_setup_timer;
        panel_setup_timer.emplace("gui_render.panel_setup",
                                  ::lfs::core::LogLevel::Performance,
                                  LFS_SOURCE_SITE_CURRENT());

        {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.focus_state", 0.25);
            auto& focus = guiFocusState();
            focus.reset();
            focus.want_capture_mouse = false;
            focus.want_capture_keyboard = rmlui_manager_.wantsCaptureKeyboard();
            focus.want_text_input = rmlui_manager_.wantsTextInput();
        }
        const bool startup_plugin_preload_blocking_python = python::is_plugin_preload_blocking_python();

        // Run queued Python/UI mutations before panel registries take draw snapshots.
        {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.python_flush_callbacks", 0.25);
            if (!startup_plugin_preload_blocking_python && python::has_pending_graphics_callbacks())
                python::flush_graphics_callbacks();
            if (!startup_plugin_preload_blocking_python && python::bridge().tick_ui_callbacks)
                python::bridge().tick_ui_callbacks();
        }

        bool modal_overlay_open = false;
        bool modal_overlay_pending = false;
        bool context_menu_open = false;
        bool startup_overlay_blocking = startup_overlay_.blocksUnderlayInput();
        bool startup_overlay_blocks_pointer = false;
        bool block_underlay_input = isStartupBlockingInput();
        {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.frame_state", 0.25);
            rmlui_manager_.serviceEmojiFont();
            rmlui_manager_.beginFrameCursorTracking();
            modal_overlay_open = rml_modal_overlay_->isOpen();
            modal_overlay_pending = rml_modal_overlay_->hasPendingRequest();
            context_menu_open = global_context_menu_ && global_context_menu_->isOpen();
            if ((modal_overlay_open || modal_overlay_pending) && startup_overlay_.isVisible()) {
                startup_overlay_.dismiss();
                startup_overlay_blocking = startup_overlay_.blocksUnderlayInput();
            }
            startup_overlay_blocks_pointer =
                startup_overlay_.blocksPointerInput(sdl_input.mouse_x, sdl_input.mouse_y);
            if (startup_overlay_blocks_pointer &&
                (hasMouseButtonClicked(sdl_input) || hasMouseButtonDown(sdl_input))) {
                startup_overlay_pointer_capture_active_ = true;
            }
            startup_overlay_blocks_pointer =
                startup_overlay_blocks_pointer || startup_overlay_pointer_capture_active_;
            if (startup_overlay_pointer_capture_active_ && !hasMouseButtonDown(sdl_input))
                startup_overlay_pointer_capture_active_ = false;
            block_underlay_input = block_underlay_input || modal_overlay_open || modal_overlay_pending || context_menu_open;
            if (block_underlay_input) {
                auto& focus = guiFocusState();
                focus.want_capture_mouse = true;
                focus.want_capture_keyboard = true;
            } else if (startup_overlay_blocks_pointer) {
                guiFocusState().want_capture_mouse = true;
            }

            const bool escape_pressed =
                std::find(sdl_input.keys_pressed.begin(), sdl_input.keys_pressed.end(),
                          SDL_SCANCODE_ESCAPE) != sdl_input.keys_pressed.end();
            const auto window_flags = SDL_GetWindowFlags(viewer_->getWindow());
            if (escape_pressed || block_underlay_input || ui_hidden_ ||
                (window_flags & SDL_WINDOW_INPUT_FOCUS) == 0) {
                rmlui_manager_.cancelDragPayload();
            }
            if (escape_pressed)
                PanelRegistry::instance().cancel_floating_interactions();
            if (escape_pressed) {
                auto* console_state = panels::PythonConsoleState::tryGetInstance();
                auto* editor = console_state ? console_state->getEditor() : nullptr;
                const bool editor_owns_escape =
                    editor && (editor->isFocused() || editor->hasActiveCompletion());
                if (!editor_owns_escape) {
                    widgets::RequestActiveEditCancel();
                    if (editor != nullptr) {
                        editor->unfocus();
                    }
                }
            }
        }

        // Check for async completions that must be applied on the main thread.
        if (async_tasks_.hasPendingMainThreadCompletions()) {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.async_poll", 0.25);
            async_tasks_.pollMesh2SplatCompletion();
            async_tasks_.pollSplatSimplifyCompletion();
            async_tasks_.pollCameraSelectionCompletion();
        }

        // Poll UV package manager for async operations
        if (python::PackageManager::instance().has_running_operation()) {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.package_poll", 0.25);
            python::PackageManager::instance().poll();
        }

        const auto should_poll_dev_resources = [&]() {
            if (!dev_resource_watch_.enabled)
                return false;
            if (dev_resource_watch_.pending_rml_reload ||
                dev_resource_watch_.pending_locale_reload ||
                dev_resource_watch_.scan_future.valid())
                return true;
            return dev_resource_watch_.next_scan == std::chrono::steady_clock::time_point{} ||
                   std::chrono::steady_clock::now() >= dev_resource_watch_.next_scan;
        }();
        if (should_poll_dev_resources) {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.dev_resource_poll", 0.25);
            pollDevResourceHotReload();
        }

        const auto language_generation = app_store().language_generation.get();
        if (language_generation != localized_rml_language_generation_)
            pending_localization_ui_refresh_ = true;

        if (pending_localization_ui_refresh_) {
            pending_localization_ui_refresh_ = false;
            localized_rml_language_generation_ = language_generation;
            ui_layout_settle_frames_ = std::max<uint8_t>(ui_layout_settle_frames_, 3);
            if (rmlui_manager_.refreshLocalizedDocuments()) {
                if (auto* const overlay_rendering = viewer_ ? viewer_->getRenderingManager() : nullptr)
                    overlay_rendering->markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
            }
        }

        // Hot-reload themes (check once per second)
        static auto next_theme_check = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        const auto now = std::chrono::steady_clock::now();
        if (now >= next_theme_check) {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.theme_poll", 0.25);
            if (checkThemeFileChanges()) {
                rml_theme::invalidateThemeMediaCache();
            }
            next_theme_check = now + std::chrono::seconds(1);
        }

        bool menu_blocks_underlay_pointer = menu_pointer_capture_active_;
        if (menu_bar_) {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.menu_bar", 0.25);
            menu_bar_->render();

            const auto project_display = viewer_->projectGetDisplayInfo();
            rml_menu_bar_.updateProjectDisplay(project_display);

            const auto menu_entries_version = menu_bar_->menuEntriesVersion();
            const auto menu_language_generation = app_store().language_generation.get();
            if (!menu_labels_synced_ ||
                menu_entries_version != synced_menu_entries_version_ ||
                menu_language_generation != synced_menu_language_generation_) {
                if (menu_bar_->hasMenuEntries()) {
                    auto entries = menu_bar_->getMenuEntries();
                    std::vector<std::string> labels;
                    std::vector<std::string> idnames;
                    labels.reserve(entries.size());
                    idnames.reserve(entries.size());
                    for (const auto& entry : entries) {
                        labels.emplace_back(LOC(entry.label.c_str()));
                        idnames.emplace_back(entry.idname);
                    }
                    rml_menu_bar_.updateLabels(labels, idnames);
                } else {
                    rml_menu_bar_.updateLabels({}, {});
                }
                synced_menu_entries_version_ = menu_entries_version;
                synced_menu_language_generation_ = menu_language_generation;
                menu_labels_synced_ = true;
            }

            PanelInputState menu_input = buildPanelInputFromSDL(sdl_input);
            menu_input.screen_x = 0.0f;
            menu_input.screen_y = 0.0f;
            menu_input.screen_w = sdl_input.window_w;
            menu_input.screen_h = sdl_input.window_h;
            if (block_underlay_input)
                menu_input = maskInputForBlockedUi(std::move(menu_input));
            else if (startup_overlay_blocks_pointer)
                menu_input = maskPointerInputForUnderlay(std::move(menu_input));

            if (block_underlay_input && rml_menu_bar_.isOpen())
                rml_menu_bar_.closeDropdown();
            const bool menu_was_open = rml_menu_bar_.isOpen();
            rml_menu_bar_.setUiHidden(ui_hidden_);
            rml_menu_bar_.processInput(menu_input);

            // A command may close its dropdown while handling mouse-down. Retain
            // ownership through release so that click sequence cannot be replayed
            // into a panel that becomes exposed in the same or following frame.
            const bool menu_owns_pointer =
                menu_was_open || rml_menu_bar_.isOpen() || rml_menu_bar_.wantsInput();
            if (menu_owns_pointer &&
                (hasMouseButtonClicked(sdl_input) || hasMouseButtonDown(sdl_input))) {
                menu_pointer_capture_active_ = true;
            }
            menu_blocks_underlay_pointer = menu_owns_pointer || menu_pointer_capture_active_;
            if (menu_pointer_capture_active_ && !hasMouseButtonDown(sdl_input))
                menu_pointer_capture_active_ = false;

            if (menu_blocks_underlay_pointer)
                guiFocusState().want_capture_mouse = true;

            if (!vulkan_gui_) {
                rml_menu_bar_.setViewportRightEdge(menu_toolbar_right_edge_ - menu_input.screen_x);
                rml_menu_bar_.draw(menu_input.screen_w, menu_input.screen_h);
            }
        } else {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.menu_bar_suspend", 0.25);
            rml_menu_bar_.suspend();
            menu_pointer_capture_active_ = false;
            menu_blocks_underlay_pointer = false;
        }

        PanelInputState frame_input;
        PanelInputState startup_overlay_input;
        {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.frame_input", 0.25);
            frame_input = buildPanelInputFromSDL(sdl_input);
            startup_overlay_input = frame_input;
            const bool startup_import_pending = isStartupLoadPending();
            if (modal_overlay_open || modal_overlay_pending || context_menu_open || startup_import_pending)
                startup_overlay_input = maskInputForBlockedUi(std::move(startup_overlay_input));
            if (startup_overlay_blocking || startup_import_pending)
                frame_input = maskInputForBlockedUi(std::move(frame_input));
            else if (startup_overlay_blocks_pointer || menu_blocks_underlay_pointer)
                frame_input = maskPointerInputForUnderlay(std::move(frame_input));
            updateInputOverrides(frame_input, mouse_in_viewport);
            if (auto* const wm = viewer_->getWindowManager()) {
                frame_input.viewport_keyboard_focus = wm->inputRouter().isViewportKeyboardFocused();
            }
        }
        const bool frame_has_input_activity =
            sdl_input.window_event || hasPointerActivity(sdl_input) || hasKeyboardActivity(sdl_input);

        auto& reg = PanelRegistry::instance();
        reg.refresh_localized_labels();
        const bool has_side_panel_plugins = reg.has_panels(PanelSpace::SidePanel);
        const bool has_floating_panels = reg.has_panels(PanelSpace::Floating);
        const bool has_status_bar_panels = reg.has_panels(PanelSpace::StatusBar);
        const bool has_viewport_overlay_panels = reg.has_panels(PanelSpace::ViewportOverlay);
        PanelAnimationDemand panel_animation_demand;
        {
            LOG_TIMER_THRESHOLD("gui_render.panel_animation_demand", 0.01);
            panel_animation_demand =
                reg.animationDemandForVisiblePanels(panelAnimationVisibility());
        }
        const bool panel_registry_needs_animation = panel_animation_demand.any();
        const bool right_panel_registry_needs_animation = panel_animation_demand.rightPanel();
        const bool bottom_dock_registry_needs_animation = panel_animation_demand.bottom_dock;

        if (!ui_hidden_) {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.shell_frame", 0.25);
            const float status_bar_h = PanelLayoutManager::STATUS_BAR_HEIGHT * current_ui_scale_;
            const float screen_w = static_cast<float>(sdl_input.window_w);
            const float screen_h = static_cast<float>(sdl_input.window_h);
            const float menu_h = rml_menu_bar_.barHeight();
            const float panel_y = menu_h;
            const float panel_h = std::max(0.0f, screen_h - menu_h - status_bar_h);
            panel_layout_.enforceWidthConstraints(show_main_panel_, ui_hidden_,
                                                  {
                                                      .work_pos = {0.0f, panel_y},
                                                      .work_size = {screen_w, panel_h},
                                                      .any_item_active = rmlui_manager_.anyItemActive(),
                                                  });

            ShellRegions shell_regions;
            shell_regions.screen = {0.0f, 0.0f, screen_w, screen_h};
            shell_regions.menu = {0.0f, 0.0f, screen_w, menu_h};

            const ScreenState shell_screen{.work_pos = {0.0f, panel_y}, .work_size = {screen_w, panel_h}};
            if (rightDockRendered()) {
                const float rpw = panel_layout_.getRightPanelWidth();
                shell_regions.right_panel = {
                    screen_w - rpw,
                    panel_y,
                    rpw,
                    panel_layout_.computeSideDockHeight(lfs::core::SideDock::Right, show_main_panel_, ui_hidden_, shell_screen),
                };
            }

            shell_regions.status = {
                0.0f,
                screen_h - status_bar_h,
                screen_w,
                status_bar_h,
            };

            const auto left = panel_layout_.computeLeftDockLayout(show_main_panel_, ui_hidden_, shell_screen);
            const float left_h = panel_layout_.computeSideDockHeight(lfs::core::SideDock::Left, show_main_panel_, ui_hidden_, shell_screen);
            const bool dragging = panel_layout_.isLeftDockResizing() && frame_input.mouse_down[0];
            const bool over_left_edge =
                !panel_layout_.isBottomDockResizing() &&
                !panel_layout_.isPositionOverBottomDockResizeEdge(
                    frame_input.mouse_x, frame_input.mouse_y, show_main_panel_, ui_hidden_, shell_screen) &&
                PanelLayoutManager::leftDockResizeHovered(left, frame_input, panel_y, left_h);
            if (!block_underlay_input && left.panel_width > 0.0f && (dragging || over_left_edge)) {
                // Paint inside the dock separator; the pointer band also extends into the viewport.
                shell_regions.left_resize = {left.edge_min_x, panel_y,
                                             left.panel_x + left.panel_width - left.edge_min_x, left_h};
                shell_regions.left_resize_active = dragging;
            }
            rml_shell_frame_.render(shell_regions);
        }

        // Update editor context state for this frame
        auto& editor_ctx = viewer_->getEditorContext();
        auto* const scene_manager = viewer_->getSceneManager();
        auto* const trainer_manager = viewer_->getTrainerManager();
        EditorContextUpdateStamp editor_context_stamp;
        editor_context_stamp.valid = true;
        editor_context_stamp.has_scene_manager = scene_manager != nullptr;
        editor_context_stamp.has_trainer_manager = trainer_manager != nullptr;
        editor_context_stamp.scene_generation = python::get_scene_generation();
        editor_context_stamp.selection_generation = app_store().selection_generation.get();
        if (scene_manager) {
            editor_context_stamp.has_dataset = scene_manager->hasDataset();
            const auto& scene_ref = scene_manager->getScene();
            editor_context_stamp.has_training_model = scene_ref.getTrainingModel() != nullptr;
            editor_context_stamp.scene_node_count =
                static_cast<std::uint64_t>(scene_ref.getNodeCount());
        }
        if (trainer_manager) {
            editor_context_stamp.trainer_running = trainer_manager->isRunning();
            editor_context_stamp.trainer_paused = trainer_manager->isPaused();
            editor_context_stamp.trainer_finished = trainer_manager->isFinished();
        }
        const bool editor_context_sources_changed =
            !(editor_context_stamp == last_editor_context_update_stamp_);
        const bool update_editor_context =
            editor_context_sources_changed || frame_has_input_activity;
        if (update_editor_context) {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.editor_context_update", 0.25);
            editor_ctx.update(scene_manager, trainer_manager);
            last_editor_context_update_stamp_ = editor_context_stamp;
        }

        // Create context for this frame
        UIContext ctx;
        {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.context_build", 0.25);
            ctx = UIContext{
                .viewer = viewer_,
                .window_states = &window_states_,
                .editor = &editor_ctx,
                .sequencer_controller = &sequencer_ui_.controller(),
                .rml_manager = &rmlui_manager_,
                .viewport_overlay = &rml_viewport_overlay_,
                .fonts = buildFontSet()};
        }

        // Build draw context for panel registry
        lfs::core::Scene* scene = nullptr;
        if (auto* sm = ctx.viewer->getSceneManager()) {
            scene = &sm->getScene();
        }
        PanelDrawContext draw_ctx;
        draw_ctx.ui = &ctx;
        draw_ctx.viewport = &viewport_layout_;
        draw_ctx.scene = scene;
        draw_ctx.ui_hidden = ui_hidden_;
        draw_ctx.screen_bounds = PanelDrawBounds{
            .width = static_cast<float>(sdl_input.window_w),
            .height = static_cast<float>(sdl_input.window_h),
        };
        draw_ctx.frame_serial = ++panel_frame_serial_;
        draw_ctx.scene_generation = python::get_scene_generation();
        draw_ctx.suppress_non_native_panels = startup_plugin_preload_blocking_python;
        if (auto* sm = ctx.viewer->getSceneManager())
            draw_ctx.has_selection = sm->hasSelectedNode();
        if (auto* cc = lfs::event::command_center())
            draw_ctx.is_training = cc->snapshot().is_running;

        if (has_side_panel_plugins) {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.side_panel_preload", 0.25);
            reg.render_panels({
                                  .target = PanelRenderTarget::for_space(PanelSpace::SidePanel),
                                  .mode = PanelRenderMode::StandardPreload,
                              },
                              draw_ctx);
        }

        s_frame_input = &sdl_input;
        PanelInputState panel_input = frame_input;
        panel_input.screen_x = 0.0f;
        panel_input.screen_y = 0.0f;
        panel_input.screen_w = sdl_input.window_w;
        panel_input.screen_h = sdl_input.window_h;
        // Top-level overlays must receive the original events. Menu capture only
        // masks the panels underneath them, including a held menu-button release.
        PanelInputState raw_panel_input = buildPanelInputFromSDL(sdl_input);
        raw_panel_input.screen_x = 0.0f;
        raw_panel_input.screen_y = 0.0f;
        raw_panel_input.screen_w = sdl_input.window_w;
        raw_panel_input.screen_h = sdl_input.window_h;
        if (block_underlay_input)
            panel_input = maskInputForBlockedUi(std::move(panel_input));
        if (!modal_overlay_open && global_context_menu_->isOpen())
            global_context_menu_->processInput(raw_panel_input);

        ScreenState screen;
        {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.panel_input_state", 0.25);
            const float menu_h = rml_menu_bar_.barHeight();
            const float status_h = PanelLayoutManager::STATUS_BAR_HEIGHT * current_ui_scale_;
            screen.work_pos = {0.0f, menu_h};
            screen.work_size = {
                static_cast<float>(sdl_input.window_w),
                std::max(0.0f, static_cast<float>(sdl_input.window_h) - menu_h - status_h),
            };
            screen.any_item_active = rmlui_manager_.anyItemActive();
        }
        const bool bottom_dock_animating = panel_layout_.tickBottomDockAnimation();
        if (bottom_dock_animating) {
            if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr) {
                rendering->markDirty(DirtyFlag::VIEWPORT, FrameReason::ViewportResize,
                                     "bottom_dock_anim");
            }
        }
        panel_layout_.enforceWidthConstraints(show_main_panel_, ui_hidden_, screen);
        viewport_layout_ = panel_layout_.computeViewportLayout(
            show_main_panel_, ui_hidden_, window_states_["python_console"], screen);

        constexpr uint8_t kUiLayoutSettleFrames = 3;
        const bool python_console_visible = window_states_["python_console"];
        const bool left_dock_rendered = panel_layout_.willRenderLeftDock(show_main_panel_, ui_hidden_, screen);
        const float bottom_dock_reserved_height =
            panel_layout_.computeBottomDockReservedHeight(show_main_panel_, ui_hidden_, screen);
        const bool extend_left = panel_layout_.bottomDockExtendsTo(lfs::core::SideDock::Left);
        const bool extend_right = panel_layout_.bottomDockExtendsTo(lfs::core::SideDock::Right);
        const bool ui_layout_changed =
            extend_left != last_ui_layout_extend_left_ ||
            extend_right != last_ui_layout_extend_right_ ||
            std::abs(screen.work_pos.x - last_ui_layout_work_pos_.x) > 0.5f ||
            std::abs(screen.work_pos.y - last_ui_layout_work_pos_.y) > 0.5f ||
            std::abs(screen.work_size.x - last_ui_layout_work_size_.x) > 0.5f ||
            std::abs(screen.work_size.y - last_ui_layout_work_size_.y) > 0.5f ||
            std::abs(panel_layout_.getRightPanelWidth() - last_ui_layout_right_panel_w_) > 0.5f ||
            std::abs(panel_layout_.getScenePanelRatio() - last_ui_layout_scene_ratio_) > 0.0001f ||
            std::abs(panel_layout_.getPythonConsoleWidth() - last_ui_layout_python_console_w_) > 0.5f ||
            std::abs(bottom_dock_reserved_height - last_ui_layout_bottom_dock_h_) > 0.5f ||
            std::abs(panel_layout_.getLeftDockWidth() - last_ui_layout_left_dock_w_) > 0.5f ||
            panel_layout_.isLeftDockCollapsed() != last_ui_layout_left_collapsed_ ||
            rightDockRendered() != last_ui_layout_right_rendered_ ||
            show_main_panel_ != last_ui_layout_show_main_panel_ ||
            panel_layout_.isShowSequencer() != last_ui_layout_show_sequencer_ ||
            ui_hidden_ != last_ui_layout_ui_hidden_ ||
            python_console_visible != last_ui_layout_python_console_visible_ ||
            panel_layout_.isBottomDockVisible() != last_ui_layout_bottom_dock_visible_ ||
            left_dock_rendered != last_ui_layout_left_dock_rendered_ ||
            panel_layout_.getActiveTab() != last_ui_layout_active_tab_ ||
            panel_layout_.getBottomDockActiveTab() != last_ui_layout_bottom_dock_active_tab_ ||
            reg.visibility_revision() != last_ui_layout_panel_visibility_revision_;

        const bool layout_resize_active =
            panel_layout_.isResizeInteractionActive();
        if (ui_layout_changed && layout_resize_active) {
            ui_layout_changed_during_resize_ = true;
        } else if (!layout_resize_active &&
                   ui_layout_changed_during_resize_) {
            if (viewer_) {
                viewer_->projectMarkSessionChapterCommitted("GUIL");
            }
            ui_layout_changed_during_resize_ = false;
        }

        if (ui_layout_changed) {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.layout_state_update", 0.25);
            if (last_ui_layout_right_rendered_ && !rightDockRendered()) {
                rml_right_panel_.suspendInput();
                reg.suspend_input(PanelSpace::SceneHeader);
                reg.suspend_input(PanelSpace::MainPanelTab);
            }
            if (last_ui_layout_left_dock_rendered_ && !left_dock_rendered)
                reg.suspend_input(PanelSpace::LeftDock);
            ui_layout_settle_frames_ = kUiLayoutSettleFrames;
            if (ui_visibility_resize_active_ &&
                ui_hidden_ != last_ui_layout_ui_hidden_) {
                // The next frame may render against the new viewport extent while
                // the broader Vulkan transition guard remains active.
                ui_visibility_layout_committed_ = true;
            }
            last_ui_layout_work_pos_ = screen.work_pos;
            last_ui_layout_work_size_ = screen.work_size;
            last_ui_layout_right_panel_w_ = panel_layout_.getRightPanelWidth();
            last_ui_layout_scene_ratio_ = panel_layout_.getScenePanelRatio();
            last_ui_layout_python_console_w_ = panel_layout_.getPythonConsoleWidth();
            last_ui_layout_bottom_dock_h_ = bottom_dock_reserved_height;
            last_ui_layout_extend_left_ = extend_left;
            last_ui_layout_extend_right_ = extend_right;
            last_ui_layout_left_dock_w_ = panel_layout_.getLeftDockWidth();
            last_ui_layout_left_collapsed_ = panel_layout_.isLeftDockCollapsed();
            last_ui_layout_right_rendered_ = rightDockRendered();
            last_ui_layout_show_main_panel_ = show_main_panel_;
            last_ui_layout_show_sequencer_ = panel_layout_.isShowSequencer();
            last_ui_layout_ui_hidden_ = ui_hidden_;
            last_ui_layout_python_console_visible_ = python_console_visible;
            last_ui_layout_bottom_dock_visible_ = panel_layout_.isBottomDockVisible();
            last_ui_layout_left_dock_rendered_ = left_dock_rendered;
            last_ui_layout_active_tab_ = panel_layout_.getActiveTab();
            last_ui_layout_bottom_dock_active_tab_ = panel_layout_.getBottomDockActiveTab();
            last_ui_layout_panel_visibility_revision_ = reg.visibility_revision();
        }

        // Resolve bottom dock visibility and resize before laying out either side.
        const bool right_resize_active = rml_right_panel_.isResizeInteractionActive();
        const bool side_resize_active = right_resize_active ||
                                        (panel_layout_.isResizeInteractionActive() && !panel_layout_.isBottomDockResizing());
        PanelInputState masked_bottom_input;
        if (side_resize_active)
            masked_bottom_input = maskPointerInputForUnderlay(panel_input);
        const auto& bottom_input = side_resize_active ? masked_bottom_input : panel_input;
        const float bottom_dock_h = bottom_dock_reserved_height;
        const auto bottom_dock_layout = panel_layout_.computeBottomDockHorizontalLayout(
            show_main_panel_, ui_hidden_, screen);
        const float bottom_dock_x = bottom_dock_layout.x;
        const float bottom_dock_w = bottom_dock_layout.width;
        const float bottom_dock_y =
            screen.work_pos.y + screen.work_size.y - bottom_dock_h;
        const float bottom_dock_grip_h = PanelLayoutManager::DOCK_GRIP_H * current_ui_scale_;
        const bool pointer_over_bottom_dock =
            panel_layout_.isBottomDockVisible() &&
            pointInRect(bottom_input.mouse_x, bottom_input.mouse_y,
                        glm::vec2{bottom_dock_x, bottom_dock_y},
                        glm::vec2{bottom_dock_w, bottom_dock_h});
        const bool pointer_over_bottom_dock_edge =
            panel_layout_.isBottomDockExpanded() &&
            bottom_dock_layout.containsResizePointer(bottom_input.mouse_x, bottom_input.mouse_y,
                                                     bottom_dock_y, current_ui_scale_);
        const bool pointer_targets_bottom_dock =
            pointer_over_bottom_dock || pointer_over_bottom_dock_edge;
        if (pointer_targets_bottom_dock &&
            (hasMouseButtonClicked(sdl_input) || hasMouseButtonDown(sdl_input))) {
            bottom_dock_pointer_live_capture_ = true;
        }
        const bool panel_layout_resize_active = panel_layout_.isResizingPanel();
        const bool bottom_dock_pointer_activity =
            hasPointerActivity(sdl_input) &&
            (pointer_targets_bottom_dock || bottom_dock_pointer_live_capture_ ||
             panel_layout_resize_active);
        const bool bottom_dock_input_activity =
            bottom_dock_pointer_activity ||
            hasKeyboardActivity(sdl_input);
        const auto make_bottom_dock_chrome = [&](const float height) {
            // Snap input and drawing together, anchored at the panel's content edge.
            const float top = screen.work_pos.y + screen.work_size.y - height;
            const float tab_h = PanelLayoutManager::TAB_BAR_H * current_ui_scale_;
            const float content_y = std::round(top + bottom_dock_grip_h + tab_h + current_ui_scale_);
            const float grip_h = std::round(bottom_dock_grip_h);
            const float bar_h = std::round(tab_h);
            const float separator_h = std::round(current_ui_scale_);
            return BottomDockLayout{
                .pos = {std::round(bottom_dock_x), content_y - grip_h - bar_h - separator_h},
                .size = {bottom_dock_w, height},
                .grip_h = grip_h,
                .tab_bar_h = bar_h,
                .separator_h = separator_h,
            };
        };
        const auto bottom_dock_active_before_input = panel_layout_.getBottomDockActiveTab();
        rml_bottom_dock_.setVisible(panel_layout_.isBottomDockExpanded());
        if (panel_layout_.isBottomDockExpanded()) {
            const auto bottom_dock_rml_layout = make_bottom_dock_chrome(bottom_dock_h);
            if (reg.isPositionOverFloatingPanel(bottom_input.mouse_x, bottom_input.mouse_y,
                                                {}, /*include_fill_viewport=*/false))
                rml_bottom_dock_.processInput(bottom_dock_rml_layout, maskInputForBlockedUi(bottom_input));
            else
                rml_bottom_dock_.processInput(bottom_dock_rml_layout, bottom_input);
            if (rml_bottom_dock_.wantsInput())
                guiFocusState().want_capture_mouse = true;
            if (rml_bottom_dock_.wantsKeyboard())
                guiFocusState().want_capture_keyboard = true;
        }
        const bool bottom_dock_active_tab_changed =
            bottom_dock_active_before_input != panel_layout_.getBottomDockActiveTab();
        const bool bottom_dock_requires_live_layout =
            ui_layout_changed || panel_layout_resize_active || bottom_dock_animating ||
            bottom_dock_registry_needs_animation || sequencer_ui_.needsAnimationFrame() ||
            bottom_dock_input_activity || rml_bottom_dock_.needsAnimationFrame() ||
            bottom_dock_active_tab_changed;
        if (block_underlay_input || !bottom_dock_requires_live_layout) {
            panel_layout_.renderBottomDockCached(draw_ctx, show_main_panel_, ui_hidden_,
                                                 bottom_input, screen);
        } else {
            panel_layout_.renderBottomDock(draw_ctx, show_main_panel_, ui_hidden_,
                                           bottom_input, screen);
        }
        rml_bottom_dock_.setVisible(panel_layout_.isBottomDockExpanded());
        std::vector<TabSnapshot> bottom_dock_tab_snaps;
        const auto& bottom_dock_tabs = panel_layout_.bottomDockTabs();
        bottom_dock_tab_snaps.reserve(bottom_dock_tabs.size());
        for (const auto& tab : bottom_dock_tabs) {
            bottom_dock_tab_snaps.push_back({
                .id = tab.id,
                .label = tab.label,
                .dom_id = makeRmlTabDomId(tab.id),
                .closeable = true,
            });
        }
        if (panel_layout_.isBottomDockExpanded()) {
            // Resize input can change the height this frame; draw at the new edge.
            auto bottom_dock_rml_layout = make_bottom_dock_chrome(
                panel_layout_.computeBottomDockReservedHeight(show_main_panel_, ui_hidden_, screen));
            bottom_dock_rml_layout.grip_hovered = panel_layout_.isBottomDockHoveringEdge();
            bottom_dock_rml_layout.grip_active = panel_layout_.isBottomDockResizing();
            rml_bottom_dock_.render(bottom_dock_rml_layout, bottom_dock_tab_snaps,
                                    panel_layout_.getBottomDockActiveTab(),
                                    bottom_input.screen_x, bottom_input.screen_y,
                                    bottom_input.screen_w, bottom_input.screen_h);
        }
        if (!hasMouseButtonDown(sdl_input))
            bottom_dock_pointer_live_capture_ = false;

        const bool bottom_owns_resize =
            panel_layout_.isBottomDockResizing() ||
            (panel_layout_.isBottomDockHoveringEdge() &&
             !left_dock_pointer_live_capture_ && !right_panel_pointer_live_capture_);
        PanelInputState masked_side_input;
        if (bottom_owns_resize)
            masked_side_input = maskPointerInputForUnderlay(panel_input);
        const auto& side_input = bottom_owns_resize ? masked_side_input : panel_input;
        bool right_panel_requires_live_layout = false;
        bool right_panel_active_tab_changed = false;
        bool right_panel_was_dirty = false;
        bool right_panel_needs_animation = false;
        bool right_panel_layout_resize_active = false;
        bool right_panel_pointer_activity = false;
        bool right_panel_pointer_targets_panel = false;
        bool right_panel_pointer_capture_active = false;
        bool right_panel_wants_input = false;
        bool right_panel_keyboard_activity = false;
        bool right_panel_scene_header_live = false;
        bool right_panel_active_tab_live = false;
        bool right_panel_pointer_over_scene_header = false;
        bool right_panel_pointer_over_active_tab = false;
        if (rightDockRendered()) {
            LOG_TIMER_THRESHOLD("gui_render.panel_setup.rml_right_panel", 0.25);
            const float rpw = panel_layout_.getRightPanelWidth();
            const float ph = panel_layout_.computeSideDockHeight(lfs::core::SideDock::Right, show_main_panel_, ui_hidden_, screen);
            const float splitter_h = PanelLayoutManager::SPLITTER_H * current_ui_scale_;
            const float tab_bar_w = PanelLayoutManager::RIGHT_TAB_BAR_W * current_ui_scale_;
            const float avail_h = ph - 16.0f;
            const float scene_h = panel_layout_.scenePanelHeight(avail_h, current_ui_scale_);

            RightPanelLayout rp_layout;
            rp_layout.pos = glm::vec2(screen.work_pos.x + screen.work_size.x - rpw, screen.work_pos.y);
            rp_layout.size = glm::vec2(rpw, ph);
            rp_layout.scene_h = scene_h + 8.0f;
            rp_layout.splitter_h = splitter_h;
            right_panel_was_dirty = rml_right_panel_.needsAnimationFrame();
            const float right_panel_edge_grab_w =
                PanelLayoutManager::RIGHT_PANEL_RESIZE_EDGE_HALF_WIDTH * current_ui_scale_;
            const bool pointer_over_right_panel =
                pointInRect(side_input.mouse_x, side_input.mouse_y,
                            rp_layout.pos, rp_layout.size);
            const bool pointer_over_right_panel_edge =
                side_input.mouse_x >= rp_layout.pos.x - right_panel_edge_grab_w &&
                side_input.mouse_x < rp_layout.pos.x + right_panel_edge_grab_w &&
                side_input.mouse_y >= rp_layout.pos.y &&
                side_input.mouse_y < rp_layout.pos.y + rp_layout.size.y;
            const bool float_blocks_rp = has_floating_panels &&
                                         reg.isPositionOverFloatingPanel(side_input.mouse_x, side_input.mouse_y,
                                                                         {}, /*include_fill_viewport=*/false);
            // Keep a viewport drag captured by the viewport when it crosses
            // the resize edge, rather than starting panel hover or resize UI.
            const bool viewport_pointer_captured =
                hasMouseButtonDown(sdl_input) && window_manager &&
                window_manager->inputRouter().state().pointer_capture == input::InputTarget::Viewport &&
                !(side_input.mouse_clicked[0] && pointer_over_right_panel_edge);
            right_panel_resize_edge_was_hovered_ = !float_blocks_rp && !viewport_pointer_captured &&
                                                   pointer_over_right_panel_edge;
            constexpr float RIGHT_PANEL_PAD = 8.0f;
            const float content_x = rp_layout.pos.x + RIGHT_PANEL_PAD;
            const float content_top = screen.work_pos.y + RIGHT_PANEL_PAD;
            const float content_w = rpw - 2.0f * RIGHT_PANEL_PAD;
            const float tab_content_y = content_top + scene_h + splitter_h +
                                        PanelLayoutManager::RIGHT_PANEL_SECTION_GAP * current_ui_scale_;
            const float tab_content_h = std::max(0.0f, content_top + avail_h - tab_content_y);
            right_panel_pointer_over_scene_header =
                !pointer_over_right_panel_edge &&
                pointInRect(side_input.mouse_x, side_input.mouse_y,
                            glm::vec2{content_x, content_top},
                            glm::vec2{content_w, scene_h});
            right_panel_pointer_over_active_tab =
                !pointer_over_right_panel_edge &&
                pointInRect(side_input.mouse_x, side_input.mouse_y,
                            glm::vec2{content_x + tab_bar_w, tab_content_y},
                            glm::vec2{std::max(0.0f, content_w - tab_bar_w), tab_content_h});

            if ((float_blocks_rp || viewport_pointer_captured) &&
                !right_resize_active) {
                rml_right_panel_.processInput(rp_layout, maskPointerInputForUnderlay(side_input));
            } else {
                rml_right_panel_.processInput(rp_layout, side_input);
            }

            // Close after click dispatch because closing can unmount the active panel.
            if (const auto id = std::exchange(closed_plugin_tab_, {}); !id.empty()) {
                if (viewer_)
                    viewer_->projectMarkSessionChapterCommitted("GUIL");
                if (panel_layout_.getActiveTab() == id)
                    panel_layout_.setActiveTab({});
                if (focus_panel_name_ == id)
                    focus_panel_name_.clear();
                const auto tab = reg.get_panel(id);
                if (tab && tab->companions.hide_on_close) {
                    if (!tab->companions.preview.empty())
                        reg.set_panel_enabled(tab->companions.preview, false);
                    if (!tab->companions.dock.empty()) {
                        reg.set_panel_enabled(tab->companions.dock, false);
                        if (panel_layout_.getBottomDockActiveTab() == tab->companions.dock) {
                            panel_layout_.setBottomDockActiveTab({});
                            for (const auto& candidate : reg.get_panels_for_space(PanelSpace::MainPanelTab)) {
                                if (candidate.id == id)
                                    continue;
                                const auto fallback = reg.get_panel(candidate.id);
                                if (fallback && !fallback->companions.dock.empty() &&
                                    reg.is_panel_enabled(fallback->companions.dock)) {
                                    panel_layout_.setBottomDockActiveTab(fallback->companions.dock);
                                    break;
                                }
                            }
                        }
                    }
                    reg.set_panel_enabled(id, false);
                } else {
                    const auto unload = python::bridge().unload_panel_plugin;
                    if (!unload || !unload(id.c_str()))
                        LOG_WARN("Closing sidebar tab '{}' did not unload its plugin", id);
                }
            }

            if (rml_right_panel_.wantsInput() && !float_blocks_rp && !viewport_pointer_captured && !bottom_owns_resize)
                guiFocusState().want_capture_mouse = true;
            if (rml_right_panel_.wantsKeyboard())
                guiFocusState().want_capture_keyboard = true;

            const auto main_tabs = reg.get_panels_for_space(PanelSpace::MainPanelTab);
            right_panel_active_tab_changed = panel_layout_.syncActiveTab(main_tabs, focus_panel_name_);
            if (right_panel_active_tab_changed) {
                const auto active_tab = panel_layout_.getActiveTab();
                if (const auto tab = reg.get_panel(active_tab); tab && !tab->companions.dock.empty())
                    rml_right_panel_.on_tab_changed(active_tab);
            }
            std::vector<TabSnapshot> tab_snaps;
            tab_snaps.reserve(main_tabs.size());
            for (size_t i = 0; i < main_tabs.size(); ++i) {
                const auto& t = main_tabs[i];
                tab_snaps.push_back({
                    .id = t.id,
                    .label = t.label,
                    .dom_id = makeRmlTabDomId(t.id),
                    .closeable = t.tab_closeable,
                });
            }

            const bool pointer_targets_right_panel =
                !float_blocks_rp && !viewport_pointer_captured &&
                (pointer_over_right_panel || pointer_over_right_panel_edge);
            right_panel_pointer_targets_panel = pointer_targets_right_panel;
            if (pointer_targets_right_panel &&
                (hasMouseButtonClicked(sdl_input) || hasMouseButtonDown(sdl_input))) {
                right_panel_pointer_live_capture_ = true;
                if (pointer_over_right_panel_edge ||
                    rml_right_panel_.getCursorRequest() != CursorRequest::None) {
                    right_panel_pointer_capture_region_ = RightPanelPointerRegion::Resize;
                } else if (right_panel_pointer_over_scene_header) {
                    right_panel_pointer_capture_region_ = RightPanelPointerRegion::SceneHeader;
                } else if (right_panel_pointer_over_active_tab) {
                    right_panel_pointer_capture_region_ = RightPanelPointerRegion::ActiveTab;
                } else {
                    right_panel_pointer_capture_region_ = RightPanelPointerRegion::Chrome;
                }
            }
            right_panel_pointer_capture_active = right_panel_pointer_live_capture_;
            right_panel_wants_input = rml_right_panel_.wantsInput();
            right_panel_pointer_activity =
                hasPointerActivity(sdl_input) &&
                (pointer_targets_right_panel || right_panel_wants_input ||
                 right_panel_pointer_live_capture_);
            right_panel_keyboard_activity = hasKeyboardActivity(sdl_input);
            right_panel_needs_animation = rml_right_panel_.needsAnimationFrame();
            right_panel_layout_resize_active = panel_layout_.isResizingPanel();

            const bool force_full_panel_live =
                ui_layout_changed || right_panel_active_tab_changed ||
                right_panel_layout_resize_active ||
                right_panel_pointer_capture_region_ == RightPanelPointerRegion::Resize;
            right_panel_scene_header_live =
                force_full_panel_live || panel_animation_demand.scene_header;
            right_panel_active_tab_live =
                force_full_panel_live || panel_animation_demand.main_panel_tab;

            if (right_panel_pointer_activity) {
                right_panel_scene_header_live =
                    right_panel_scene_header_live || right_panel_pointer_over_scene_header ||
                    right_panel_pointer_capture_region_ == RightPanelPointerRegion::SceneHeader;
                right_panel_active_tab_live =
                    right_panel_active_tab_live || right_panel_pointer_over_active_tab ||
                    right_panel_pointer_capture_region_ == RightPanelPointerRegion::ActiveTab;
            }

            if (right_panel_keyboard_activity) {
                right_panel_scene_header_live = true;
                right_panel_active_tab_live = true;
            }

            right_panel_requires_live_layout =
                right_panel_scene_header_live || right_panel_active_tab_live;

            rml_right_panel_.render(rp_layout, tab_snaps, panel_layout_.getActiveTab(),
                                    side_input.screen_x, side_input.screen_y,
                                    side_input.screen_w, side_input.screen_h);
        } else {
            right_panel_pointer_live_capture_ = false;
            right_panel_pointer_capture_region_ = RightPanelPointerRegion::None;
            right_panel_resize_edge_was_hovered_ = false;
        }
        if (!hasMouseButtonDown(sdl_input)) {
            right_panel_pointer_live_capture_ = false;
            right_panel_pointer_capture_region_ = RightPanelPointerRegion::None;
        }
        if (block_underlay_input || !right_panel_requires_live_layout) {
            panel_layout_.renderRightPanelCached(ctx, draw_ctx, show_main_panel_, ui_hidden_,
                                                 window_states_, focus_panel_name_, side_input, screen);
        } else {
            panel_layout_.renderRightPanel(ctx, draw_ctx, show_main_panel_, ui_hidden_,
                                           window_states_, focus_panel_name_, side_input, screen,
                                           {
                                               .scene_header_live = right_panel_scene_header_live,
                                               .active_tab_live = right_panel_active_tab_live,
                                           });
        }

        syncUndoWorkspace();

        // ── Left Dock ─────────────────────────────────────────────
        auto left_dock_layout = panel_layout_.computeLeftDockLayout(show_main_panel_, ui_hidden_, screen);
        const float left_dock_h = panel_layout_.computeSideDockHeight(lfs::core::SideDock::Left, show_main_panel_, ui_hidden_, screen);
        const bool pointer_over_left_dock =
            left_dock_layout.panel_width > 0.0f &&
            pointInRect(side_input.mouse_x, side_input.mouse_y,
                        glm::vec2{left_dock_layout.panel_x, screen.work_pos.y},
                        glm::vec2{left_dock_layout.panel_width, left_dock_h});
        const bool pointer_over_left_dock_edge =
            left_dock_layout.panel_width > 0.0f &&
            side_input.mouse_x >= left_dock_layout.edge_min_x &&
            side_input.mouse_x < left_dock_layout.edge_max_x &&
            side_input.mouse_y >= screen.work_pos.y &&
            side_input.mouse_y < screen.work_pos.y + left_dock_h;
        const bool pointer_targets_left_dock =
            pointer_over_left_dock || pointer_over_left_dock_edge;
        if (pointer_targets_left_dock &&
            (hasMouseButtonClicked(sdl_input) || hasMouseButtonDown(sdl_input))) {
            left_dock_pointer_live_capture_ = true;
        }
        const bool left_dock_pointer_activity =
            hasPointerActivity(sdl_input) &&
            (pointer_targets_left_dock || left_dock_pointer_live_capture_ ||
             panel_layout_resize_active);
        const bool left_dock_input_activity =
            left_dock_pointer_activity ||
            hasKeyboardActivity(sdl_input);
        const bool left_dock_requires_live_layout =
            ui_layout_changed || panel_layout_resize_active ||
            panel_animation_demand.left_dock ||
            left_dock_input_activity;
        if (block_underlay_input || !left_dock_requires_live_layout) {
            panel_layout_.renderLeftDockCached(draw_ctx, show_main_panel_, ui_hidden_,
                                               side_input, screen);
        } else {
            panel_layout_.renderLeftDock(draw_ctx, show_main_panel_, ui_hidden_,
                                         side_input, screen);
        }
        if (!hasMouseButtonDown(sdl_input))
            left_dock_pointer_live_capture_ = false;

        if (left_dock_requires_live_layout) {
            left_dock_layout = panel_layout_.computeLeftDockLayout(show_main_panel_, ui_hidden_, screen);
        }

        const bool dock_resize_interaction_active = layout_resize_active;
        if (dock_resize_interaction_active != dock_resize_interaction_active_) {
            viewer_->getRenderingManager()->setViewportResizeActive(dock_resize_interaction_active);
            dock_resize_interaction_active_ = dock_resize_interaction_active;
        }

        if (has_side_panel_plugins || has_floating_panels || has_status_bar_panels ||
            right_panel_requires_live_layout || bottom_dock_requires_live_layout ||
            left_dock_requires_live_layout ||
            ui_layout_changed || panel_registry_needs_animation || block_underlay_input) {
            LOG_PERF("gui_render.router side_panel_plugins={} floating_panels={} status_bar_panels={} viewport_overlay_panels={} editor_update={} right_live={} right_scene_live={} right_tab_live={} bottom_live={} layout_changed={} panel_registry_anim={} right_registry_anim={} bottom_registry_anim={} viewport_registry_anim={} block_underlay={}",
                     has_side_panel_plugins,
                     has_floating_panels,
                     has_status_bar_panels,
                     has_viewport_overlay_panels,
                     update_editor_context,
                     right_panel_requires_live_layout,
                     right_panel_scene_header_live,
                     right_panel_active_tab_live,
                     bottom_dock_requires_live_layout,
                     ui_layout_changed,
                     panel_registry_needs_animation,
                     right_panel_registry_needs_animation,
                     bottom_dock_registry_needs_animation,
                     panel_animation_demand.viewport_overlay,
                     block_underlay_input);
            if (right_panel_requires_live_layout) {
                LOG_PERF("gui_render.router.right_panel_reasons layout={} tab={} dirty={} animation={} registry_anim={} resize={} pointer={} pointer_target={} pointer_scene={} pointer_tab={} pointer_capture={} capture_region={} wants_input={} keyboard={} scene_live={} active_tab_live={}",
                         ui_layout_changed,
                         right_panel_active_tab_changed,
                         right_panel_was_dirty,
                         right_panel_needs_animation,
                         right_panel_registry_needs_animation,
                         right_panel_layout_resize_active,
                         right_panel_pointer_activity,
                         right_panel_pointer_targets_panel,
                         right_panel_pointer_over_scene_header,
                         right_panel_pointer_over_active_tab,
                         right_panel_pointer_capture_active,
                         static_cast<int>(right_panel_pointer_capture_region_),
                         right_panel_wants_input,
                         right_panel_keyboard_activity,
                         right_panel_scene_header_live,
                         right_panel_active_tab_live);
            }
        }

        applyFrameInputCapture(&rml_right_panel_, &rml_bottom_dock_);

        auto apply_cursor = [](CursorRequest req) {
            switch (req) {
            case CursorRequest::ResizeEW: {
                static SDL_Cursor* const cursor = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_EW_RESIZE);
                if (cursor)
                    setCursorIfChanged(cursor);
                break;
            }
            case CursorRequest::ResizeNS: {
                static SDL_Cursor* const cursor = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_NS_RESIZE);
                if (cursor)
                    setCursorIfChanged(cursor);
                break;
            }
            default: break;
            }
        };
        viewport_layout_ = panel_layout_.computeViewportLayout(
            show_main_panel_, ui_hidden_, window_states_["python_console"], screen);
        python::set_viewport_bounds(viewport_layout_.pos.x, viewport_layout_.pos.y,
                                    viewport_layout_.size.x, viewport_layout_.size.y);

        // The render-mode toolbar anchors to the right panel's edge, so the docked
        // editor console must not drag it left when it shrinks the viewport.
        const ViewportLayout toolbar_layout = panel_layout_.computeViewportLayout(
            show_main_panel_, ui_hidden_, false, screen);
        menu_toolbar_right_edge_ = toolbar_layout.pos.x + toolbar_layout.size.x;

        {
            LOG_TIMER_THRESHOLD("gui_render.gizmo_update", 0.25);
            gizmo_manager_.updateToolState(ctx, ui_hidden_);
            gizmo_manager_.updateCropFlash();
        }

        const float viewport_content_offset = viewport_layout_.pos.x - screen.work_pos.x;
        float primary_toolbar_x = viewport_content_offset;
        float primary_toolbar_width = viewport_layout_.size.x;
        bool show_secondary_toolbar = false;
        float secondary_toolbar_x = 0.0f;
        float secondary_toolbar_width = 0.0f;
        if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr;
            rendering && rendering->isIndependentSplitViewActive() && !editor_ctx.isEmpty()) {
            if (const auto primary_panel = rendering->resolveViewerPanel(
                    viewer_->getViewport(),
                    viewport_layout_.pos, viewport_layout_.size, std::nullopt, SplitViewPanelId::Left)) {
                primary_toolbar_x = primary_panel->x - screen.work_pos.x;
                primary_toolbar_width = primary_panel->width;
            }
            if (const auto secondary_panel = rendering->resolveViewerPanel(
                    viewer_->getViewport(),
                    viewport_layout_.pos, viewport_layout_.size, std::nullopt, SplitViewPanelId::Right)) {
                show_secondary_toolbar = secondary_panel->valid();
                secondary_toolbar_x = secondary_panel->x - screen.work_pos.x;
                secondary_toolbar_width = secondary_panel->width;
            }
        }

        rml_viewport_overlay_.setToolbarPanels(primary_toolbar_x,
                                               primary_toolbar_width,
                                               left_dock_layout.toolbar_x - left_dock_layout.panel_x - left_dock_layout.panel_width,
                                               show_secondary_toolbar,
                                               secondary_toolbar_x,
                                               secondary_toolbar_width);
        const glm::vec2 overlay_pos = {screen.work_pos.x, viewport_layout_.pos.y};
        const glm::vec2 overlay_size = {viewport_layout_.size.x + viewport_content_offset, viewport_layout_.size.y};
        rml_viewport_overlay_.setViewportBounds(
            overlay_pos, overlay_size,
            {panel_input.screen_x, panel_input.screen_y});
        rml_viewport_overlay_.setViewportContentOffset(viewport_content_offset);
        // Reopen controls remain available while a dock is collapsed.
        const bool dock_controls_available = show_main_panel_ && !ui_hidden_;
        rml_viewport_overlay_.setSideDocks(
            dock_controls_available && reg.has_panels(PanelSpace::LeftDock),
            panel_layout_.isLeftDockCollapsed(), dock_controls_available,
            panel_layout_.isRightDockCollapsed(),
            dock_controls_available && panel_layout_.isBottomDockVisible(),
            panel_layout_.isBottomDockCollapsed());
        const bool bottom_dock_expanded = panel_layout_.isBottomDockExpanded();
        rml_viewport_overlay_.setDockCorners(bottom_dock_expanded && left_dock_rendered, extend_left,
                                             bottom_dock_expanded && rightDockRendered(), extend_right);
        RmlViewportOverlay::SplitDividerOverlayState split_divider_state;
        if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr;
            rendering && rendering->isSplitViewActive()) {
            const auto* alignment = op::modelAlignmentSession();
            const bool model_alignment = alignment != nullptr;
            const bool comparison_divider = !rendering->isIndependentSplitViewActive();
            if (comparison_divider || model_alignment) {
                const auto divider_x = rendering->getSplitDividerScreenX(viewport_layout_.pos, viewport_layout_.size);
                const auto content_bounds = rendering->getContentBounds(glm::ivec2(
                    std::max(static_cast<int>(viewport_layout_.size.x), 0),
                    std::max(static_cast<int>(viewport_layout_.size.y), 0)));
                if (divider_x && content_bounds.width > 0.0f && content_bounds.height > 0.0f) {
                    const auto& t = theme();
                    constexpr float kSplitDividerMinWidthPx = 10.0f;
                    const float divider_width =
                        std::max(kSplitDividerMinWidthPx * current_ui_scale_,
                                 std::round(t.viewport.border_size * current_ui_scale_ * 4.0f));
                    split_divider_state.visible = true;
                    split_divider_state.x = std::round((*divider_x - screen.work_pos.x) - divider_width * 0.5f);
                    // The split follows the image horizontally, but its handle spans the viewport.
                    split_divider_state.width = divider_width;
                    split_divider_state.height = viewport_layout_.size.y;
                    auto info = rendering->getSplitViewInfo();
                    if (alignment) {
                        const auto& scene = viewer_->getSceneManager()->getScene();
                        const auto* reference = scene.getNodeByUuid(alignment->nodes[0]);
                        const auto* mobile = scene.getNodeByUuid(alignment->nodes[1]);
                        info.left_name = alignment->compositePanel() == SplitViewPanelId::Left ? LOC("align.composite_name")
                                                                                               : LOCF("align.reference_name", reference ? reference->name : "");
                        info.right_name = alignment->compositePanel() == SplitViewPanelId::Right ? LOC("align.composite_name")
                                                                                                 : LOCF("align.mobile_name", mobile ? mobile->name : "");
                    }
                    if (alignment ||
                        splitViewUsesNodeComparison(rendering->getSettings().split_view_mode)) {
                        const float inset = 10.0f * current_ui_scale_;
                        split_divider_state.left_name = info.left_name;
                        split_divider_state.right_name = info.right_name;
                        split_divider_state.left_name_right = *divider_x - screen.work_pos.x - inset;
                        split_divider_state.right_name_right = viewport_content_offset + content_bounds.x + content_bounds.width - inset;
                        split_divider_state.name_bottom = content_bounds.y + content_bounds.height - inset;
                        const float left_width = *divider_x - viewport_layout_.pos.x - content_bounds.x;
                        const float right_width = content_bounds.width - left_width;
                        split_divider_state.name_max_width = std::max(0.0f, std::min(left_width, right_width) - 2.0f * inset);
                    }
                }
            }
        }
        rml_viewport_overlay_.setSplitDividerOverlay(split_divider_state);
        rml_viewport_overlay_.setSourceTransport(
            sequencer_ui_, ui_hidden_ ? std::nullopt : sequencer_ui_.selectedPlySourceTransport());
        RmlViewportOverlay::LodStatsOverlayState lod_stats_state;
        if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr) {
            lod_stats_state = makeLodStatsOverlayState(rendering->getLodStats());
        }
        rml_viewport_overlay_.setLodStatsOverlay(std::move(lod_stats_state));
        AppStore::GTMetricsOverlayConfig gt_metrics_config;
        if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr) {
            const auto settings = rendering->getSettings();
            if (rendering->isGTComparisonActive() &&
                settings.camera_metrics_mode != RenderSettings::CameraMetricsMode::Off) {
                gt_metrics_config.visible = true;
                gt_metrics_config.show_ssim =
                    settings.camera_metrics_mode == RenderSettings::CameraMetricsMode::PSNRSSIM;
                const auto* const trainer_manager = viewer_ ? viewer_->getTrainerManager() : nullptr;
                const auto* const trainer = trainer_manager ? trainer_manager->getTrainer() : nullptr;
                if (!trainer || !trainer->isInitialized()) {
                    gt_metrics_config.metrics_status =
                        AppStore::CameraMetricsStatus::NeedsInitializedTrainingSession;
                }

                const auto content_bounds = rendering->getContentBounds(glm::ivec2(
                    std::max(static_cast<int>(viewport_layout_.size.x), 0),
                    std::max(static_cast<int>(viewport_layout_.size.y), 0)));
                gt_metrics_config.x =
                    content_bounds.x + content_bounds.width * settings.split_position + 18.0f;
                gt_metrics_config.y = content_bounds.y + 18.0f;
                gt_metrics_config.current_camera_id = rendering->getCurrentCameraId();
            }
        }
        if (!published_gt_metrics_overlay_config_ ||
            !(*published_gt_metrics_overlay_config_ == gt_metrics_config)) {
            app_store().gt_metrics_overlay_config.set(gt_metrics_config);
            published_gt_metrics_overlay_config_ = gt_metrics_config;
        }
        const auto update_vram_hud_overlay = [&]() {
            if (!isVramHudOverlayVisible() || viewer_->isPreparingStartupGpu()) {
                perf_sampler_.stop();
                if (perf_hud_visible_published_) {
                    app_store().perf_hud.set(AppStore::PerfHud{});
                    perf_hud_visible_published_ = false;
                }
                rml_viewport_overlay_.setVramHudOverlay({});
                return;
            }

            const auto* rendering = viewer_->getRenderingManager();
            const bool idle = rendering && rendering->isFpsIdleFrame();
            if (idle || viewer_->isPreparingTrainingPreview())
                perf_sampler_.stop();
            else
                perf_sampler_.start();
            const auto now = std::chrono::steady_clock::now();
            rml_status_bar_.pollGpuMemoryQuery(now, viewer_);
            if (!vram_hud_sample_policy::shouldPublish(perf_hud_visible_published_,
                                                       last_hud_expanded_ != perf_hud_expanded_,
                                                       now,
                                                       last_hud_sample_))
                return;
            last_hud_sample_ = now;
            last_hud_expanded_ = perf_hud_expanded_;

            {
                RmlViewportOverlay::VramHudOverlayState overlay;
                const auto memory = cachedGpuMemory();
                auto perf_snapshot = std::make_shared<AppStore::PerfHudSnapshot>();
                perf_snapshot->vram_process_bytes = memory.process_used;
                perf_snapshot->vram_used_bytes = memory.total_used;
                perf_snapshot->vram_total_bytes = memory.total;
                if (const auto sample = perf_sampler_.latest()) {
                    perf_snapshot->ram_process_bytes = sample->host.process_rss_bytes;
                    perf_snapshot->ram_used_bytes = sample->host.system_used_bytes;
                    perf_snapshot->ram_total_bytes = sample->host.system_total_bytes;
                    perf_snapshot->gpu_utilization_percent = sample->gpu_utilization_percent;
                    perf_snapshot->gpu_utilization_valid = sample->gpu_utilization_valid && !idle;
                    perf_snapshot->process_cpu_percent = sample->host.process_cpu_percent;
                    if (!idle)
                        perf_snapshot->per_core_cpu_percent = sample->host.per_core_cpu_percent;
                    perf_snapshot->cpu_valid = sample->host.cpu_valid && !idle;
                }
                if (auto* rm = viewer_->getRenderingManager()) {
                    const auto rates = rm->guiFrameRates();
                    perf_snapshot->rate = rates.view;
                    perf_snapshot->ui_fps = rates.ui;
                }

                auto& profiler = lfs::diagnostics::VramProfiler::instance();
                if (profiler.enabled()) {
                    LOG_TIMER("gui_render.vram_hud_sample");
                    // Design trap 4: process memory + VMA must land BEFORE the
                    // single snapshot used for both the strip badge and Ledger tab.
                    if (memory.total != 0) {
                        profiler.updateProcessMemory(memory.process_used,
                                                     memory.total_used,
                                                     memory.total,
                                                     memory.device_name);
                    }
                    if (auto* const wm = viewer_ ? viewer_->getWindowManager() : nullptr) {
                        if (auto* const vk = wm->getVulkanContext()) {
                            const auto rmlui_vma = rmlui_manager_.getVulkanRenderInterface()
                                                       ? rmlui_manager_.getVulkanRenderInterface()->QueryVmaStatistics()
                                                       : RenderInterface_VK::VmaStatistics{};
                            profiler.setVulkanVmaUsed(vk->queryVmaUsedBytes(
                                static_cast<std::size_t>(rmlui_vma.block_bytes),
                                static_cast<std::size_t>(rmlui_vma.allocation_bytes)));
                        }
                    }
                    const auto snapshot = profiler.snapshot();
                    const auto ledger = lfs::diagnostics::buildLiveLedger(snapshot);
                    perf_snapshot->ledger_valid = true;
                    perf_snapshot->ledger_closed =
                        ledger.closure == lfs::diagnostics::LedgerClosureState::Closed;
                    perf_snapshot->ledger_over =
                        ledger.closure == lfs::diagnostics::LedgerClosureState::Over;
                    overlay.visible = true;
                    overlay.snapshot = snapshot;
                }
                // Measurements belong to this frame. Publishing them through the
                // reactive store would request another frame just to measure it.
                overlay.perf_hud = {.visible = true,
                                    .expanded = perf_hud_expanded_,
                                    .snapshot = std::move(perf_snapshot)};
                app_store().perf_hud.set({.visible = true, .expanded = perf_hud_expanded_});
                rml_viewport_overlay_.setVramHudOverlay(std::move(overlay));
                perf_hud_visible_published_ = true;
            }
        };
        if (startup_overlay_.isVisible()) {
            startup_overlay_.setInput(&startup_overlay_input);
            if (startup_overlay_.blocksUnderlayInput()) {
                auto& focus = guiFocusState();
                focus.want_capture_mouse = true;
                focus.want_capture_keyboard = true;
            }
        } else {
            startup_overlay_.setInput(nullptr);
        }
        const auto resolve_project_asset_drag = [this, &sdl_input]() {
            constexpr std::string_view kProjectPayloadType =
                "application/x-lichtfeld-project";
            constexpr std::string_view kGalleryPayloadType =
                "application/x-lichtfeld-gallery-scene";
            constexpr std::string_view kSceneNodePayloadType =
                "application/x-lichtfeld-scene-node";
            const auto payload = rmlui_manager_.dragPayload();
            const auto hit = hitTestPointer(sdl_input.mouse_x, sdl_input.mouse_y);
            const bool in_viewport =
                isPositionInViewport(sdl_input.mouse_x, sdl_input.mouse_y) &&
                !hit.blocks_pointer && !hit.blocks_mouse_button;
            const bool is_project_or_gallery =
                payload && (payload->type == kProjectPayloadType || payload->type == kGalleryPayloadType);
            const bool is_scene_node =
                payload && payload->type == kSceneNodePayloadType;
            const bool can_drop = is_project_or_gallery && in_viewport;

            if (payload && payload->released) {
                const auto released = rmlui_manager_.takeReleasedDragPayload();
                rml_viewport_overlay_.setProjectDragOverlay({});
                if (released && is_scene_node && in_viewport) {
                    if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr) {
                        core::NodeId node_id = core::NULL_NODE;
                        const auto* begin = released->data.data();
                        const auto* end = begin + released->data.size();
                        if (const auto [ptr, ec] = std::from_chars(begin, end, node_id);
                            ec == std::errc{} && ptr == end && node_id != core::NULL_NODE) {
                            const float split_ratio = rendering->isSplitViewActive()
                                                          ? std::clamp(rendering->getSplitPosition(), 0.0f, 1.0f)
                                                          : 0.5f;
                            const float divider_x = viewport_layout_.pos.x + viewport_layout_.size.x * split_ratio;
                            const auto panel = sdl_input.mouse_x < divider_x
                                                   ? SplitViewPanelId::Left
                                                   : SplitViewPanelId::Right;
                            if (rendering->setSplitViewNode(panel, node_id, true) && viewer_) {
                                viewer_->projectMarkSessionChapterCommitted("VIEW");
                            }
                        }
                    }
                    return;
                }
                if (released && can_drop) {
                    if (released->type == kGalleryPayloadType) {
                        const auto panel = PanelRegistry::instance().get_panel_instance("lfs.asset_manager");
                        if (panel)
                            panel->onViewportDrop(released->type, released->data);
                        return;
                    }
                    const auto path = lfs::core::utf8_to_path(released->data);
                    lfs::core::events::cmd::ProjectOpen{
                        .path = path,
                        .keep_asset_manager_open = true}
                        .emit();
                    LOG_INFO("Opening Asset Manager project via viewport drop: {}",
                             lfs::core::path_to_utf8(path.filename()));
                }
                return;
            }

            rml_viewport_overlay_.setProjectDragOverlay({
                .visible = can_drop,
                .gallery_scene = can_drop && payload->type == kGalleryPayloadType,
                .label = can_drop ? payload->label : std::string{},
            });
        };
        resolve_project_asset_drag();
        PanelInputState viewport_overlay_input = panel_input;
        if (has_floating_panels &&
            reg.isPositionOverFloatingPanel(panel_input.mouse_x, panel_input.mouse_y)) {
            viewport_overlay_input = maskInputForBlockedUi(std::move(viewport_overlay_input));
        }
        if (pointer_targets_left_dock)
            viewport_overlay_input = maskInputForBlockedUi(std::move(viewport_overlay_input));
        {
            LOG_TIMER_THRESHOLD("gui_render.rml_viewport_overlay.processInput", 0.25);
            if (!block_underlay_input)
                rml_viewport_overlay_.processInput(viewport_overlay_input,
                                                   [left_dock_layout, top = screen.work_pos.y, left_dock_h](float x, float y) {
                                                       return PanelRegistry::instance().isPositionOverFloatingPanel(x, y) ||
                                                              (left_dock_layout.panel_width > 0.0f && y >= top && y < top + left_dock_h &&
                                                               ((x >= left_dock_layout.panel_x && x < left_dock_layout.panel_x + left_dock_layout.panel_width) ||
                                                                (x >= left_dock_layout.edge_min_x && x < left_dock_layout.edge_max_x)));
                                                   });
        }
        if (rml_viewport_overlay_.wantsInput() && viewport_overlay_input.mouse_clicked[0]) {
            if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr;
                rendering && rendering->isIndependentSplitViewActive()) {
                if (const auto target_panel = rendering->resolveViewerPanel(
                        viewer_->getViewport(),
                        viewport_layout_.pos,
                        viewport_layout_.size,
                        glm::vec2(viewport_overlay_input.mouse_x,
                                  viewport_overlay_input.mouse_y))) {
                    if (auto* const input_controller = viewer_->getInputController()) {
                        input_controller->setFocusedSplitPanel(target_panel->panel);
                    } else {
                        rendering->setFocusedSplitPanel(target_panel->panel);
                    }
                }
            }
        }
        const bool has_python_overlay_hooks =
            !startup_plugin_preload_blocking_python &&
            lfs::python::has_python_hooks("viewport_overlay", "draw");
        const bool has_overlay_popups =
            !startup_plugin_preload_blocking_python && python::has_python_popups();

        lfs::rendering::ScreenOverlayRenderer* overlay_renderer = nullptr;
        if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr) {
            overlay_renderer = rendering->getScreenOverlayRenderer();
        }
        const bool needs_screen_overlay_frame =
            has_viewport_overlay_panels || has_python_overlay_hooks || has_overlay_popups ||
            (floating_panel_cursor_hidden_ && !vulkan_gui_);
        if (overlay_renderer && needs_screen_overlay_frame) {
            LOG_TIMER_THRESHOLD("gui_render.screen_overlay_renderer.beginFrame", 0.25);
            overlay_renderer->beginFrame();
        }

        const auto draw_screen_overlay_content = [&]() {
            if (has_python_overlay_hooks) {
                LOG_TIMER_THRESHOLD("gui_render.viewport_overlay.python_hooks", 0.25);
                lfs::python::invoke_python_hooks("viewport_overlay", "draw", true);
                lfs::python::invoke_python_hooks("viewport_overlay", "draw", false);
            }

            if (has_viewport_overlay_panels) {
                LOG_TIMER_THRESHOLD("gui_render.render_panels.ViewportOverlay", 0.25);
                reg.render_panels({
                                      .target = PanelRenderTarget::for_space(PanelSpace::ViewportOverlay),
                                  },
                                  draw_ctx);
            }

            if (has_overlay_popups) {
                LOG_TIMER("gui_render.python_popups");
                python::draw_python_popups(scene);
            }
        };

        prepareSelectionRingCursor(sdl_input.mouse_x, sdl_input.mouse_y);
        if (overlay_renderer && needs_screen_overlay_frame) {
            const python::ScopedOverlayDrawContext overlay_context(
                {.renderer = overlay_renderer});
            draw_screen_overlay_content();
        } else {
            draw_screen_overlay_content();
        }

        update_vram_hud_overlay();
        {
            LOG_TIMER_THRESHOLD("gui_render.rml_viewport_overlay.render", 0.10);
            rml_viewport_overlay_.renderCached();
        }

        const bool dock_resize_owns_pointer =
            panel_layout_.isResizingPanel() ||
            rml_right_panel_.isResizeInteractionActive() ||
            right_panel_resize_edge_was_hovered_;
        PanelInputState floating_input =
            dock_resize_owns_pointer ? maskPointerInputForUnderlay(panel_input) : panel_input;
        panel_setup_timer.reset();
        if (has_floating_panels) {
            LOG_TIMER_THRESHOLD("gui_render.render_panels.Floating", 0.25);
            reg.render_panels({
                                  .target = PanelRenderTarget::for_space(PanelSpace::Floating),
                                  .input = &floating_input,
                              },
                              draw_ctx);
        }
        updateFloatingPanelCursorVisibility();
        // Floating Rml panels process their release after the viewport overlay,
        // so resolve a second time to consume a drag ending in this frame.
        resolve_project_asset_drag();

        applyFrameInputCapture(&rml_right_panel_, &rml_bottom_dock_);

        if (!ui_hidden_) {
            LOG_TIMER_THRESHOLD("gui_render.status_bar_and_StatusBar", 0.10);
            const float status_bar_height =
                PanelLayoutManager::STATUS_BAR_HEIGHT * lfs::python::get_shared_dpi_scale();
            const float status_bar_x = screen.work_pos.x;
            const float status_bar_y = screen.work_pos.y + screen.work_size.y;
            const float status_bar_w = screen.work_size.x;
            const float status_local_x = panel_input.mouse_x - status_bar_x;
            const float status_local_y = panel_input.mouse_y - status_bar_y;
            const bool inside_status_overlay =
                rml_status_bar_.isOverlayPoint(status_local_x, status_local_y, status_bar_w);
            const bool status_input =
                !block_underlay_input &&
                (((status_local_x >= 0.0f && status_local_x < status_bar_w &&
                   status_local_y >= 0.0f && status_local_y < status_bar_height) ||
                  inside_status_overlay) ||
                 panel_input.mouse_released[0]);
            if (status_input) {
                rml_status_bar_.processInput(panel_input, status_bar_x, status_bar_y,
                                             status_bar_w, status_bar_height);
            } else {
                rml_status_bar_.clearTooltip();
            }
            rml_status_bar_.render(draw_ctx, status_bar_x, status_bar_y,
                                   status_bar_w, status_bar_height,
                                   panel_input.screen_w, panel_input.screen_h);
            if (has_status_bar_panels) {
                auto status_draw_ctx = draw_ctx;
                status_draw_ctx.bounds = PanelDrawBounds{
                    .x = status_bar_x,
                    .y = status_bar_y,
                    .width = status_bar_w,
                    .height = status_bar_height,
                };
                reg.render_panels({
                                      .target = PanelRenderTarget::for_space(PanelSpace::StatusBar),
                                      .input = &panel_input,
                                  },
                                  status_draw_ctx);
            }
        }

        if (!startup_plugin_preload_blocking_python && python::has_python_modals()) {
            LOG_TIMER("gui_render.python_modals");
            python::draw_python_modals(scene);
        }

        if (rml_modal_overlay_->isOpen()) {
            LOG_TIMER_THRESHOLD("gui_render.rml_modal_processInput", 0.25);
            rml_modal_overlay_->processInput(raw_panel_input);
        }
        const bool window_resize_active =
            viewer_ &&
            viewer_->getWindowManager() &&
            viewer_->getWindowManager()->manualResizeEdgeMask() != 0;
        if (!window_resize_active) {
            auto rml_cursor = rmlui_manager_.consumeCursorRequest();
            if (const auto overlay_cursor = rml_viewport_overlay_.cursorRequest();
                !block_underlay_input && overlay_cursor != RmlCursorRequest::None)
                rml_cursor = overlay_cursor;
            const bool floating_resize_applied =
                !floating_panel_cursor_hidden_ && has_floating_panels &&
                reg.apply_floating_resize_cursor();
            if (!floating_resize_applied) {
                const auto right_panel_cursor = rml_right_panel_.getCursorRequest();
                const auto bottom_dock_cursor = rml_bottom_dock_.getCursorRequest();
                const auto layout_cursor = panel_layout_.getCursorRequest();
                if (floating_panel_cursor_hidden_) {
                    last_selection_cursor_ = nullptr;
                } else {
                    applyRmlCursorRequest(rml_cursor);
                    apply_cursor(right_panel_cursor);
                    apply_cursor(bottom_dock_cursor);
                    apply_cursor(layout_cursor);
                    auto* const input_controller = viewer_->getInputController();
                    if (input_controller)
                        input_controller->applySplitterCursorOverride();

                    const bool gizmo_cursor_applied =
                        isBoundsGizmoHovered() || isBoundsGizmoActive() ||
                        isRotationGizmoHovered() || isRotationGizmoActive() ||
                        isScaleGizmoHovered() || isScaleGizmoActive() ||
                        isTranslationGizmoHovered() || isTranslationGizmoActive() ||
                        gizmo_manager_.isPositionInViewportGizmo(sdl_input.mouse_x, sdl_input.mouse_y);
                    const bool higher_priority_cursor_applied =
                        (rml_cursor != RmlCursorRequest::None &&
                         rml_cursor != RmlCursorRequest::Arrow) ||
                        right_panel_cursor != CursorRequest::None ||
                        bottom_dock_cursor != CursorRequest::None ||
                        layout_cursor != CursorRequest::None ||
                        gizmo_cursor_applied ||
                        (input_controller && input_controller->hasViewportCursorOverride());
                    const auto pointer_hit = hitTestPointer(sdl_input.mouse_x, sdl_input.mouse_y);

                    std::optional<input::SelectionOp> selection_op;
                    if (input_controller) {
                        selection_op = input_controller->selectionDragOperation();
                        if (!selection_op && viewer_->getSelectionTool() &&
                            viewer_->getSelectionTool()->isEnabled() &&
                            viewer_->getEditorContext().getActiveTool() == ToolType::Selection) {
                            selection_op = input::selectionOpForModifiers(
                                input_controller->getBindings(),
                                input::ToolMode::SELECTION,
                                input_controller->currentModifierKeys());
                        }
                    }
                    // RmlUI can publish a default-arrow request when a viewport
                    // mouse press changes its capture state. Allow the selection
                    // cursor to replace that transient reset while retaining the
                    // normal priority for specialized RmlUI cursors.
                    if (rml_cursor == RmlCursorRequest::Arrow)
                        last_selection_cursor_ = nullptr;
                    SDL_Cursor* wanted_selection_cursor = nullptr;
                    if (!higher_priority_cursor_applied &&
                        !pointer_hit.blocks_pointer && !pointer_hit.blocks_mouse_button) {
                        if (selection_ring_cursor_ &&
                            selectionRingCursorParameters(sdl_input.mouse_x, sdl_input.mouse_y)) {
                            wanted_selection_cursor = selection_ring_cursor_;
                        } else if (isPositionInViewport(sdl_input.mouse_x, sdl_input.mouse_y) &&
                                   (!guiFocusState().want_capture_mouse || selection_op.has_value()) &&
                                   (selection_op.has_value() ||
                                    (viewer_->getSelectionTool() && viewer_->getSelectionTool()->isEnabled() &&
                                     viewer_->getEditorContext().getActiveTool() == ToolType::Selection))) {
                            if (selection_op == input::SelectionOp::Add)
                                wanted_selection_cursor = selection_add_cursor_;
                            else if (selection_op == input::SelectionOp::Remove)
                                wanted_selection_cursor = selection_remove_cursor_;
                            else if (selection_op == input::SelectionOp::Intersect)
                                wanted_selection_cursor = selection_intersect_cursor_;
                        }
                    }
                    if (higher_priority_cursor_applied) {
                        last_selection_cursor_ = nullptr;
                    } else if (wanted_selection_cursor != last_selection_cursor_ ||
                               (wanted_selection_cursor && wanted_selection_cursor != SDL_GetCursor())) {
                        setCursorIfChanged(wanted_selection_cursor ? wanted_selection_cursor : SDL_GetDefaultCursor());
                        last_selection_cursor_ = wanted_selection_cursor;
                    }
                }
            } else {
                last_selection_cursor_ = nullptr;
            }
        } else if (floating_panel_cursor_hidden_) {
            last_selection_cursor_ = nullptr;
        } else if (auto* const wm = viewer_->getWindowManager()) {
            last_selection_cursor_ = nullptr;
            wm->refreshResizeCursor();
        }
        if (selection_ring_cursor_pending_destroy_ &&
            selection_ring_cursor_pending_destroy_ != SDL_GetCursor()) {
            SDL_DestroyCursor(selection_ring_cursor_pending_destroy_);
            selection_ring_cursor_pending_destroy_ = nullptr;
        }
        // Re-sample after every Rml surface has processed input so the next
        // SDL key (handleKey) sees text focus even when GUI frames are idle.
        if (rmlui_manager_.wantsTextInput())
            guiFocusState().want_text_input = true;
        rmlui_manager_.syncTextInput();

        if (!vulkan_gui_)
            renderFloatingPanelDragCursor();
        if (overlay_renderer && needs_screen_overlay_frame) {
            // Selection labels must observe the final cursor too, otherwise a
            // label queued before installing a ring can persist on idle frames.
            if (!ui_hidden_ && !isViewportExportLocked()) {
                if (auto* const tool = viewer_->getSelectionTool(); tool && tool->isEnabled()) {
                    tool->renderUI(ctx, nullptr);
                }
            }
            LOG_TIMER_THRESHOLD("gui_render.screen_overlay_renderer.endFrame", 0.25);
            overlay_renderer->endFrame();
        }

        if (vulkan_gui_) {
            LOG_TIMER_THRESHOLD("gui_render.menu_context_modal_render", 0.25);
            if (menu_bar_) {
                LOG_TIMER_THRESHOLD("gui_render.menu_context_modal_render.menu_bar", 0.25);
                rml_menu_bar_.setUiHidden(ui_hidden_);
                rml_menu_bar_.setViewportRightEdge(menu_toolbar_right_edge_ - panel_input.screen_x);
                rml_menu_bar_.draw(panel_input.screen_w, panel_input.screen_h);
            }
            if (startup_overlay_.isVisible()) {
                LOG_TIMER_THRESHOLD("gui_render.menu_context_modal_render.startup_overlay", 0.25);
                startup_overlay_.render(panel_input.screen_x,
                                        panel_input.screen_y,
                                        static_cast<float>(panel_input.screen_w),
                                        static_cast<float>(panel_input.screen_h),
                                        drag_drop_hovering_);
                if (!startup_overlay_.isVisible() && !file_association_checked_)
                    lfs::python::request_redraw();
            }
            if (global_context_menu_->hasPendingRenderWork()) {
                LOG_TIMER_THRESHOLD("gui_render.menu_context_modal_render.context_menu", 0.25);
                global_context_menu_->render(panel_input.screen_w, panel_input.screen_h,
                                             panel_input.screen_x, panel_input.screen_y);
            }
            if (rml_toast_overlay_ && rml_toast_overlay_->hasPendingRenderWork()) {
                LOG_TIMER_THRESHOLD("gui_render.menu_context_modal_render.toast_overlay", 0.25);
                rml_toast_overlay_->render(panel_input.screen_w,
                                           panel_input.screen_h,
                                           panel_input.screen_x,
                                           panel_input.screen_y,
                                           panel_input.screen_x,
                                           panel_input.screen_y,
                                           static_cast<float>(panel_input.screen_w),
                                           static_cast<float>(panel_input.screen_h));
            }
            if (rml_modal_overlay_->hasPendingRenderWork()) {
                LOG_TIMER_THRESHOLD("gui_render.menu_context_modal_render.modal_overlay", 0.25);
                rml_modal_overlay_->render(panel_input.screen_w, panel_input.screen_h);
            }
        }

        if (vulkan_gui_) {
            guiFocusState().any_item_active |= rmlui_manager_.anyItemActive();

            const auto& bg = lfs::vis::theme().menu_background();
            VkClearValue clear_value{};
            clear_value.color = VkClearColorValue{{bg.x, bg.y, bg.z, 1.0f}};

            bool interop_prepare_ok = true;
            auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr;
            if (vulkan_context) {
                if (!isViewportExportLocked()) {
                    LOG_TIMER_THRESHOLD("gui_render.prepareVulkanSceneInterop", 0.25);
                    try {
                        if (rendering) {
                            rendering->prepareViewportInterop(*vulkan_context);
                        }
                    } catch (const std::exception& error) {
                        interop_prepare_ok = false;
                        LOG_ERROR("Skipping Vulkan GUI frame after CUDA/Vulkan interop failure: {}",
                                  error.what());
                    } catch (...) {
                        interop_prepare_ok = false;
                        LOG_ERROR(
                            "Skipping Vulkan GUI frame after unknown CUDA/Vulkan interop failure");
                    }
                } else if (rendering) {
                    // Export-locked frames still run begin/endFrame, so layout-commit
                    // markers must be evaluated every frame even when Phases 1–2 uploads skip.
                    rendering->viewportInterop().syncUnsubmittedLayoutCommits(*vulkan_context);
                }
            }

            VulkanContext::Frame frame{};
            bool begin_ok = false;
            {
                cpu_ui_before_vulkan_timer.reset();
                LOG_TIMER("frame_pacing.vulkan_beginFrame");
                begin_ok = interop_prepare_ok && vulkan_context &&
                           vulkan_context->beginFrame(clear_value, frame);
            }
            if (begin_ok) {
                if (rendering && !bindViewportFrameInterop(*vulkan_context, frame, rendering->viewportInterop())) {
                    LOG_ERROR("Unable to bind viewport interop to the frame: {}", vulkan_context->lastError());
                }
                // Mark the due refresh consumed before buildVulkanViewportParams
                // can re-arm the timer for a partial upload batch.
                static_cast<void>(consumeCameraThumbnailRefresh());
                VulkanViewportPassParams viewport_params{};
                {
                    LOG_TIMER_THRESHOLD("gui_render.buildVulkanViewportParams", 0.25);
                    viewport_params = buildVulkanViewportParams(frame.extent, frame.frame_slot);
                    viewport_params.camera_effects_frame = &frame;
                }
                if (auto* const window_manager = viewer_ ? viewer_->getWindowManager() : nullptr) {
                    const auto& input = window_manager->frameInput();
                    drawn_pointer_in_viewport_ = !guiFocusState().want_capture_mouse &&
                                                 isPositionInViewport(input.mouse_x, input.mouse_y);
                    drawn_viewport_gizmo_hover_ = gizmo_manager_.viewportGizmoPress()
                                                      ? -1
                                                      : gizmo_manager_.viewportGizmoHover(input.mouse_x, input.mouse_y);
                }
                bool viewport_pass_ready = false;
                if (!vulkan_viewport_pass_) {
                    vulkan_viewport_pass_ = std::make_unique<VulkanViewportPass>();
                }
                viewport_pass_ready = vulkan_viewport_pass_->init(*vulkan_context);
                if (viewport_pass_ready) {
                    LOG_TIMER_THRESHOLD("gui_render.viewport_pass_prepare_record", 0.25);
                    vulkan_viewport_pass_->prepare(*vulkan_context, viewport_params);
                    if (auto* const rendering_manager = viewer_ ? viewer_->getRenderingManager() : nullptr) {
                        rendering_manager->reportSceneUpscalerRuntimeSelection(
                            vulkan_viewport_pass_->sceneUpscalerSelection());
                    }
                    struct SceneCaptureContext {
                        VulkanContext* context;
                        const VulkanContext::Frame* frame;
                    } scene_capture_context{vulkan_context, &frame};
                    const bool capture_armed = viewport_params.needsComposedSceneCapture() && viewer_ &&
                                               viewer_->hasActiveSceneCaptureJob();
                    if (capture_armed) {
                        vulkan_context->requestSceneCapture();
                        viewport_params.scene_capture_context = &scene_capture_context;
                        viewport_params.record_scene_capture = [](void* state, VkCommandBuffer cb) {
                            const auto* capture = static_cast<const SceneCaptureContext*>(state);
                            return capture->context->recordSceneCapture(cb, *capture->frame);
                        };
                    }
                    if (capture_armed) {
                        try {
                            recordVulkanViewport(frame.command_buffer, frame.extent, viewport_params);
                        } catch (...) {
                            vulkan_context->cancelSceneCaptureRequest();
                            throw;
                        }
                        vulkan_context->cancelSceneCaptureRequest();
                    } else {
                        recordVulkanViewport(frame.command_buffer, frame.extent, viewport_params);
                    }
                }
                {
                    LOG_TIMER("gui_render.rmlui_record");
                    if (rmlui_manager_.beginVulkanFrame(frame.command_buffer,
                                                        frame.extent,
                                                        frame.swapchain_image,
                                                        frame.swapchain_image_view,
                                                        frame.depth_stencil_image_view,
                                                        frame.frame_slot)) {
                        rml_viewport_overlay_.renderFrostedGlass();
                        {
                            LOG_TIMER_THRESHOLD("gui_render.rmlui_record.background", 0.25);
                            rmlui_manager_.renderQueuedVulkanContexts(false);
                        }
                        {
                            LOG_TIMER_THRESHOLD("gui_render.rmlui_record.foreground", 0.25);
                            rmlui_manager_.renderQueuedVulkanContexts(true);
                        }
                        renderFloatingPanelDragCursor();
                        rmlui_manager_.endVulkanFrame();
                    } else {
                        rmlui_manager_.clearVulkanQueue(false);
                    }
                }
                if (viewer_) {
                    viewer_->completeSceneCaptureFrame(viewport_pass_ready);
                    viewer_->processRenderWorkQueue();
                }
                // Synchronous full-window capture explicitly submits and consumes
                // the active frame before returning its readback.
                if (vulkan_context->hasActiveFrame()) {
                    LOG_TIMER("frame_pacing.vulkan_endFrame_present");
                    presented = vulkan_context->endFrame();
                    if (!presented) {
                        LOG_WARN("Vulkan GUI frame present failed: {}", vulkan_context->lastError());
                    }
                }
            } else if (vulkan_context) {
                rmlui_manager_.clearVulkanQueue(false);
                clearLineRendererCommands();
                if (vulkan_context->rendererTerminalState() == RendererTerminalState::Running &&
                    !vulkan_context->lastError().empty()) {
                    LOG_WARN("Vulkan GUI frame begin failed: {} (ui_hidden={}, fullscreen_pending={}, ui_pending={}, settling={}, resume_training_pending={})",
                             vulkan_context->lastError(),
                             ui_hidden_,
                             fullscreen_toggle_pending_,
                             ui_toggle_pending_,
                             isInteractiveTransitionSettling(),
                             interactive_transition_resume_training_);
                }
                if (viewer_) {
                    viewer_->completeSceneCaptureFrame(false);
                    viewer_->processRenderWorkQueue();
                }
            }

            if (!ui_layout_changed && ui_layout_settle_frames_ > 0)
                --ui_layout_settle_frames_;

            updateInteractiveTransitionGuard();
            if (!first_render_completed_) {
                first_render_completed_ = true;
                if (auto* const overlay_rendering = viewer_ ? viewer_->getRenderingManager() : nullptr)
                    overlay_rendering->markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
            }
            rmlui_manager_.renderNativeWindows();
            return presented;
        }

        if (!vulkan_gui_ && viewer_) {
            viewer_->completeSceneCaptureFrame(false);
            viewer_->processRenderWorkQueue();
        }
        updateInteractiveTransitionGuard();
        if (!first_render_completed_) {
            first_render_completed_ = true;
            if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr)
                rendering->markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
        }
        return false;
    }

    void GuiManager::renderSelectionOverlays(const UIContext& ctx) {
        if (isViewportExportLocked()) {
            return;
        }

        // Node rectangle-drag outline. Uses the same ScreenOverlayRenderer path
        // as the cursor preview / align tool so it stays consistent with the
        // other native viewport overlays.
        if (auto* const ic = ctx.viewer->getInputController();
            !ui_hidden_ && ic && ic->isNodeRectDragging()) {
            if (auto* const rm = ctx.viewer->getRenderingManager()) {
                if (auto* const overlay = rm->getScreenOverlayRenderer();
                    overlay && overlay->isFrameActive()) {
                    const glm::vec2 s = ic->getNodeRectStart();
                    const glm::vec2 e = ic->getNodeRectEnd();
                    const glm::vec2 tl{std::min(s.x, e.x), std::min(s.y, e.y)};
                    const glm::vec2 br{std::max(s.x, e.x), std::max(s.y, e.y)};
                    if (br.x - tl.x > 0.5f && br.y - tl.y > 0.5f) {
                        const auto& warn = theme().palette.warning;
                        const lfs::rendering::OverlayColor fill{warn.x, warn.y, warn.z, warn.w * 0.15f};
                        const lfs::rendering::OverlayColor stroke{warn.x, warn.y, warn.z, warn.w * 0.85f};
                        overlay->addRectFilled(tl, br, fill);
                        overlay->addRect(tl, br, stroke, 2.0f);
                    }
                }
            }
        }

        const bool mouse_over_ui = guiFocusState().want_capture_mouse;
        const auto* const selection_tool = ctx.viewer->getSelectionTool();
        if ((!ui_hidden_ || (selection_tool && selection_tool->isEnabled())) &&
            !mouse_over_ui && viewport_layout_.size.x > 0 && viewport_layout_.size.y > 0) {
            auto* rm = ctx.viewer->getRenderingManager();
            lfs::rendering::ScreenOverlayRenderer* overlay = nullptr;
            if (rm) {
                overlay = rm->getScreenOverlayRenderer();
            }
            if (!overlay || !overlay->isFrameActive()) {
                return;
            }
            const auto toCol = [](const ThemeColor& c, float a) {
                return lfs::rendering::OverlayColor{c.x, c.y, c.z, a};
            };
            const auto toCol4 = [](const ThemeColor& c) {
                return lfs::rendering::OverlayColor{c.x, c.y, c.z, c.w};
            };
            const glm::ivec2 rendered_size = rm ? rm->getRenderedSize() : glm::ivec2(0);
            struct PreviewPanelContext {
                float x = 0.0f;
                float y = 0.0f;
                float width = 0.0f;
                float height = 0.0f;
                int render_width = 0;
                int render_height = 0;
                const Viewport* viewport = nullptr;
            };
            const auto resolve_preview_panel = [&](const std::optional<SplitViewPanelId> panel) {
                PreviewPanelContext panel_ctx{
                    .x = viewport_layout_.pos.x,
                    .y = viewport_layout_.pos.y,
                    .width = viewport_layout_.size.x,
                    .height = viewport_layout_.size.y,
                    .render_width =
                        rendered_size.x > 0 ? rendered_size.x : static_cast<int>(ctx.viewer->getViewport().windowSize.x),
                    .render_height =
                        rendered_size.y > 0 ? rendered_size.y : static_cast<int>(ctx.viewer->getViewport().windowSize.y),
                    .viewport = &ctx.viewer->getViewport(),
                };
                if (!rm || !panel || !rm->isIndependentSplitViewActive()) {
                    return panel_ctx;
                }

                const auto info = rm->resolveViewerPanel(
                    ctx.viewer->getViewport(),
                    {viewport_layout_.pos.x, viewport_layout_.pos.y},
                    {viewport_layout_.size.x, viewport_layout_.size.y},
                    std::nullopt,
                    panel);
                if (!info) {
                    return panel_ctx;
                }

                panel_ctx.x = info->x;
                panel_ctx.y = info->y;
                panel_ctx.width = info->width;
                panel_ctx.height = info->height;
                panel_ctx.render_width = info->render_width;
                panel_ctx.render_height = info->render_height;
                panel_ctx.viewport = info->viewport;
                return panel_ctx;
            };
            const auto render_to_screen = [&](const PreviewPanelContext& panel_ctx, const float x, const float y) {
                const float render_to_screen_x =
                    (panel_ctx.render_width > 0)
                        ? (panel_ctx.width / static_cast<float>(panel_ctx.render_width))
                        : (1.0f / std::max(rm ? rm->getSettings().render_scale : 1.0f, 0.001f));
                const float render_to_screen_y =
                    (panel_ctx.render_height > 0)
                        ? (panel_ctx.height / static_cast<float>(panel_ctx.render_height))
                        : (1.0f / std::max(rm ? rm->getSettings().render_scale : 1.0f, 0.001f));
                return glm::vec2(panel_ctx.x + x * render_to_screen_x,
                                 panel_ctx.y + y * render_to_screen_y);
            };
            // Keep preview overlays inside the live viewport region so docked panels stay in front.
            const auto push_preview_clip = [&](const PreviewPanelContext& panel_ctx) {
                const glm::vec2 clip_min(panel_ctx.x, panel_ctx.y);
                float clip_bottom = panel_ctx.y + panel_ctx.height;
                const float bottom_dock_top = panel_layout_.bottomDockTopY();
                if (bottom_dock_top > 0.0f) {
                    clip_bottom = std::min(clip_bottom, bottom_dock_top);
                }

                const glm::vec2 clip_max(panel_ctx.x + panel_ctx.width, clip_bottom);
                if (clip_max.x <= clip_min.x || clip_max.y <= clip_min.y) {
                    return false;
                }

                overlay->pushClipRect(clip_min, clip_max, true);
                return true;
            };

            const bool hardware_selection_ring = isHardwareSelectionRingActive();
            // The Centers brush fallback is emitted once by the late shape pass,
            // after the final SDL cursor is chosen. Queuing it here can leave a
            // software ring underneath a hardware ring installed later this frame.
            if (rm && rm->getSelectionPreviewMode() != SelectionPreviewMode::Centers &&
                rm->isCursorPreviewActive() && !hardware_selection_ring) {
                const auto& t = theme();
                float bx, by, br;
                bool add_mode;
                rm->getCursorPreviewState(bx, by, br, add_mode);
                const auto panel_ctx = resolve_preview_panel(rm->getCursorPreviewPanel());

                const glm::vec2 screen_pos = render_to_screen(panel_ctx, bx, by);
                const float screen_radius =
                    (panel_ctx.render_width > 0)
                        ? br * (panel_ctx.width / static_cast<float>(panel_ctx.render_width))
                        : br;

                const auto brush_color = add_mode ? toCol(t.palette.success, 0.8f)
                                                  : toCol(t.palette.error, 0.8f);
                if (push_preview_clip(panel_ctx)) {
                    overlay->addCircle(screen_pos, screen_radius, brush_color, 32, 2.0f);
                    overlay->addCircleFilled(screen_pos, 3.0f, brush_color);
                    overlay->popClipRect();
                }
            }

            if (rm && rm->isRectPreviewActive()) {
                const auto& t = theme();
                float rx0, ry0, rx1, ry1;
                bool add_mode;
                rm->getRectPreview(rx0, ry0, rx1, ry1, add_mode);
                const auto panel_ctx = resolve_preview_panel(rm->getRectPreviewPanel());

                const glm::vec2 p0 = render_to_screen(panel_ctx, rx0, ry0);
                glm::vec2 p1 = render_to_screen(panel_ctx, rx1, ry1);
                if (rm->rectPreviewTracksCursor() && s_frame_input) {
                    p1 = {s_frame_input->mouse_x, s_frame_input->mouse_y};
                }

                const auto fill_color = add_mode ? toCol(t.palette.success, 0.15f)
                                                 : toCol(t.palette.error, 0.15f);
                const auto border_color = add_mode ? toCol(t.palette.success, 0.8f)
                                                   : toCol(t.palette.error, 0.8f);

                if (push_preview_clip(panel_ctx)) {
                    overlay->addRectFilled(p0, p1, fill_color);
                    overlay->addRect(p0, p1, border_color, 2.0f);
                    overlay->popClipRect();
                }
            }

            if (rm && rm->isPolygonPreviewActive()) {
                const auto& t = theme();
                const auto& points = rm->getPolygonPoints();
                const auto& world_points = rm->getPolygonWorldPoints();
                const bool closed = rm->isPolygonClosed();
                const bool add_mode = rm->isPolygonAddMode();
                const auto panel_ctx = resolve_preview_panel(rm->getPolygonPreviewPanel());

                if (!points.empty() || !world_points.empty()) {
                    const auto line_color = add_mode ? toCol(t.palette.success, 0.8f)
                                                     : toCol(t.palette.error, 0.8f);
                    const auto fill_color = add_mode ? toCol(t.palette.success, 0.15f)
                                                     : toCol(t.palette.error, 0.15f);
                    const auto vertex_color = toCol4(t.palette.warning);
                    const auto vertex_hover_color = toCol4(t.palette.success);
                    const auto close_hint_color = toCol(t.palette.success, 0.78f);
                    const auto line_to_mouse_color = add_mode
                                                         ? toCol(t.palette.success, 0.5f)
                                                         : toCol(t.palette.error, 0.5f);

                    std::vector<glm::vec2> screen_points;
                    if (rm->isPolygonPreviewWorldSpace()) {
                        const auto render_settings = rm->getSettings();
                        screen_points.reserve(world_points.size());

                        if (!panel_ctx.viewport) {
                            screen_points.clear();
                        }
                        Viewport projection_viewport = panel_ctx.viewport ? *panel_ctx.viewport : ctx.viewer->getViewport();
                        projection_viewport.windowSize = {std::max(panel_ctx.render_width, 1),
                                                          std::max(panel_ctx.render_height, 1)};

                        bool all_visible = true;
                        for (const auto& world_point : world_points) {
                            const auto projected = lfs::rendering::projectWorldPoint(
                                projection_viewport.camera.R,
                                projection_viewport.camera.t,
                                projection_viewport.windowSize,
                                world_point,
                                render_settings.focal_length_mm,
                                render_settings.orthographic,
                                projection_viewport.rasterOrthoScale(
                                    render_settings.ortho_scale, projection_viewport.windowSize.y, panel_ctx.height));
                            if (!projected) {
                                all_visible = false;
                                break;
                            }

                            screen_points.emplace_back(
                                panel_ctx.x + projected->x * (panel_ctx.width / static_cast<float>(projection_viewport.windowSize.x)),
                                panel_ctx.y + projected->y * (panel_ctx.height / static_cast<float>(projection_viewport.windowSize.y)));
                        }

                        if (!all_visible) {
                            screen_points.clear();
                        }
                    } else {
                        screen_points.reserve(points.size());
                        for (const auto& [px, py] : points) {
                            screen_points.push_back(render_to_screen(panel_ctx, px, py));
                        }
                    }

                    if (push_preview_clip(panel_ctx)) {
                        if (closed && screen_points.size() >= 3) {
                            overlay->addConvexPolyFilled(screen_points, fill_color);
                        }

                        for (size_t i = 0; i + 1 < screen_points.size(); ++i) {
                            overlay->addLine(screen_points[i], screen_points[i + 1], line_color, 2.0f);
                        }
                        if (closed && screen_points.size() >= 3) {
                            overlay->addLine(screen_points.back(), screen_points.front(), line_color, 2.0f);
                        }

                        const glm::vec2 mouse_pos =
                            s_frame_input
                                ? glm::vec2(s_frame_input->mouse_x, s_frame_input->mouse_y)
                                : glm::vec2(viewport_layout_.pos.x, viewport_layout_.pos.y);
                        constexpr float CLOSE_THRESHOLD = 12.0f;
                        constexpr float VERTEX_RADIUS = 5.0f;
                        const auto distance_sq = [](const glm::vec2 a, const glm::vec2 b) {
                            const float dx = a.x - b.x;
                            const float dy = a.y - b.y;
                            return dx * dx + dy * dy;
                        };
                        const bool can_close = !closed && screen_points.size() >= 3 &&
                                               distance_sq(mouse_pos, screen_points.front()) <
                                                   CLOSE_THRESHOLD * CLOSE_THRESHOLD;
                        int hovered_idx = -1;
                        for (size_t i = 0; i < screen_points.size(); ++i) {
                            if (distance_sq(mouse_pos, screen_points[i]) <= VERTEX_RADIUS * VERTEX_RADIUS) {
                                hovered_idx = static_cast<int>(i);
                                break;
                            }
                        }

                        if (!closed && !screen_points.empty()) {
                            overlay->addLine(screen_points.back(), mouse_pos, line_to_mouse_color, 1.0f);

                            if (can_close) {
                                overlay->addCircle(screen_points.front(), 9.0f, close_hint_color, 16, 2.0f);
                            }
                        }

                        for (size_t i = 0; i < screen_points.size(); ++i) {
                            const auto color = (static_cast<int>(i) == hovered_idx || (can_close && i == 0))
                                                   ? vertex_hover_color
                                                   : vertex_color;
                            overlay->addCircleFilled(screen_points[i], VERTEX_RADIUS, color);
                            overlay->addCircle(screen_points[i], VERTEX_RADIUS, line_color, 16, 1.5f);
                        }

                        if (!screen_points.empty()) {
                            const float initial_ring_radius = can_close ? 9.0f : 8.0f;
                            const float initial_ring_thickness = can_close ? 2.0f : 1.5f;
                            overlay->addCircle(screen_points.front(), initial_ring_radius,
                                               close_hint_color, 24, initial_ring_thickness);
                        }

                        if (closed && screen_points.size() >= 3) {
                            float cx = 0.0f, cy = 0.0f;
                            for (const auto& sp : screen_points) {
                                cx += sp.x;
                                cy += sp.y;
                            }
                            cx /= static_cast<float>(screen_points.size());
                            cy /= static_cast<float>(screen_points.size());

                            constexpr std::string_view hint_lines[] = {
                                "Enter to confirm",
                                "Shift-click edge: add",
                                "Ctrl-click vertex: remove"};
                            const float font_px = theme().fonts.small_size;
                            float max_w = 0.0f;
                            for (const auto& line : hint_lines) {
                                max_w = std::max(max_w, overlay->measureText(line, font_px).x);
                            }
                            const float line_h = font_px * 1.2f;
                            const float total_h = line_h * static_cast<float>(std::size(hint_lines));
                            const float start_x = cx - max_w * 0.5f;
                            const float start_y = cy - total_h * 0.5f;
                            const auto text_color = toCol(t.palette.text, 0.9f);
                            for (size_t i = 0; i < std::size(hint_lines); ++i) {
                                overlay->addText({start_x, start_y + line_h * static_cast<float>(i)},
                                                 hint_lines[i], text_color, font_px);
                            }
                        }

                        overlay->popClipRect();
                    }
                }
            }

            if (rm && rm->isLassoPreviewActive()) {
                const auto& t = theme();
                const auto& points = rm->getLassoPoints();
                const bool add_mode = rm->isLassoAddMode();
                const auto panel_ctx = resolve_preview_panel(rm->getLassoPreviewPanel());

                if (points.size() >= 2) {
                    const auto line_color = add_mode ? toCol(t.palette.success, 0.8f)
                                                     : toCol(t.palette.error, 0.8f);

                    if (push_preview_clip(panel_ctx)) {
                        glm::vec2 prev = render_to_screen(panel_ctx, points[0].first, points[0].second);
                        for (size_t i = 1; i < points.size(); ++i) {
                            const glm::vec2 curr = render_to_screen(panel_ctx, points[i].first, points[i].second);
                            overlay->addLine(prev, curr, line_color, 2.0f);
                            prev = curr;
                        }
                        if (rm->lassoPreviewTracksCursor() && s_frame_input) {
                            overlay->addLine(prev, {s_frame_input->mouse_x, s_frame_input->mouse_y},
                                             line_color, 2.0f);
                        }
                        overlay->popClipRect();
                    }
                }
            }
        }

        auto* align_tool = ctx.viewer->getAlignTool();
        const auto* renderer = ctx.viewer->getRenderingManager();
        const bool model_alignment = renderer && op::modelAlignmentSession();
        // Model alignment remains editable with the UI hidden, so keep its viewport feedback.
        if (align_tool && (model_alignment || (align_tool->isEnabled() && !ui_hidden_))) {
            align_tool->renderUI(ctx, nullptr);
        }
        auto* scale_distance_tool = ctx.viewer->getScaleDistanceTool();
        if (!model_alignment && scale_distance_tool && scale_distance_tool->isEnabled() && !ui_hidden_) {
            scale_distance_tool->renderUI(ctx, nullptr);
        }
    }

    void GuiManager::renderViewportDecorations() {
        if (!ui_hidden_ && viewport_layout_.size.x > 0 && viewport_layout_.size.y > 0) {
            (void)theme();
        }
    }

    void GuiManager::updateInputOverrides(const PanelInputState& input,
                                          bool mouse_in_viewport) {
        if (rml_menu_bar_.wantsInput())
            return;

        auto& focus = guiFocusState();
        const bool any_popup_or_modal_open =
            isModalWindowOpen() ||
            (global_context_menu_ && global_context_menu_->isOpen());
        const bool ui_wants_input = focus.want_text_input || focus.want_capture_keyboard;

        if (isTransformGizmoOverOrUsing() && !any_popup_or_modal_open) {
            focus.want_capture_mouse = false;
            focus.want_capture_keyboard = false;
        }

        if (mouse_in_viewport && !any_popup_or_modal_open && !ui_wants_input) {
            if (input.mouse_down[1] || input.mouse_down[2]) {
                focus.want_capture_mouse = false;
            }
            if (input.mouse_clicked[0] || input.mouse_clicked[1]) {
                focus.want_capture_keyboard = false;
                auto* console_state = panels::PythonConsoleState::tryGetInstance();
                if (console_state != nullptr) {
                    auto* editor = console_state->getEditor();
                    if (editor != nullptr) {
                        editor->unfocus();
                    }
                }
            }
        }

        auto* rendering_manager = viewer_->getRenderingManager();
        if (rendering_manager) {
            const auto& settings = rendering_manager->getSettings();
            if (settings.point_cloud_mode && mouse_in_viewport &&
                !any_popup_or_modal_open && !ui_wants_input) {
                focus.want_capture_mouse = false;
                focus.want_capture_keyboard = false;
            }
        }
    }

    glm::vec2 GuiManager::getViewportPos() const {
        return viewport_layout_.pos;
    }

    glm::vec2 GuiManager::getViewportSize() const {
        return viewport_layout_.size;
    }

    glm::vec2 GuiManager::getSceneRenderViewportPos() const {
        return ui_visibility_target_ready_ && !ui_visibility_layout_committed_
                   ? ui_visibility_target_layout_.pos
                   : viewport_layout_.pos;
    }

    glm::vec2 GuiManager::getSceneRenderViewportSize() const {
        return ui_visibility_target_ready_ && !ui_visibility_layout_committed_
                   ? ui_visibility_target_layout_.size
                   : viewport_layout_.size;
    }

    void GuiManager::commitUiVisibilityTransitionIfFrameReady(const bool frame_ready) {
        if (!frame_ready || !ui_visibility_resize_active_ ||
            !ui_visibility_target_ready_ || ui_visibility_layout_committed_) {
            return;
        }

        commitUiVisibilityTransition(true);
    }

    void GuiManager::commitUiVisibilityTransition(const bool matched_frame) {
        panel_layout_.setPythonConsoleWidth(ui_visibility_target_console_width_);
        panel_layout_.setSideDockCollapsed(lfs::core::SideDock::Left, ui_target_left_collapsed_);
        panel_layout_.setSideDockCollapsed(lfs::core::SideDock::Right, ui_target_right_collapsed_);
        panel_layout_.setSideDockCollapsed(lfs::core::SideDock::Bottom, ui_target_bottom_collapsed_);
        if (viewer_ && ui_hidden_ != ui_visibility_target_hidden_) {
            // An in-flight stroke retains the old viewport coordinates.
            if (auto* const selection_tool = viewer_->getSelectionTool(); selection_tool && selection_tool->isEnabled())
                selection_tool->cancelSelectionGesture();
        }
        ui_hidden_ = ui_visibility_target_hidden_;
        if (viewer_) {
            viewer_->projectMarkSessionChapterCommitted("GUIL");
        }
        viewport_layout_ = ui_visibility_target_layout_;
        ui_visibility_layout_committed_ = true;
        ui_visibility_target_ready_ = false;
        if (matched_frame) {
            LOG_DEBUG("UI visibility transition committed with a matching viewport frame: ui_hidden={}",
                      ui_hidden_);
        } else {
            LOG_WARN("UI visibility transition timed out before a matching viewport frame; committed the requested layout and retained the pending scene render: ui_hidden={}",
                     ui_hidden_);
        }
    }

    bool GuiManager::isViewportFocused() const {
        return viewport_layout_.has_focus;
    }

    bool GuiManager::isPositionInViewport(double x, double y) const {
        return (x >= viewport_layout_.pos.x &&
                x < viewport_layout_.pos.x + viewport_layout_.size.x &&
                y >= viewport_layout_.pos.y &&
                y < viewport_layout_.pos.y + viewport_layout_.size.y);
    }

    bool GuiManager::isPositionOverFloatingPanel(const double x, const double y) const {
        return PanelRegistry::instance().isPositionOverFloatingPanel(x, y);
    }

    bool GuiManager::rightDockRendered() const {
        return show_main_panel_ && !ui_hidden_ && !panel_layout_.isRightDockCollapsed();
    }

    bool GuiManager::isPositionOverRightPanelResizeEdge(const double x, const double y) const {
        if (!rightDockRendered() ||
            last_ui_layout_work_size_.x <= 0.0f || last_ui_layout_work_size_.y <= 0.0f) {
            return false;
        }

        const float panel_x = last_ui_layout_work_pos_.x + last_ui_layout_work_size_.x -
                              panel_layout_.getRightPanelWidth();
        const float strip_half_w =
            PanelLayoutManager::RIGHT_PANEL_RESIZE_EDGE_HALF_WIDTH * current_ui_scale_;
        return x >= panel_x - strip_half_w && x < panel_x + strip_half_w &&
               y >= last_ui_layout_work_pos_.y &&
               y < last_ui_layout_work_pos_.y + panel_layout_.computeSideDockHeight(
                                                    lfs::core::SideDock::Right, show_main_panel_, ui_hidden_,
                                                    {.work_pos = last_ui_layout_work_pos_, .work_size = last_ui_layout_work_size_});
    }

    GuiHitTestResult GuiManager::hitTestPointer(const double x, const double y) const {
        if (isCapturingInput() || isModalWindowOpen() || isStartupBlockingInput() ||
            (global_context_menu_ && global_context_menu_->isOpen())) {
            return {.blocks_pointer = true, .takes_keyboard_focus = true};
        }

        if (rml_menu_bar_.isOpen()) {
            return {.blocks_pointer = true, .takes_keyboard_focus = true};
        }

        if (isViewportExportLocked() && isPositionInViewport(x, y)) {
            return {.blocks_pointer = true, .takes_keyboard_focus = true};
        }

        if (rmlui_manager_.activeOverlayContainsPoint(static_cast<float>(x),
                                                      static_cast<float>(y))) {
            return {.blocks_pointer = true, .takes_keyboard_focus = true};
        }

        if (panel_layout_.isResizingPanel() || isPositionOverFloatingPanel(x, y)) {
            return {.blocks_pointer = true, .takes_keyboard_focus = true};
        }

        if (sequencer_ui_.blocksPointer(x, y) || rml_viewport_overlay_.blocksPointer(x, y)) {
            return {.blocks_pointer = true, .takes_keyboard_focus = true};
        }

        // Keep resize presses out of the viewport, including the part of the
        // bottom edge that extends into either side dock.
        if (isPositionOverRightPanelResizeEdge(x, y) ||
            panel_layout_.isPositionOverBottomDockResizeEdge(
                static_cast<float>(x), static_cast<float>(y), show_main_panel_, ui_hidden_,
                {.work_pos = last_ui_layout_work_pos_, .work_size = last_ui_layout_work_size_}))
            return {.blocks_mouse_button = true};

        return {};
    }

    GuiInputState GuiManager::inputState() const {
        const auto& focus = guiFocusState();
        const bool modal_open =
            isCapturingInput() ||
            isModalWindowOpen() ||
            isStartupBlockingInput() ||
            (global_context_menu_ && global_context_menu_->isOpen()) ||
            rmlui_manager_.wantsModalKeyboardCapture() ||
            isViewportExportLocked() ||
            sequencer_ui_.blocksKeyboard();

        return {
            .has_keyboard_focus = focus.any_item_active || focus.want_capture_keyboard ||
                                  rmlui_manager_.wantsCaptureKeyboard(),
            .text_input_active = focus.want_text_input || rmlui_manager_.wantsTextInput(),
            .modal_open = modal_open,
        };
    }

    void GuiManager::discardImportMesh(uint64_t mesh_id) {
        if (vulkan_viewport_pass_)
            vulkan_viewport_pass_->discardImportMesh(mesh_id);
    }

    void GuiManager::beginImportRenderCheck() {
        endImportRenderCheck();
        // Include uploads attempted by normal GUI frames between attachment and
        // offscreen validation. The capture ends with this attachment, so old
        // fallback errors cannot reject a later, unrelated import.
        import_error_capture_ = std::make_unique<VulkanImportErrorScope>(import_render_error_);
    }

    void GuiManager::endImportRenderCheck() {
        import_error_capture_.reset();
        import_render_error_.clear();
    }

    std::optional<std::string> GuiManager::pollImportRenderCheck(const core::Uuid& provisional_node) {
        if (!import_render_error_.empty())
            return import_render_error_;

        auto* rendering = viewer_->getRenderingManager();
        auto* context = viewer_->getWindowManager()->getVulkanContext();
        try {
            const RenderingManager::RenderContext preparation{
                .viewport = viewer_->getViewport(),
                .settings = rendering->getSettings(),
                .scene_manager = viewer_->getSceneManager(),
                .vulkan_context = context,
                .provisional_import_node = provisional_node};
            auto result = rendering->pollImportRenderCheck(preparation, [&] {
                const auto frame = rendering->getVulkanMeshFrame();
                VulkanViewportPassParams params;
                params.mesh_view_projection = frame.view_projection;
                params.mesh_camera_position = frame.camera_position;
                params.mesh_camera_backward = frame.camera_backward;
                params.mesh_orthographic = frame.orthographic;
                params.mesh_depth_view = frame.depth_view;
                params.mesh_depth_view_min = frame.depth_view_min;
                params.mesh_depth_view_max = frame.depth_view_max;
                params.mesh_depth_grayscale = frame.depth_grayscale;
                params.mesh_items = frame.items;
                params.mesh_panels = frame.panels;
                params.environment = frame.environment;
                params.depth_blit = frame.depth_blit;
                params.split_view = frame.split_view;
                std::unique_ptr<VulkanViewportPass> validation_pass;
                if (!vulkan_viewport_pass_)
                    vulkan_viewport_pass_ = std::make_unique<VulkanViewportPass>();
                if (!rendering->importUsesCombinedModel())
                    validation_pass = std::make_unique<VulkanViewportPass>();
                auto* pass = validation_pass ? validation_pass.get() : vulkan_viewport_pass_.get();
                rendering->prepareViewportInterop(*context);
                for (size_t slot = 0; slot < context->framesInFlight(); ++slot) {
                    params.frame_slot = slot;
                    rendering->bindViewportInteropParams(params, slot, false);
                    pass->prepareImport(*context, params, validation_pass ? vulkan_viewport_pass_.get() : nullptr);
                }
            });
            if (!import_render_error_.empty())
                return import_render_error_;
            return result;
        } catch (const std::exception& error) {
            LOG_ERROR("Import viewport validation failed: {}", error.what());
            return error.what();
        }
    }

    void GuiManager::setupEventHandlers() {
        using namespace lfs::core::events;

        error_consumer_ = std::make_unique<GuiErrorConsumer>(GuiErrorConsumer::Sinks{
            .modal = [this](lfs::core::ModalRequest req) { enqueueModal(std::move(req)); },
            .toast = [this](ToastRequest req) { enqueueToast(std::move(req)); },
            .status = [this](std::string text, ErrorNoticeLevel level) {
                rml_status_bar_.postStatusMessage(std::move(text), level);
                if (auto* const window_manager = viewer_ ? viewer_->getWindowManager() : nullptr)
                    window_manager->wakeEventLoop(); },
        });
        error_subscription_ = lfs::ErrorBus::instance().subscribe(*error_consumer_);
        registerErrorEventBridge();

        ui::FileDropReceived::when([this](const auto&) {
            startup_overlay_.dismiss();
            drag_drop_.resetHovering();
        });

        state::SceneCleared::when([](const auto&) {
            cameraThumbnailCache().clear();
            cameraFrustumCache().clear();
            cachedFrustumOverlay() = CachedFrustumOverlay{};
        });

        cmd::ShowWindow::when([this](const auto& e) {
            showWindow(e.window_name, e.show);
        });

        cmd::ChooseVideoDropAction::when([this](const auto& e) {
            if (asyncTasks().sceneReplacementPending()) {
                auto event = e;
                if (asyncTasks().deferUntilSceneReplacement([event = std::move(event)] { event.emit(); }))
                    return;
            }
            const std::vector<std::filesystem::path> video_paths =
                !e.paths.empty() ? e.paths : std::vector<std::filesystem::path>{e.path};
            if (video_paths.empty() || video_paths.front().empty())
                return;
            VideoDropChoice choice = makeVideoDropChoice(lfs::python::uses_legacy_capture_windows());
            core::ModalRequest request;
            request.title = video_paths.size() > 1
                                ? LOCF("file_drop.open_videos", video_paths.size())
                                : LOC("file_drop.open_video");
            if (video_paths.size() == 1) {
                request.body_rml = escapeRmlText(core::path_to_utf8(video_paths.front().filename()));
            } else {
                constexpr std::size_t MAX_DISPLAY = 5;
                const std::size_t display_count = std::min(video_paths.size(), MAX_DISPLAY);
                std::string body;
                for (std::size_t i = 0; i < display_count; ++i) {
                    body += std::format("<div class=\"content-row\">{}</div>",
                                        escapeRmlText(core::path_to_utf8(video_paths[i].filename())));
                }
                if (video_paths.size() > MAX_DISPLAY) {
                    body += std::format("<div class=\"content-row\">{}</div>",
                                        escapeRmlText(LOCF("file_drop.and_more_videos", video_paths.size() - MAX_DISPLAY)));
                }
                request.body_rml = std::move(body);
            }
            request.buttons = std::move(choice.buttons);
            request.on_result = [this, video_paths, extract = std::move(choice.extract_label),
                                 track = std::move(choice.capture_label)](const core::ModalResult& result) {
                try {
                    const auto primary = video_paths.front();
                    if (result.button_label == extract) {
                        if (!lfs::python::open_slam_capture(video_paths, false, {}, {}, {}, true, true)) {
                            enqueueToast(ToastRequest{
                                .title = LOC("menu.file.extract_video_frames"),
                                .message = LOC("video_extractor.drop_rejected"),
                                .level = ErrorNoticeLevel::Warning,
                            });
                        }
                    } else if (result.button_label == track) {
                        cmd::OpenSlamCapture{
                            .path = primary,
                            .paths = video_paths.size() > 1 ? video_paths : std::vector<std::filesystem::path>{}}
                            .emit();
                    }
                } catch (const std::exception& error) {
                    LOG_ERROR("Video drop could not be opened: {}", error.what());
                    enqueueToast(ToastRequest{
                        .title = result.button_label == extract ? LOC("menu.file.extract_video_frames") : track,
                        .message = LOC("video_extractor.drop_rejected"),
                        .level = ErrorNoticeLevel::Error,
                    });
                }
            };
            enqueueModal(std::move(request));
        });

        cmd::ShowVideoExtractor::when([this](const auto& e) {
            auto& panels = PanelRegistry::instance();
            panels.set_panel_enabled("native.video_extractor", true);
            panels.bring_panel_to_front("native.video_extractor");
            if (!video_widget_) {
                LOG_ERROR("Video extractor widget is not available");
                return;
            }
            const std::vector<std::filesystem::path> video_paths =
                !e.video_paths.empty() ? e.video_paths : std::vector<std::filesystem::path>{e.video_path};
            if (video_paths.size() > 1) {
                if (!video_widget_->openVideoPaths(video_paths)) {
                    LOG_WARN("Failed to open {} dropped videos in extractor (first: {})",
                             video_paths.size(), lfs::core::path_to_utf8(video_paths.front()));
                }
            } else if (!video_paths.empty() && !video_paths.front().empty()) {
                if (!video_widget_->openVideoPath(video_paths.front())) {
                    LOG_WARN("Failed to open dropped video in extractor: {}",
                             lfs::core::path_to_utf8(video_paths.front()));
                }
            }
        });

        cmd::OpenSlamCapture::when([this](const auto& e) {
            if (asyncTasks().sceneReplacementPending()) {
                auto event = e;
                if (asyncTasks().deferUntilSceneReplacement([event = std::move(event)] { event.emit(); }))
                    return;
            }
            const std::vector<std::filesystem::path> capture_paths =
                !e.paths.empty() ? e.paths : std::vector<std::filesystem::path>{e.path};
            const bool ok = lfs::python::open_slam_capture(
                capture_paths, e.auto_start, {}, e.calibration_path, e.mask_paths, true);
            if (!ok) {
                if (e.paths.size() > 1) {
                    LOG_WARN("Failed to open {} dropped capture files in Capture (first: {})",
                             e.paths.size(), lfs::core::path_to_utf8(e.paths.front()));
                } else {
                    LOG_WARN("Failed to open dropped capture in Capture: {}",
                             lfs::core::path_to_utf8(e.path));
                }
            }
        });

        cmd::GoToCamView::when([this](const auto& e) {
            if (auto* sm = viewer_->getSceneManager()) {
                const auto& scene = sm->getScene();
                for (const auto* node : scene.getNodes()) {
                    if (node->type == core::NodeType::CAMERA && node->camera_uid == e.cam_id) {
                        ui::NodeSelected{.path = node->name, .type = "Camera", .metadata = {}}.emit();
                        break;
                    }
                }
            }
        });

        ui::FocusTrainingPanel::when([this](const auto&) {
            revealPanel(TRAINING_PANEL_ID);
            lfs::python::request_redraw();
        });

        ui::RevealPanel::when([this](const auto& event) {
            revealPanel(event.id);
        });

        ui::ToggleBottomDockCorner::when([this](const auto& event) {
            if (!viewer_ || !show_main_panel_ || ui_hidden_ || !panel_layout_.isBottomDockExpanded() ||
                !(event.side == lfs::core::SideDock::Left ? last_ui_layout_left_dock_rendered_
                                                          : event.side == lfs::core::SideDock::Right && rightDockRendered()))
                return;
            panel_layout_.toggleBottomDockCorner(event.side);
            viewer_->projectMarkSessionChapterCommitted("GUIL");
            lfs::python::request_redraw();
        });

        ui::ToggleSideDock::when([this](const auto& event) {
            queueSideDockToggle(event.side);
        });

        ui::ToggleUI::when([this](const auto&) {
            queueUiVisibilityToggle();
        });

        const auto save_hud_preferences = [this](LayoutState& state) {
            bool backed_up = false;
            state.saveUserPreferences(&backed_up);
            if (backed_up)
                enqueueToast(ToastRequest{
                    .title = LOC("preferences.ui_preferences_backup_title"),
                    .message = LOC("preferences.ui_preferences_backup_message"),
                    .level = ErrorNoticeLevel::Warning,
                });
        };

        ui::ToggleVramHud::when([this, save_hud_preferences](const auto&) {
            show_vram_hud_ = !show_vram_hud_;
            LayoutState state;
            state.load();
            state.perf_hud_visible = show_vram_hud_;
            state.perf_hud_expanded = perf_hud_expanded_;
            save_hud_preferences(state);
            if (auto* rm = viewer_->getRenderingManager())
                rm->frameDemandLedger().request({.reason = FrameReason::GuiLayout,
                                                 .scope = FrameScope::Gui,
                                                 .views = 0,
                                                 .detail = "performance_hud"});
        });

        ui::TogglePerfHudExpanded::when([this, save_hud_preferences](const auto&) {
            perf_hud_expanded_ = !perf_hud_expanded_;
            LayoutState state;
            state.load();
            state.perf_hud_visible = show_vram_hud_;
            state.perf_hud_expanded = perf_hud_expanded_;
            save_hud_preferences(state);
            if (auto* rm = viewer_->getRenderingManager())
                rm->frameDemandLedger().request({.reason = FrameReason::GuiLayout,
                                                 .scope = FrameScope::Gui,
                                                 .views = 0,
                                                 .detail = "performance_hud"});
        });

        ui::OpenPerfHudLedger::when([this, save_hud_preferences](const auto&) {
            perf_hud_expanded_ = true;
            LayoutState state;
            state.load();
            state.perf_hud_visible = show_vram_hud_;
            state.perf_hud_expanded = true;
            state.vram_hud_active_tab = "ledger";
            save_hud_preferences(state);
            if (auto* rm = viewer_->getRenderingManager())
                rm->frameDemandLedger().request({.reason = FrameReason::GuiLayout,
                                                 .scope = FrameScope::Gui,
                                                 .views = 0,
                                                 .detail = "performance_hud"});
        });

        ui::ToggleFullscreen::when([this](const auto&) {
            queueFullscreenToggle();
        });

        internal::DisplayScaleChanged::when([this](const auto& e) {
            if (lfs::vis::loadUiScalePreference() <= 0.0f) {
                pending_ui_scale_ = std::clamp(e.scale, 1.0f, 4.0f);
                lfs::python::request_redraw();
            }
        });

        internal::UiScaleChangeRequested::when([this](const auto& e) {
            if (e.scale <= 0.0f) {
                pending_ui_scale_ = std::clamp(SDL_GetWindowDisplayScale(viewer_->getWindow()), 1.0f, 4.0f);
            } else {
                pending_ui_scale_ = std::clamp(e.scale, 1.0f, 4.0f);
            }
            lfs::python::request_redraw();
        });

        state::DiskSpaceSaveFailed::when([this](const auto& e) {
            using namespace lichtfeld::Strings;
            if (!e.is_disk_space_error || e.is_project_save)
                return;

            auto formatBytes = [](size_t bytes) -> std::string {
                constexpr double KB = 1024.0;
                constexpr double MB = KB * 1024.0;
                constexpr double GB = MB * 1024.0;
                if (bytes >= static_cast<size_t>(GB))
                    return std::format("{:.2f} GB", static_cast<double>(bytes) / GB);
                if (bytes >= static_cast<size_t>(MB))
                    return std::format("{:.2f} MB", static_cast<double>(bytes) / MB);
                if (bytes >= static_cast<size_t>(KB))
                    return std::format("{:.2f} KB", static_cast<double>(bytes) / KB);
                return std::format("{} bytes", bytes);
            };

            const auto& path = e.path;
            if (path.empty())
                return;
            const auto available_bytes = e.available_bytes;
            const auto subtitle = LOC(DiskSpaceDialog::EXPORT_FAILED);

            std::string body;
            body += std::format("<div>{}</div>", LOC(DiskSpaceDialog::INSUFFICIENT_SPACE_PREFIX));
            body += std::format("<div class=\"content-row\"><span class=\"dim-text\">{} </span>{}</div>",
                                LOC(DiskSpaceDialog::LOCATION_LABEL), lfs::core::path_to_utf8(path.parent_path()));
            if (e.required_bytes > 0) {
                body += std::format("<div class=\"content-row\"><span class=\"dim-text\">{} </span>{}</div>",
                                    LOC(DiskSpaceDialog::REQUIRED_LABEL), formatBytes(e.required_bytes));
            }
            if (available_bytes > 0) {
                body += std::format("<div class=\"content-row\"><span class=\"dim-text\">{} </span>"
                                    "<span class=\"error-text\">{}</span></div>",
                                    LOC(DiskSpaceDialog::AVAILABLE_LABEL), formatBytes(available_bytes));
            }
            body += std::format("<div class=\"warning-text\">{}</div>", LOC(DiskSpaceDialog::INSTRUCTION));

            lfs::core::ModalRequest req;
            req.title = std::format("{} | {}", LOC(DiskSpaceDialog::ERROR_LABEL), subtitle);
            req.body_rml = body;
            req.style = lfs::core::ModalStyle::Error;
            req.width_dp = 480;
            req.buttons = {
                {LOC(DiskSpaceDialog::CANCEL), "secondary"},
                {LOC(DiskSpaceDialog::CHANGE_LOCATION), "warning"},
                {LOC(DiskSpaceDialog::RETRY), "primary"}};

            req.on_result = [path](const lfs::core::ModalResult& result) {
                if (result.button_label == LOC(DiskSpaceDialog::RETRY)) {
                    LOG_INFO("Export disk-space failure: re-export manually from File > Export");
                } else if (result.button_label == LOC(DiskSpaceDialog::CHANGE_LOCATION)) {
                    const auto new_location = PickFolderDialog(path.parent_path());
                    if (!new_location.empty())
                        LOG_INFO("Re-export manually using File > Export to: {}", lfs::core::path_to_utf8(new_location));
                } else {
                    LOG_INFO("Export cancelled by user");
                }
            };
            req.on_cancel = [] { LOG_INFO("Export cancelled by user"); };
            enqueueModal(std::move(req));
        });

        state::DatasetLoadCompleted::when([this](const auto& e) {
            if (e.success) {
                focus_panel_name_ = TRAINING_PANEL_ID;
            }
        });

        state::SplatBatchLoadFailed::when([this](const auto& e) {
            lfs::core::ModalRequest req;
            req.title = lfs::event::formatLocalized(
                importFailureTitleKey(lfs::event::LocalizationManager::getInstance().getCurrentLanguage(), e.failures.size()),
                e.failures.size());
            std::string body;
            for (const auto& [path, reason] : e.failures) {
                body += std::format("<div class=\"content-row error-text\">{}: {}</div>",
                                    escapeRmlText(lfs::core::path_to_utf8(path.filename())),
                                    escapeRmlText(isImportOutOfMemory(reason) ? LOC("runtime.import_out_of_memory") : reason));
            }
            const auto* const manager = viewer_->getSceneManager();
            const bool has_retained_models = manager && std::ranges::any_of(manager->getScene().getNodes(), [](const auto* node) {
                                                 return node->type == core::NodeType::SPLAT || node->type == core::NodeType::MESH;
                                             });
            if (e.loaded_count > 0 || has_retained_models)
                body += std::format("<div class=\"content-row\">{}</div>",
                                    escapeRmlText(LOC("runtime.import_batch_kept")));
            req.body_rml = std::move(body);
            req.style = lfs::core::ModalStyle::Error;
            req.width_dp = 640;
            req.buttons = {{"OK", "primary"}};
            enqueueModal(std::move(req));
        });

        state::SplatFileLoadFailed::when([this](const auto& e) {
            lfs::core::ModalRequest req;
            req.title = LOC(lichtfeld::Strings::ErrorModal::FILE_OPEN_FAILED);
            req.body_rml = std::format(
                "<div>{}</div>"
                "<div class=\"content-row error-text\" style=\"margin-top: 8dp;\">{}</div>",
                LOCF(lichtfeld::Strings::Runtime::FILE_LOAD_FAILED_BODY, lfs::core::path_to_utf8(e.path.filename())),
                e.error);
            req.style = lfs::core::ModalStyle::Error;
            req.width_dp = 520;
            req.buttons = {{"OK", "primary"}};
            enqueueModal(std::move(req));
        });

        internal::TrainerReady::when([this](const auto&) {
            focus_panel_name_ = TRAINING_PANEL_ID;
            lfs::python::request_redraw();
        });
    }

    bool GuiManager::isCapturingInput() const {
        if (auto* input_controller = viewer_->getInputController()) {
            return input_controller->getBindings().isCapturing();
        }
        return false;
    }

    bool GuiManager::hasActivePointerInteraction() const {
        return isCapturingInput() ||
               gizmo_manager_.isPieMenuOpen() ||
               isBoundsGizmoActive() ||
               isRotationGizmoActive() ||
               isScaleGizmoActive() ||
               isTranslationGizmoActive() ||
               panel_layout_.isResizingPanel() ||
               menu_pointer_capture_active_ ||
               startup_overlay_pointer_capture_active_ ||
               right_panel_pointer_live_capture_ ||
               bottom_dock_pointer_live_capture_ ||
               left_dock_pointer_live_capture_ ||
               drag_drop_hovering_;
    }

    bool GuiManager::isModalWindowOpen() const {
        return rml_modal_overlay_->isOpen();
    }

    bool GuiManager::passiveMouseMoveNeedsRender(const float mouse_x, const float mouse_y) const {
        if (rml_menu_bar_.isOpen())
            return true;

        // Point picking draws directly in the viewport overlay. Keep it current
        // on idle pointer motion, including when the pointer leaves the viewport.
        if (viewer_ && (drawn_pointer_in_viewport_ || isPositionInViewport(mouse_x, mouse_y))) {
            if (const auto* alignment = op::modelAlignmentSession()) {
                if (!alignment->preview)
                    return true;
            } else if (!ui_hidden_) {
                const auto* align = viewer_->getAlignTool();
                const auto* scale = viewer_->getScaleDistanceTool();
                if ((align && align->isEnabled() && services().alignPointPick().getPickedPoints().size() < 3) ||
                    (scale && scale->isEnabled() && services().scaleDistancePointPick().getPickedPoints().size() < 2))
                    return true;
            }
        }

        // Gizmo hover is refreshed only when the gizmo is drawn. Wake both while
        // already hovered/using and when hovering into the viewport with an active
        // gizmo tool so hover highlights and first-click grabs work immediately,
        // including when docked UI chrome is hidden.
        if (isTransformGizmoOverOrUsing())
            return true;

        // The axis widget shows its sphere and marker under the pointer at once.
        if (gizmo_manager_.viewportGizmoHover(mouse_x, mouse_y) != drawn_viewport_gizmo_hover_)
            return true;

        if (!guiFocusState().want_capture_mouse && isPositionInViewport(mouse_x, mouse_y)) {
            const ToolType tool = gizmo_manager_.getCurrentToolMode();
            const bool gizmo_tool_active =
                tool == ToolType::Translate || tool == ToolType::Rotate ||
                tool == ToolType::Scale || tool == ToolType::Mirror ||
                gizmo_manager_.isCropboxGizmoActive() ||
                gizmo_manager_.isEllipsoidGizmoActive() ||
                gizmo_manager_.isCropPolygonGizmoActive();
            if (gizmo_tool_active)
                return true;
            if (auto* const sel = viewer_ ? viewer_->getSelectionTool() : nullptr; sel && sel->isEnabled()) {
                return selectionCursorNeedsRender(mouse_x, mouse_y);
            }
        }

        if (ui_hidden_)
            return false;

        const bool ui_popup_open = global_context_menu_ && global_context_menu_->isOpen();
        if (isCapturingInput() || ui_popup_open || isStartupBlockingInput() || drag_drop_hovering_) {
            return true;
        }

        // Wake a frame while the pointer is over the resize edge so the panel
        // can update its cursor request even while the GUI is otherwise idle.
        if (right_panel_resize_edge_was_hovered_ ||
            isPositionOverRightPanelResizeEdge(mouse_x, mouse_y)) {
            return true;
        }

        if (panel_layout_.isBottomDockHoveringEdge() ||
            panel_layout_.isPositionOverBottomDockResizeEdge(
                mouse_x, mouse_y, show_main_panel_, ui_hidden_,
                {.work_pos = last_ui_layout_work_pos_, .work_size = last_ui_layout_work_size_})) {
            return true;
        }

        return rmlui_manager_.passiveMouseMoveNeedsRender(mouse_x, mouse_y);
    }

    std::optional<double> GuiManager::secondsUntilTooltipReveal() const {
        return rmlui_manager_.secondsUntilTooltipReveal();
    }

    void GuiManager::captureKey(int physical_key, int logical_key, int mods) {
        if (auto* input_controller = viewer_->getInputController()) {
            input_controller->getBindings().captureKey(physical_key, logical_key, mods);
        }
    }

    void GuiManager::captureMouseButton(int button, int mods, double x, double y, std::optional<int> chord_key) {
        if (auto* input_controller = viewer_->getInputController()) {
            input_controller->getBindings().captureMouseButton(button, mods, x, y, chord_key);
        }
    }

    void GuiManager::captureMouseButtonRelease(int button) {
        if (auto* input_controller = viewer_->getInputController()) {
            input_controller->getBindings().captureMouseButtonRelease(button);
        }
    }

    void GuiManager::captureMouseMove(double x, double y) {
        if (auto* input_controller = viewer_->getInputController()) {
            input_controller->getBindings().captureMouseMove(x, y);
        }
    }

    void GuiManager::requestThumbnail(const std::string& video_id) {
        if (menu_bar_) {
            menu_bar_->requestThumbnail(video_id);
        }
    }

    void GuiManager::processThumbnails() {
        if (menu_bar_) {
            menu_bar_->processThumbnails();
        }
    }

    bool GuiManager::isThumbnailReady(const std::string& video_id) const {
        return menu_bar_ ? menu_bar_->isThumbnailReady(video_id) : false;
    }

    uint64_t GuiManager::getThumbnailTexture(const std::string& video_id) const {
        return menu_bar_ ? menu_bar_->getThumbnailTexture(video_id) : 0;
    }

    int GuiManager::getHighlightedCameraUid() const {
        if (auto* sm = viewer_->getSceneManager()) {
            return sm->getSelectedCameraUid();
        }
        return -1;
    }

    void GuiManager::applyDefaultStyle() {
        const std::string preferred_theme = loadThemePreferenceName();
        if (!setThemeByName(preferred_theme)) {
            setTheme(darkTheme());
        }
        rmlui_manager_.activateTheme(currentThemeId());
    }

    void GuiManager::showWindow(const std::string& name, bool show) {
        if (window_states_[name] != show && viewer_) {
            viewer_->projectMarkSessionChapterCommitted("GUIL");
        }
        window_states_[name] = show;
    }

    void GuiManager::prepareLayout() {
        if (auto* console = panels::PythonConsoleState::tryGetInstance())
            console->setVisible(window_states_["python_console"] && !ui_hidden_);
        if (pending_ui_scale_ > 0.0f) {
            applyUiScale(pending_ui_scale_);
            pending_ui_scale_ = 0.0f;
        }
        if (ui_visibility_resize_active_)
            return;
        const auto size = viewer_->getWindowManager()->getFramebufferSize();
        const float menu_h = rml_menu_bar_.barHeight();
        const float status_h = PanelLayoutManager::STATUS_BAR_HEIGHT * current_ui_scale_;
        const ScreenState screen{
            .work_pos = {0.0f, menu_h},
            .work_size = {static_cast<float>(size.x), std::max(0.0f, size.y - menu_h - status_h)}};
        panel_layout_.enforceWidthConstraints(show_main_panel_, ui_hidden_, screen);
        const auto layout = panel_layout_.computeViewportLayout(
            show_main_panel_, ui_hidden_, window_states_["python_console"], screen);
        if (layout.pos != viewport_layout_.pos || layout.size != viewport_layout_.size) {
            viewport_layout_ = layout;
            if (auto* rm = viewer_->getRenderingManager())
                rm->markDirty(DirtyFlag::VIEWPORT, FrameReason::ViewportResize, "gui_layout");
        }
    }

    void GuiManager::prepareInput() {
        if (python::has_python_modals())
            python::draw_python_modals(viewer_ && viewer_->getSceneManager() ? &viewer_->getSceneManager()->getScene() : nullptr);
        if (rml_modal_overlay_)
            rml_modal_overlay_->activatePending();
    }

    void GuiManager::enqueueModal(lfs::core::ModalRequest request) {
        if (!rml_modal_overlay_)
            return;

        rml_modal_overlay_->enqueue(std::move(request));
        if (auto* const window_manager = viewer_ ? viewer_->getWindowManager() : nullptr)
            window_manager->wakeEventLoop();
    }

    void GuiManager::enqueueToast(ToastRequest request) {
        if (!rml_toast_overlay_)
            return;

        rml_toast_overlay_->enqueue(std::move(request));
        if (auto* const window_manager = viewer_ ? viewer_->getWindowManager() : nullptr)
            window_manager->wakeEventLoop();
    }

    bool GuiManager::isVramHudOverlayVisible() const {
        return show_vram_hud_;
    }

    void GuiManager::syncVisiblePanelsBeforeSceneRender() {
        const std::uint64_t sync_generation = lfs::python::pre_scene_panel_sync_generation();
        if (sync_generation == 0 ||
            sync_generation == last_pre_scene_panel_sync_generation_)
            return;
        last_pre_scene_panel_sync_generation_ = sync_generation;

        if (!viewer_ || !rightDockRendered()) {
            return;
        }

        auto& reg = PanelRegistry::instance();
        const auto main_tabs = reg.get_panels_for_space(PanelSpace::MainPanelTab);
        if (main_tabs.empty()) {
            return;
        }

        panel_layout_.syncActiveTab(main_tabs, focus_panel_name_);
        const std::string& active_tab = panel_layout_.getActiveTab();
        if (active_tab.empty()) {
            return;
        }

        int window_w = 0;
        int window_h = 0;
        if (viewer_ && viewer_->getWindow()) {
            SDL_GetWindowSizeInPixels(viewer_->getWindow(), &window_w, &window_h);
        }
        const float work_w = static_cast<float>(window_w);
        const float work_h = static_cast<float>(window_h);
        if (work_w <= 0.0f || work_h <= 0.0f) {
            return;
        }

        auto& editor_ctx = viewer_->getEditorContext();
        auto* scene_manager = viewer_->getSceneManager();
        auto* trainer_manager = viewer_->getTrainerManager();
        editor_ctx.update(scene_manager, trainer_manager);

        UIContext ctx{
            .viewer = viewer_,
            .window_states = &window_states_,
            .editor = &editor_ctx,
            .sequencer_controller = &sequencer_ui_.controller(),
            .rml_manager = &rmlui_manager_,
            .fonts = buildFontSet()};

        lfs::core::Scene* scene = nullptr;
        if (scene_manager)
            scene = &scene_manager->getScene();

        PanelDrawContext draw_ctx;
        draw_ctx.ui = &ctx;
        draw_ctx.viewport = &viewport_layout_;
        draw_ctx.scene = scene;
        draw_ctx.ui_hidden = ui_hidden_;
        draw_ctx.scene_generation = python::get_scene_generation();
        draw_ctx.suppress_non_native_panels = python::is_plugin_preload_blocking_python();
        if (scene_manager)
            draw_ctx.has_selection = scene_manager->hasSelectedNode();
        if (auto* cc = lfs::event::command_center())
            draw_ctx.is_training = cc->snapshot().is_running;

        PanelInputState input;
        input.mouse_x = -1.0e9f;
        input.mouse_y = -1.0e9f;
        input.screen_x = 0.0f;
        input.screen_y = 0.0f;
        input.screen_w = window_w;
        input.screen_h = window_h;

        const float dpi = lfs::python::get_shared_dpi_scale();
        const float panel_h = work_h - PanelLayoutManager::STATUS_BAR_HEIGHT * dpi;
        if (panel_h <= 0.0f) {
            return;
        }

        constexpr float kPanelPad = 8.0f;
        constexpr float kPreloadMaxHeight = 100000.0f;
        const float content_w = panel_layout_.getRightPanelWidth() - 2.0f * kPanelPad -
                                PanelLayoutManager::RIGHT_TAB_BAR_W * dpi;
        if (content_w <= 0.0f) {
            return;
        }

        const float splitter_h = PanelLayoutManager::SPLITTER_H * dpi;
        const float avail_h = panel_h - 2.0f * kPanelPad;
        const float scene_h = panel_layout_.scenePanelHeight(avail_h, dpi);
        const float content_top = kPanelPad;
        const float tab_content_y = content_top + scene_h + splitter_h + PanelLayoutManager::RIGHT_PANEL_SECTION_GAP * dpi;
        const float tab_content_h =
            std::max(0.0f, content_top + avail_h - tab_content_y);
        const float clip_y_min = tab_content_y;
        const float clip_y_max = tab_content_y + tab_content_h;

        reg.render_panels({
                              .target = PanelRenderTarget::for_panel(active_tab),
                              .mode = PanelRenderMode::DirectPreload,
                              .width = content_w,
                              .height = kPreloadMaxHeight,
                              .clip_y_min = clip_y_min,
                              .clip_y_max = clip_y_max,
                              .input = &input,
                          },
                          draw_ctx);
        reg.render_panels({
                              .target = PanelRenderTarget::for_children(active_tab),
                              .mode = PanelRenderMode::DirectPreload,
                              .width = content_w,
                              .height = kPreloadMaxHeight,
                              .clip_y_min = clip_y_min,
                              .clip_y_max = clip_y_max,
                              .input = &input,
                          },
                          draw_ctx);
    }

    bool GuiManager::needsAnimationFrame() const {
        const auto now = std::chrono::steady_clock::now();
        if (cameraThumbnailRefreshDue(now)) {
            if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr)
                rendering->markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
            return true;
        }
        const bool ui_toggle_due = ui_toggle_pending_ || side_dock_toggle_pending_.any() || ui_visibility_resize_active_;
        const bool fullscreen_toggle_due =
            fullscreen_toggle_pending_ && now >= fullscreen_toggle_next_allowed_at_;
        if (ui_toggle_due || fullscreen_toggle_due || interactive_transition_resume_training_ ||
            now < interactive_transition_guard_until_) {
            return true;
        }
        if (isViewportExportLocked())
            return true;
        if (rmlui_manager_.dragPayload())
            return true;
        if (startup_overlay_.needsAnimationFrame())
            return true;
        if (rml_modal_overlay_ && rml_modal_overlay_->needsAnimationFrame())
            return true;
        if (rml_toast_overlay_ && rml_toast_overlay_->needsAnimationFrame())
            return true;
        if (global_context_menu_ && global_context_menu_->needsAnimationFrame())
            return true;
        if (sequencer_ui_.needsAnimationFrame(!ui_hidden_))
            return true;
        if (video_widget_ && video_widget_->isVideoPlaying())
            return true;
        if (ui_layout_settle_frames_ > 0)
            return true;
        if (rml_viewport_overlay_.needsAnimationFrame())
            return true;
        if (rml_menu_bar_.needsAnimationFrame())
            return true;
        if (rightDockRendered() && rml_right_panel_.needsAnimationFrame())
            return true;
        if (panel_layout_.isBottomDockAnimating())
            return true;
        if (rml_bottom_dock_.needsAnimationFrame())
            return true;
        if (!ui_hidden_ && rml_status_bar_.animationFrameDue(now))
            return true;
        if (!python::is_plugin_preload_running() &&
            PanelRegistry::instance().needsAnimationFrameForVisiblePanels(
                panelAnimationVisibility()))
            return true;
        return false;
    }

    std::string GuiManager::describeAnimationDemand() const {
        if (!lfs::core::Logger::get().is_enabled(lfs::core::LogLevel::Performance))
            return {};

        const auto now = std::chrono::steady_clock::now();
        if (last_animation_demand_description_at_ != std::chrono::steady_clock::time_point{} &&
            now - last_animation_demand_description_at_ < std::chrono::seconds(1))
            return animation_demand_description_cache_;

        std::string result;
        const auto add = [&result](const bool active, const std::string_view source) {
            if (!active)
                return;
            if (!result.empty())
                result += ',';
            result += source;
        };

        add(ui_toggle_pending_ || side_dock_toggle_pending_.any() || ui_visibility_resize_active_, "ui_visibility");
        add(cameraThumbnailRefreshDue(now), "camera_thumbnails");
        add(fullscreen_toggle_pending_ && now >= fullscreen_toggle_next_allowed_at_,
            "fullscreen_toggle");
        add(interactive_transition_resume_training_ || now < interactive_transition_guard_until_,
            "interactive_transition");
        add(isViewportExportLocked(), "viewport_export");
        add(static_cast<bool>(rmlui_manager_.dragPayload()), "drag_payload");
        add(startup_overlay_.needsAnimationFrame(), "startup_overlay");
        if (rml_modal_overlay_) {
            if (const auto modal_demand = rml_modal_overlay_->animationDemandDescription();
                !modal_demand.empty()) {
                if (!result.empty())
                    result += ',';
                result += modal_demand;
            }
        }
        add(rml_toast_overlay_ && rml_toast_overlay_->needsAnimationFrame(), "toast_overlay");
        add(global_context_menu_ && global_context_menu_->needsAnimationFrame(), "context_menu");
        add(video_widget_ && video_widget_->isVideoPlaying(), "video");
        add(ui_layout_settle_frames_ > 0, "layout_settle");
        add(rml_viewport_overlay_.needsAnimationFrame(), "viewport_overlay");
        add(rml_menu_bar_.needsAnimationFrame(), "menu_bar");
        if (const auto right_panel_demand = rml_right_panel_.animationDemandDescription();
            !right_panel_demand.empty()) {
            if (!result.empty())
                result += ',';
            result += right_panel_demand;
        }
        add(panel_layout_.isBottomDockAnimating(), "bottom_dock_anim");
        if (const auto bottom_dock_demand = rml_bottom_dock_.animationDemandDescription();
            !bottom_dock_demand.empty()) {
            if (!result.empty())
                result += ',';
            result += bottom_dock_demand;
        }
        add(!ui_hidden_ && rml_status_bar_.animationFrameDue(now), "status_bar");

        if (!python::is_plugin_preload_running()) {
            const auto panel_sources = PanelRegistry::instance().describeAnimationDemand(
                panelAnimationVisibility());
            if (!panel_sources.empty()) {
                if (!result.empty())
                    result += ',';
                result += "panels=";
                result += panel_sources;
            }
        }

        last_animation_demand_description_at_ = now;
        animation_demand_description_cache_ = result.empty() ? "none" : std::move(result);
        return animation_demand_description_cache_;
    }

    bool GuiManager::needsImmediateAnimationFrame() const {
        return PanelRegistry::instance().needsImmediateAnimationFrameForVisiblePanels(
            panelAnimationVisibility());
    }

    PanelAnimationVisibility GuiManager::panelAnimationVisibility() const {
        return {
            .active_main_tab = panel_layout_.getActiveTab(),
            .ui_visible = !ui_hidden_,
            .right_panel_visible = rightDockRendered(),
            .bottom_dock_visible = panel_layout_.isBottomDockExpanded(),
            .left_dock_visible = panel_layout_.isLeftDockVisible(),
        };
    }

    std::optional<double> GuiManager::secondsUntilNextAnimationFrame(const char** source) const {
        if (source)
            *source = nullptr;

        auto min_delay = [source](std::optional<double> a,
                                  std::optional<double> b,
                                  const char* b_source) -> std::optional<double> {
            if (!a) {
                if (source)
                    *source = b_source;
                return b;
            }
            if (!b)
                return a;
            if (*b < *a) {
                if (source)
                    *source = b_source;
                return b;
            }
            return a;
        };

        std::optional<double> result;
        const auto now = std::chrono::steady_clock::now();

        result = min_delay(result, rmlui_manager_.secondsUntilNativeGeometryFlush(), "external_window_geometry");

        if (!python::is_plugin_preload_running()) {
            result = min_delay(result,
                               PanelRegistry::instance().nextScheduledAnimationDelayForVisiblePanels(
                                   panelAnimationVisibility()),
                               "panels");
        }

        if (rml_modal_overlay_)
            result = min_delay(result, rml_modal_overlay_->secondsUntilNextUpdate(), "modal_overlay");

        result = min_delay(result, rml_viewport_overlay_.nextScheduledUpdateDelay(),
                           "viewport_overlay");
        if (!ui_hidden_)
            result = min_delay(result, rml_status_bar_.secondsUntilAnimationFrame(now), "status_bar");

        if (camera_thumbnail_refresh_pending_.load(std::memory_order_acquire)) {
            const auto due_ns = camera_thumbnail_refresh_due_ns_.load(std::memory_order_acquire);
            const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    now.time_since_epoch())
                                    .count();
            if (due_ns > now_ns) {
                result = min_delay(result,
                                   static_cast<double>(due_ns - now_ns) / 1.0e9,
                                   "camera_thumbnails");
            }
        }

        return result;
    }

    bool GuiManager::isViewportExportLocked() const {
        return (async_tasks_.isExporting() && !async_tasks_.isDragExport()) || async_tasks_.isExportingVideo();
    }

    bool GuiManager::isStartupBlockingInput() const {
        return startup_overlay_.blocksUnderlayInput() || isStartupLoadPending();
    }

    bool GuiManager::isStartupLoadPending() const {
        return viewer_ && viewer_->startupBlocksInput();
    }

    void GuiManager::setStartupPluginLoadState(const bool started,
                                               const bool active,
                                               const float progress,
                                               const std::string& stage) {
        startup_overlay_.setPluginLoadState(started, active, progress, stage);
    }

    void GuiManager::setStartupGpuProgress(const std::optional<GpuProgress> progress) {
        startup_overlay_.setGpuProgress(progress);
    }

    void GuiManager::requestExitConfirmation(
        const bool training_in_progress, const bool extraction_only) {
        exit_confirmation_requested_ = true;
        exit_confirmation_dismissed_ = false;
        lfs::python::set_exit_popup_open(true);
        startup_overlay_.dismiss();
        lfs::core::events::cmd::
            ShowExitConfirmation{
                .training_in_progress = training_in_progress,
                .extraction_only = extraction_only}
                .emit();
        const bool overlay_live =
            rml_modal_overlay_ &&
            (rml_modal_overlay_->isOpen() ||
             rml_modal_overlay_->hasPendingRequest());
        if (!overlay_live) {
            dismissExitConfirmation();
        }
    }

    void GuiManager::openPreferences() {
        openPreferencesPanel();
    }

    std::expected<void, std::string> GuiManager::resetLayout() {
        const auto paths = lfs::core::UserPaths::resolve();
        if (!paths)
            return std::unexpected(lfs::format_for_developer(paths.error()));
        if (const auto backup = paths->resetLayout(); !backup)
            return std::unexpected(lfs::format_for_developer(backup.error()));
        rmlui_manager_.resetNativeWindowGeometry();

        panel_layout_.applyProjectState(PanelLayoutProjectState{});
        auto& registry = PanelRegistry::instance();
        registry.reset_project_state();
        registry.apply_panel_payloads({});
        registry.set_panel_enabled("lfs.preferences", true);
        resetSceneTreeChrome();
        setTabStripScroll(0.0f);

        applyDefaultWindowStates(window_states_);
        show_vram_hud_ = false;
        perf_hud_expanded_ = true;

        LayoutState user_preferences;
        user_preferences.load();
        user_preferences.vram_hud_x = -1.0f;
        user_preferences.vram_hud_y = -1.0f;
        user_preferences.vram_hud_width = -1.0f;
        user_preferences.vram_hud_height = -1.0f;
        user_preferences.vram_hud_active_tab.clear();
        user_preferences.vram_hud_collapsed_paths.clear();
        user_preferences.perf_hud_visible = false;
        user_preferences.perf_hud_expanded = true;
        if (const auto saved = user_preferences.saveUserPreferencesChecked(); !saved)
            return std::unexpected(lfs::format_for_developer(saved.error()));
        return {};
    }

    std::expected<void, std::string> GuiManager::resetWindowState() {
        const auto paths = lfs::core::UserPaths::resolve();
        if (!paths)
            return std::unexpected(lfs::format_for_developer(paths.error()));
        if (const auto backup = paths->resetWindowState(); !backup)
            return std::unexpected(lfs::format_for_developer(backup.error()));

        auto* const window_manager = viewer_ ? viewer_->getWindowManager() : nullptr;
        if (!window_manager)
            return std::unexpected(std::string(LOC("preferences.window_manager_unavailable")));
        if (!window_manager->resetPersistentWindowState())
            return std::unexpected(std::string(LOC("preferences.window_state_reset_failed")));
        rmlui_manager_.resetNativeWindowGeometry();
        return {};
    }

    void GuiManager::dismissExitConfirmation() {
        exit_confirmation_dismissed_ = true;
        lfs::python::set_exit_popup_open(false);
    }

    void GuiManager::noteExitPopupMirror(const bool open) {
        if (!open) {
            exit_confirmation_dismissed_ = true;
        }
    }

    bool GuiManager::isExitConfirmationPending() const {
        return exit_confirmation_requested_ &&
               !exit_confirmation_dismissed_;
    }

} // namespace lfs::vis::gui
