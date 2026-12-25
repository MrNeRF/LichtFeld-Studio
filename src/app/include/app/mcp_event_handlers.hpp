/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "app/mcp_media_tools.hpp"
#include "core/event_bridge/scoped_handler.hpp"
#include "core/events.hpp"
#include "core/nodes/events.hpp"
#include "core/path_utils.hpp"
#include "core/training_progress_json.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

namespace lfs::app {

    enum class McpEventStreamKind {
        RuntimeJournal,
        SubscriptionQueue,
    };

    inline constexpr std::array<std::string_view, 35> kMcpRuntimeEventTypes = {
        "media.extract.started",
        "media.extract.progress",
        "media.extract.completed",
        "media.extract.failed",
        "media.extract.cancelled",
        "nodes.evaluation.started",
        "nodes.evaluation.progress",
        "nodes.evaluation.completed",
        "nodes.evaluation.failed",
        "shader.compile.started",
        "shader.compile.completed",
        "shader.compile.failed",
        "shader.bindings.changed",
        "shader.applied",
        "editor.started",
        "editor.completed",
        "scene.loaded",
        "scene.cleared",
        "selection.changed",
        "training.started",
        "training.progress",
        "training.paused",
        "training.resumed",
        "training.completed",
        "training.stopped",
        "dataset.load_started",
        "dataset.load_progress",
        "dataset.load_completed",
        "export.completed",
        "export.failed",
        "video_export.completed",
        "video_export.failed",
        "mesh2splat.completed",
        "mesh2splat.failed",
        "disk_space.save_failed",
    };

    inline constexpr std::array<std::string_view, 41> kMcpSubscriptionEventTypes = {
        "media.extract.started",
        "media.extract.progress",
        "media.extract.completed",
        "media.extract.failed",
        "media.extract.cancelled",
        "nodes.evaluation.started",
        "nodes.evaluation.progress",
        "nodes.evaluation.completed",
        "nodes.evaluation.failed",
        "shader.compile.started",
        "shader.compile.completed",
        "shader.compile.failed",
        "shader.bindings.changed",
        "shader.applied",
        "editor.started",
        "editor.completed",
        "scene.loaded",
        "scene.cleared",
        "scene.changed",
        "scene.node_added",
        "scene.node_removed",
        "scene.node_reparented",
        "selection.changed",
        "training.started",
        "training.progress",
        "training.paused",
        "training.resumed",
        "training.completed",
        "training.stopped",
        "dataset.load_started",
        "dataset.load_progress",
        "dataset.load_completed",
        "render.frame",
        "keyframes.changed",
        "export.completed",
        "export.failed",
        "video_export.completed",
        "video_export.failed",
        "mesh2splat.completed",
        "mesh2splat.failed",
        "disk_space.save_failed",
    };

    inline const char* mcp_export_format_name(const core::ExportFormat format) {
        switch (format) {
        case core::ExportFormat::PLY:
            return "ply";
        case core::ExportFormat::SOG:
            return "sog";
        case core::ExportFormat::SSOG:
            return "ssog";
        case core::ExportFormat::SPZ:
            return "spz";
        case core::ExportFormat::GLB:
            return "glb";
        case core::ExportFormat::HTML_VIEWER:
            return "html";
        case core::ExportFormat::USD:
            return "usd";
        case core::ExportFormat::NUREC_USDZ:
            return "usdz_nurec";
        case core::ExportFormat::RAD:
            return "rad";
        case core::ExportFormat::COLMAP:
            return "colmap";
        case core::ExportFormat::TRIGSBIN:
            return "trigsbin";
        case core::ExportFormat::SCHEMATIC:
            return "schematic";
        case core::ExportFormat::ASOG:
            return "asog";
        case core::ExportFormat::GALLERY_SCENE:
        case core::ExportFormat::GALLERY_SOG:
        case core::ExportFormat::GALLERY_SSOG:
        case core::ExportFormat::GALLERY_SPZ:
            return "licht";
        }
        return "unknown";
    }

    inline nlohmann::json mcp_runtime_event_types_json() {
        nlohmann::json event_types = nlohmann::json::array();
        for (const auto type : kMcpRuntimeEventTypes) {
            event_types.push_back(type);
        }
        return event_types;
    }

    inline nlohmann::json mcp_subscription_event_types_json() {
        nlohmann::json event_types = nlohmann::json::array();
        for (const auto type : kMcpSubscriptionEventTypes) {
            event_types.push_back(type);
        }
        return event_types;
    }

    inline bool is_mcp_runtime_event_type(const std::string_view type) {
        return std::find(kMcpRuntimeEventTypes.begin(), kMcpRuntimeEventTypes.end(), type) !=
               kMcpRuntimeEventTypes.end();
    }

    template <typename PublishFn>
    void register_mcp_event_handlers(event::ScopedHandler& handlers,
                                     const McpEventStreamKind kind,
                                     PublishFn&& publish) {
        auto publisher = std::make_shared<std::decay_t<PublishFn>>(std::forward<PublishFn>(publish));
        handlers.subscribe<MediaExtractEvent>([publisher](const auto& event) {
            std::invoke(*publisher, "media.extract." + event.phase, event.data);
        });
        handlers.subscribe<lfs::nodes::EvaluationEvent>([publisher](const auto& event) {
            std::invoke(*publisher, "nodes.evaluation." + event.phase,
                        nlohmann::json{{"job_id", "nodes.evaluate"}, {"generation", event.generation}, {"target", event.target}, {"node", event.node}, {"label", event.label}, {"completed", event.completed}, {"total", event.total}, {"ok", event.ok}});
        });
        auto register_handler = [&handlers, publisher]<typename Event, typename Builder>(
                                    std::string_view type,
                                    Builder&& builder) {
            handlers.subscribe<Event>(
                [publisher, type = std::string(type), builder = std::forward<Builder>(builder)](const Event& event) mutable {
                    std::invoke(*publisher, type, builder(event));
                });
        };

        register_handler.template operator()<core::events::state::EditorScriptStarted>("editor.started", [](const auto& event) {
            return nlohmann::json{
                {"path", core::path_to_utf8(event.path)},
                {"code_chars", static_cast<int64_t>(event.code_chars)},
            };
        });
        register_handler.template operator()<core::events::state::EditorScriptCompleted>("editor.completed", [](const auto& event) {
            return nlohmann::json{
                {"path", core::path_to_utf8(event.path)},
                {"code_chars", static_cast<int64_t>(event.code_chars)},
                {"output_chars", static_cast<int64_t>(event.output_chars)},
                {"success", event.success},
                {"interrupted", event.interrupted},
            };
        });
        register_handler.template operator()<core::events::state::SceneLoaded>("scene.loaded", [](const auto& event) {
            return nlohmann::json{
                {"path", core::path_to_utf8(event.path)},
                {"type", static_cast<int>(event.type)},
                {"num_gaussians", static_cast<int64_t>(event.num_gaussians)},
                {"checkpoint_iteration", event.checkpoint_iteration},
            };
        });
        register_handler.template operator()<core::events::state::SceneCleared>("scene.cleared", [](const auto&) {
            return nlohmann::json::object();
        });
        register_handler.template operator()<core::events::state::SelectionChanged>("selection.changed", [](const auto& event) {
            return nlohmann::json{
                {"has_selection", event.has_selection},
                {"count", event.count},
            };
        });
        register_handler.template operator()<core::events::state::TrainingStarted>("training.started", [](const auto& event) {
            return nlohmann::json{{"total_iterations", event.total_iterations}};
        });
        register_handler.template operator()<core::events::state::TrainingProgress>("training.progress", [](const auto& event) {
            return nlohmann::json(event);
        });
        register_handler.template operator()<core::events::state::TrainingPaused>("training.paused", [](const auto& event) {
            return nlohmann::json{{"iteration", event.iteration}};
        });
        register_handler.template operator()<core::events::state::TrainingResumed>("training.resumed", [](const auto& event) {
            return nlohmann::json{{"iteration", event.iteration}};
        });
        register_handler.template operator()<core::events::state::TrainingCompleted>("training.completed", [](const auto& event) {
            nlohmann::json payload{
                {"iteration", event.iteration},
                {"final_loss", event.final_loss},
                {"elapsed_seconds", event.elapsed_seconds},
                {"success", event.success},
                {"user_stopped", event.user_stopped},
            };
            if (event.error) {
                payload["error"] = *event.error;
            }
            if (event.error_info) {
                payload["error_info"] = *event.error_info;
            }
            return payload;
        });
        register_handler.template operator()<core::events::state::TrainingStopped>("training.stopped", [](const auto& event) {
            return nlohmann::json{
                {"iteration", event.iteration},
                {"user_requested", event.user_requested},
            };
        });
        register_handler.template operator()<core::events::state::DatasetLoadStarted>("dataset.load_started", [](const auto& event) {
            return nlohmann::json{{"path", core::path_to_utf8(event.path)}};
        });
        register_handler.template operator()<core::events::state::DatasetLoadProgress>("dataset.load_progress", [](const auto& event) {
            return nlohmann::json{
                {"path", core::path_to_utf8(event.path)},
                {"progress", event.progress},
                {"step", event.step},
            };
        });
        register_handler.template operator()<core::events::state::DatasetLoadCompleted>("dataset.load_completed", [](const auto& event) {
            nlohmann::json payload{
                {"path", core::path_to_utf8(event.path)},
                {"success", event.success},
                {"num_images", static_cast<int64_t>(event.num_images)},
                {"num_points", static_cast<int64_t>(event.num_points)},
            };
            if (event.error) {
                payload["error"] = *event.error;
            }
            return payload;
        });
        register_handler.template operator()<core::events::state::ExportCompleted>("export.completed", [](const auto& event) {
            return nlohmann::json{
                {"path", core::path_to_utf8(event.path)},
                {"format", mcp_export_format_name(event.format)},
            };
        });
        register_handler.template operator()<core::events::state::ExportFailed>("export.failed", [](const auto& event) {
            nlohmann::json payload{{"error", event.error}};
            if (event.error_info) {
                payload["error_info"] = *event.error_info;
            }
            return payload;
        });
        register_handler.template operator()<core::events::state::VideoExportCompleted>("video_export.completed", [](const auto& event) {
            return nlohmann::json{
                {"path", core::path_to_utf8(event.path)},
                {"total_frames", event.total_frames},
            };
        });
        register_handler.template operator()<core::events::state::VideoExportFailed>("video_export.failed", [](const auto& event) {
            return nlohmann::json{{"error", event.error}};
        });
        register_handler.template operator()<core::events::state::Mesh2SplatCompleted>("mesh2splat.completed", [](const auto& event) {
            return nlohmann::json{
                {"source_name", event.source_name},
                {"node_name", event.node_name},
                {"num_gaussians", static_cast<int64_t>(event.num_gaussians)},
            };
        });
        register_handler.template operator()<core::events::state::Mesh2SplatFailed>("mesh2splat.failed", [](const auto& event) {
            return nlohmann::json{{"error", event.error}};
        });
        register_handler.template operator()<core::events::state::DiskSpaceSaveFailed>("disk_space.save_failed", [](const auto& event) {
            return nlohmann::json{
                {"iteration", event.iteration},
                {"path", core::path_to_utf8(event.path)},
                {"error", event.error},
                {"required_bytes", static_cast<int64_t>(event.required_bytes)},
                {"available_bytes", static_cast<int64_t>(event.available_bytes)},
                {"is_disk_space_error", event.is_disk_space_error},
            };
        });

        if (kind != McpEventStreamKind::SubscriptionQueue) {
            return;
        }

        register_handler.template operator()<core::events::state::SceneChanged>("scene.changed", [](const auto& event) {
            return nlohmann::json{{"mutation_flags", event.mutation_flags}};
        });
        register_handler.template operator()<core::events::state::PLYAdded>("scene.node_added", [](const auto& event) {
            return nlohmann::json{
                {"name", event.name},
                {"uuid", event.uuid.to_string()},
                {"node_gaussians", static_cast<int64_t>(event.node_gaussians)},
                {"total_gaussians", static_cast<int64_t>(event.total_gaussians)},
                {"is_visible", event.is_visible},
                {"parent_name", event.parent_name},
                {"is_group", event.is_group},
                {"node_type", event.node_type},
            };
        });
        register_handler.template operator()<core::events::state::PLYRemoved>("scene.node_removed", [](const auto& event) {
            return nlohmann::json{
                {"name", event.name},
                {"uuid", event.uuid.to_string()},
                {"children_kept", event.children_kept},
                {"parent_of_removed", event.parent_of_removed},
            };
        });
        register_handler.template operator()<core::events::state::NodeReparented>("scene.node_reparented", [](const auto& event) {
            return nlohmann::json{
                {"name", event.name},
                {"old_parent", event.old_parent},
                {"new_parent", event.new_parent},
            };
        });
        register_handler.template operator()<core::events::state::FrameRendered>("render.frame", [](const auto& event) {
            return nlohmann::json{
                {"render_ms", event.render_ms},
                {"fps", event.fps},
                {"num_gaussians", event.num_gaussians},
            };
        });
        register_handler.template operator()<core::events::state::KeyframeListChanged>("keyframes.changed", [](const auto& event) {
            return nlohmann::json{{"count", static_cast<int64_t>(event.count)}};
        });
    }

} // namespace lfs::app
