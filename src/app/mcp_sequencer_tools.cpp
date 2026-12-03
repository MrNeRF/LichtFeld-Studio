/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/include/app/mcp_sequencer_tools.hpp"

#include "app/include/app/mcp_app_utils.hpp"
#include "app/include/app/view_info_json.hpp"
#include "core/error_envelope.hpp"
#include "mcp/mcp_tools.hpp"
#include "python/python_runtime.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "sequencer/keyframe.hpp"
#include "visualizer/ipc/view_context.hpp"
#include "visualizer/sequencer/sequencer_controller.hpp"
#include "visualizer/visualizer.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <format>
#include <optional>
#include <string>

#include <glm/glm.hpp>

namespace lfs::app {

    namespace {

        using json = nlohmann::json;
        using mcp::McpTool;

        json number_array_schema(const std::string& description) {
            return json{{"type", "array"}, {"minItems", 3}, {"maxItems", 3}, {"items", json{{"type", "number"}}}, {"description", description}};
        }

        json vec3_to_json(const glm::vec3& value) {
            return json::array({value.x, value.y, value.z});
        }

        std::expected<std::optional<glm::vec3>, std::string> optional_vec3_arg(const json& args, const char* key) {
            if (!args.contains(key) || args[key].is_null())
                return std::optional<glm::vec3>{};

            const auto& value = args[key];
            if (!value.is_array() || value.size() != 3 ||
                !std::ranges::all_of(value, [](const json& item) { return item.is_number(); }))
                return std::unexpected(std::format("Field '{}' must be a 3-element number array (got {})", key, value.dump()));
            const glm::vec3 result(value[0].get<float>(), value[1].get<float>(), value[2].get<float>());
            if (!std::isfinite(result.x) || !std::isfinite(result.y) || !std::isfinite(result.z))
                return std::unexpected(std::format("Field '{}' must contain finite float values (got {})", key, value.dump()));
            return result;
        }

        std::optional<std::string> view_vectors_error(const glm::vec3& eye, const glm::vec3& target) {
            constexpr float max_coordinate = 1.0e20f;
            const auto coordinate_ok = [](const glm::vec3& value) {
                constexpr float limit = 1.0e20f;
                return std::abs(value.x) <= limit && std::abs(value.y) <= limit && std::abs(value.z) <= limit;
            };
            if (!coordinate_ok(eye) || !coordinate_ok(target))
                return std::format("Camera eye and target coordinates must be within +/-{}", max_coordinate);
            const glm::vec3 direction = target - eye;
            if (!std::isfinite(glm::length(direction)) || glm::length(direction) <= 1.0e-6f)
                return "Camera eye and target must not coincide";
            return std::nullopt;
        }

        std::optional<std::string> explicit_up_error(const glm::vec3& eye, const glm::vec3& target,
                                                     const glm::vec3& up) {
            const float up_length = glm::length(up);
            if (!std::isfinite(up_length) || up_length <= 1.0e-6f)
                return "Camera up vector must have finite length greater than 1e-6";
            const glm::vec3 forward = glm::normalize(target - eye);
            if (glm::length(glm::cross(forward, up / up_length)) <= 1.0e-6f)
                return "Camera up vector must not be parallel to the view direction";
            return std::nullopt;
        }

        const char* keyframe_easing_name(const uint8_t easing) {
            switch (easing) {
            case 0: return "linear";
            case 1: return "ease_in";
            case 2: return "ease_out";
            case 3: return "ease_in_out";
            default: return "unknown";
            }
        }

        json keyframe_json(const sequencer::Keyframe& keyframe, const int64_t visible_index) {
            return json{
                {"name", "Keyframe " + std::to_string(visible_index + 1)},
                {"id", keyframe.id},
                {"time", keyframe.time},
                {"position", vec3_to_json(keyframe.position)},
                {"rotation_quat", json::array({keyframe.rotation.w, keyframe.rotation.x, keyframe.rotation.y, keyframe.rotation.z})},
                {"focal_length_mm", keyframe.focal_length_mm},
                {"easing", keyframe.easing},
                {"easing_name", keyframe_easing_name(static_cast<uint8_t>(keyframe.easing))},
            };
        }

        std::expected<vis::SequencerController*, std::string> ensure_ready_controller(const SequencerToolBackend& backend) {
            if (backend.ensure_ready) {
                auto ready = backend.ensure_ready();
                if (!ready)
                    return std::unexpected(ready.error());
            }

            if (!backend.controller)
                return std::unexpected("Sequencer controller backend is unavailable");

            auto* const controller = backend.controller();
            if (!controller)
                return std::unexpected("Sequencer controller not initialized");

            return controller;
        }

        std::expected<std::optional<size_t>, std::string> resolve_optional_sequencer_keyframe_command_index(
            const json& args,
            const SequencerToolBackend& backend) {
            auto controller = ensure_ready_controller(backend);
            if (!controller)
                return std::unexpected(controller.error());

            const auto& timeline = (*controller)->timeline();
            if (args.contains("keyframe_id")) {
                const auto keyframe_id = args["keyframe_id"].get<sequencer::KeyframeId>();
                if (const auto keyframe_index = timeline.findKeyframeIndex(keyframe_id); keyframe_index.has_value()) {
                    const auto* const keyframe = timeline.getKeyframe(*keyframe_index);
                    if (keyframe && !keyframe->is_loop_point)
                        return std::optional<size_t>(*keyframe_index);
                }
                return std::unexpected("Keyframe id not found: " + std::to_string(keyframe_id));
            }

            return std::optional<size_t>{};
        }

        std::expected<size_t, std::string> resolve_required_sequencer_keyframe_command_index(
            const json& args,
            const SequencerToolBackend& backend) {
            auto resolved = resolve_optional_sequencer_keyframe_command_index(args, backend);
            if (!resolved)
                return std::unexpected(resolved.error());
            if (!resolved->has_value())
                return std::unexpected("Missing keyframe_id");
            return **resolved;
        }

        json sequencer_state_json(const SequencerToolBackend& backend, const vis::SequencerController& controller) {
            const auto& timeline = controller.timeline();
            const bool has_ply_sequence = controller.hasPlySequence();
            const bool has_any_timeline_state =
                timeline.realKeyframeCount() > 0 || timeline.hasAnimationClip() || timeline.revealClip().has_value() || has_ply_sequence;
            json keyframe_list = json::array();
            int64_t visible_index = 0;
            for (const auto& keyframe : timeline.keyframes()) {
                if (keyframe.is_loop_point)
                    continue;
                keyframe_list.push_back(keyframe_json(keyframe, visible_index));
                ++visible_index;
            }

            const auto* const ui_state = backend.ui_state ? backend.ui_state() : nullptr;
            json result = json{
                {"success", true},
                {"visible", backend.is_visible ? backend.is_visible() : false},
                {"has_keyframes", has_any_timeline_state},
                {"playback_speed", controller.playbackSpeed()},
                {"has_ply_sequence", has_ply_sequence},
                {"ply_sequence_node", has_ply_sequence ? controller.plySequence()->node_name : ""},
                {"ply_sequence_uuid", has_ply_sequence ? controller.plySequence()->node_uuid.to_string() : ""},
                {"ply_sequence_fps", controller.plySequenceFps()},
                {"ply_sequence_frame_count", has_ply_sequence ? controller.plySequence()->frames.size() : 0},
                {"show_camera_path", ui_state ? ui_state->show_camera_path : true},
                {"follow_playback", ui_state ? ui_state->follow_playback : false},
                {"camera_width", ui_state ? ui_state->camera_width : 16},
                {"camera_height", ui_state ? ui_state->camera_height : 9},
                {"video_framerate_numerator", ui_state ? ui_state->framerate : 30},
                {"video_framerate_denominator", ui_state ? ui_state->framerate_denominator : 1},
                {"export_fit", ui_state ? ui_state->export_fit : 0},
                {"keyframe_count", keyframe_list.size()},
                {"keyframes", keyframe_list},
            };
            result["selected_keyframe_id"] = controller.selectedKeyframeId()
                                                 ? json(*controller.selectedKeyframeId())
                                                 : json(nullptr);
            result["ply_sequence_current_frame"] = controller.currentPlySequenceFrameIndex()
                                                       ? json(*controller.currentPlySequenceFrameIndex())
                                                       : json(nullptr);
            if (backend.ply_sequence_status) {
                const std::string status = backend.ply_sequence_status();
                if (!status.empty()) {
                    if (auto parsed = json::parse(status, nullptr, false); !parsed.is_discarded())
                        result["ply_player"] = std::move(parsed);
                }
            }
            return result;
        }

        void apply_camera_args(
            const std::optional<glm::vec3>& eye,
            const std::optional<glm::vec3>& target,
            const std::optional<glm::vec3>& up,
            const std::optional<float>& fov) {
            if (eye && target) {
                const glm::vec3 up_value = up.value_or(glm::vec3(0.0f, 1.0f, 0.0f));
                vis::apply_set_view(vis::SetViewParams{
                    .eye = {eye->x, eye->y, eye->z},
                    .target = {target->x, target->y, target->z},
                    .up = {up_value.x, up_value.y, up_value.z},
                });
            }
            if (fov)
                vis::apply_set_fov(*fov);
        }

    } // namespace

    void register_gui_sequencer_tools(
        mcp::ToolRegistry& registry,
        vis::Visualizer* viewer,
        SequencerToolBackend backend) {
        assert(viewer);

        registry.register_tool(
            McpTool{
                .name = "sequencer.get",
                .description = "Inspect sequencer visibility, selected keyframe, and stable keyframe IDs",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [viewer, backend](const json&) -> json {
                return post_and_wait(viewer, [backend]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};
                    return sequencer_state_json(backend, **controller);
                });
            });

        registry.register_tool(
            McpTool{.name = "sequencer.reveal_get",
                    .description = "Read the live sequencer reveal clip",
                    .input_schema = {.type = "object", .properties = json::object(), .required = {}},
                    .metadata =
                        {.category = "sequencer", .kind = "query", .runtime = "gui", .thread_affinity = "gui_thread"}},
            [viewer, backend](const json&) -> json {
                return post_and_wait(viewer, [backend]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};
                    const auto& clip = (*controller)->timeline().revealClip();
                    return json{{"success", true}, {"reveal", clip ? clip->toJson() : json(nullptr)}};
                });
            });

        registry.register_tool(McpTool{.name = "sequencer.reveal_set",
                                       .description = "Set the live sequencer reveal clip",
                                       .input_schema = {.type = "object",
                                                        .properties = json{{"start", {{"type", "number"}}},
                                                                           {"end", {{"type", "number"}}},
                                                                           {"softness", {{"type", "number"}}},
                                                                           {"effect", {{"type", "integer"}}},
                                                                           {"shader_id", {{"type", "string"}}}},
                                                        .required = {"start", "end", "softness", "effect"}},
                                       .metadata = {.category = "sequencer",
                                                    .kind = "mutation",
                                                    .runtime = "gui",
                                                    .thread_affinity = "gui_thread"}},
                               [viewer, backend](const json& args) -> json {
                                   const auto clip = sequencer::RevealClip::fromJson(args);
                                   if (!clip)
                                       return json{{"error", core::to_wire_envelope(clip.error())}};
                                   return post_and_wait(viewer, [backend, clip = *clip]() -> json {
                                       auto controller = ensure_ready_controller(backend);
                                       if (!controller)
                                           return json{{"error", controller.error()}};
                                       if (auto changed = (*controller)->setRevealClip(clip); !changed)
                                           return json{{"error", core::to_wire_envelope(changed.error())}};
                                       return json{{"success", true}};
                                   });
                               });

        registry.register_tool(
            McpTool{.name = "sequencer.reveal_remove",
                    .description = "Remove the live sequencer reveal clip",
                    .input_schema = {.type = "object", .properties = json::object(), .required = {}},
                    .metadata = {.category = "sequencer",
                                 .kind = "mutation",
                                 .runtime = "gui",
                                 .thread_affinity = "gui_thread"}},
            [viewer, backend](const json&) -> json {
                return post_and_wait(viewer, [backend]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};
                    if (auto removed = (*controller)->setRevealClip(std::nullopt); !removed)
                        return json{{"error", core::to_wire_envelope(removed.error())}};
                    return json{{"success", true}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "sequencer.add_keyframe",
                .description = "Add a keyframe at the current viewport camera, optionally setting the camera first",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"time", json{{"type", "number"}, {"description", "Keyframe time in seconds; defaults to the playhead. Times past the clip duration extend it, which scrubbing cannot reach."}}},
                        {"eye", number_array_schema("Optional camera eye position [x,y,z]")},
                        {"target", number_array_schema("Optional camera target [x,y,z]")},
                        {"up", number_array_schema("Optional camera up vector [x,y,z]")},
                        {"fov_degrees", json{{"type", "number"}, {"description", "Optional camera FOV override"}}},
                        {"show_sequencer", json{{"type", "boolean"}, {"description", "Show the sequencer panel before operating (default: true)"}}}},
                    .required = {}}},
            [viewer, backend](const json& args) -> json {
                auto eye = optional_vec3_arg(args, "eye");
                if (!eye)
                    return json{{"error", eye.error()}};
                auto target = optional_vec3_arg(args, "target");
                if (!target)
                    return json{{"error", target.error()}};
                auto up = optional_vec3_arg(args, "up");
                if (!up)
                    return json{{"error", up.error()}};
                if (eye->has_value() != target->has_value())
                    return json{{"error", "Fields 'eye' and 'target' must either both be provided or both be omitted"}};
                if (eye->has_value()) {
                    if (auto error = view_vectors_error(**eye, **target))
                        return mcp::invalid_argument_result(*error, "eye");
                    if (up->has_value()) {
                        if (auto error = explicit_up_error(**eye, **target, **up))
                            return mcp::invalid_argument_result(*error, "up");
                    }
                }

                const std::optional<float> fov = args.contains("fov_degrees")
                                                     ? std::optional<float>(args["fov_degrees"].get<float>())
                                                     : std::nullopt;
                const bool has_time = args.contains("time") && !args["time"].is_null();
                const std::optional<float> time = has_time
                                                      ? std::optional<float>(args["time"].get<float>())
                                                      : std::nullopt;
                if (time && *time < 0.0f)
                    return json{{"error", "Field 'time' must not be negative"}};
                const bool show_sequencer = args.value("show_sequencer", true);

                return post_and_wait(viewer, [backend, eye = *eye, target = *target, up = *up, fov, time, show_sequencer]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};

                    if (show_sequencer && backend.set_visible)
                        backend.set_visible(true);
                    apply_camera_args(eye, target, up, fov);
                    if (backend.add_keyframe)
                        backend.add_keyframe(time);
                    return sequencer_state_json(backend, **controller);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "sequencer.update_keyframe",
                .description = "Update the selected keyframe, optionally selecting it and/or setting the viewport camera first",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"keyframe_id", json{{"type", "integer"}, {"description", "Stable keyframe id to select before updating"}}},
                        {"eye", number_array_schema("Optional camera eye position [x,y,z]")},
                        {"target", number_array_schema("Optional camera target [x,y,z]")},
                        {"up", number_array_schema("Optional camera up vector [x,y,z]")},
                        {"fov_degrees", json{{"type", "number"}, {"description", "Optional camera FOV override"}}},
                        {"show_sequencer", json{{"type", "boolean"}, {"description", "Show the sequencer panel before operating (default: true)"}}}},
                    .required = {}}},
            [viewer, backend](const json& args) -> json {
                auto eye = optional_vec3_arg(args, "eye");
                if (!eye)
                    return json{{"error", eye.error()}};
                auto target = optional_vec3_arg(args, "target");
                if (!target)
                    return json{{"error", target.error()}};
                auto up = optional_vec3_arg(args, "up");
                if (!up)
                    return json{{"error", up.error()}};
                if (eye->has_value() != target->has_value())
                    return json{{"error", "Fields 'eye' and 'target' must either both be provided or both be omitted"}};
                if (eye->has_value()) {
                    if (auto error = view_vectors_error(**eye, **target))
                        return mcp::invalid_argument_result(*error, "eye");
                    if (up->has_value()) {
                        if (auto error = explicit_up_error(**eye, **target, **up))
                            return mcp::invalid_argument_result(*error, "up");
                    }
                }

                const std::optional<float> fov = args.contains("fov_degrees")
                                                     ? std::optional<float>(args["fov_degrees"].get<float>())
                                                     : std::nullopt;
                const bool show_sequencer = args.value("show_sequencer", true);

                return post_and_wait(viewer, [backend, args, eye = *eye, target = *target, up = *up, fov, show_sequencer]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};

                    const auto keyframe_index = resolve_optional_sequencer_keyframe_command_index(args, backend);
                    if (!keyframe_index)
                        return json{{"error", keyframe_index.error()}};

                    if (show_sequencer && backend.set_visible)
                        backend.set_visible(true);
                    if (keyframe_index->has_value() && backend.select_keyframe)
                        backend.select_keyframe(**keyframe_index);
                    apply_camera_args(eye, target, up, fov);
                    if (backend.update_selected_keyframe)
                        backend.update_selected_keyframe();
                    return sequencer_state_json(backend, **controller);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "sequencer.select_keyframe",
                .description = "Select a keyframe in the shared sequencer timeline",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"keyframe_id", json{{"type", "integer"}, {"description", "Stable keyframe id"}}},
                        {"show_sequencer", json{{"type", "boolean"}, {"description", "Show the sequencer panel before operating (default: true)"}}}},
                    .required = {"keyframe_id"}}},
            [viewer, backend](const json& args) -> json {
                const bool show_sequencer = args.value("show_sequencer", true);

                return post_and_wait(viewer, [backend, args, show_sequencer]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};

                    const auto keyframe_index = resolve_required_sequencer_keyframe_command_index(args, backend);
                    if (!keyframe_index)
                        return json{{"error", keyframe_index.error()}};
                    if (show_sequencer && backend.set_visible)
                        backend.set_visible(true);
                    if (backend.select_keyframe)
                        backend.select_keyframe(*keyframe_index);
                    return sequencer_state_json(backend, **controller);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "sequencer.go_to_keyframe",
                .description = "Move the viewport camera to a sequencer keyframe",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"keyframe_id", json{{"type", "integer"}, {"description", "Stable keyframe id"}}},
                        {"show_sequencer", json{{"type", "boolean"}, {"description", "Show the sequencer panel before operating (default: true)"}}}},
                    .required = {"keyframe_id"}}},
            [viewer, backend](const json& args) -> json {
                const bool show_sequencer = args.value("show_sequencer", true);

                return post_and_wait(viewer, [backend, args, show_sequencer]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};

                    const auto keyframe_index = resolve_required_sequencer_keyframe_command_index(args, backend);
                    if (!keyframe_index)
                        return json{{"error", keyframe_index.error()}};
                    if (show_sequencer && backend.set_visible)
                        backend.set_visible(true);
                    if (backend.go_to_keyframe)
                        backend.go_to_keyframe(*keyframe_index);

                    json result = sequencer_state_json(backend, **controller);
                    const auto info = vis::get_current_view_info();
                    if (info)
                        result["camera"] = view_info_json(*info)["camera"];
                    return result;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "sequencer.delete_keyframe",
                .description = "Delete a keyframe from the shared sequencer timeline",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"keyframe_id", json{{"type", "integer"}, {"description", "Stable keyframe id"}}}},
                    .required = {"keyframe_id"}}},
            [viewer, backend](const json& args) -> json {
                return post_and_wait(viewer, [backend, args]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};

                    const auto keyframe_index = resolve_required_sequencer_keyframe_command_index(args, backend);
                    if (!keyframe_index)
                        return json{{"error", keyframe_index.error()}};

                    if (backend.delete_keyframe)
                        backend.delete_keyframe(*keyframe_index);
                    return sequencer_state_json(backend, **controller);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "sequencer.set_easing",
                .description = "Set the easing mode for a keyframe",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"keyframe_id", json{{"type", "integer"}, {"description", "Stable keyframe id"}}},
                        {"easing", json{{"oneOf", json::array({json{{"type", "integer"}},
                                                               json{{"type", "string"}, {"enum", json::array({"linear", "ease_in", "ease_out", "ease_in_out"})}}})},
                                        {"minimum", 0},
                                        {"maximum", 3},
                                        {"description", "Easing mode as integer or name"}}}},
                    .required = {"keyframe_id", "easing"}}},
            [viewer, backend](const json& args) -> json {
                int easing = 0;
                if (args["easing"].is_string()) {
                    const std::string value = args["easing"].get<std::string>();
                    if (value == "linear")
                        easing = 0;
                    else if (value == "ease_in")
                        easing = 1;
                    else if (value == "ease_out")
                        easing = 2;
                    else if (value == "ease_in_out")
                        easing = 3;
                    else
                        return json{{"error", "Unsupported easing mode: " + value}};
                } else {
                    easing = args["easing"].get<int>();
                }

                return post_and_wait(viewer, [backend, args, easing]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};

                    const auto keyframe_index = resolve_required_sequencer_keyframe_command_index(args, backend);
                    if (!keyframe_index)
                        return json{{"error", keyframe_index.error()}};

                    if (backend.set_keyframe_easing)
                        backend.set_keyframe_easing(*keyframe_index, easing);
                    return sequencer_state_json(backend, **controller);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "sequencer.play_pause",
                .description = "Toggle sequencer playback",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [viewer, backend](const json&) -> json {
                return post_and_wait(viewer, [backend]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};

                    if (backend.play_pause)
                        backend.play_pause();
                    json result = sequencer_state_json(backend, **controller);
                    result["toggled"] = true;
                    return result;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "sequencer.clear",
                .description = "Clear all sequencer keyframes",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [viewer, backend](const json&) -> json {
                return post_and_wait(viewer, [backend]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};

                    if (backend.clear)
                        backend.clear();
                    return sequencer_state_json(backend, **controller);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "sequencer.save_path",
                .description = "Save the sequencer camera path to JSON",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Destination JSON path"}}}},
                    .required = {"path"}}},
            [viewer, backend](const json& args) -> json {
                const std::string path = args["path"].get<std::string>();

                return post_and_wait(viewer, [backend, path]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};

                    const bool saved = backend.save_path && backend.save_path(path);
                    if (!saved)
                        return json{{"error", "Failed to save camera path"}};

                    json result = sequencer_state_json(backend, **controller);
                    result["path"] = path;
                    return result;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "sequencer.load_path",
                .description = "Load the sequencer camera path from JSON",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Source JSON path"}}},
                        {"show_sequencer", json{{"type", "boolean"}, {"description", "Show the sequencer panel before operating (default: true)"}}}},
                    .required = {"path"}}},
            [viewer, backend](const json& args) -> json {
                const std::string path = args["path"].get<std::string>();
                const bool show_sequencer = args.value("show_sequencer", true);

                return post_and_wait(viewer, [backend, path, show_sequencer]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};

                    if (show_sequencer && backend.set_visible)
                        backend.set_visible(true);

                    const bool loaded = backend.load_path && backend.load_path(path);
                    if (!loaded)
                        return json{{"error", "Failed to load camera path"}};

                    json result = sequencer_state_json(backend, **controller);
                    result["path"] = path;
                    return result;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "sequencer.set_playback_speed",
                .description = "Set the sequencer playback speed multiplier",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"speed", json{{"type", "number"}, {"minimum", 0.1}, {"maximum", 4.0}, {"description", "Playback speed multiplier"}}}},
                    .required = {"speed"}}},
            [viewer, backend](const json& args) -> json {
                const float speed = args["speed"].get<float>();

                return post_and_wait(viewer, [backend, speed]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};

                    if (backend.set_playback_speed)
                        backend.set_playback_speed(speed);
                    return sequencer_state_json(backend, **controller);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "sequencer.load_ply_sequence",
                .description = "Load an ordered PLY frame sequence from a directory for streaming playback",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"directory", json{{"type", "string"}, {"description", "Directory containing ordered .ply frames"}}},
                        {"fps", json{{"type", "number"}, {"minimum", 1}, {"maximum", 240}, {"description", "Playback frame rate (1-240, default 24)"}}},
                        {"append", json{{"type", "boolean"}, {"description", "Add an independent source to the existing primary PLY sequence (default: false)"}}},
                        {"numbered_order", json{{"type", "boolean"}, {"description", "Compare ASCII digit runs in filenames by value, breaking ties by filename order (default: true)"}}},
                        {"show_sequencer", json{{"type", "boolean"}, {"description", "Show the sequencer panel (default: true)"}}}},
                    .required = {"directory"}}},
            [viewer, backend](const json& args) -> json {
                const std::string directory = args["directory"].get<std::string>();
                const float fps = args.value("fps", 24.0f);
                const bool show_sequencer = args.value("show_sequencer", true);

                const bool numbered_order = args.value("numbered_order", true);

                const bool append = args.value("append", false);
                return post_and_wait(viewer, [backend, directory, fps, show_sequencer, numbered_order, append]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};

                    if (show_sequencer && backend.set_visible)
                        backend.set_visible(true);
                    if (!backend.load_ply_sequence)
                        return json{{"error", "load_ply_sequence backend unavailable"}};
                    if (const auto loaded = backend.load_ply_sequence(directory, fps, numbered_order, append); !loaded)
                        return json{{"error", loaded.error().user_message()}};

                    json result = sequencer_state_json(backend, **controller);
                    result["directory"] = directory;
                    return result;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "sequencer.set_ply_source_playback",
                .description = "Seek or pause/resume an individual PLY source by scene UUID",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"uuid", json{{"type", "string"}}},
                        {"frame", json{{"type", "integer"}, {"minimum", 0}}},
                        {"playing", json{{"type", "boolean"}}}},
                    .required = {"uuid"}}},
            [viewer, backend](const json& args) -> json {
                if (!args.is_object() || !args.contains("uuid") || !args["uuid"].is_string() ||
                    args["uuid"].get_ref<const std::string&>().empty())
                    return json{{"error", "uuid must be a non-empty string"}};
                const auto uuid = args["uuid"].get<std::string>();
                std::optional<size_t> frame;
                if (const auto it = args.find("frame"); it != args.end() && !it->is_null()) {
                    if (it->is_number_unsigned()) {
                        frame = it->get<size_t>();
                    } else if (it->is_number_integer()) {
                        const auto signed_frame = it->get<int64_t>();
                        if (signed_frame < 0)
                            return json{{"error", "frame must be a non-negative integer"}};
                        frame = static_cast<size_t>(signed_frame);
                    } else {
                        return json{{"error", "frame must be a non-negative integer"}};
                    }
                }
                std::optional<bool> playing;
                if (const auto it = args.find("playing"); it != args.end() && !it->is_null()) {
                    if (!it->is_boolean())
                        return json{{"error", "playing must be a boolean"}};
                    playing = it->get<bool>();
                }
                return post_and_wait(viewer, [backend, uuid, frame, playing]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};
                    if (!backend.set_ply_source_playback || !backend.set_ply_source_playback(uuid, frame, playing))
                        return json{{"error", "PLY source unavailable or frame out of range"}};
                    return sequencer_state_json(backend, **controller);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "sequencer.scrub",
                .description = "Move the sequencer playhead to a time (seconds) or PLY-sequence frame index, optionally updating the viewport camera. PLY seeks are asynchronous: success is false and pending is true until the requested frame is displayed. Poll sequencer.get ply_player.on_target and requested_frame_failed for completion",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"time", json{{"type", "number"}, {"description", "Playhead time in seconds"}}},
                        {"frame", json{{"type", "integer"}, {"description", "PLY-sequence frame index (overrides time)"}}},
                        {"update_camera", json{{"type", "boolean"}, {"description", "Apply the interpolated camera pose to the viewport (default: false)"}}}},
                    .required = {}}},
            [viewer, backend](const json& args) -> json {
                const bool has_time = args.contains("time") && !args["time"].is_null();
                const bool has_frame = args.contains("frame") && !args["frame"].is_null();
                const std::optional<float> time = has_time ? std::optional<float>(args["time"].get<float>()) : std::nullopt;
                const std::optional<int64_t> frame = has_frame ? std::optional<int64_t>(args["frame"].get<int64_t>()) : std::nullopt;
                const bool update_camera = args.value("update_camera", false);

                return post_and_wait(viewer, [backend, time, frame, update_camera]() -> json {
                    auto controller = ensure_ready_controller(backend);
                    if (!controller)
                        return json{{"error", controller.error()}};

                    float target_time = time.value_or((*controller)->playhead());
                    if (frame.has_value()) {
                        const float fps = (*controller)->plySequenceFps();
                        target_time = static_cast<float>(std::max<int64_t>(*frame, 0)) / (fps > 0.0f ? fps : 24.0f);
                    }
                    bool camera_updated = false;
                    if (backend.scrub_to_time) {
                        camera_updated = backend.scrub_to_time(target_time, update_camera);
                    } else {
                        (*controller)->seek(target_time);
                    }

                    json result = sequencer_state_json(backend, **controller);
                    result["scrubbed_to_time"] = target_time;
                    result["camera_updated"] = camera_updated;
                    if (const auto player = result.find("ply_player"); player != result.end()) {
                        const bool displayed = player->value("on_target", false);
                        const bool failed = !displayed && player->value("requested_frame_failed", false);
                        result["success"] = displayed;
                        result["pending"] = !displayed && !failed;
                        if (failed) {
                            result["error"] = std::format(
                                "Failed to load requested PLY sequence frame {} (displayed frame: {})",
                                player->value("requested_frame", -1ll), player->value("displayed_frame", -1ll));
                        }
                    }
                    return result;
                });
            });
    }

} // namespace lfs::app
