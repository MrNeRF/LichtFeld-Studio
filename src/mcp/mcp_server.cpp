/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mcp_server.hpp"
#include "config.h"
#include "core/base64.hpp"
#include "core/error.hpp"
#include "core/error_envelope.hpp"
#include "core/event_bridge/command_center_bridge.hpp"
#include "git_version.h"

#include <cassert>

namespace lfs::mcp {

    namespace {

        std::optional<std::string_view> string_field(const json& value, const char* key) {
            if (!value.is_object())
                return std::nullopt;
            const auto it = value.find(key);
            if (it == value.end() || !it->is_string())
                return std::nullopt;
            return it->get_ref<const std::string&>();
        }

        json tool_result_to_content(const json& result) {
            if (const auto mime_type = string_field(result, "mime_type")) {
                if (mime_type->starts_with("image/")) {
                    if (const auto data = string_field(result, "data")) {
                        return json::array({json{
                            {"type", "image"},
                            {"mimeType", *mime_type},
                            {"data", *data},
                        }});
                    }
                }

                if (mime_type->starts_with("text/")) {
                    if (const auto text = string_field(result, "text")) {
                        return json::array({json{
                            {"type", "text"},
                            {"text", *text},
                        }});
                    }
                }
            }

            return json::array({json{
                {"type", "text"},
                {"text", result.dump(2, ' ', false, nlohmann::json::error_handler_t::replace)},
            }});
        }

        std::string default_server_instructions() {
            return "LichtFeld Studio MCP runtime guide:\n"
                   "- Embedded Python (editor_run): `import lichtfeld as lf; sc = lf.get_scene()`. Use LichtFeld's "
                   "built-in vectorized `lf.Tensor` (`zeros`, `ones`, `full`, `arange`, `linspace`, `sin`, `cos`, "
                   "`sqrt`, `clamp`, `stack`, `cat`, `reshape([dims...])`, CPU or GPU) instead of assuming `numpy` "
                   "or `PIL` are installed. Stdlib `array('f', ...)` / `array('i', ...)` convert via "
                   "`lf.Tensor.from_numpy(arr).reshape([-1, 3])`.\n"
                   "- Coordinate convention: visualizer world and `camera_set_view` use +X right, +Y up, +Z back. "
                   "Raw scene/mesh/splat data uses dataset coordinates (+X right, +Y down, +Z forward), transformed "
                   "by diag(1, -1, -1) at display time. To place a Y-up mesh upright in visualizer coordinates, "
                   "negate Y and Z on vertices/normals `(x, -y, -z)` (determinant +1 preserves CCW winding) or set "
                   "the node transform via `lf.set_node_visualizer_world_transform`.\n"
                   "- Direct PBR meshes via `lf.Tensor` (no disk round-trip; missing normals and normal-map tangents "
                   "are computed automatically; ORM texture = R:AO, G:Roughness, B:Metallic; `parent` is an `int` "
                   "node ID from `sc.add_group(...)` or `sc.get_node(name).id`):\n"
                   "  md = lf.mesh.MeshData(verts_f32_V3, idx_i32_F3); md.set_texcoords(uv_f32_V2)\n"
                   "  t_alb = md.add_texture(alb_HWC_u8_or_f32)  # 1-based texture ID\n"
                   "  m0 = md.add_material(lf.mesh.Material(name='m', base_color=(1,1,1,1), metallic=0.8, "
                   "roughness=0.2, albedo_tex=t_alb))\n"
                   "  md.add_submesh(0, idx_i32_F3.shape[0] * 3, m0)  # (start_index, index_count, material_index)\n"
                   "  sc.add_mesh('part', md, parent=root_id); sc.notify_changed()\n"
                   "  (Single-material shortcut: `sc.add_mesh(name, verts, idx, texcoords=uv, material=mat, "
                   "albedo_tex=alb, normal_tex=nrm, metallic_roughness_tex=orm, parent=root_id)`.)\n"
                   "- Visual verification: configure lighting with `render_settings_set` (`mesh_light_intensity`, "
                   "`mesh_ambient`, `mesh_shadow_enabled`, `mesh_backface_culling`, `mesh_light_dir`, "
                   "`background_color`, `antialiasing`), pose views with `camera_set_view`, and inspect with "
                   "`render_capture`.";
        }

    } // namespace

    McpServer::McpServer(const McpServerOptions& options) {
        capabilities_.tools = options.enable_tools;
        capabilities_.resources = options.enable_resources;
        capabilities_.prompts = false;
        capabilities_.logging = options.enable_logging;
        instructions_ = options.instructions.empty() ? default_server_instructions() : options.instructions;
    }

    McpServer::~McpServer() {
    }

    JsonRpcResponse McpServer::handle_request(const JsonRpcRequest& req, lfs::OperationId operation_id) {
        if (req.method == "initialize") {
            return handle_initialize(req);
        }
        if (req.method == "notifications/initialized" || req.method == "initialized") {
            return handle_initialized(req);
        }
        if (req.method == "ping") {
            return handle_ping(req);
        }

        if (!initialized_ && req.method != "initialize") {
            return make_error_response(
                req.id,
                JsonRpcError::INVALID_REQUEST,
                "Server not initialized. Call 'initialize' first.");
        }

        if (capabilities_.tools && req.method == "tools/list") {
            return handle_tools_list(req);
        }
        if (capabilities_.tools && req.method == "tools/call") {
            return handle_tools_call(req, operation_id);
        }
        if (capabilities_.resources && req.method == "resources/list") {
            return handle_resources_list(req);
        }
        if (capabilities_.resources && req.method == "resources/read") {
            return handle_resources_read(req, operation_id);
        }

        return make_error_response(
            req.id,
            JsonRpcError::METHOD_NOT_FOUND,
            "Method not found: " + req.method);
    }

    JsonRpcResponse McpServer::handle_initialize(const JsonRpcRequest& req) {
        McpInitializeResult result;
        result.capabilities = capabilities_;
        result.server_info.name = "lichtfeld-mcp";
        result.server_info.version = GIT_TAGGED_VERSION;
        result.instructions = instructions_;

        initialized_ = true;

        return make_success_response(req.id, initialize_result_to_json(result));
    }

    JsonRpcResponse McpServer::handle_initialized(const JsonRpcRequest& req) {
        return make_success_response(req.id, json::object());
    }

    JsonRpcResponse McpServer::handle_ping(const JsonRpcRequest& req) {
        return make_success_response(req.id, json::object());
    }

    JsonRpcResponse McpServer::handle_tools_list(const JsonRpcRequest& req) {
        auto tools = ToolRegistry::instance().list_tools();

        json tools_array = json::array();
        for (const auto& tool : tools) {
            tools_array.push_back(tool_to_json(tool));
        }

        return make_success_response(req.id, json{{"tools", tools_array}});
    }

    JsonRpcResponse McpServer::handle_tools_call(const JsonRpcRequest& req, lfs::OperationId operation_id) {
        if (!req.params) {
            return make_error_response(
                req.id,
                JsonRpcError::INVALID_PARAMS,
                "Missing params for tools/call");
        }

        const auto& params = *req.params;

        if (!params.contains("name") || !params["name"].is_string()) {
            return make_error_response(
                req.id,
                JsonRpcError::INVALID_PARAMS,
                "Missing or invalid 'name' parameter");
        }

        std::string tool_name = params["name"].get<std::string>();
        json arguments = params.value("arguments", json::object());

        json result = ToolRegistry::instance().call_tool(tool_name, arguments, operation_id);
        bool is_error = false;
        if (result.is_object() && result.contains("error")) {
            const auto& error = result["error"];
            is_error = !error.is_string() || !error.get_ref<const std::string&>().empty();
        }

        const json content = tool_result_to_content(result);

        return make_success_response(req.id, json{
                                                 {"content", content},
                                                 {"structuredContent", result},
                                                 {"isError", is_error},
                                             });
    }

    JsonRpcResponse McpServer::handle_resources_list(const JsonRpcRequest& req) {
        auto resources = ResourceRegistry::instance().list_resources();
        json resources_json = json::array();
        for (const auto& resource : resources) {
            resources_json.push_back(resource_to_json(resource));
        }

        return make_success_response(req.id, json{{"resources", resources_json}});
    }

    JsonRpcResponse McpServer::handle_resources_read(const JsonRpcRequest& req, lfs::OperationId operation_id) {
        if (!req.params || !req.params->contains("uri")) {
            return make_error_response(
                req.id,
                JsonRpcError::INVALID_PARAMS,
                "Missing 'uri' parameter");
        }

        std::string uri = (*req.params)["uri"].get<std::string>();
        auto contents = ResourceRegistry::instance().read_resource(uri);
        if (!contents) {
            const std::string reason = contents.error();
            const lfs::ErrorCode code = reason.starts_with("Unknown resource URI:")
                                            ? lfs::ErrorCode::NotFound
                                            : lfs::ErrorCode::FailedPrecondition;
            lfs::Error error = lfs::make_legacy_error(reason, lfs::LegacyErrorContext{
                                                                  .code = code,
                                                                  .domain = lfs::ErrorDomain::MCP,
                                                                  .operation = "mcp.resource:" + uri,
                                                                  .source = LFS_SOURCE_SITE_CURRENT(),
                                                                  .operation_id = operation_id,
                                                              });
            return make_error_response(
                req.id,
                JsonRpcError::INVALID_PARAMS,
                reason,
                lfs::core::to_wire_envelope(error));
        }

        json result;
        result["contents"] = json::array();
        for (const auto& content : *contents) {
            json item{{"uri", content.uri}};
            if (content.mime_type)
                item["mimeType"] = *content.mime_type;

            if (std::holds_alternative<std::string>(content.content)) {
                const auto& string_content = std::get<std::string>(content.content);
                const bool is_blob = content.mime_type && content.mime_type->starts_with("image/");
                if (is_blob) {
                    item["blob"] = string_content;
                } else {
                    item["text"] = string_content;
                }
            } else {
                item["blob"] = core::base64_encode(std::get<std::vector<uint8_t>>(content.content));
            }
            result["contents"].push_back(std::move(item));
        }

        return make_success_response(req.id, result);
    }
} // namespace lfs::mcp
