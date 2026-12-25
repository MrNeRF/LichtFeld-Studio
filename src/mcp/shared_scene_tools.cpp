/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "shared_scene_tools.hpp"

#include "core/error_envelope.hpp"
#include "core/path_utils.hpp"
#include "mcp_tools.hpp"

#include <format>
#include <utility>

namespace lfs::mcp {

    namespace {

        constexpr std::string_view NO_MODEL_LOADED_ERROR = "No model loaded";

        constexpr std::string_view kDefaultStrategyAlias = "default";

        McpToolMetadata command_metadata(const SharedSceneToolBackend& backend,
                                         std::string category,
                                         const bool destructive = false,
                                         const bool long_running = false) {
            return McpToolMetadata{
                .category = std::move(category),
                .kind = "command",
                .runtime = backend.runtime,
                .thread_affinity = backend.thread_affinity,
                .destructive = destructive,
                .long_running = long_running,
            };
        }

        McpToolMetadata query_metadata(const SharedSceneToolBackend& backend,
                                       std::string category) {
            return McpToolMetadata{
                .category = std::move(category),
                .kind = "query",
                .runtime = backend.runtime,
                .thread_affinity = backend.thread_affinity,
            };
        }

        std::expected<void, std::string> apply_dataset_load_arguments(
            const json& args,
            core::param::TrainingParameters& params) {
            std::string resolved_strategy = params.optimization.strategy;
            if (args.contains("strategy")) {
                const auto requested = args["strategy"].get<std::string>();
                if (requested != kDefaultStrategyAlias) {
                    if (const auto canonical = core::param::canonical_strategy_name(requested); !canonical.empty()) {
                        resolved_strategy = std::string(canonical);
                    } else {
                        return std::unexpected(std::format(
                            "Invalid strategy '{}'. Use one of: default, mcmc, mrnf, igs+",
                            requested));
                    }
                }
            }

            params.optimization = core::param::OptimizationParameters::defaults_for_strategy(resolved_strategy);

            if (args.contains("images_folder"))
                params.dataset.images = args["images_folder"].get<std::string>();
            if (args.contains("max_iterations")) {
                const auto max_iterations = args["max_iterations"].get<int64_t>();
                if (max_iterations < 1)
                    return std::unexpected("max_iterations must be 1 or greater");
                params.optimization.iterations = static_cast<size_t>(max_iterations);
            }
            if (args.contains("output_path")) {
                params.dataset.output_path = args["output_path"].get<std::string>();
                params.dataset.output_path_explicit = !params.dataset.output_path.empty();
            }
            if (args.contains("min_track_length")) {
                const int min_track = args["min_track_length"].get<int>();
                if (min_track < 0)
                    return std::unexpected("min_track_length must be 0 or greater");
                params.dataset.min_track_length = min_track;
            }
            if (params.dataset.output_path.empty())
                params.dataset.output_path = core::param::default_dataset_output_path(params.dataset.data_path);

            // Reject before the backend stages these as the next-run preset.
            if (auto invalid = params.optimization.validate(); !invalid.empty())
                return std::unexpected(std::move(invalid));

            return {};
        }

    } // namespace

    void register_shared_scene_tools(const SharedSceneToolBackend& backend) {
        auto& registry = ToolRegistry::instance();

        registry.register_tool(
            McpTool{
                .name = "scene.load_dataset",
                .description = "Load a COLMAP dataset or a synchronized COLMAP timestamp file for training/viewing",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Path to a COLMAP dataset directory or its frame_timestamps.json for synchronized import"}}},
                        {"images_folder", json{{"type", "string"}, {"description", "Images subfolder (default: images)"}}},
                        {"output_path", json{{"type", "string"}, {"description", "Optional output directory for project saves and exports (default: <dataset>/output)"}}},
                        {"min_track_length", json{{"type", "integer"}, {"minimum", 0}, {"description", "Minimum COLMAP track length for sparse point import; 0 disables filtering"}}},
                        {"max_iterations", json{{"type", "integer"}, {"minimum", 1}, {"description", "Maximum training iterations (default: 30000)"}}},
                        {"strategy", json{{"type", "string"}, {"enum", json::array({"default", "mcmc", "mrnf", "igs+"})}, {"description", "Training strategy or 'default' to keep the built-in default"}}}},
                    .required = {"path"}},
                .metadata = command_metadata(backend, "scene", true)},
            [backend](const json& args) -> json {
                std::filesystem::path path = lfs::core::utf8_to_path(args["path"].get<std::string>());

                core::param::TrainingParameters params;
                params.dataset.data_path = path;
                if (auto parsed = apply_dataset_load_arguments(args, params); !parsed) {
                    return json{{"error", parsed.error()}};
                }

                auto result = backend.load_dataset(path, params);
                if (!result)
                    return json{{"error", result.error()}};

                json response{
                    {"success", true},
                    {"path", core::path_to_utf8(path)},
                    {"output_path", core::path_to_utf8(params.dataset.output_path)},
                    {"min_track_length", params.dataset.min_track_length},
                    {"strategy", params.optimization.strategy},
                };
                if (*result == SharedSceneToolBackend::DatasetLoad::Queued) {
                    response["pending"] = true;
                    response["job_id"] = "import.dataset";
                    return response;
                }
                if (backend.gaussian_count) {
                    if (const auto count = backend.gaussian_count(); count) {
                        response["num_gaussians"] = *count;
                    } else if (count.error() == NO_MODEL_LOADED_ERROR) {
                        response["num_gaussians"] = 0;
                    }
                }
                return response;
            });

        registry.register_tool(
            McpTool{
                .name = "scene.load_checkpoint",
                .description = "Load a training checkpoint (.resume file)",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Path to checkpoint file"}}}},
                    .required = {"path"}},
                .metadata = command_metadata(backend, "scene", true)},
            [backend](const json& args) -> json {
                std::filesystem::path path = lfs::core::utf8_to_path(args["path"].get<std::string>());
                auto result = backend.load_checkpoint(path);
                if (!result)
                    return json{{"error", result.error()}};
                return json{{"success", true}, {"path", core::path_to_utf8(path)}};
            });

        registry.register_tool(
            McpTool{
                .name = "scene.save_ply",
                .description = "Save current model as a PLY file",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Path to save PLY file"}}},
                        {"include_provenance", json{{"type", "boolean"}, {"description", "When true (default), write a full provenance stamp; when false, write a minimal build stamp (app version + build commit)"}}}},
                    .required = {"path"}},
                .metadata = command_metadata(backend, "scene", false, true)},
            [backend](const json& args) -> json {
                std::filesystem::path path = lfs::core::utf8_to_path(args["path"].get<std::string>());
                const bool include_provenance = args.value("include_provenance", true);
                auto result = backend.save_ply(path, include_provenance);
                if (!result)
                    return json{{"error", result.error()}};
                return json{{"success", true}, {"path", core::path_to_utf8(path)}};
            });

        registry.register_tool(
            McpTool{
                .name = "training.start",
                .description = "Start training in the current runtime",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"overwrite", json{{"type", "boolean"}, {"default", false}, {"description", "Explicitly authorize replacing a finished training run with a new run from iteration 0"}}}},
                    .required = {}},
                .metadata = command_metadata(backend, "training", false, true)},
            [backend](const json& args) -> json {
                auto result = backend.start_training(args.value("overwrite", false));
                if (!result)
                    return json{{"error", result.error()}};
                return json{{"success", true}, {"message", "Training started"}};
            });

        registry.register_tool(
            McpTool{
                .name = "render.capture",
                .description = "Capture the current scene. Pass camera_index to render the dataset camera UID reported by camera_list with its pose and intrinsics; omit it to capture the live viewport region. By default this reads the renderer's internal raster when available; set presented=true to capture the presented viewport (window crop after Spatial/Temporal reconstruction, includes viewport overlays). Scenes with no Gaussian or point-cloud content (meshes and environment backgrounds alone) are composited straight into the window, so their capture is cropped from it and includes any viewport overlays such as the axis gizmo and floating toolbars.",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"camera_index", json{{"type", "integer"}, {"description", "Dataset camera UID as camera_list reports it; omit to capture the live viewport region only"}}},
                        {"width", capture_size_schema("Optional output width in pixels; preserves aspect ratio when height is omitted")},
                        {"height", capture_size_schema("Optional output height in pixels; preserves aspect ratio when width is omitted")},
                        {"presented", json{{"type", "boolean"}, {"default", false}, {"description", "Capture the presented viewport (window crop after Spatial/Temporal reconstruction, includes viewport overlays) instead of the renderer's internal raster"}}}},
                    .required = {}},
                .metadata = query_metadata(backend, "render")},
            [backend](const json& args) -> json {
                const int width = args.value("width", 0);
                const int height = args.value("height", 0);
                const bool presented = args.value("presented", false);

                const std::optional<int> camera_index = args.contains("camera_index")
                                                            ? std::optional<int>(args["camera_index"].get<int>())
                                                            : std::nullopt;
                auto result = backend.render_capture(camera_index, width, height, presented);
                if (!result)
                    return json{{"error", core::to_wire_envelope(result.error())}};

                return json{
                    {"success", true},
                    {"mime_type", "image/png"},
                    {"data", *result},
                };
            });

        if (backend.last_training_error) {
            registry.register_tool(
                McpTool{
                    .name = "training.get_last_error",
                    .description = "Get the most recent training failure as a structured error "
                                   "envelope, or null if none. During an active run this may briefly "
                                   "differ from the legacy 'last_error' string surface.",
                    .input_schema = {.type = "object", .properties = json::object(), .required = {}},
                    .metadata = query_metadata(backend, "training")},
                [backend](const json&) -> json {
                    auto latched = backend.last_training_error();
                    if (!latched) {
                        return json{{"success", true}, {"last_error", nullptr}, {"last_error_message", nullptr}};
                    }
                    json envelope = core::to_wire_envelope(*latched);
                    std::string message = envelope.value("message", std::string{});
                    return json{
                        {"success", true},
                        {"last_error", std::move(envelope)},
                        {"last_error_message", std::move(message)}};
                });
        }
    }

} // namespace lfs::mcp
