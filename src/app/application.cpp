/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/application.hpp"
#include "app/gpu_preflight.hpp"
#include "app/headless_recovery_document.hpp"
#include "app/headless_run_coordinator.hpp"
#include "app/ptx_precompile.hpp"
#include "app/slam_cli_progress.hpp"
#include "app/terminal_progress_bar.hpp"
#include "core/checkpoint_format.hpp"
#include "core/crash_handler.hpp"
#include "core/cuda_version.hpp"
#include "core/environment.hpp"
#include "core/event_bridge/command_api.hpp"
#include "core/event_bridge/command_center_bridge.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/event_bridge/scoped_handler.hpp"
#include "core/events.hpp"
#include "core/executable_path.hpp"
#include "core/gpu_device_info.hpp"
#include "core/image_loader.hpp"
#include "core/legacy_settings_migration.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/optimization_step_schedule.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/pinned_memory_allocator.hpp"
#include "core/provenance.hpp"
#include "core/scene.hpp"
#include "core/session_breadcrumb.hpp"
#include "core/slam_capture_path.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "core/user_paths.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "io/cache_image_loader.hpp"
#include "io/camera_mask_resolver.hpp"
#include "io/embedded_dataset.hpp"
#include "io/project_document.hpp"
#include "io/project_recovery.hpp"
#include "rendering/scene_renderer_factory.hpp"
#include "slam/session.hpp"
#if LFS_BUILD_TRAINER
#include "tcp/include/tcp_publisher.hpp"
#include "tcp/include/tcp_responder.hpp"
#endif
#include "core/camera_metrics.hpp"
#include <future>
#if LFS_BUILD_TRAINER
#include "training/components/temporal_capture.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/session_colors.hpp"
#include "training/trainer.hpp"
#endif
#include "training/training_setup.hpp"
#include "visualizer/core/training_manager.hpp"
#include "visualizer/visualizer.hpp"

#include "app/mcp_gui_tools.hpp"
#include "app/mcp_media_tools.hpp"
#include "gui/gpu_memory_query.hpp"
#include "io/exporter.hpp"
#include "io/filesystem_utils.hpp"
#include "io/loader.hpp"
#include "io/loaders/missing_dataset_images.hpp"
#include "io/video/video_encoder.hpp"
#include "io/video/video_export_schedule.hpp"
#include "mcp/mcp_http_server.hpp"
#include "mcp/mcp_tools.hpp"
#include "preprocessing/preprocess.hpp"
#include "python/runner.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/scene_renderer.hpp"
#include "sequencer/timeline.hpp"
#include "visualizer/gui/layout_state.hpp"
#include "visualizer/gui/panels/python_scripts_panel.hpp"
#include "visualizer/gui/video_widget_interface.hpp"
#include "visualizer/gui/windows/video_extractor_dialog.hpp"
#include "visualizer/input/input_bindings.hpp"
#include "visualizer/preferences.hpp"
#include "visualizer/window/window_manager.hpp"
#include "window/graphics_context.hpp"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#if LFS_HAS_CUDA
#include <cuda_runtime.h>
#include <curand.h>
#endif
#include <format>
#include <future>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <print>
#if LFS_BUILD_TRAINER
#include "lfs/training/ops/registry.hpp"
#endif
#include <stop_token>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#ifdef WIN32
#include <windows.h>
#endif

#if LFS_HAS_CUDA && !defined(LFS_MIN_SM)
#error "LFS_MIN_SM must be defined by the build (CMakeLists.txt)"
#endif

namespace lfs::app {

    std::optional<core::nn::WeightFile> prepare_lpips_weights(const bool allow_download) {
        const auto custom = core::environment::value("LFS_LPIPS_WEIGHTS");
        auto result = custom ? core::nn::WeightFile::open(core::utf8_to_path(*custom))
                             : lfs::preprocessing::ensure_lpips_weights(allow_download);
        if (result)
            return std::move(*result);
        LOG_WARN("LPIPS unavailable: {}", result.error().detail());
        return std::nullopt;
    }

    void install_image_loader(const bool use_cpu_memory) {
        // On Windows lfs_io is linked into both the exe and lfs_visualizer.dll, each with its own CacheLoader
        // singleton; the callback runs in the exe, so the exe's copy must exist before it is invoked.
        lfs::io::CacheLoader::getInstance(use_cpu_memory);
        lfs::core::set_image_loader([](const lfs::core::ImageLoadParams& p) {
            return lfs::io::CacheLoader::getInstance().load_cached_image(
                p.path,
                {.resize_factor = p.resize_factor,
                 .max_width = p.max_width,
                 .cuda_stream = p.stream,
                 .undistort = p.undistort,
                 .output_uint8 = p.output_uint8,
                 .skip_blob_cache = p.skip_blob_cache,
                 .mask_grayscale = p.mask_grayscale,
                 .input_lut = p.input_lut});
        });
    }

    namespace {

        struct HeadlessPluginSignalGuard {
            HeadlessPluginSignalGuard() {
                python::set_plugin_preload_completion_hook(
                    &HeadlessRunCoordinator::install_signal_handlers);
            }

            ~HeadlessPluginSignalGuard() {
                python::set_plugin_preload_completion_hook(nullptr);
            }

            HeadlessPluginSignalGuard(const HeadlessPluginSignalGuard&) = delete;
            HeadlessPluginSignalGuard& operator=(
                const HeadlessPluginSignalGuard&) = delete;
        };

        // Headless runs train into the project they were started from unless
        // -o redirects the result to a fresh project file in the output folder.
        [[nodiscard]] std::filesystem::path headless_project_save_destination(
            const core::param::TrainingParameters& cli_params,
            const std::filesystem::path& source) {
            if (!cli_params.dataset.output_path_explicit)
                return source;

            const auto destination = cli_params.dataset.project_file();
            LOG_INFO("Headless project destination: {}",
                     core::path_to_utf8(destination));
            return destination;
        }

        // Without -o, final exports go next to the project the run saves into.
        [[nodiscard]] core::param::TrainingParameters with_export_folder(
            core::param::TrainingParameters params,
            const std::filesystem::path& project_folder) {
            if (params.dataset.output_path.empty())
                params.dataset.output_path = project_folder;
            return params;
        }

        // Empty for a plain dataset-folder run, which keeps the default
        // project file destination in the output folder.
        [[nodiscard]] std::filesystem::path headless_dataset_project_destination(
            const core::param::TrainingParameters& params) {
            if (!params.dataset_project)
                return {};
            return headless_project_save_destination(params, *params.dataset_project);
        }

        [[nodiscard]] lfs::Error training_project_error(
            const lfs::ErrorCode code,
            std::string detail,
            const lfs::core::SourceSite source,
            lfs::SmallFields fields = {}) {
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::App,
                .user_message =
                    "The training project could not be restored.",
                .detail = std::move(detail),
                .detection = source,
                .fields = std::move(fields),
            });
        }

        // --data-path may name an untrained .licht. Resolve its dataset, the
        // external folder recorded in REFS or else the embedded copy extracted
        // to the per-user cache, and continue as a dataset-folder run that
        // trains into the project unless -o redirects the result.
        [[nodiscard]] lfs::Result<void> adoptDatasetProject(
            core::param::TrainingParameters& params) {
            const auto path = *params.dataset_project;
            auto document = io::project::ProjectDocument::open(
                path,
                io::project::ProjectDocumentOpenOptions{
                    .reader = {},
                    .geometry = {},
                    .defer_geometry_payloads = true,
                });
            if (!document) {
                return lfs::Status::failure(
                    std::move(document).error().with_context(
                        "open training project",
                        LFS_SOURCE_SITE_CURRENT()));
            }

            auto checkpoint_uuid = document->bound_checkpoint_uuid();
            if (!checkpoint_uuid) {
                return lfs::Status::failure(
                    std::move(checkpoint_uuid).error());
            }
            // Check whether there's a checkpoint, hence being trained before.
            if (*checkpoint_uuid) {
                return lfs::Status::failure(training_project_error(
                    lfs::ErrorCode::FailedPrecondition,
                    "The project already has a training checkpoint; pass it "
                    "to --resume to continue training",
                    LFS_SOURCE_SITE_CURRENT()));
            }

            auto snapshot = document->parameters().snapshot();
            if (!snapshot) {
                return lfs::Status::failure(
                    std::move(snapshot).error().with_context(
                        "read training project parameters",
                        LFS_SOURCE_SITE_CURRENT()));
            }

            // Prefer the original dataset folder recorded in REFS when it is
            // still reachable, so nothing has to be unpacked.
            std::optional<std::filesystem::path> dataset_root;
            std::filesystem::path original_dataset_root = snapshot->dataset.data_path;
            std::string images_folder = snapshot->dataset.images;
            if (const auto dataset_ref =
                    document->project().dataset_reference();
                dataset_ref && *dataset_ref) {
                if (const auto record = document->references().find(**dataset_ref);
                    record && *record && (*record)->locator.absolute_fallback &&
                    !(*record)->locator.absolute_fallback->empty()) {
                    original_dataset_root = core::utf8_to_path(*(*record)->locator.absolute_fallback);
                }
                auto external = io::project::resolve_path_reference(
                    document->references(), path.parent_path(),
                    **dataset_ref);
                if (external && lfs::core::native_fs::is_regular_file(*external) &&
                    io::Loader::isDatasetPath(*external)) {
                    external = io::resolve_dataset_root(*external);
                }
                if (external && lfs::core::native_fs::is_directory(*external)) {
                    dataset_root = std::move(*external);
                }
            }
            // Otherwise unpack the embedded DSRC chunks into the per-user cache.
            // Files already present with a matching hash are reused.
            if (!dataset_root) {
                auto cache_dir =
                    io::project::embedded_dataset_cache_dir(*document);
                if (!cache_dir) {
                    return lfs::Status::failure(
                        std::move(cache_dir).error());
                }
                auto extracted = io::project::extract_embedded_dataset(
                    *document, *cache_dir);
                if (!extracted) {
                    return lfs::Status::failure(
                        std::move(extracted).error());
                }
                if (*extracted) {
                    dataset_root = std::move(**extracted);
                    // The manifest records which images folder was embedded.
                    if (const auto manifest =
                            document->parameters().embedded_dataset();
                        manifest && *manifest) {
                        images_folder = (*manifest)->images_folder;
                    }
                }
            }
            if (!dataset_root) {
                return lfs::Status::failure(training_project_error(
                    lfs::ErrorCode::NotFound,
                    "The project's dataset is neither reachable nor embedded",
                    LFS_SOURCE_SITE_CURRENT()));
            }

            if (!params.init_path) {
                auto initialization = document->project().training_initialization();
                if (!initialization) {
                    return lfs::Status::failure(std::move(initialization).error());
                }
                if (*initialization && (*initialization)->init_reference_uuid) {
                    const auto& uuid = *(*initialization)->init_reference_uuid;
                    const auto init_path = io::project::resolve_path_reference(
                        document->references(), path.parent_path(), uuid);
                    std::error_code error;
                    if (init_path && core::native_fs::is_regular_file(*init_path, error)) {
                        params.init_path = core::path_to_utf8(*init_path);
                    } else {
                        LOG_WARN("Training initialization file '{}' is unavailable; using the dataset point cloud.",
                                 init_path ? core::path_to_utf8(*init_path) : uuid.to_string());
                    }
                }
            }

            // Preserve an explicit manifest file (.opf / .json) when the resolved
            // directory contains multiple manifests or dual format markers.
            const auto resolve_dataset_load_target =
                [&](const std::filesystem::path& root,
                    const std::filesystem::path& saved_data_path) -> std::filesystem::path {
                if (!saved_data_path.empty()) {
                    const auto ext = io::detail::normalize_lookup_key(saved_data_path.extension());
                    if (ext == ".opf" || ext == ".json") {
                        if (const auto manifest = root / saved_data_path.filename();
                            core::native_fs::is_regular_file(manifest)) {
                            return manifest;
                        }
                    }
                }
                if (const auto manifest = document->parameters().embedded_dataset();
                    manifest && *manifest) {
                    std::filesystem::path unique_opf;
                    size_t opf_count = 0;
                    for (const auto& entry : (*manifest)->entries) {
                        const auto rel = core::utf8_to_path(entry.rel_path);
                        if (rel.parent_path().empty() && io::detail::has_opf_extension(rel)) {
                            unique_opf = root / rel;
                            ++opf_count;
                        }
                    }
                    if (opf_count == 1 && core::native_fs::is_regular_file(unique_opf)) {
                        return unique_opf;
                    }
                }
                return root;
            };
            const auto dataset_load_target =
                resolve_dataset_load_target(*dataset_root, snapshot->dataset.data_path);

            // Without -o, exports land beside the project.
            if (!params.dataset.output_path_explicit)
                params.dataset.output_path = path.parent_path();
            if (snapshot->dataset.data_path.empty() && !original_dataset_root.empty())
                snapshot->dataset.data_path = original_dataset_root;
            io::project::adopt_project_training_parameters(
                params, std::move(*snapshot), dataset_load_target,
                std::move(images_folder), document->references(), path.parent_path());
            if (const auto cm_error = core::param::resolve_camera_mask_mode(
                    params, params.overrides.has_optimization_key("mask_mode"));
                !cm_error.empty()) {
                return lfs::Status::failure(training_project_error(
                    lfs::ErrorCode::InvalidArgument,
                    cm_error,
                    LFS_SOURCE_SITE_CURRENT()));
            }
            // The dataset load disables these cameras again, matched by uid
            // as for a checkpoint's disabled cameras.
            auto disabled = io::project::disabled_camera_uids(document->scene_graph());
            if (!disabled) {
                return lfs::Status::failure(
                    std::move(disabled).error().with_context(
                        "read training project cameras",
                        LFS_SOURCE_SITE_CURRENT()));
            }
            params.disabled_camera_uids = std::move(*disabled);
            // dataset_project stays set: it is the save destination unless
            // -o redirects the result, exactly like --resume.
            LOG_INFO(
                "Training from project {}; dataset resolved to {}",
                core::path_to_utf8(path),
                core::path_to_utf8(params.dataset.data_path));
            return {};
        }

#if LFS_BUILD_TRAINER
        // A new run on a dataset exported by Capture trains with the camera masks stored beside it.
        void adoptDatasetCameraMasks(core::param::TrainingParameters& params) {
            auto masks = training::discoverCameraMasks(params, params.overrides);
            if (masks.empty())
                return;
            auto masked = params;
            masked.dataset.camera_masks = std::move(masks);
            (void)core::param::resolve_camera_mask_mode(masked, false);
            if (const auto error = masked.validate(); error.empty())
                params = std::move(masked);
            else
                LOG_WARN("Training without the dataset's camera masks: {}", error);
        }

        std::expected<core::param::TrainingParameters, std::string> loadCheckpointParams(const core::param::TrainingParameters& params, core::Scene& scene) {
            LOG_INFO("Resuming from checkpoint: {}", core::path_to_utf8(*params.resume_checkpoint));

            auto params_result = core::load_checkpoint_params(*params.resume_checkpoint);
            if (!params_result) {
                return std::unexpected(std::format("Failed to load checkpoint params: {}", params_result.error()));
            }
            auto checkpoint_params = std::move(*params_result);
            // Standalone checkpoints load their cameras from a disk dataset.
            checkpoint_params.dataset.colmap_from_scene = false;
            const auto saved_dataset_root = io::resolve_dataset_root(checkpoint_params.dataset.data_path);
            const auto saved_images_folder = checkpoint_params.dataset.images;

            if (!params.dataset.data_path.empty())
                checkpoint_params.dataset.data_path = params.dataset.data_path;
            if (!params.dataset.output_path.empty())
                checkpoint_params.dataset.output_path = params.dataset.output_path;
            if (!params.dataset.output_name.empty())
                checkpoint_params.dataset.output_name = params.dataset.output_name;

            // Runtime-only CLI controls are not part of the serialized
            // training state. Preserve them when a resume is requested so
            // --perf-bench (and its warmup) still applies to the resumed run.
            checkpoint_params.optimization.perf_bench = params.optimization.perf_bench;
            checkpoint_params.optimization.perf_bench_warmup = params.optimization.perf_bench_warmup;
            checkpoint_params.cli_iterations_set = params.cli_iterations_set;
            checkpoint_params.cli_step_values_set = params.cli_step_values_set;
            checkpoint_params.no_download = params.no_download;
            checkpoint_params.cli_bg_color_set = params.cli_bg_color_set;
            if (params.cli_iterations_set)
                checkpoint_params.optimization.iterations = params.optimization.iterations;
            if (params.cli_bg_color_set)
                checkpoint_params.optimization.bg_color = params.optimization.bg_color;
            checkpoint_params.overrides = params.overrides;
            core::param::apply_explicit_training_overrides(
                checkpoint_params, checkpoint_params.overrides);
            if (!checkpoint_params.overrides.has_dataset_key("camera_masks")) {
                const auto effective_root = io::resolve_dataset_root(checkpoint_params.dataset.data_path);
                io::rebase_camera_mask_specs(
                    checkpoint_params.dataset.camera_masks, saved_dataset_root, effective_root);
                if (!effective_root.empty() && checkpoint_params.dataset.images != saved_images_folder) {
                    io::rebase_camera_mask_specs(
                        checkpoint_params.dataset.camera_masks,
                        effective_root / core::utf8_to_path(saved_images_folder),
                        effective_root / core::utf8_to_path(checkpoint_params.dataset.images));
                }
            }
            if (const auto cm_error = core::param::resolve_camera_mask_mode(
                    checkpoint_params, checkpoint_params.overrides.has_optimization_key("mask_mode"));
                !cm_error.empty()) {
                return std::unexpected(cm_error);
            }

            if (checkpoint_params.temporal_training) {
                checkpoint_params.export_formats = params.export_formats;
                if (auto error = checkpoint_params.validate_temporal_options(); !error.empty())
                    return std::unexpected(error);
            }
            if (checkpoint_params.dataset.data_path.empty()) {
                return std::unexpected("Checkpoint has no dataset path and none provided via --data-path");
            }
            if (!lfs::core::native_fs::exists(checkpoint_params.dataset.data_path)) {
                return std::unexpected(std::format("Dataset path does not exist: {}", core::path_to_utf8(checkpoint_params.dataset.data_path)));
            }

            if (const auto result = training::validateDatasetPath(checkpoint_params); !result) {
                return std::unexpected(std::format("Dataset validation failed: {}", result.error()));
            }

            checkpoint_params.resume_checkpoint = *params.resume_checkpoint;
            if (const auto result = training::loadTrainingInputIntoScene(checkpoint_params, scene); !result) {
                return std::unexpected(std::format("Failed to load training data: {}", result.error()));
            }

            for (const auto* node : scene.getNodes()) {
                if (node->type == core::NodeType::POINTCLOUD) {
                    scene.removeNode(node->name, false);
                    break;
                }
            }

            auto splat_result = core::load_checkpoint_splat_data(*params.resume_checkpoint, {}, core::CheckpointModelUse::RestoreTraining);
            if (!splat_result) {
                return std::unexpected(std::format("Failed to load checkpoint splat data: {}", splat_result.error()));
            }

            auto splat_data = std::make_unique<core::SplatData>(std::move(*splat_result));
            const auto model_id = scene.addSplat("Model", std::move(splat_data), core::NULL_NODE);
            if (model_id == core::NULL_NODE) {
                return std::unexpected("Failed to add checkpoint training model to scene");
            }
            scene.setTrainingModelNode(model_id);

            return checkpoint_params;
        }

#endif

        struct LoadedTrainingProject {
            detail::HeadlessRecoveryDocument document;
            core::param::TrainingParameters params;
            core::Uuid checkpoint_uuid;
            int iteration = 0;
            std::optional<std::filesystem::path> snapshot_source_path;
        };

        lfs::Result<LoadedTrainingProject>
        loadTrainingProject(
            const core::param::TrainingParameters& cli_params,
            core::Scene& scene) {
            if (!cli_params.resume_project) {
                return training_project_error(
                    lfs::ErrorCode::InvalidArgument,
                    "No .licht resume project was provided",
                    LFS_SOURCE_SITE_CURRENT());
            }
            const auto& path =
                *cli_params.resume_project;
            std::filesystem::path open_path = path;
            std::optional<
                io::project::RecoverySession>
                recovery_session;
            LOG_INFO(
                "Opening training project: {}",
                core::path_to_utf8(path));

            auto recovery =
                io::project::inspect_autosave_recovery(
                    path);
            if (!recovery) {
                return std::move(recovery)
                    .error()
                    .with_context(
                        "inspect training project autosave",
                        LFS_SOURCE_SITE_CURRENT());
            }
            if (recovery->disposition ==
                    io::project::RecoveryDisposition::Offer &&
                recovery->selected_path) {
                auto session =
                    io::project::
                        begin_recovery_session(
                            path,
                            *recovery
                                 ->selected_path);
                if (!session) {
                    return std::move(session)
                        .error()
                        .with_context(
                            "hold headless recovery master lock",
                            LFS_SOURCE_SITE_CURRENT());
                }
                open_path = io::project::
                    recovery_session_temp_path(
                        path);
                auto materialized =
                    io::project::
                        materialize_recovered_project(
                            path,
                            *recovery
                                 ->selected_path,
                            open_path, *session);
                if (!materialized) {
                    return std::move(
                               materialized)
                        .error()
                        .with_context(
                            "materialize headless autosave recovery",
                            LFS_SOURCE_SITE_CURRENT());
                }
                recovery_session.emplace(
                    std::move(*session));
                LOG_INFO(
                    "Automatically recovering autosave sequence {} for headless project open",
                    recovery
                        ->autosave_sequence);
            }

            auto document =
                io::project::ProjectDocument::open(
                    open_path);
            if (!document) {
                if (recovery_session) {
                    static_cast<void>(
                        recovery_session
                            ->release());
                }
                return std::move(document)
                    .error()
                    .with_context(
                        "open training project",
                        LFS_SOURCE_SITE_CURRENT());
            }
            detail::HeadlessRecoveryDocument
                recovery_document(
                    std::move(*document),
                    std::move(recovery_session));
            auto checkpoint_uuid =
                recovery_document.document().bound_checkpoint_uuid();
            if (!checkpoint_uuid) {
                return std::move(checkpoint_uuid).error();
            }
            if (!*checkpoint_uuid) {
                return training_project_error(
                    lfs::ErrorCode::FailedPrecondition,
                    "Training project has no checkpoint to resume; pass an "
                    "untrained project to --data-path instead",
                    LFS_SOURCE_SITE_CURRENT());
            }
            const auto bound_checkpoint_uuid = **checkpoint_uuid;
            const auto* checkpoint =
                recovery_document.document()
                    .find_checkpoint(bound_checkpoint_uuid);
            if (!checkpoint) {
                return training_project_error(
                    lfs::ErrorCode::ContractViolation,
                    "Training project CKPT handle disappeared",
                    LFS_SOURCE_SITE_CURRENT());
            }

            std::optional<
                core::CheckpointParametersLoadResult>
                parsed_params;
            auto visited =
                checkpoint->visit_stream(
                    [&](std::istream& source,
                        const std::uint64_t bytes)
                        -> lfs::Result<void> {
                        parsed_params =
                            core::load_checkpoint_params(
                                source, bytes);
                        return {};
                    });
            if (!visited) {
                return std::move(visited)
                    .error()
                    .with_context(
                        "stream CKPT parameters",
                        LFS_SOURCE_SITE_CURRENT());
            }
            if (!parsed_params ||
                !*parsed_params) {
                return training_project_error(
                    lfs::ErrorCode::DataLoss,
                    parsed_params
                        ? std::format(
                              "Failed to parse CKPT parameters: {}",
                              parsed_params->error())
                        : "CKPT parameter visitor did not run",
                    LFS_SOURCE_SITE_CURRENT());
            }
            auto checkpoint_params =
                std::move(**parsed_params);
            const auto checkpoint_dataset_path =
                checkpoint_params.dataset.data_path;
            const auto checkpoint_dataset_root =
                io::resolve_dataset_root(checkpoint_dataset_path);
            checkpoint_params.dataset.images = core::path_to_generic_utf8(core::path_from_source_format(
                core::utf8_to_path(checkpoint_params.dataset.images), checkpoint_dataset_root));
            const auto checkpoint_images_folder =
                checkpoint_params.dataset.images;

            // Only retain the source dataset when the effective training root
            // still denotes the checkpoint's dataset (including path aliases).
            std::error_code dataset_error;
            const bool same_dataset = cli_params.dataset.data_path.empty() ||
                                      lfs::core::native_fs::equivalent(
                                          checkpoint_params.temporal_training ? cli_params.dataset.data_path : io::resolve_dataset_root(cli_params.dataset.data_path),
                                          checkpoint_params.temporal_training ? checkpoint_dataset_path : checkpoint_dataset_root, dataset_error);
            const auto snapshot_source_path = same_dataset
                                                  ? recovery_document.document().source_path()
                                                  : std::nullopt;
            if (!cli_params.dataset.data_path.empty()) {
                checkpoint_params.dataset.data_path = cli_params.dataset.data_path;
            } else {
                std::optional<std::filesystem::path> resolved_dataset;
                const auto is_dataset_source = [&](const std::filesystem::path& candidate) {
                    return checkpoint_params.temporal_training ? core::native_fs::is_regular_file(candidate)
                                                               : core::native_fs::is_directory(candidate);
                };
                if (const auto dataset_ref =
                        recovery_document.document().project().dataset_reference();
                    dataset_ref && *dataset_ref) {
                    auto external = io::project::resolve_path_reference(
                        recovery_document.document().references(), path.parent_path(), **dataset_ref);
                    if (!checkpoint_params.temporal_training && external && lfs::core::native_fs::is_regular_file(*external) &&
                        io::Loader::isDatasetPath(*external)) {
                        external = io::resolve_dataset_root(*external);
                    }
                    if (external && is_dataset_source(*external)) {
                        resolved_dataset = std::move(*external);
                    }
                }
                const auto& source = checkpoint_params.temporal_training ? checkpoint_dataset_path : checkpoint_dataset_root;
                if (!resolved_dataset && !source.empty() && is_dataset_source(source)) {
                    resolved_dataset = source;
                }
                if (!resolved_dataset) {
                    const auto manifest = recovery_document.document().parameters().embedded_dataset();
                    if (manifest && *manifest && (**manifest).complete) {
                        auto cache_dir = io::project::embedded_dataset_cache_dir(
                            recovery_document.document());
                        if (!cache_dir) {
                            return std::move(cache_dir).error();
                        }
                        auto extracted = io::project::extract_embedded_dataset(
                            recovery_document.document(), *cache_dir);
                        if (!extracted) {
                            return std::move(extracted).error();
                        }
                        if (*extracted) {
                            resolved_dataset = std::move(**extracted);
                            checkpoint_params.dataset.images = (**manifest).images_folder;
                        }
                    }
                }
                if (!resolved_dataset) {
                    return training_project_error(
                        lfs::ErrorCode::NotFound,
                        "The project's dataset is neither reachable nor completely embedded",
                        LFS_SOURCE_SITE_CURRENT());
                }
                auto load_target = std::move(*resolved_dataset);
                if (!checkpoint_dataset_path.empty()) {
                    const auto ext = io::detail::normalize_lookup_key(checkpoint_dataset_path.extension());
                    if (ext == ".opf" || ext == ".json") {
                        if (const auto manifest = load_target / checkpoint_dataset_path.filename();
                            core::native_fs::is_regular_file(manifest)) {
                            load_target = manifest;
                        }
                    }
                }
                checkpoint_params.dataset.data_path = std::move(load_target);
            }
            if (!cli_params.dataset.output_path.empty()) {
                checkpoint_params.dataset.output_path =
                    cli_params.dataset.output_path;
            }
            if (!cli_params.dataset.output_name.empty()) {
                checkpoint_params.dataset.output_name =
                    cli_params.dataset.output_name;
            }
            if (cli_params.cli_iterations_set) {
                checkpoint_params.optimization.iterations =
                    cli_params.optimization.iterations;
            }
            checkpoint_params.optimization.headless =
                cli_params.optimization.headless;
            checkpoint_params.optimization.perf_bench = cli_params.optimization.perf_bench;
            checkpoint_params.optimization.perf_bench_warmup = cli_params.optimization.perf_bench_warmup;
            checkpoint_params.optimization.auto_train =
                cli_params.optimization.auto_train;
            checkpoint_params.optimization.no_splash =
                cli_params.optimization.no_splash;
            checkpoint_params.server =
                cli_params.server;
            checkpoint_params.no_download = cli_params.no_download;
            checkpoint_params.python_scripts =
                cli_params.python_scripts;
            checkpoint_params.resume_checkpoint.reset();
            checkpoint_params.resume_project = path;
            checkpoint_params.save_project_at_iteration =
                cli_params.save_project_at_iteration;
            checkpoint_params.save_project_path =
                cli_params.save_project_path;
            checkpoint_params.cli_iterations_set =
                cli_params.cli_iterations_set;
            checkpoint_params.cli_step_values_set =
                cli_params.cli_step_values_set;
            checkpoint_params.cli_bg_color_set =
                cli_params.cli_bg_color_set;
            checkpoint_params.overrides = cli_params.overrides;
            core::param::apply_explicit_training_overrides(
                checkpoint_params, checkpoint_params.overrides);
            if (const auto cm_error = core::param::resolve_camera_mask_mode(
                    checkpoint_params, checkpoint_params.overrides.has_optimization_key("mask_mode"));
                !cm_error.empty()) {
                return training_project_error(
                    lfs::ErrorCode::InvalidArgument,
                    cm_error,
                    LFS_SOURCE_SITE_CURRENT());
            }

            if (checkpoint_params.temporal_training) {
                checkpoint_params.export_formats = cli_params.export_formats;
                if (auto error = checkpoint_params.validate_temporal_options(); !error.empty())
                    return training_project_error(lfs::ErrorCode::InvalidArgument, error, LFS_SOURCE_SITE_CURRENT());
            }

            auto hydration =
                recovery_document.document()
                    .hydrate(scene, {}, {}, core::CheckpointModelUse::RestoreTraining);
            if (!hydration) {
                return std::move(hydration)
                    .error()
                    .with_context(
                        "hydrate training project display state",
                        LFS_SOURCE_SITE_CURRENT());
            }
            if (!hydration->trainer_state_pending ||
                !hydration->checkpoint_uuid ||
                *hydration->checkpoint_uuid !=
                    bound_checkpoint_uuid ||
                !hydration->checkpoint_header) {
                return training_project_error(
                    lfs::ErrorCode::ContractViolation,
                    "Project hydration did not preserve the lazy CKPT "
                    "trainer-state barrier",
                    LFS_SOURCE_SITE_CURRENT());
            }

            const auto effective_dataset_root =
                io::resolve_dataset_root(checkpoint_params.dataset.data_path);
            const bool dataset_root_changed =
                effective_dataset_root != checkpoint_dataset_root;
            const bool images_folder_changed =
                checkpoint_params.dataset.images != checkpoint_images_folder;
            const bool camera_masks_overridden =
                checkpoint_params.overrides.has_dataset_key("camera_masks");
            if (dataset_root_changed) {
                scene.rebaseCameraAssetPaths(
                    checkpoint_dataset_root, effective_dataset_root);
                if (!camera_masks_overridden) {
                    io::rebase_camera_mask_specs(
                        checkpoint_params.dataset.camera_masks,
                        checkpoint_dataset_root, effective_dataset_root);
                }
            }
            if (images_folder_changed) {
                const auto old_images_dir = effective_dataset_root / core::utf8_to_path(checkpoint_images_folder);
                const auto new_images_dir = effective_dataset_root / core::utf8_to_path(checkpoint_params.dataset.images);
                scene.rebaseCameraAssetPaths(old_images_dir, new_images_dir);
                if (!camera_masks_overridden) {
                    io::rebase_camera_mask_specs(
                        checkpoint_params.dataset.camera_masks,
                        old_images_dir, new_images_dir);
                }
            }
            if (dataset_root_changed || images_folder_changed) {
                const auto missing_images = scene.revalidateCameraImagePresence();
                if (!missing_images.empty()) {
                    std::vector<std::string> missing_paths;
                    for (const auto& camera : scene.getAllCameras()) {
                        if (!camera->has_image() && !camera->image_path().empty())
                            missing_paths.push_back(core::path_to_utf8(camera->image_path()));
                    }
                    lfs::SmallFields fields;
                    fields.add("missing_count", static_cast<std::int64_t>(missing_images.size()));
                    fields.add("examples", io::join_missing_dataset_image_examples(missing_paths));
                    return training_project_error(
                        lfs::ErrorCode::InvalidArgument,
                        "The supplied dataset is not compatible with the resumed project's cameras",
                        LFS_SOURCE_SITE_CURRENT(), std::move(fields));
                }
            }
            // The temporal capture loader resolves sidecars inside each frame dataset.
            if (!checkpoint_params.temporal_training &&
                (checkpoint_params.optimization.mask_mode != core::param::MaskMode::None ||
                 camera_masks_overridden)) {
                auto mask_source = io::Loader::create()->load(
                    checkpoint_params.dataset.data_path,
                    io::LoadOptions{
                        .resize_factor = checkpoint_params.dataset.resize_factor,
                        .max_width = checkpoint_params.dataset.max_width,
                        .images_folder = checkpoint_params.dataset.images,
                        .min_track_length = checkpoint_params.dataset.min_track_length,
                        .load_masks = true,
                        .camera_masks = checkpoint_params.dataset.camera_masks,
                    });
                if (!mask_source) {
                    return training_project_error(
                        lfs::ErrorCode::InvalidArgument,
                        std::format(
                            "Could not load sidecar masks for resumed project: {}",
                            mask_source.error().format()),
                        LFS_SOURCE_SITE_CURRENT());
                }
                const auto* loaded_scene = std::get_if<io::LoadedScene>(&mask_source->data);
                if (!loaded_scene) {
                    return training_project_error(
                        lfs::ErrorCode::InvalidArgument,
                        "The resumed dataset did not load as a camera scene",
                        LFS_SOURCE_SITE_CURRENT());
                }
                struct LoadedMaskBinding {
                    std::filesystem::path primary;
                    std::vector<std::filesystem::path> extras;
                };
                const auto norm_root = io::normalize_absolute_dir_path(effective_dataset_root);
                const auto norm_images = io::normalize_absolute_dir_path(
                    effective_dataset_root / core::utf8_to_path(checkpoint_params.dataset.images));
                const auto make_camera_key = [&](const core::Camera& cam) {
                    std::string key = io::dataset_mask_lookup_name(
                        cam.image_path(), cam.image_name(), norm_root, norm_images);
                    std::replace(key.begin(), key.end(), '\\', '/');
                    return key;
                };
                std::unordered_map<std::string, LoadedMaskBinding> masks_by_image;
                std::unordered_set<std::string> ambiguous_image_keys;
                for (const auto& camera : loaded_scene->cameras) {
                    if (!camera)
                        continue;
                    const std::string key = make_camera_key(*camera);
                    const auto [it, inserted] = masks_by_image.try_emplace(
                        key,
                        LoadedMaskBinding{
                            .primary = camera->mask_path(),
                            .extras = camera->extra_mask_paths(),
                        });
                    if (!inserted)
                        ambiguous_image_keys.insert(key);
                }
                size_t bound_mask_count = 0;
                for (const auto& camera : scene.getAllCameras()) {
                    if (!camera) {
                        continue;
                    }
                    const std::string key = make_camera_key(*camera);
                    if (ambiguous_image_keys.contains(key)) {
                        return training_project_error(
                            lfs::ErrorCode::InvalidArgument,
                            std::format(
                                "Ambiguous camera image key '{}' when rebinding masks for resumed project",
                                key),
                            LFS_SOURCE_SITE_CURRENT());
                    }
                    const auto it = masks_by_image.find(key);
                    if (it == masks_by_image.end()) {
                        continue;
                    }
                    const auto& loaded = it->second;
                    if (camera_masks_overridden) {
                        if (!camera->has_in_memory_mask() && !camera->mask_asset_uuid() &&
                            camera->mask_path().empty() && !loaded.primary.empty()) {
                            camera->set_mask_path(loaded.primary);
                            ++bound_mask_count;
                        }
                        camera->set_extra_mask_paths(loaded.extras);
                        if (!loaded.extras.empty())
                            ++bound_mask_count;
                    } else {
                        if (!camera->has_in_memory_mask() && !camera->mask_asset_uuid() &&
                            camera->mask_path().empty() && !loaded.primary.empty()) {
                            camera->set_mask_path(loaded.primary);
                            ++bound_mask_count;
                        }
                        if (!loaded.extras.empty()) {
                            std::vector<std::filesystem::path> extras = camera->extra_mask_paths();
                            for (const auto& ep : loaded.extras) {
                                if (!ep.empty() &&
                                    (camera->mask_path().empty() ||
                                     !io::paths_equivalent_or_lexically_equal(camera->mask_path(), ep)) &&
                                    std::ranges::none_of(extras, [&](const auto& existing) {
                                        return io::paths_equivalent_or_lexically_equal(existing, ep);
                                    })) {
                                    extras.push_back(ep);
                                }
                            }
                            if (extras.size() != camera->extra_mask_paths().size()) {
                                camera->set_extra_mask_paths(std::move(extras));
                                ++bound_mask_count;
                            }
                        }
                    }
                }
                scene.rebaseCameraAssetPaths(
                    effective_dataset_root,
                    effective_dataset_root);
                LOG_DEBUG("Bound {} sidecar masks to resumed project cameras", bound_mask_count);
            }
            if (hydration->checkpoint_header->iteration < 0) {
                return training_project_error(
                    lfs::ErrorCode::DataLoss,
                    "Project CKPT iteration is negative",
                    LFS_SOURCE_SITE_CURRENT());
            }

            return LoadedTrainingProject{
                .document =
                    std::move(recovery_document),
                .params =
                    std::move(checkpoint_params),
                .checkpoint_uuid =
                    bound_checkpoint_uuid,
                .iteration =
                    hydration
                        ->checkpoint_header
                        ->iteration,
                .snapshot_source_path = snapshot_source_path,
            };
        }

#if LFS_BUILD_TRAINER
        void trainWithTcp(const core::param::TrainingParameters& params,
                          const std::shared_ptr<vis::TrainerManager>& manager,
                          HeadlessRunCoordinator& coordinator) {
            tcp::ResponderServer responder(params.server.tcp_server_connection_port, manager);
            tcp::PublisherServer publisher(params.server.tcp_broadcast_connection_port, manager);

            responder.start();
            publisher.start();
            LOG_INFO("Responder server listening on {}", responder.getEndpoint());
            LOG_INFO("Publisher server listening on {}", publisher.getEndpoint());

            std::mutex completion_mutex;
            std::condition_variable completion_cv;
            std::optional<core::events::state::TrainingCompleted> completion;
            lfs::event::ScopedHandler completion_subscription;
            completion_subscription.subscribe<core::events::state::TrainingCompleted>(
                [&](const core::events::state::TrainingCompleted& event) {
                    {
                        std::lock_guard lock(completion_mutex);
                        if (completion) {
                            return;
                        }
                        completion = event;
                    }
                    completion_cv.notify_all();
                });

            if (!manager->startTraining()) {
                throw std::runtime_error("Failed to start TCP headless training");
            }

            bool stop_requested = false;
            std::optional<std::chrono::steady_clock::time_point> stop_deadline;
            std::string completion_error;
            std::unique_lock completion_lock(completion_mutex);
            while (!completion) {
                completion_cv.wait_for(completion_lock, std::chrono::milliseconds(100));
                if (completion) {
                    break;
                }

                if (coordinator.interrupted() && !stop_requested) {
                    stop_requested = true;
                    stop_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                    completion_lock.unlock();
                    LOG_INFO("Interrupt signal received, requesting TCP training stop");
                    manager->stopTraining();
                    completion_lock.lock();
                }

                if (manager->isFinished()) {
                    completion_error = "Training reached a terminal state without a completion event";
                    break;
                }
                if (stop_deadline && std::chrono::steady_clock::now() >= *stop_deadline) {
                    completion_error = "Timed out waiting for interrupted TCP training to save and stop";
                    break;
                }
            }
            completion_lock.unlock();

            if (!manager->waitForCompletion()) {
                throw std::runtime_error("Training worker did not finish after terminal event");
            }

            if (!completion_error.empty()) {
                throw std::runtime_error(completion_error);
            }
            if (!completion) {
                throw std::runtime_error("TCP training completion was not observed");
            }

            publisher.stop();
            responder.stop();
            responder.join();
        }

        // Sets the steps of a new MRNF run for its view count, on the fast or the linear schedule, unless the user set a
        // step value.
        void resolveHeadlessSchedule(core::param::TrainingParameters& params, const core::Scene& scene) {
            auto& opt = params.optimization;
            if (!opt.supports_automatic_schedule()) {
                if (opt.fast_schedule)
                    opt.apply_classic_mrnf_schedule_defaults();
                return;
            }
            const bool linear = core::param::canonical_training_schedule_name(opt.training_schedule) ==
                                core::param::kTrainingScheduleLinear;
            if (params.cli_step_values_set || core::param::has_explicit_steps(params.overrides)) {
                if (!linear && !opt.fast_schedule && params.overrides.has_optimization_key("training_schedule"))
                    LOG_WARN("The fast schedule was requested, but the given step values replace it: training {} iterations",
                             opt.iterations);
                return;
            }
            const size_t views = scene.getActiveTrainingViewCount(opt.undistort);
            if (views == 0)
                return;
            if (linear) {
                if (opt.fast_schedule)
                    opt.apply_classic_mrnf_schedule_defaults();
                const float scaler = core::param::image_count_scaler_for_views(views);
                // A project already holds the steps for the views it was saved with, so only the difference applies.
                const float previous = opt.steps_scaler > 0.0f ? opt.image_count_scaler : 1.0f;
                if (scaler != previous) {
                    const float user_scaler = opt.steps_scaler > 0.0f ? opt.steps_scaler / previous : 1.0f;
                    opt.scale_steps(scaler / previous);
                    opt.image_count_scaler = scaler;
                    opt.steps_scaler = user_scaler * scaler;
                    LOG_INFO("Linear MRNF schedule for {} training views: {} iterations (scaler {:.2f})",
                             views, opt.iterations, scaler);
                }
                return;
            }
            opt.apply_automatic_schedule(views, &params.overrides);
            LOG_INFO("Fast MRNF schedule for {} training views: {} iterations, refinement every {} steps until {}",
                     views, opt.iterations, opt.refine_every, opt.stop_refine);
        }
#endif

        int runHeadlessWithTCP(std::unique_ptr<lfs::core::param::TrainingParameters> params) {
#if LFS_BUILD_TRAINER
            if (params->dataset.data_path.empty() &&
                !params->resume_checkpoint &&
                !params->resume_project) {
                LOG_ERROR("Headless with TCP mode requires --data-path or --resume");
                return 1;
            }

            lfs::event::CommandCenterBridge::instance().set(&lfs::training::CommandCenter::instance());
            HeadlessRunCoordinator coordinator;
            HeadlessPluginSignalGuard plugin_signals;

            {
                core::Scene scene;
                std::optional<core::param::TrainingParameters> checkpoint_params{std::nullopt};
                std::optional<LoadedTrainingProject>
                    training_project;

                if (params->resume_project) {
                    auto loaded =
                        loadTrainingProject(
                            *params, scene);
                    if (!loaded) {
                        LOG_ERROR(
                            "Failed to load training project: {}",
                            lfs::format_for_developer(
                                loaded.error()));
                        return 1;
                    }
                    checkpoint_params =
                        loaded->params;
                    training_project.emplace(
                        std::move(*loaded));
                } else if (params->resume_checkpoint) {
                    const auto ckpt_params_result = loadCheckpointParams(*params, scene);
                    if (!ckpt_params_result) {
                        LOG_ERROR("Failed to load checkpoint: {}", ckpt_params_result.error());
                        return 1;
                    }
                    checkpoint_params = *ckpt_params_result;
                } else {
                    LOG_INFO("Starting headless with TCP training...");

                    adoptDatasetCameraMasks(*params);
                    if (const auto result = training::loadTrainingDataIntoScene(*params, scene); !result) {
                        LOG_ERROR("Failed to load training data: {}", result.error());
                        return 1;
                    }
                    resolveHeadlessSchedule(*params, scene);

                    if (const auto result = training::initializeTrainingModel(*params, scene); !result) {
                        LOG_ERROR("Failed to initialize model: {}", result.error());
                        return 1;
                    }
                }

                auto manager = std::make_shared<vis::TrainerManager>();
                manager->set_evaluation_weights_preparer(
                    [no_download = params->no_download](const bool allow_download) {
                        return prepare_lpips_weights(allow_download && !no_download);
                    });
                {
                    const auto& effective_params =
                        checkpoint_params
                            ? *checkpoint_params
                            : *params;

                    if (!effective_params.python_scripts.empty()) {
                        vis::gui::panels::PythonScriptManagerState::getInstance().setScripts(effective_params.python_scripts);
                    }

                    if (training_project) {
                        std::optional<
                            io::project::RecoverySession>
                            recovery_session;
                        if (const auto* session =
                                training_project->document
                                    .recovery_session()) {
                            recovery_session = *session;
                        }
                        auto installed =
                            training::
                                installTrainerFromProjectCheckpoint(
                                    scene,
                                    training_project
                                        ->document
                                        .document(),
                                    training_project
                                        ->checkpoint_uuid,
                                    effective_params,
                                    core::path_to_utf8(
                                        *params
                                             ->resume_project),
                                    training_project
                                        ->iteration,
                                    recovery_session);
                        if (!installed) {
                            LOG_ERROR(
                                "Failed to complete project CKPT "
                                "hydration before TCP training: {}",
                                installed.error());
                            return 1;
                        }
                        training::grant_headless_project_saves(
                            *installed->trainer,
                            effective_params,
                            headless_project_save_destination(
                                *params, *params->resume_project),
                            training_project->snapshot_source_path);
                        manager->setTrainer(
                            std::move(installed->trainer));
                    } else {
                        // Legacy .resume auto-load remains unchanged.
                        auto trainer =
                            std::make_unique<training::Trainer>(
                                scene);
                        if (!effective_params.python_scripts
                                 .empty()) {
                            trainer->set_python_scripts(
                                effective_params
                                    .python_scripts);
                        }
                        if (auto updated = trainer->setParams(effective_params); !updated) {
                            LOG_ERROR("Failed to apply training parameters: {}",
                                      lfs::format_for_developer(updated.error()));
                            return 1;
                        }
                        training::grant_headless_project_saves(
                            *trainer, effective_params,
                            headless_dataset_project_destination(effective_params),
                            effective_params.dataset_project);
                        manager->setTrainer(std::move(trainer));
                    }
                }

                core::Tensor::trim_memory_pool();

                try {
                    trainWithTcp(*params, manager, coordinator);
                } catch (const std::exception& e) {
                    LOG_ERROR("Headless TCP lifecycle failed: {}", e.what());
                    return 1;
                }

                if (manager->getStateMachine().getFinishReason() == vis::FinishReason::Error) {
                    LOG_ERROR("Training error: {}", manager->getLastError());
                    if (!params->python_scripts.empty()) {
                        core::teardown_gpu_before_exit();
                        python::finalize();
                        core::flush_and_exit(1);
                    }
                    return 1;
                }

                if (training_project && !params->dataset.output_path_explicit) {
                    if (auto rebound =
                            training_project->document
                                .rebind_after_durable_merge();
                        !rebound) {
                        LOG_ERROR(
                            "Headless TCP recovery merge could not rebind the live project document: {}",
                            lfs::format_for_developer(
                                rebound.error()));
                        return 1;
                    }
                }

                LOG_INFO("Headless with TCP training completed");
            }

            core::teardown_gpu_before_exit();

            const int exit_code = coordinator.interrupted() ? coordinator.interrupted_exit_code() : 0;
            if (!params->python_scripts.empty()) {
                python::finalize();
                core::flush_and_exit(exit_code);
            }
            return exit_code;

#else
            LOG_ERROR("Training is not included in this build");
            return 1;
#endif
        }

        int runHeadlessSlam(const lfs::core::param::TrainingParameters& params) {
            if (!params.slam_capture_path) {
                LOG_ERROR("SLAM mode requires a SLAM capture --data-path");
                return 1;
            }
            const auto& capture_path = *params.slam_capture_path;
            if (!lfs::core::native_fs::exists(capture_path)) {
                LOG_ERROR("Capture not found: {}", lfs::core::path_to_utf8(capture_path));
                return 1;
            }
            HeadlessRunCoordinator coordinator;
            lfs::slam::Options slam_options;
            slam_options.video = capture_path;
            slam_options.target_fps = std::clamp(params.slam_fps, 1.0, 60.0);
            slam_options.realtime = false;
            slam_options.deterministic_ordered_mapping = params.slam_deterministic;
            slam_options.ordered_offline_reconstruction = true;
            slam_options.no_dense = params.slam_no_dense;
            slam_options.ignore_sky = params.slam_ignore_sky;
            LOG_INFO("SLAM execution policy: mapping={}, pacing=offline, depth_admission={}, klt={}, ignore_sky={}",
                     slam_options.deterministic_ordered_mapping ? "ordered" : "async",
                     slam_options.no_dense ? "disabled" : "final_map",
                     slam_options.deterministic_ordered_mapping ? "off" : "adaptive",
                     slam_options.ignore_sky ? "on" : "off");
            slam_options.render_live_preview = false;
            if (slam_options.no_dense) {
                slam_options.bulk_publish_interval = 2.0;
                slam_options.sparse_publish_interval = 0.25;
            }
            if (!params.slam_packed_fisheye.empty()) {
                slam_options.packed_fisheye = lfs::slam::packedFisheyeFromString(
                    params.slam_packed_fisheye, params.slam_reverse_packed_lenses);
            }
            slam_options.assume_equirectangular = params.slam_equirectangular;
            try {
                slam_options.color = lfs::io::video::parseVideoColorOptions(params.slam_color);
            } catch (const std::exception& e) {
                LOG_ERROR("Invalid --slam-color: {}", e.what());
                return 1;
            }
            slam_options.trajectory_output_dir = params.dataset.output_path;
            if (!params.slam_calibration.empty()) {
                slam_options.calibration = params.slam_calibration;
                LOG_INFO("Using SLAM calibration file: {}", lfs::core::path_to_utf8(params.slam_calibration.filename()));
            }
            slam_options.floorplan_path = params.slam_floorplan;
            slam_options.floorplan_resolution = params.slam_floorplan_resolution;
            if (lfs::core::native_fs::is_directory(capture_path)) {
                const auto bundle = lfs::core::classify_slam_capture_drop({capture_path});
                const auto& discovered = bundle.videos;
                if (discovered.size() >= 2) {
                    LOG_INFO("Starting multi-video SLAM on {} videos from {}",
                             discovered.size(), lfs::core::path_to_utf8(capture_path));
                    slam_options.videos = discovered;
                    slam_options.video = discovered.front();
                }
                if (slam_options.calibration.empty() && !bundle.calibration_json.empty()) {
                    slam_options.calibration = bundle.calibration_json;
                    LOG_INFO("Auto-discovered SLAM calibration file: {}",
                             lfs::core::path_to_utf8(bundle.calibration_json.filename()));
                }
            }
            if (!params.dataset.camera_masks.empty()) {
                auto built_masks = lfs::slam::buildSlamCaptureMasks(slam_options, params.dataset.camera_masks);
                if (!built_masks) {
                    LOG_ERROR("{}", built_masks.error().user_message());
                    return 1;
                }
                slam_options.capture_masks = std::move(*built_masks);
            }
            const bool will_export_colmap = !params.dataset.output_path.empty();
            TerminalProgressBar progress_bar("SLAM");
            float progress = 0.0f;
            int last_percent = -1;
            auto last_phase = lfs::slam::SlamPhase::Idle;
            auto last_refresh = std::chrono::steady_clock::now() - std::chrono::seconds(1);
            progress_bar.report(0.0f, "Opening capture...");

            auto& loc = lfs::event::LocalizationManager::getInstance();
            if (!loc.hasKey("capture.err_rig_open")) {
                const auto locale_dir = lfs::core::getLocalesDir();
                if (lfs::core::native_fs::is_directory(locale_dir)) {
                    (void)loc.initialize(lfs::core::path_to_utf8(locale_dir));
                }
            }

            lfs::slam::Session session;
            try {
                session.start(slam_options);
            } catch (const std::exception& e) {
                progress_bar.abort();
                LOG_ERROR("Failed to start SLAM: {}", e.what());
                return 1;
            }

            auto toProgressSample = [](const lfs::slam::Snapshot& snap) -> SlamCliProgressSample {
                return SlamCliProgressSample{
                    .phase = static_cast<SlamCliPhase>(static_cast<uint8_t>(snap.phase)),
                    .startup_progress = snap.startup_progress,
                    .timestamp = snap.timestamp,
                    .duration = snap.duration,
                    .progress_start_time = snap.progress_start_time,
                    .progress_end_time = snap.progress_end_time,
                    .frames = snap.frames,
                    .tracked_frames = snap.tracked_frames,
                    .keyframes = snap.keyframes,
                    .map_points = snap.map_points,
                    .depth_point_count = snap.depth_point_count,
                    .depth_views = snap.depth_views,
                    .depth_total = snap.depth_total,
                    .loop_closures = snap.loop_closures,
                    .state = snap.state,
                };
            };

            bool stop_sent = false;
            while (true) {
                if (!stop_sent && coordinator.stop_token().stop_requested()) {
                    stop_sent = true;
                    progress_bar.abort();
                    LOG_INFO("Stopping SLAM reconstruction...");
                    session.stop();
                    break;
                }
                const auto snap = session.snapshot();
                const auto sample = toProgressSample(*snap);
                progress = computeSlamCliProgress(sample, progress, will_export_colmap);
                const int percent = static_cast<int>(std::clamp(progress, 0.0f, 1.0f) * 100.0f);
                const auto now = std::chrono::steady_clock::now();
                const bool phase_changed = snap->phase != last_phase;
                const bool percent_changed = percent != last_percent;
                const bool refresh_due = (now - last_refresh) >= std::chrono::milliseconds(250);
                if (phase_changed || percent_changed || refresh_due) {
                    progress_bar.report(progress, formatSlamCliStage(sample));
                    last_percent = percent;
                    last_phase = snap->phase;
                    last_refresh = now;
                }
                if (!snap->running)
                    break;
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            session.stop();
            const auto final_snap = session.snapshot();
            if (!final_snap->error.empty()) {
                progress_bar.abort();
                LOG_ERROR("SLAM reconstruction failed: {}", final_snap->error);
                return 1;
            }
            if (final_snap->state == "Stopped" || coordinator.stop_token().stop_requested()) {
                progress_bar.abort();
                LOG_WARN("SLAM reconstruction stopped before completion");
                return 130;
            }
            if (will_export_colmap) {
                progress_bar.report(0.99f, "Exporting COLMAP...");
                try {
                    lfs::slam::DatasetFrameSelectionOptions sel_opts;
                    sel_opts.enabled = params.slam_frame_select;
                    sel_opts.sharp_only = params.slam_sharp_only;
                    sel_opts.min_sharpness_ratio = params.slam_min_sharpness_ratio;
                    sel_opts.spatial_select = params.slam_spatial_select;
                    sel_opts.max_overlap_pct = params.slam_max_overlap_pct;
                    sel_opts.target_max_frames = params.slam_max_frames;
                    sel_opts.target_export_fps = params.slam_export_fps;
                    session.exportColmap(params.dataset.output_path, 4000000, sel_opts);
                } catch (const std::exception& e) {
                    progress_bar.abort();
                    LOG_ERROR("Failed to export COLMAP dataset to {}: {}",
                              lfs::core::path_to_utf8(params.dataset.output_path), e.what());
                    return 1;
                }
            }
            progress_bar.complete();
            if (final_snap->reprojection_rms_px > 0.0) {
                LOG_INFO("SLAM finished: {} tracked frames, {} keyframes, {} map points, {:.2f} px RMSE (med={:.2f} px, {})",
                         final_snap->tracked_frames, final_snap->keyframes, final_snap->map_points,
                         final_snap->reprojection_rms_px, final_snap->reprojection_median_px, final_snap->message);
            } else {
                LOG_INFO("SLAM finished: {} tracked frames, {} keyframes, {} map points, {:.2f} px RMSE ({})",
                         final_snap->tracked_frames, final_snap->keyframes, final_snap->map_points,
                         final_snap->image_rmse, final_snap->message);
            }
            if (final_snap->sky_masked_keypoints > 0) {
                LOG_INFO("SLAM sky filter: {} sky keypoints ignored ({:.1f}% sky in last probe)",
                         final_snap->sky_masked_keypoints, 100.0f * final_snap->sky_fraction);
            }
            if (will_export_colmap) {
                LOG_INFO("Exported COLMAP dataset to {}", lfs::core::path_to_utf8(params.dataset.output_path));
            }
            return 0;
        }

#if LFS_BUILD_TRAINER
        int runHeadlessTemporal(core::param::TrainingParameters& params, HeadlessRunCoordinator& coordinator) {
            const auto requested_stem = params.dataset.output_stem();
            const auto stem = requested_stem.empty() ? "temporal" : requested_stem;
            const auto output = params.dataset.output_path / core::utf8_to_path(stem + ".ply");
            const auto partial_output = params.dataset.output_path / core::utf8_to_path(stem + "-partial.ply");
            const auto project = params.dataset.project_file();
            for (const auto* path : {&output, &partial_output, &project}) {
                if (core::native_fs::exists(*path)) {
                    LOG_ERROR("Temporal output already exists: {}", core::path_to_utf8(*path));
                    return 1;
                }
            }
            const auto frames = training::read_temporal_capture(params.dataset.data_path, params.dataset.data_path.parent_path());
            if (!frames) {
                LOG_ERROR("{}", lfs::format_for_developer(frames.error()));
                return 1;
            }
            auto captures = training::loadTemporalTrainingCapture(params, *frames, coordinator.stop_token());
            if (!captures) {
                LOG_ERROR("{}", lfs::format_for_developer(captures.error()));
                return coordinator.interrupted() ? coordinator.interrupted_exit_code() : 1;
            }
            auto prepared = training::prepareTemporalTrainingInput(params, std::move(*captures), coordinator.stop_token());
            if (!prepared) {
                LOG_ERROR("{}", lfs::format_for_developer(prepared.error()));
                return coordinator.interrupted() ? coordinator.interrupted_exit_code() : 1;
            }
            captures->clear();
            if (!params.cli_step_values_set && !params.overrides.has_optimization_key("steps_scaler")) {
                std::unordered_set<double> times;
                for (const auto& camera : prepared->scene->getActiveCameras()) {
                    if (const auto t = camera->capture_seconds())
                        times.insert(*t);
                }
                if (!times.empty()) {
                    constexpr size_t steps_per_time = 100;
                    constexpr size_t minimum_steps = 6000;
                    if (times.size() > static_cast<size_t>(std::numeric_limits<int>::max()) / steps_per_time) {
                        LOG_ERROR("Temporal iteration count exceeds the trainer limit");
                        return 1;
                    }
                    const size_t target = std::max(minimum_steps, times.size() * steps_per_time);
                    if (params.optimization.iterations != target) {
                        auto scaled = params.optimization.scaled_to_iterations(target);
                        const float user_scaler = params.optimization.steps_scaler > 0.f
                                                      ? params.optimization.steps_scaler / params.optimization.image_count_scaler
                                                      : 1.f;
                        scaled.image_count_scaler = scaled.steps_scaler / user_scaler;
                        if (const auto error = scaled.validate(); !error.empty()) {
                            LOG_ERROR("Auto-scaled temporal schedule invalid: {}", error);
                            return 1;
                        }
                        params.optimization = std::move(scaled);
                        LOG_INFO("Auto-scaled headless temporal schedule to {} iterations ({} capture timestamps)",
                                 target, times.size());
                    }
                }
            }
            auto trainer = std::make_unique<training::Trainer>(*prepared->scene);
            if (!params.python_scripts.empty()) {
                trainer->set_python_scripts(params.python_scripts);
                vis::gui::panels::PythonScriptManagerState::getInstance().setScripts(params.python_scripts);
                if (!python::ensure_plugins_loaded(true)) {
                    LOG_ERROR("Failed to load plugins before running headless Python scripts");
                    return 1;
                }
            }
            if (const auto initialized = trainer->initialize(
                    params, prepared->scene->getActiveCameras(),
                    training::Trainer::TemporalInitialization{prepared->motion});
                !initialized) {
                LOG_ERROR("Failed to initialize temporal trainer: {}", initialized.error());
                return 1;
            }
            prepared->motion.clear();
            training::grant_headless_project_saves(*trainer, params);
            std::shared_ptr<vis::TrainerManager> manager;
            if (params.server.tcp_connection) {
                manager = std::make_shared<vis::TrainerManager>();
                manager->setTrainer(std::move(trainer));
                try {
                    trainWithTcp(params, manager, coordinator);
                } catch (const std::exception& e) {
                    LOG_ERROR("Headless TCP lifecycle failed: {}", e.what());
                    return 1;
                }
                if (manager->getStateMachine().getFinishReason() == vis::FinishReason::Error) {
                    LOG_ERROR("Training error: {}", manager->getLastError());
                    return 1;
                }
            } else if (const auto trained = trainer->train(coordinator.stop_token()); !trained) {
                LOG_ERROR("{}", lfs::format_for_developer(trained.error()));
                return 1;
            }
            auto* active_trainer = manager ? manager->getTrainer() : trainer.get();
            const auto updates = active_trainer->get_strategy_mutable().get_optimizer().get_step_count(training::ParamType::Means);
            const bool interrupted = updates < active_trainer->get_total_iterations() &&
                                     (active_trainer->has_stopped() || coordinator.interrupted() ||
                                      (manager && manager->getStateMachine().getFinishReason() == vis::FinishReason::UserStopped));
            const int exit_code = interrupted && coordinator.interrupted() ? coordinator.interrupted_exit_code() : 0;
            const auto& destination = interrupted ? partial_output : output;
            if (interrupted && updates == 0)
                return exit_code;
            if (core::native_fs::exists(destination)) {
                LOG_ERROR("Temporal output already exists: {}", core::path_to_utf8(destination));
                return interrupted ? exit_code : 1;
            }
            if (const auto saved = training::exportTemporalTrainingModel(*active_trainer, destination); !saved) {
                LOG_ERROR("{}", lfs::format_for_developer(saved.error()));
                return 1;
            }
            LOG_INFO("Saved temporal PLY to {}", core::path_to_utf8(destination));
            return exit_code;
        }
#endif

        int runHeadless(std::unique_ptr<lfs::core::param::TrainingParameters> params) {
            if (params->slam_capture_path) {
                return runHeadlessSlam(*params);
            }
#if LFS_BUILD_TRAINER
            if (params->dataset.data_path.empty() &&
                !params->resume_checkpoint &&
                !params->resume_project) {
                LOG_ERROR("Headless mode requires --data-path or --resume");
                return 1;
            }

            lfs::event::CommandCenterBridge::instance().set(&lfs::training::CommandCenter::instance());
            HeadlessRunCoordinator coordinator;
            HeadlessPluginSignalGuard plugin_signals;
            if (params->temporal_training) {
                const auto result = runHeadlessTemporal(*params, coordinator);
                core::teardown_gpu_before_exit();
                if (result == 0)
                    core::mark_clean_exit();
                if (!params->python_scripts.empty()) {
                    python::finalize();
                    core::flush_and_exit(result);
                }
                return result;
            }

            bool final_export_failed = false;
            // A failed export is recorded, not returned: the trainer and the GPU still have to be released.
            const auto export_and_shutdown = [&](std::unique_ptr<training::Trainer>& trainer,
                                                 const core::param::TrainingParameters& export_params,
                                                 core::Scene& scene) {
                const auto fail = [&](const lfs::Error& error) {
                    LOG_ERROR("{}", lfs::format_for_developer(error));
                    final_export_failed = true;
                };
                const auto exported = training::export_final_splats(*trainer, export_params);
                auto session_colors = exported ? training::prepare_session_colors(*trainer, export_params)
                                               : lfs::Result<std::optional<training::SessionColors>>{std::nullopt};
                trainer->shutdown();
                static_cast<void>(trainer.release());
                if (!exported)
                    return fail(exported.error());
                if (!session_colors)
                    return fail(session_colors.error());
                if (!*session_colors)
                    return;
                // The main outputs are written; the session runs need the device the main model holds.
                scene.clear();
                core::Tensor::trim_memory_pool();
                if (const auto refit = training::run_session_colors(**session_colors, coordinator.stop_token()); !refit) {
                    if (refit.error().code() == lfs::ErrorCode::Cancelled) {
                        LOG_WARN("{}; the main outputs are complete", lfs::format_for_developer(refit.error()));
                        return;
                    }
                    fail(refit.error());
                }
            };
            {
                core::Scene scene;

                if (params->resume_project) {
                    auto project =
                        loadTrainingProject(
                            *params, scene);
                    if (!project) {
                        LOG_ERROR(
                            "Failed to load training project: {}",
                            lfs::format_for_developer(
                                project.error()));
                        return 1;
                    }

                    if (!project->params
                             .python_scripts
                             .empty()) {
                        vis::gui::panels::
                            PythonScriptManagerState::
                                getInstance()
                                    .setScripts(
                                        project->params
                                            .python_scripts);
                    }
                    if (!project->params
                             .python_scripts
                             .empty() &&
                        !python::ensure_plugins_loaded(
                            true)) {
                        LOG_ERROR(
                            "Failed to load plugins before running "
                            "headless Python scripts");
                        return 1;
                    }
                    std::optional<
                        io::project::RecoverySession>
                        recovery_session;
                    if (const auto* session =
                            project->document
                                .recovery_session()) {
                        recovery_session = *session;
                    }
                    auto installed =
                        training::
                            installTrainerFromProjectCheckpoint(
                                scene,
                                project->document
                                    .document(),
                                project
                                    ->checkpoint_uuid,
                                project->params,
                                core::path_to_utf8(
                                    *params
                                         ->resume_project),
                                project->iteration,
                                recovery_session);
                    if (!installed) {
                        LOG_ERROR(
                            "Failed to restore project trainer state: {}",
                            installed.error());
                        return 1;
                    }
                    auto trainer =
                        std::move(installed->trainer);
                    if (project->params.optimization.enable_eval)
                        trainer->set_lpips_weights_preparer([allow_download = !params->no_download] { return prepare_lpips_weights(allow_download); });
                    training::grant_headless_project_saves(
                        *trainer, project->params,
                        headless_project_save_destination(
                            *params, *params->resume_project),
                        project->snapshot_source_path);
                    LOG_INFO(
                        "Project display hydration complete; full "
                        "trainer state restored at iteration {}",
                        project->iteration);

                    core::Tensor::trim_memory_pool();
                    if (const auto result =
                            trainer->train(
                                coordinator
                                    .stop_token());
                        !result) {
                        LOG_ERROR(
                            "Training error: {}",
                            lfs::format_for_developer(
                                result.error()));
                        return 1;
                    }
                    if (auto rebound = params->dataset.output_path_explicit
                                           ? lfs::Result<void>{}
                                           : project->document.rebind_after_durable_merge();
                        !rebound) {
                        LOG_ERROR(
                            "Headless recovery merge could not rebind the live project document: {}",
                            lfs::format_for_developer(
                                rebound.error()));
                        return 1;
                    }
                    export_and_shutdown(trainer, with_export_folder(*params, params->resume_project->parent_path()), scene);
                } else if (params->resume_checkpoint) {
                    const auto ckpt_params_result = loadCheckpointParams(*params, scene);
                    if (!ckpt_params_result) {
                        LOG_ERROR("Failed to load checkpoint: {}", ckpt_params_result.error());
                        return 1;
                    }

                    auto trainer = std::make_unique<training::Trainer>(scene);

                    if (!params->python_scripts.empty()) {
                        trainer->set_python_scripts(params->python_scripts);
                        vis::gui::panels::PythonScriptManagerState::getInstance().setScripts(params->python_scripts);
                    }

                    if (!params->python_scripts.empty() && !python::ensure_plugins_loaded(true)) {
                        LOG_ERROR("Failed to load plugins before running headless Python scripts");
                        return 1;
                    }

                    if (const auto result = trainer->initialize(*ckpt_params_result); !result) {
                        LOG_ERROR("Failed to initialize trainer: {}", result.error());
                        return 1;
                    }
                    training::grant_headless_project_saves(
                        *trainer, *ckpt_params_result);

                    // initialize() already loads resume_checkpoint and propagates errors.
                    LOG_INFO("Resumed from iteration {}", trainer->get_current_iteration());
                    if (ckpt_params_result->optimization.enable_eval)
                        trainer->set_lpips_weights_preparer([allow_download = !params->no_download] { return prepare_lpips_weights(allow_download); });

                    core::Tensor::trim_memory_pool();

                    if (const auto result = trainer->train(coordinator.stop_token()); !result) {
                        LOG_ERROR("Training error: {}", lfs::format_for_developer(result.error()));
                        if (!params->python_scripts.empty()) {
                            core::teardown_gpu_before_exit();
                            python::finalize();
                            core::flush_and_exit(1);
                        }
                        return 1;
                    }
                    export_and_shutdown(trainer, with_export_folder(*params, ckpt_params_result->dataset.output_path), scene);
                } else {
                    adoptDatasetCameraMasks(*params);
                    if (const auto result = training::loadTrainingDataIntoScene(*params, scene); !result) {
                        LOG_ERROR("Failed to load training data: {}", result.error());
                        return 1;
                    }
                    resolveHeadlessSchedule(*params, scene);

                    if (const auto result = training::initializeTrainingModel(*params, scene); !result) {
                        LOG_ERROR("Failed to initialize model: {}", result.error());
                        return 1;
                    }

                    auto trainer = std::make_unique<training::Trainer>(scene);

                    if (!params->python_scripts.empty()) {
                        trainer->set_python_scripts(params->python_scripts);
                        vis::gui::panels::PythonScriptManagerState::getInstance().setScripts(params->python_scripts);
                    }

                    if (!params->python_scripts.empty() && !python::ensure_plugins_loaded(true)) {
                        LOG_ERROR("Failed to load plugins before running headless Python scripts");
                        return 1;
                    }

                    if (const auto result = trainer->initialize(*params); !result) {
                        LOG_ERROR("Failed to initialize trainer: {}", result.error());
                        return 1;
                    }
                    if (params->optimization.enable_eval)
                        trainer->set_lpips_weights_preparer([allow_download = !params->no_download] { return prepare_lpips_weights(allow_download); });
                    training::grant_headless_project_saves(
                        *trainer, *params,
                        headless_dataset_project_destination(*params),
                        params->dataset_project);

                    core::Tensor::trim_memory_pool();

                    if (const auto result = trainer->train(coordinator.stop_token()); !result) {
                        LOG_ERROR("Training error: {}", lfs::format_for_developer(result.error()));
                        if (!params->python_scripts.empty()) {
                            core::teardown_gpu_before_exit();
                            python::finalize();
                            core::flush_and_exit(1);
                        }
                        return 1;
                    }
                    export_and_shutdown(trainer, *params, scene);
                }

                if (final_export_failed) {
                    LOG_ERROR("Headless training finished but a final export failed");
                }
                core::teardown_gpu_before_exit();
                core::mark_clean_exit();
                core::flush_and_exit(final_export_failed ? 1 : 0);
            }

            core::teardown_gpu_before_exit();

            const int exit_code = coordinator.interrupted() ? coordinator.interrupted_exit_code() : 0;
            if (!params->python_scripts.empty()) {
                python::finalize();
                core::flush_and_exit(exit_code);
            }
            return exit_code;

#else
            LOG_ERROR("Training is not included in this build");
            return 1;
#endif
        }

        // eval subcommand: restore the model like a resume (or load a splat file as saved) and score it.
        int runHeadlessEvaluation(std::unique_ptr<lfs::core::param::TrainingParameters> params) {
#if LFS_BUILD_TRAINER
            lfs::event::CommandCenterBridge::instance().set(&lfs::training::CommandCenter::instance());
            core::Scene scene;
            std::unique_ptr<training::Trainer> trainer;

            if (params->resume_project) {
                auto project = loadTrainingProject(*params, scene);
                if (!project) {
                    LOG_ERROR("Failed to load the project: {}", lfs::format_for_developer(project.error()));
                    return 1;
                }
                std::optional<io::project::RecoverySession> recovery_session;
                if (const auto* session = project->document.recovery_session()) {
                    recovery_session = *session;
                }
                auto installed = training::installTrainerFromProjectCheckpoint(
                    scene, project->document.document(), project->checkpoint_uuid, project->params,
                    core::path_to_utf8(*params->resume_project), project->iteration, recovery_session);
                if (!installed) {
                    LOG_ERROR("Failed to restore the project model: {}", installed.error());
                    return 1;
                }
                trainer = std::move(installed->trainer);
            } else if (params->resume_checkpoint) {
                const auto ckpt_params = loadCheckpointParams(*params, scene);
                if (!ckpt_params) {
                    LOG_ERROR("Failed to load checkpoint: {}", ckpt_params.error());
                    return 1;
                }
                trainer = std::make_unique<training::Trainer>(scene);
                if (const auto result = trainer->initialize(*ckpt_params); !result) {
                    LOG_ERROR("Failed to initialize trainer: {}", result.error());
                    return 1;
                }
            } else {
                adoptDatasetCameraMasks(*params);
                if (const auto result = training::loadTrainingDataIntoScene(*params, scene); !result) {
                    LOG_ERROR("Failed to load the dataset: {}", result.error());
                    return 1;
                }
                if (const auto result = training::initializeTrainingModel(*params, scene); !result) {
                    LOG_ERROR("Failed to load the model: {}", result.error());
                    return 1;
                }
                trainer = std::make_unique<training::Trainer>(scene);
                if (const auto result = trainer->initialize(*params); !result) {
                    LOG_ERROR("Failed to initialize trainer: {}", result.error());
                    return 1;
                }
                auto& model = trainer->get_strategy_mutable().get_model();
                model.set_active_sh_degree(model.get_max_sh_degree());
            }

            trainer->set_lpips_weights_preparer([allow_download = !params->no_download] { return prepare_lpips_weights(allow_download); });
            core::Tensor::trim_memory_pool();
            const auto result = trainer->evaluate_current_model();
            trainer->shutdown();
            static_cast<void>(trainer.release());
            if (!result) {
                LOG_ERROR("Evaluation failed: {}", lfs::format_for_developer(result.error()));
                return 1;
            }
            LOG_INFO("Evaluation written to {}", core::path_to_utf8(params->dataset.output_path));
            core::teardown_gpu_before_exit();
            core::mark_clean_exit();
            core::flush_and_exit(0);
#else
            LOG_ERROR("Training is not included in this build");
            return 1;
#endif
        }

        // Renders a sequencer camera path against a trained scene to a video file, headless.
        int runHeadlessRender(std::unique_ptr<lfs::core::param::TrainingParameters> params) {
            const auto& cfg = *params->render_path;

            auto graphics_context = vis::createGraphicsContext();
            auto& context = *graphics_context;
            if (!context.initializeHeadless()) {
                LOG_ERROR("Off-screen renderer initialization failed: {}", context.lastError());
                return 1;
            }
            auto renderer = vis::createSceneRenderer(context);
            const auto splat_allocator = context.splatTensorAllocator(true);

            // Pipeline creation does not read the scene. Overlap it with the load.
            auto loading = std::async(std::launch::async, [&]() -> std::expected<std::shared_ptr<core::SplatData>, std::string> {
                std::shared_ptr<core::SplatData> model;
                const auto load_ext = lfs::core::path_to_utf8(cfg.load_path.extension());
                if (load_ext == ".resume") {
                    auto splat_result = core::load_checkpoint_splat_data(cfg.load_path);
                    if (!splat_result) {
                        return std::unexpected(std::format("Failed to load checkpoint: {}", splat_result.error()));
                    }
                    model = std::make_shared<core::SplatData>(std::move(*splat_result));
                } else {
                    auto loader = lfs::io::Loader::create();
                    lfs::io::LoadOptions load_options;
                    load_options.splat_tensor_allocator = splat_allocator;
                    auto load_result = loader->load(cfg.load_path, load_options);
                    if (!load_result) {
                        return std::unexpected(std::format("Failed to load scene: {}", load_result.error().message));
                    }
                    if (auto* const splat = std::get_if<std::shared_ptr<core::SplatData>>(&load_result->data)) {
                        model = *splat;
                    } else {
                        return std::unexpected(std::format(
                            "--render-load is not a Gaussian splat scene: {}", core::path_to_utf8(cfg.load_path)));
                    }
                }
                if (!model || model->size() == 0) {
                    return std::unexpected(std::format(
                        "Loaded scene has no Gaussians: {}", core::path_to_utf8(cfg.load_path)));
                }
                if (!lfs::io::splatTensorsRendererReady(*model)) {
                    if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(*model, splat_allocator); !migrated) {
                        return std::unexpected(std::format(
                            "Failed to prepare scene for rendering: {}", migrated.error().message));
                    }
                }
                return model;
            });
            const auto pipelines = renderer->prepareDevice();
            auto loaded = loading.get();
            if (!pipelines) {
                LOG_ERROR("Off-screen renderer initialization failed: {}", pipelines.error());
                return 1;
            }
            if (!loaded) {
                LOG_ERROR("{}", loaded.error());
                return 1;
            }
            std::shared_ptr<core::SplatData> model = std::move(*loaded);

            lfs::sequencer::Timeline timeline;
            if (!timeline.loadFromJson(core::path_to_utf8(cfg.camera_path)) || timeline.empty()) {
                LOG_ERROR("Failed to load camera path (or it has no keyframes): {}", core::path_to_utf8(cfg.camera_path));
                return 1;
            }

            lfs::io::video::VideoEncoder encoder;
            lfs::io::video::VideoExportOptions options;
            options.preset = lfs::io::video::VideoPreset::CUSTOM;
            options.width = cfg.width;
            options.height = cfg.height;
            options.framerate = cfg.fps;
            options.crf = cfg.crf;
            options.provenance = cfg.include_provenance ? core::make_provenance_stamp()
                                                        : core::make_minimal_provenance_stamp();
            if (const auto open_result = encoder.open(cfg.output_path, options); !open_result) {
                LOG_ERROR("Failed to open video encoder: {}", open_result.error());
                return 1;
            }

            const float duration = timeline.clipDuration();
            const std::vector<glm::mat4> model_transforms{
                rendering::DATA_TO_VISUALIZER_WORLD_AXES_4};
            const int total_frames = lfs::io::video::videoExportFrameCount(duration, cfg.fps);
            LOG_INFO("Rendering {} frame(s) ({:.2f}s @ {}fps) from {} to {}",
                     total_frames, duration, cfg.fps,
                     core::path_to_utf8(cfg.camera_path), core::path_to_utf8(cfg.output_path));

            vis::RenderTargetRegistry targets;
            const auto target = targets.allocate();
            for (int frame = 0; frame < total_frames; ++frame) {
                const float t = lfs::io::video::videoExportSampleTime(frame, cfg.fps);
                const auto cam_state = timeline.evaluate(t);

                rendering::ViewportRenderRequest request;
                request.scene.model_transforms = &model_transforms;
                request.frame_view.size = {cfg.width, cfg.height};
                request.frame_view.rotation = glm::mat3_cast(cam_state.rotation);
                request.frame_view.translation = cam_state.position;
                request.frame_view.focal_length_mm = cam_state.focal_length_mm;
                // The loaded scene is immutable for the whole path. The live-training
                // upload flag shares the training arena and disables the immutable HiGS chain.
                auto rendered = renderer->render(*model, request, frame == 0,
                                                 target, false, true);
                if (!rendered) {
                    LOG_ERROR("Failed to render frame {}: {}", frame, rendered.error());
                    return 1;
                }
                auto image = renderer->readOutputImage(target);
                if (!image) {
                    LOG_ERROR("Failed to read frame {}: {}", frame, image.error());
                    return 1;
                }
                auto image_hwc = **image;

                const auto write_result = encoder.writeFrame(image_hwc);
                if (!write_result) {
                    LOG_ERROR("Failed to encode frame {}: {}", frame, write_result.error());
                    if (const auto close_result = encoder.close(); !close_result)
                        LOG_WARN("Failed to finalize partial video: {}", close_result.error());
                    return 1;
                }
                LOG_INFO("Encoded frame {}/{}", frame + 1, total_frames);
            }

            if (const auto close_result = encoder.close(); !close_result) {
                LOG_ERROR("Failed to finalize video: {}", close_result.error());
                return 1;
            }

            LOG_INFO("Wrote {} frame(s) to {}", total_frames, core::path_to_utf8(cfg.output_path));
            core::mark_clean_exit();
            return 0;
        }

        // Only an accurate paraphrase of SM 7.5 — Turing also covers the GTX 16-series and T4,
        // so this must not say "RTX only". Drop the hint if the floor ever moves.
#if LFS_HAS_CUDA
        constexpr std::string_view kMinGpuHint =
            LFS_MIN_SM == 75 ? " Cards from the GTX 16-series, RTX 20-series and newer qualify." : "";
#endif

        // English literals on purpose: this runs before the visualizer exists, so
        // LocalizationManager has no catalog loaded yet. Do not convert to LOC(...).
        void reportFatalStartupError(const std::string& title, const std::string& message,
                                     const bool show_dialog) {
            // Only the training argument path reaches Logger::init, so for convert, mesh2splat,
            // preprocess and --warmup a LOG_ERROR would be dropped and the refusal would look
            // like a silent exit. Same fallback contract as error_reporter.cpp.
            if (core::Logger::get().is_ready()) {
                LOG_ERROR("{}", message);
            } else {
                std::println(stderr, "{}", message);
            }
#ifdef WIN32
            if (show_dialog) {
                MessageBoxW(nullptr, core::utf8_to_wstring(message).c_str(),
                            core::utf8_to_wstring(title).c_str(), MB_ICONERROR | MB_OK);
            }
#else
            (void)title;
            (void)show_dialog;
#endif
        }

    } // namespace

    // The binary only carries code for SM >= LFS_MIN_SM, so a lower card can never JIT our
    // kernels. Without this gate the first launch inside warmup_kernels dies with no
    // user-facing message (#1540). show_dialog is false for CLI-only modes: a modal in a
    // non-interactive process blocks it forever.
    bool preflightGpu(const bool show_dialog, const bool viewer_only) {
        // Falling back changes the default, so it must not be resolved yet.
        if (lfs::core::configured_gpu_backend() == lfs::core::GpuBackend::Metal) {
            // Training reaches Trainer::initialize, which names any missing families.
            if (lfs::core::gpu_backend_available(lfs::core::GpuBackend::Metal))
                return true;
#ifndef LFS_GRAPHICS_METAL
            if (viewer_only) {
                if (lfs::core::gpu_backend_available(lfs::core::GpuBackend::Vulkan) &&
                    lfs::core::set_default_gpu_backend(lfs::core::GpuBackend::Vulkan).has_value()) {
                    LOG_WARN("The Metal tensor backend needs macOS 26 and a Metal 4 GPU; the viewer runs "
                             "on the Vulkan tensor backend");
                    return true;
                }
            }
#endif
            reportFatalStartupError(
                "LichtFeld Studio - No usable GPU",
#ifdef LFS_GRAPHICS_METAL
                "This Metal-only build requires macOS 26 and a Metal 4 GPU. Vulkan fallback is not compiled into this application.",
#else
                "The selected Metal tensor backend requires macOS 26 and a Metal 4 GPU; only the viewer can fall back to Vulkan.",
#endif
                show_dialog);
            return false;
        }
#if LFS_HAS_CUDA
        if (lfs::core::configured_gpu_backend() == lfs::core::GpuBackend::Vulkan) {
            if (lfs::core::gpu_backend_available(lfs::core::GpuBackend::Vulkan)) {
                return true;
            }
            reportFatalStartupError(
                "LichtFeld Studio - No usable GPU",
                "The selected Vulkan tensor backend requires a Vulkan GPU.",
                show_dialog);
            return false;
        }
        const bool cuda_usable =
            lfs::core::gpu_backend_available(lfs::core::GpuBackend::CUDA);
        // A usable CUDA session must not initialize a saved, inactive Vulkan
        // adapter merely to check a fallback it does not need.
        const auto vulkan_usable = [] {
            return lfs::core::gpu_backend_available(lfs::core::GpuBackend::Vulkan);
        };
        const bool explicit_cuda = lfs::vis::gpuStartupBackendRequest() == lfs::core::GpuBackend::CUDA;
        bool nvidia_present = false;
        if (!cuda_usable) {
            const auto hardware = lfs::core::enumerate_vulkan_hardware();
            nvidia_present = std::ranges::any_of(hardware, [](const auto& device) {
                return device.vendor_id == 0x10de && !device.software;
            });
        }
        // A CUDA-capable computer with a broken driver is not a Vulkan-only
        // computer. Preserve the actionable failure and the user's request.
        const bool may_fallback = !cuda_usable && !explicit_cuda && !nvidia_present;
        switch (decide_gpu_preflight(viewer_only, cuda_usable, may_fallback && vulkan_usable(), explicit_cuda, nvidia_present)) {
        case GpuPreflightDecision::UseVulkan: {
            const lfs::Status backend = lfs::core::set_default_gpu_backend(
                lfs::core::GpuBackend::Vulkan);
            if (!backend.has_value()) {
                reportFatalStartupError(
                    "LichtFeld Studio - No usable GPU",
                    std::format("No usable NVIDIA GPU found, and the Vulkan tensor backend "
                                "could not be selected ({}).",
                                lfs::format_for_developer(backend.error())),
                    show_dialog);
                return false;
            }
            LOG_WARN("GPU fallback: requested=Auto, effective=Vulkan, reason=no CUDA GPU detected; viewer and training use Vulkan");
            return true;
        }
        case GpuPreflightDecision::Fatal:
            reportFatalStartupError(
                "LichtFeld Studio - No usable GPU",
                std::format("CUDA is unavailable{}. LichtFeld Studio requires an NVIDIA GPU with compute capability {}.{} or newer.{} "
                            "For NVIDIA hardware, install or update the NVIDIA driver (570 or newer; CUDA 12.8 required). "
                            "{}",
                            nvidia_present ? " on the detected NVIDIA GPU" : "",
                            LFS_MIN_SM / 10, LFS_MIN_SM % 10, kMinGpuHint,
                            nvidia_present ? "To use Vulkan instead, select it explicitly in Hardware & GPUs."
                                           : "To use another GPU, select Auto or Vulkan in Hardware & GPUs."),
                show_dialog);
            return false;
        case GpuPreflightDecision::UseCuda:
            break;
        }

        const auto info = lfs::core::check_cuda_version();
        if (info.query_failed) {
            reportFatalStartupError("LichtFeld Studio - CUDA driver query failed",
                                    "Could not query the NVIDIA CUDA driver. Install or update the NVIDIA driver (570 or newer; CUDA 12.8 required).",
                                    show_dialog);
            return false;
        } else {
            LOG_INFO("CUDA driver version: {}.{}", info.major, info.minor);
            if (!info.supported) {
                reportFatalStartupError(
                    "LichtFeld Studio - Incompatible driver",
                    std::format("CUDA {}.{} is too old. LichtFeld Studio requires CUDA 12.8 or "
                                "newer, which needs NVIDIA driver 570 or newer.",
                                info.major, info.minor),
                    show_dialog);
                return false;
            }
        }

        cudaDeviceProp prop{};
        if (const cudaError_t err = cudaGetDeviceProperties(&prop, lfs::core::selected_cuda_device()); err != cudaSuccess) {
            reportFatalStartupError(
                "LichtFeld Studio - No usable GPU",
                std::format("No usable NVIDIA GPU found ({}). LichtFeld Studio requires an "
                            "NVIDIA GPU with compute capability {}.{} or newer.{}",
                            cudaGetErrorString(err), LFS_MIN_SM / 10, LFS_MIN_SM % 10, kMinGpuHint),
                show_dialog);
            return false;
        }

        LOG_INFO("GPU: {} (SM {}.{}, {} MB)", prop.name, prop.major, prop.minor,
                 prop.totalGlobalMem / (1024 * 1024));

        if (const int device_sm = prop.major * 10 + prop.minor; device_sm < LFS_MIN_SM) {
            reportFatalStartupError(
                "LichtFeld Studio - Incompatible GPU",
                std::format("This PC's GPU ({}) has compute capability {}.{}, below the {}.{} "
                            "this build requires.{}",
                            prop.name, prop.major, prop.minor, LFS_MIN_SM / 10, LFS_MIN_SM % 10,
                            kMinGpuHint),
                show_dialog);
            return false;
        }
        lfs::core::activate_selected_cuda_device();
        return true;
#else
        if (lfs::core::gpu_backend_available(lfs::core::GpuBackend::Vulkan)) {
            return true;
        }
        reportFatalStartupError(
            "LichtFeld Studio - No usable GPU",
            "CUDA is not compiled into this build and no Vulkan GPU is available.",
            show_dialog);
        return false;
#endif
    }

#if LFS_HAS_CUDA
    void analyzeCudaContextDistribution() {
        lfs::core::activate_selected_cuda_device();
        auto& p = lfs::diagnostics::VramProfiler::instance();
        const auto report_limit_status = [](const cudaError_t status, const char* operation) {
            if (status != cudaSuccess)
                LOG_WARN("CUDA startup {} failed: {}", operation, cudaGetErrorString(status));
        };

        // Phase 1: primary context creation. cudaFree(nullptr) forces the primary
        // context to exist on the selected device.
        report_limit_status(cudaFree(nullptr), "context initialization");

        // Shrink the per-thread stack reserve from the 1 KiB default. Our kernels do not
        // recurse and have small frames; 256 B is comfortable and avoids ~144-192 MiB of
        // unused driver stack reservation on high-SM GPUs.
        report_limit_status(cudaDeviceSetLimit(cudaLimitStackSize, 256), "stack limit update");

        // Phase 2: default cudaMallocAsync pool. Query its initial backing reservation.
        std::size_t pool_reserved = 0;
        int device = 0;
        if (cudaGetDevice(&device) == cudaSuccess) {
#if CUDART_VERSION >= 12080
            cudaMemPool_t pool = nullptr;
            if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess) {
                std::uint64_t reserved = 0;
                if (cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) ==
                    cudaSuccess) {
                    pool_reserved = static_cast<std::size_t>(reserved);
                }
            }
#endif
        }
        p.recordCudaPhaseBytes("default_pool", pool_reserved);

        // Phase 3: driver limits the user can query exactly.
        std::size_t printf_fifo = 0;
        std::size_t per_thread_stack = 0;
        std::size_t malloc_heap = 0;
        report_limit_status(cudaDeviceGetLimit(&printf_fifo, cudaLimitPrintfFifoSize), "printf FIFO query");
        report_limit_status(cudaDeviceGetLimit(&per_thread_stack, cudaLimitStackSize), "stack limit query");
        report_limit_status(cudaDeviceGetLimit(&malloc_heap, cudaLimitMallocHeapSize), "heap limit query");

        // Stack is per-thread; total reservation = stack * max_threads_per_sm * num_sms.
        cudaDeviceProp prop{};
        std::size_t stack_total = 0;
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            stack_total = per_thread_stack *
                          static_cast<std::size_t>(prop.multiProcessorCount) *
                          static_cast<std::size_t>(prop.maxThreadsPerMultiProcessor);
        }
        p.recordCudaPhaseBytes("printf_fifo", printf_fifo);
        p.recordCudaPhaseBytes("stack_reserve", stack_total);
        p.recordCudaPhaseBytes("malloc_heap", malloc_heap);

        // Device-wide baseline is cheap and does not load NVML. The per-process
        // measurements and libcurand probe are completed by the warmup worker.
        p.captureCudaDeviceBaseline();
    }
#endif

    namespace {

        std::future<void>& cudaWarmupFuture() {
            static std::future<void> fut;
            return fut;
        }

        void waitForCudaWarmup() {
            if (auto& fut = cudaWarmupFuture(); fut.valid())
                fut.wait();
        }

        std::stop_source& cudaWarmupStopSource() {
            static std::stop_source stop;
            return stop;
        }

        using StartupGpuStatus = vis::ViewerOptions::DeferredStartup::GpuStatus;
        std::atomic<StartupGpuStatus> cuda_warmup_status{StartupGpuStatus::Pending};

        std::mutex cuda_warmup_progress_mutex;
        std::optional<vis::GpuProgress> cuda_warmup_progress;
        std::string cuda_warmup_error;

        std::optional<vis::GpuProgress> cudaWarmupProgress() {
            std::lock_guard lock(cuda_warmup_progress_mutex);
            return cuda_warmup_progress;
        }

        std::string cudaWarmupError() {
            std::lock_guard lock(cuda_warmup_progress_mutex);
            return cuda_warmup_error;
        }

        void setCudaWarmupError(std::string message) {
            std::lock_guard lock(cuda_warmup_progress_mutex);
            cuda_warmup_error = std::move(message);
        }

#if defined(LFS_BUILD_CUDA_PTX_ONLY)
        void publishCudaWarmupProgress(const std::optional<vis::GpuProgress> progress) {
            {
                std::lock_guard lock(cuda_warmup_progress_mutex);
                if (cuda_warmup_progress == progress)
                    return;
                cuda_warmup_progress = progress;
            }
            vis::WindowManager::wakeEventLoop();
        }

        // Fills the private CUDA kernel cache before this process loads any module.
        void prepareGpuKernels(const std::stop_token& stop) {
            LOG_TIMER("startup.cuda.ptx_precompile");
            const auto result = ptx::precompile(stop, publishCudaWarmupProgress);
            publishCudaWarmupProgress(std::nullopt);
            const auto detail = result.detail.empty() ? std::string{} : ": " + result.detail;
            switch (result.outcome) {
            case ptx::Outcome::Warm:
            case ptx::Outcome::Cancelled:
                LOG_DEBUG("GPU kernel cache {}{}", ptx::outcome_name(result.outcome), detail);
                break;
            case ptx::Outcome::Complete:
                LOG_INFO("Prepared {} GPU kernel modules in {:.1f} s", result.jobs, result.seconds);
                break;
            case ptx::Outcome::Disabled: LOG_INFO("GPU kernel preparation skipped{}", detail); break;
            case ptx::Outcome::Failed:
                LOG_WARN("GPU kernel preparation failed{}; kernels compile on first use", detail);
                break;
            }
        }
#endif

#if LFS_HAS_CUDA
        void warmupCudaAsync() {
            static std::once_flag started;
            std::call_once(started, [] {
                cudaWarmupFuture() = std::async(std::launch::async, [stop = cudaWarmupStopSource().get_token()] {
                    auto status = StartupGpuStatus::Ready;
                    try {
                        [&] {
                            LOG_TIMER("startup.cuda.warmup");
#if defined(LFS_BUILD_CUDA_PTX_ONLY)
                            // Before the context exists, so that even CUDA_MODULE_LOADING=EAGER
                            // creates it from cached modules.
                            prepareGpuKernels(stop);
                            if (stop.stop_requested())
                                return;
#endif
                            auto& profiler = lfs::diagnostics::VramProfiler::instance();
                            // Create the primary context and lower cudaLimitStackSize off the UI thread
                            // after the initial GUI presentation on normal interactive startup.
                            LOG_DEBUG("Starting CUDA context preparation");
                            analyzeCudaContextDistribution();
                            if (stop.stop_requested())
                                return;

                            const auto process_used_now = [] {
                                return lfs::vis::gui::queryGpuMemory().process_used;
                            };
                            const std::size_t before_curand = process_used_now();
                            profiler.recordCudaPhaseBytes("primary_context", 0);

                            curandGenerator_t generator = nullptr;
                            if (curandCreateGenerator(&generator, CURAND_RNG_PSEUDO_DEFAULT) ==
                                CURAND_STATUS_SUCCESS) {
                                curandDestroyGenerator(generator);
                            }
                            if (stop.stop_requested())
                                return;
                            const std::size_t after_curand = process_used_now();
                            profiler.recordCudaPhaseBytes(
                                "curand_load",
                                after_curand > before_curand ? after_curand - before_curand : 0);
                            profiler.setCudaContextBaselineBytes(after_curand);
                            // PTX-only builds took their kernels from the prepared cache above;
                            // launching them here would only repeat that work in this process.
#if LFS_BUILD_TRAINER && !defined(LFS_BUILD_CUDA_PTX_ONLY)
                            if (const auto* fast = lfs::training::training_ops(lfs::core::GpuBackend::CUDA).fast;
                                fast && !stop.stop_requested()) {
                                fast->warmup();
                            }
#endif
                            if (!stop.stop_requested())
                                profiler.captureCudaWarmupDelta();
                        }();
                    } catch (const std::exception& error) {
                        LOG_ERROR("CUDA startup preparation failed: {}", error.what());
                        setCudaWarmupError(error.what());
                        status = StartupGpuStatus::Failed;
                    } catch (...) {
                        LOG_ERROR("CUDA startup preparation failed");
                        setCudaWarmupError("Unknown error during CUDA startup preparation");
                        status = StartupGpuStatus::Failed;
                    }
                    cuda_warmup_status.store(status, std::memory_order_release);
                    vis::WindowManager::wakeEventLoop();
                });
            });
        }
#endif

        // Only a CUDA session has a context and kernels to prepare; every other backend is ready at once.
        void prepareStartupGpu() {
#if LFS_HAS_CUDA
            if (lfs::core::default_gpu_backend() == lfs::core::GpuBackend::CUDA &&
                lfs::core::gpu_backend_available(lfs::core::GpuBackend::CUDA)) {
                warmupCudaAsync();
                return;
            }
#endif
            cuda_warmup_status.store(StartupGpuStatus::Ready, std::memory_order_release);
        }

        int runGui(std::unique_ptr<lfs::core::param::TrainingParameters> params) {
            const bool safe_mode = params->safe_mode ||
                                   lfs::core::environment::flag("LFS_SAFE_MODE", false);
            python::set_user_plugin_loading_enabled(!safe_mode);
            vis::gui::LayoutState::setPersistenceEnabled(!safe_mode);
            vis::input::InputBindings::setPersistenceEnabled(!safe_mode);
            if (const auto paths = lfs::core::UserPaths::resolve()) {
                if (!safe_mode) {
                    if (const auto migration = lfs::core::migrateLegacySettings(*paths); !migration)
                        LOG_WARN("Unable to migrate legacy user settings: {}",
                                 lfs::format_for_developer(migration.error()));
                }
                const auto reset_file = [&paths](const bool requested, const char* const label,
                                                 const auto& reset) {
                    if (!requested)
                        return;
                    const auto result = reset();
                    if (!result) {
                        LOG_ERROR("Unable to reset {}: {}", label,
                                  lfs::format_for_developer(result.error()));
                    } else if (*result) {
                        LOG_INFO("Reset {}. Backup saved to {}", label,
                                 lfs::core::path_to_utf8(**result));
                    } else {
                        LOG_INFO("Reset {}. No existing settings file required a backup", label);
                    }
                };
                const bool reset_preferences = params->reset_preferences || params->reset_all_settings;
                const bool reset_layout = params->reset_layout || params->reset_all_settings;
                reset_file(reset_preferences, "preferences", [&paths] { return paths->resetPreferences(); });
                reset_file(reset_layout, "layout", [&paths] { return paths->resetLayout(); });
                reset_file(reset_layout, "UI preferences", [&paths] { return paths->resetUiPreferences(); });
                reset_file(params->reset_all_settings, "window", [&paths] { return paths->resetWindowState(); });
                reset_file(params->reset_all_settings, "project lifecycle", [&paths] {
                    return paths->resetProjectLifecycle();
                });

            } else {
                LOG_WARN("Unable to resolve user settings path: {}",
                         lfs::format_for_developer(paths.error()));
            }

            if (safe_mode) {
                LOG_WARN("Safe mode active: user plugin loading is disabled for this process");
            }

            const std::string window_title = safe_mode
                                                 ? "LichtFeld Studio (Safe Mode)"
                                                 : "LichtFeld Studio";

            if (!params->python_scripts.empty()) {
                vis::gui::panels::PythonScriptManagerState::getInstance().setScripts(params->python_scripts);
            }

            const bool disable_splash =
#ifdef LFS_BUILD_PORTABLE
                false;
#else
                params->optimization.no_splash;
#endif

            bool startup_failed = false;

            lfs::event::CommandCenterBridge::instance().set(&lfs::training::CommandCenter::instance());

            lfs::gui::setVideoWidgetFactory([] {
                return std::make_unique<lfs::gui::VideoExtractorDialog>();
            });
            lfs::gui::setVideoEncoderFactory([] {
                return std::make_unique<lfs::io::video::VideoEncoder>();
            });

            mcp::McpHttpServer mcp_http({.enable_resources = true});
            const auto mcp_preferences = vis::loadMcpPreferences();
            const auto mcp_port_override = params->mcp_port;
            const auto startup_project =
                params->project_path
                    ? params->project_path
                    : params->resume_project;
            const auto start_mcp = [&] {
                if (!mcp_http.start({
                        .enabled = mcp_preferences.enabled,
                        .expose_network = mcp_preferences.expose_network,
                        .port = mcp_port_override.value_or(mcp_preferences.port),
                        .request_logging = mcp_preferences.request_logging,
                        .allow_port_fallback = !mcp_port_override.has_value(),
                    }))
                    LOG_ERROR("Failed to start MCP HTTP server");
            };
            auto viewer = vis::Visualizer::create({
                .title = window_title,
                .width = 1280,
                .height = 720,
                .antialiasing = false,
                .show_startup_overlay = !disable_splash,
                .safe_mode = safe_mode,
                .mcp_status_provider = [] {
                    const auto status = mcp::activeMcpHttpStatus();
                    return vis::RuntimeServiceStatus{
                        .enabled = status.enabled,
                        .running = status.running,
                        .phase = [&] {
                            switch (status.phase) {
                            case mcp::McpHttpPhase::Disabled:
                                return vis::RuntimeServicePhase::Disabled;
                            case mcp::McpHttpPhase::Starting:
                                return vis::RuntimeServicePhase::Starting;
                            case mcp::McpHttpPhase::Running:
                                return vis::RuntimeServicePhase::Running;
                            case mcp::McpHttpPhase::Stopping:
                                return vis::RuntimeServicePhase::Stopping;
                            case mcp::McpHttpPhase::Failed:
                                return vis::RuntimeServicePhase::Failed;
                            }
                            return vis::RuntimeServicePhase::Failed; }(),
                        .network_exposed = status.expose_network,
                        .port = status.port,
                        .request_count = status.request_count,
                        .success_count = status.success_count,
                        .error_count = status.error_count,
                        .endpoints = status.endpoints,
                        .request_logging = status.request_logging,
                        .log_file = status.log_file,
                        .error = status.error,
                        .error_kind = [&] {
                            switch (status.error_kind) {
                            case mcp::McpHttpErrorKind::None:
                                return vis::RuntimeServiceErrorKind::None;
                            case mcp::McpHttpErrorKind::InvalidPort:
                                return vis::RuntimeServiceErrorKind::InvalidPort;
                            case mcp::McpHttpErrorKind::BindFailed:
                                return vis::RuntimeServiceErrorKind::BindFailed;
                            case mcp::McpHttpErrorKind::ListenerFailed:
                            case mcp::McpHttpErrorKind::CredentialFailed:
                                return vis::RuntimeServiceErrorKind::RuntimeFailure;
                            }
                            return vis::RuntimeServiceErrorKind::RuntimeFailure; }(),
                        .error_address = status.error_address,
                        .error_port = status.error_port,
                    }; },
                .gut = params->optimization.gut,
                .startup_project = startup_project,
                .deferred_startup = vis::ViewerOptions::DeferredStartup{
                    .prepare_gpu = prepareStartupGpu,
                    .gpu_status = [] { return cuda_warmup_status.load(std::memory_order_acquire); },
                    .gpu_progress = cudaWarmupProgress,
                    .cancel_gpu = [] { cudaWarmupStopSource().request_stop(); },
                    .on_finished = [&](bool success) {
                        startup_failed = !success;
                        if (success)
                            start_mcp(); },
#if defined(LFS_BUILD_CUDA_PTX_ONLY)
#if defined(_WIN32)
                    .defer_first_training_preview = true,
#endif
                    // Kernel preparation keeps input blocked until the cache is ready.
                    .block_input_during_gpu_preparation = true,
#else
                    .block_input_during_gpu_preparation = false,
#endif
                },
            });

            viewer->setParameters(*params);
            viewer->set_evaluation_weights_preparer(
                [no_download = params->no_download](const bool allow_download) {
                    return prepare_lpips_weights(allow_download && !no_download);
                });

            const auto finish_gui = [&](const int exit_code, const bool mark_clean = true) -> int {
                // GuiManager drains scheduled Python UI work while tearing down the
                // viewer. Keep the runtime/GIL available until that work and the
                // Python-backed UI resources have been released.
                waitForCudaWarmup();
                viewer.reset();

                python::finalize();

                core::teardown_gpu_before_exit();

                if (mark_clean)
                    core::mark_clean_exit();
                core::flush_and_exit(exit_code);
            };

            for (const auto& vp : params->view_paths) {
                if (!lfs::core::native_fs::exists(vp)) {
                    LOG_ERROR("File not found: {}", lfs::core::path_to_utf8(vp));
                    return finish_gui(1);
                }
            }
            if (!params->dataset.data_path.empty() && !lfs::core::native_fs::exists(params->dataset.data_path)) {
                LOG_ERROR("Dataset not found: {}", lfs::core::path_to_utf8(params->dataset.data_path));
                return finish_gui(1);
            }
            if (params->slam_capture_path && !lfs::core::native_fs::exists(*params->slam_capture_path)) {
                LOG_ERROR("Capture not found: {}", lfs::core::path_to_utf8(*params->slam_capture_path));
                return finish_gui(1);
            }

            mcp::ToolRegistry::instance().set_lazy_initializer([viewer_ptr = viewer.get()] {
                mcp::register_core_tools();
                register_gui_scene_tools(viewer_ptr);
            });
            mcp::ResourceRegistry::instance().set_lazy_initializer([viewer_ptr = viewer.get()] {
                mcp::register_core_resources();
                register_gui_scene_resources(viewer_ptr);
            });

            mcp::setActiveMcpHttpServer(&mcp_http);
            vis::setRuntimeServiceControls({
                .toggle_mcp_enabled = [safe_mode, mcp_port_override] {
                    if (safe_mode)
                        return false;
                    const auto status = mcp::activeMcpHttpStatus();
                    const auto mcp_preferences = vis::loadMcpPreferences();
                    const mcp::McpHttpConfig config{
                        .enabled = !status.enabled,
                        .expose_network = status.expose_network,
                        .port = mcp_port_override.value_or(mcp_preferences.port),
                        .request_logging = status.request_logging,
                    };
                    if (!mcp::applyActiveMcpHttpConfig(config))
                        return false;
                    vis::saveMcpPreferences({
                        .enabled = config.enabled,
                        .expose_network = config.expose_network,
                        .port = mcp_preferences.port,
                        .request_logging = config.request_logging,
                    });
                    return true; },
                .toggle_mcp_binding = [safe_mode, mcp_port_override] {
                    if (safe_mode)
                        return false;
                    const auto status = mcp::activeMcpHttpStatus();
                    const auto mcp_preferences = vis::loadMcpPreferences();
                    const mcp::McpHttpConfig config{
                        .enabled = status.enabled,
                        .expose_network = !status.expose_network,
                        .port = mcp_port_override.value_or(mcp_preferences.port),
                        .request_logging = status.request_logging,
                    };
                    if (!mcp::applyActiveMcpHttpConfig(config))
                        return false;
                    vis::saveMcpPreferences({
                        .enabled = config.enabled,
                        .expose_network = config.expose_network,
                        .port = mcp_preferences.port,
                        .request_logging = config.request_logging,
                    });
                    return true; },
                .mcp_port_override = mcp_port_override,
            });
            viewer->setShutdownRequestedCallback([&]() {
                vis::setRuntimeServiceControls({});
                mcp::setActiveMcpHttpServer(nullptr);
                mcp_http.stop();
                shutdown_media_extract_job();
                // Keep SDL and the viewer's GPU resources alive until the warmup
                // worker has left the driver and delivered its final wake event.
                waitForCudaWarmup();
            });

            std::string fatal_gui_error;
            int fatal_exit_code = 1;
            try {
                viewer->run();
            } catch (const std::exception& e) {
                fatal_gui_error = std::format("Unexpected error during GUI startup/runtime: {}", e.what());
                LOG_ERROR("{}", fatal_gui_error);
                fatal_exit_code = 70;
            } catch (...) {
                fatal_gui_error = "Unexpected unknown error during GUI startup/runtime.";
                LOG_ERROR("{}", fatal_gui_error);
                fatal_exit_code = 70;
            }

            vis::setRuntimeServiceControls({});
            mcp::setActiveMcpHttpServer(nullptr);
            mcp_http.stop();
            shutdown_media_extract_job();

            const std::string viewer_startup_error = viewer ? viewer->lastStartupError() : std::string{};
            const std::string gpu_error = cudaWarmupError();
            if (fatal_gui_error.empty() && (startup_failed || !viewer_startup_error.empty())) {
                if (!viewer_startup_error.empty()) {
                    fatal_gui_error = viewer_startup_error;
                } else if (!gpu_error.empty()) {
                    fatal_gui_error = "GPU startup preparation failed: " + gpu_error;
                } else {
                    fatal_gui_error = "LichtFeld Studio failed to initialize graphics or startup state.";
                }
            }

            if (!fatal_gui_error.empty()) {
                const std::string crash_path = core::crash_diagnostic_path();
                const std::string detail = crash_path.empty()
                                               ? fatal_gui_error
                                               : std::format("{}\n\nDiagnostic log: {}", fatal_gui_error, crash_path);
                reportFatalStartupError("LichtFeld Studio - Startup failed", detail, true);
                return finish_gui(fatal_exit_code, false);
            }

            return finish_gui(0, true);
        }

#ifdef WIN32
        void hideConsoleWindow() {
            HWND hwnd = GetConsoleWindow();
            Sleep(1);
            HWND owner = GetWindow(hwnd, GW_OWNER);
            DWORD processId;
            GetWindowThreadProcessId(hwnd, &processId);

            if (GetCurrentProcessId() == processId) {
                ShowWindow(owner ? owner : hwnd, SW_HIDE);
            }
        }
#endif

    } // namespace

    int Application::run(std::unique_ptr<lfs::core::param::TrainingParameters> params) {
        install_image_loader(params->dataset.loading_params.use_cpu_memory);

        if (params->render_path) {
            const int result = runHeadlessRender(std::move(params));
            if (result == 0) {
                core::teardown_gpu_before_exit();
            }
            return result;
        }

        if (params->evaluate_only) {
            return runHeadlessEvaluation(std::move(params));
        }

        if (params->slam_only) {
            const int result = runHeadlessSlam(*params);
            if (result == 0) {
                core::teardown_gpu_before_exit();
                core::mark_clean_exit();
            }
            return result;
        }

        if (params->dataset_project) {
            if (!params->optimization.headless) {
                LOG_ERROR("--data-path project.licht requires --headless; use -v to open a project");
                return 1;
            }
            if (const auto adopted = adoptDatasetProject(*params); !adopted) {
                LOG_ERROR("Failed to load training project: {}",
                          lfs::format_for_developer(adopted.error()));
                return 1;
            }
        }

        if (params->optimization.headless && params->server.tcp_connection && !params->temporal_training) {
            return runHeadlessWithTCP(std::move(params));
        }

        if (params->optimization.headless) {
            return runHeadless(std::move(params));
        }

#ifdef WIN32
        hideConsoleWindow();
#endif

        return runGui(std::move(params));
    }

} // namespace lfs::app
