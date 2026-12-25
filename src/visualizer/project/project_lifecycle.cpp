/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "project_lifecycle.hpp"
#include "core/image_io.hpp"
#include "core/native_fs.hpp"
#include "core/resource_messages.hpp"
#include "gui/editor/python_editor.hpp"
#include "gui/panels/python_console_panel.hpp"
#include "io/capture_omit_filter.hpp"
#include "io/project_operations.hpp"
#include "io/session_chapters.hpp"
#include "io/sfm_observation_chapter.hpp"
#include "python/runner.hpp"

#include "core/assert.hpp"
#include "core/checkpoint_format.hpp"
#include "core/data_loading_service.hpp"
#include "core/environment.hpp"
#include "core/error_bus.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/file_extensions.hpp"
#include "core/logger.hpp"
#include "core/modal_request.hpp"
#include "core/parameter_manager.hpp"
#include "core/path_utils.hpp"
#include "core/persisted_settings.hpp"
#include "core/project_path.hpp"
#include "core/skybox_shell.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_completion.hpp"
#if LFS_BUILD_TRAINER
#include "lfs/training/ops/registry.hpp"
#endif
#include "core/user_paths.hpp"
#include "core/utc_time.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "gui/error_event_bridge.hpp"
#include "gui/error_surface_types.hpp"
#include "gui/gui_manager.hpp"
#include "gui/string_keys.hpp"
#include "gui/utils/native_file_dialog.hpp"
#include "io/camera_mask_resolver.hpp"
#include "io/embedded_dataset.hpp"
#include "io/filesystem_utils.hpp"
#include "io/loader.hpp"
#include "io/loaders/missing_dataset_images.hpp"
#include "io/project_container.hpp"
#include "io/project_recovery.hpp"
#include "io/scene_chapter_adapter.hpp"
#include "io/selection_chapter.hpp"
#include "io/snapshot_path.hpp"
#include "ipc/view_context.hpp"
#include "operation/undo_entry.hpp"
#include "operation/undo_history.hpp"
#include "preferences.hpp"
#include "project/project_switch_error.hpp"
#include "project/session_state.hpp"
#include "rendering/graphics_external_tensor.hpp"
#include "rendering/image_layout.hpp"
#include "scene/scene_manager.hpp"
#include "scene/viewer_splat_quantize.hpp"
#if LFS_BUILD_TRAINER
#include "training/checkpoint.hpp"
#include "training/project_snapshot_chapters.hpp"
#include "training/trainer.hpp"
#endif
#include "core/training_manager.hpp"
#include "training/components/temporal_capture.hpp"
#include "training/training_setup.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer_impl.hpp"

#include <nlohmann/json.hpp>
#include <stb_image_write.h>

#if LFS_HAS_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <ctime>
#include <cwctype>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <istream>
#include <mutex>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

namespace lfs::vis::project {

    namespace {
#if LFS_BUILD_TRAINER
        void publishTrainingPreparation(VisualizerImpl& viewer, const bool preparing) {
            auto& presentation = app_store().training_state;
            if (preparing) {
                presentation.set("preparing");
            } else if (presentation.get() == "preparing") {
                // Preparation only accepts a fresh start or an ungranted resume.
                // Do not overwrite a state already published by a replaced trainer.
                const auto* manager = viewer.getTrainerManager();
                presentation.set(manager && manager->isPaused()                           ? "paused"
                                 : manager && manager->getState() == TrainingState::Ready ? "ready"
                                                                                          : "idle");
            }
        }
#endif

        [[nodiscard]] size_t errorFieldBytes(const lfs::Error& error, const std::string_view key) {
            for (const auto& frame : error.frames())
                for (const auto& entry : frame.fields.entries())
                    if (entry.key == key)
                        if (const auto* bytes = std::get_if<std::uint64_t>(&entry.value))
                            return static_cast<size_t>(*bytes);
            return 0;
        }

        using Json = nlohmann::json;
        using lfs::io::project::ChunkKey;
        using lfs::io::project::DatasetEmbedSource;
        using lfs::io::project::EmbeddedDatasetEntry;
        using lfs::io::project::EmbeddedDatasetManifest;
        using lfs::io::project::Fourcc;
        using lfs::io::project::PayloadBinding;
        using lfs::io::project::ProjectDocument;
        using lfs::io::project::ProjectDocumentSaveOptions;
        using lfs::io::project::ProjectSessionChapters;
        using lfs::io::project::TrainingFinishReason;

        [[nodiscard]] bool projectHasPreview(
            const ProjectDocument* document) {
            const auto* reader =
                document ? document->source_reader() : nullptr;
            return reader && reader->preview().has_value();
        }

        [[nodiscard]] bool storedSessionCompleted(
            const int iteration,
            const int max_iterations,
            const TrainingFinishReason finish_reason) {
            if (finish_reason == TrainingFinishReason::Completed) {
                return true;
            }
            return max_iterations > 0 && iteration >= max_iterations;
        }

        void retireSceneAsync(std::unique_ptr<lfs::core::Scene> scene) {
            if (!scene) {
                return;
            }
            try {
                std::thread([retired = std::move(scene)]() mutable {
                    retired.reset();
                    lfs::core::Tensor::trim_device_memory_pool();
                }).detach();
            } catch (const std::exception& e) {
                LOG_WARN("Failed to start asynchronous scene retirement: {}",
                         e.what());
                scene.reset();
                lfs::core::Tensor::trim_device_memory_pool();
            }
        }

        [[nodiscard]] lfs::Error lifecycleError(
            const lfs::ErrorCode code,
            std::string message,
            std::string detail,
            const std::string_view field = {}) {
            lfs::SmallFields fields;
            if (!field.empty()) {
                fields.add("field", field);
            }
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::App,
                .severity = lfs::Severity::Error,
                .retryability = lfs::Retryability::NotRetryable,
                .operation_id = {},
                .user_message = std::move(message),
                .detail = std::move(detail),
                .detection = LFS_SOURCE_SITE_CURRENT(),
                .fields = std::move(fields),
                .native = std::nullopt,
            });
        }

        [[nodiscard]] lfs::Error failedHydrationWriteError(
            const std::string& detail) {
            return lifecycleError(
                lfs::ErrorCode::FailedPrecondition,
                "The project could not be opened.", detail,
                "project.hydration");
        }

        template <typename T>
        [[nodiscard]] lfs::Result<T> fail(
            const lfs::ErrorCode code,
            std::string message,
            std::string detail,
            const std::string_view field = {}) {
            if constexpr (std::same_as<T, void>) {
                return lfs::Result<void>::failure(
                    lifecycleError(
                        code, std::move(message),
                        std::move(detail), field));
            } else {
                return lifecycleError(
                    code, std::move(message),
                    std::move(detail), field);
            }
        }

        [[nodiscard]] std::optional<int>
        readBoundCheckpointHeaderIteration(
            const lfs::io::project::LazyChunkValue&
                checkpoint) {
            std::array<std::byte, sizeof(lfs::core::CheckpointHeader)>
                prefix{};
            if (auto peeked = checkpoint.peek_prefix(prefix); !peeked) {
                return std::nullopt;
            }
            std::istringstream source(
                std::string(reinterpret_cast<const char*>(prefix.data()),
                            prefix.size()),
                std::ios::binary);
            auto header = lfs::core::load_checkpoint_header(
                source, checkpoint.size());
            if (!header) {
                return std::nullopt;
            }
            return header->iteration;
        }

        [[nodiscard]] lfs::Result<lfs::core::param::TrainingParameters>
        checkpointParamsFromReportOrStream(
            const lfs::io::project::ProjectDocumentHydrationReport&
                report,
            const lfs::io::project::LazyChunkValue& checkpoint) {
            if (report.checkpoint_params) {
                return *report.checkpoint_params;
            }
            std::optional<lfs::core::CheckpointParametersLoadResult>
                parsed_params;
            auto params_visit = checkpoint.visit_stream(
                [&](std::istream& source, const std::uint64_t bytes)
                    -> lfs::Result<void> {
                    parsed_params = lfs::core::load_checkpoint_params(
                        source, bytes);
                    return {};
                });
            if (!params_visit) {
                return std::move(params_visit).error();
            }
            if (!parsed_params || !*parsed_params) {
                return fail<lfs::core::param::TrainingParameters>(
                    lfs::ErrorCode::DataLoss,
                    "Could not read checkpoint parameters.",
                    parsed_params ? parsed_params->error()
                                  : "CKPT parameter visitor did not run",
                    "CKPT.params");
            }
            return std::move(**parsed_params);
        }

        [[nodiscard]] std::string developerError(
            const lfs::Error& error) {
            return lfs::format_for_developer(error);
        }

        [[nodiscard]] lfs::Result<void>
        reportDatasetEmbedStartFailure(
            lfs::Result<void> result) {
            if (!result) {
                LOG_ERROR(
                    "Dataset embed could not start: {}",
                    developerError(result.error()));
            }
            return result;
        }

        [[nodiscard]] std::filesystem::path
        projectRootFor(
            const ProjectDocument& document) {
            if (auto refs = document.references().records(); refs) {
                for (const auto& ref : *refs) {
                    if (document.find_dataset_source(ref.uuid)) {
                        if (auto directory = document.embedded_asset_directory(); directory)
                            return *directory;
                    }
                }
            }
            if (const auto source =
                    document.source_path();
                source && !source->empty()) {
                return source->parent_path();
            }
            return {};
        }

        // Streamed nodes (3D Tiles, streamed SOG) are stored as REFS to their source file
        // (tag "tiles3d" for both); hydration reloads it and keeps each tile source for the streamer attached after commit.
        struct Tiles3dHydration {
            struct Stream {
                std::shared_ptr<lfs::io::SplatTileSource> source;
                std::filesystem::path path;
            };
            std::mutex mutex;
            std::unordered_map<lfs::core::Uuid, Stream> streams; // by reference UUID
        };

        [[nodiscard]] lfs::io::project::ScenePayloadResolver makeTiles3dResolver(
            const ProjectDocument& document, lfs::core::SplatTensorAllocator allocator,
            std::shared_ptr<Tiles3dHydration> hydration) {
            lfs::io::project::ScenePayloadResolver resolver;
            resolver.splat = [references = document.references(), root = projectRootFor(document),
                              allocator = std::move(allocator), hydration = std::move(hydration)](
                                 const PayloadBinding& binding) -> lfs::Result<std::unique_ptr<lfs::core::SplatData>> {
                using Model = std::unique_ptr<lfs::core::SplatData>;
                if (binding.fourcc != "REFS" || binding.source_kind != "tiles3d" || !binding.reference_uuid) {
                    return fail<Model>(lfs::ErrorCode::FailedPrecondition,
                                       "An external splat payload cannot be opened.",
                                       std::format("{} ({}) has no external resolver", binding.fourcc,
                                                   binding.source_kind),
                                       "REFS");
                }
                const auto path = lfs::io::project::resolve_path_reference(references, root, *binding.reference_uuid);
                if (!path) {
                    return fail<Model>(lfs::ErrorCode::NotFound,
                                       "The streamed model file of this project was not found.",
                                       binding.reference_uuid->to_string(), "REFS");
                }
                auto loaded = lfs::io::Loader::create()->load(*path, {.splat_tensor_allocator = allocator});
                if (!loaded) {
                    return fail<Model>(lfs::ErrorCode::DataLoss, "The streamed model file could not be opened.",
                                       loaded.error().format(), "REFS");
                }
                auto* const splat = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&loaded->data);
                if (!splat || !*splat) {
                    return fail<Model>(lfs::ErrorCode::DataLoss, "The streamed model file has no splat data.",
                                       lfs::core::path_to_utf8(*path), "REFS");
                }
                if (loaded->tile_source) {
                    std::lock_guard lock(hydration->mutex);
                    hydration->streams.insert_or_assign(*binding.reference_uuid,
                                                        Tiles3dHydration::Stream{loaded->tile_source, *path});
                }
                return std::make_unique<lfs::core::SplatData>(std::move(**splat));
            };
            return resolver;
        }

        void publishProjectToast(lfs::Error error,
                                 const char* operation) {
            lfs::Error contextual = std::move(error);
            lfs::ErrorBus::instance().publish(
                lfs::ErrorNotification{
                    .error = std::move(contextual)
                                 .with_context(
                                     operation,
                                     LFS_SOURCE_SITE_CURRENT()),
                    .surface = lfs::ErrorSurface::Toast,
                    .actions = {},
                    .operation_id =
                        lfs::OperationId::generate(),
                });
        }

        void publishProjectToast(
            const lfs::ErrorCode code,
            const lfs::ErrorDomain domain,
            std::string user_message,
            const char* operation) {
            publishProjectToast(
                lfs::make_error(lfs::ErrorInit{
                    .code = code,
                    .domain = domain,
                    .severity = lfs::Severity::Error,
                    .retryability =
                        lfs::Retryability::NotRetryable,
                    .operation_id = {},
                    .user_message =
                        std::move(user_message),
                    .detail = {},
                    .detection =
                        LFS_SOURCE_SITE_CURRENT(),
                    .fields = {},
                    .native = std::nullopt,
                }),
                operation);
        }

        void publishAutosaveMemoryWarning(std::string detail) {
            auto warning = lfs::make_error(
                lfs::ErrorInit{
                    .code = lfs::ErrorCode::ResourceExhausted,
                    .domain = lfs::ErrorDomain::IO,
                    .severity = lfs::Severity::Warning,
                    .retryability =
                        lfs::Retryability::RetryableWithBackoff,
                    .operation_id = {},
                    .user_message = LOC("runtime.autosave_deferred_no_memory"),
                    .detail = std::move(detail),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                    .fields = {},
                    .native = std::nullopt,
                });
            publishProjectToast(std::move(warning), "autosave");
        }

        void publishAutosaveMemoryWarning(
            const lfs::Error& cause) {
            publishAutosaveMemoryWarning(developerError(cause));
        }

        [[nodiscard]] bool isTemporalTraining(const VisualizerImpl& viewer) {
            const auto* const manager = viewer.getTrainerManager();
            return manager && manager->isTemporalTraining();
        }

        [[nodiscard]] bool trainerInitialized([[maybe_unused]] const TrainerManager* const manager) {
#if LFS_BUILD_TRAINER
            const auto* const trainer = manager ? manager->getTrainer() : nullptr;
            return trainer && trainer->isInitialized();
#else
            return false;
#endif
        }

        void notifyTrainerRestoreFailure(
            VisualizerImpl& viewer,
            const std::string& detail) {
            LOG_ERROR(
                "Project trainer restore failed (display model kept): {}",
                detail);
            if (auto* gui = viewer.getGuiManager()) {
                const auto generic = LOC(
                    "toast.trainer_not_restored.message");
                gui->enqueueToast({
                    .title = LOC(
                        "toast.trainer_not_restored.title"),
                    .message =
                        detail.empty()
                            ? generic
                            : std::format(
                                  "{}\n{}", generic,
                                  detail),
                    .level =
                        lfs::vis::gui::
                            ErrorNoticeLevel::
                                Error,
                    .fingerprint =
                        std::hash<std::string>{}(
                            "project-trainer-restore-failed"),
                });
            }
        }

        std::filesystem::path projectDatasetReferencePath(const std::filesystem::path& source, const SceneManager* scene_manager) {
            if (lfs::core::native_fs::is_regular_file(source) && lfs::io::Loader::isDatasetPath(source) &&
                !(scene_manager && scene_manager->hasTemporalCapture()))
                return lfs::io::resolve_dataset_root(source);
            return source;
        }

        [[nodiscard]] std::optional<
            std::filesystem::path>
        resolveDatasetRootForTrainer(
            const ProjectDocument& document,
            const std::filesystem::path& dataset_hint,
            std::filesystem::path* rebase_from = nullptr) {
            const auto project_root =
                projectRootFor(document);
            std::optional<std::filesystem::path> missing_external;
            const auto dataset_ref = document.project().dataset_reference();
            if (dataset_ref && *dataset_ref) {
                if (auto resolved =
                        lfs::io::project::
                            resolve_path_reference(
                                document
                                    .references(),
                                project_root,
                                **dataset_ref,
                                dataset_hint)) {
                    if (rebase_from) {
                        *rebase_from = *resolved;
                        // Camera paths are saved against the original dataset root.
                        const auto record = document.references().find(**dataset_ref);
                        if (record && *record && (*record)->locator.absolute_fallback &&
                            !(*record)->locator.absolute_fallback->empty()) {
                            *rebase_from = lfs::core::utf8_to_path(*(*record)->locator.absolute_fallback);
                        }
                    }
                    if (lfs::core::native_fs::exists(*resolved)) {
                        return *resolved;
                    }
                    missing_external = *resolved;
                }
            }
            if (auto embedded = document.parameters().embedded_dataset();
                embedded && *embedded && (*embedded)->complete) {
                if (const auto paths = lfs::core::UserPaths::resolve(); paths) {
                    const auto cache = paths->rootDir() / "cache" /
                                       "embedded_datasets" /
                                       document.project_uuid().to_string();
                    const auto marker = cache / ".complete";
                    std::error_code marker_error;
                    if (lfs::core::native_fs::is_regular_file(marker, marker_error) &&
                        !marker_error) {
                        return cache;
                    }
                }
            }
            if (missing_external) {
                return missing_external;
            }
            if (!dataset_hint.empty()) {
                return dataset_hint;
            }
            return std::nullopt;
        }

        [[nodiscard]] std::optional<std::filesystem::path>
        resolveExternalDatasetRoot(const ProjectDocument& document) {
            const auto dataset_ref = document.project().dataset_reference();
            if (!dataset_ref || !*dataset_ref) {
                return std::nullopt;
            }
            auto resolved = lfs::io::project::resolve_path_reference(
                document.references(), projectRootFor(document), **dataset_ref, {});
            if (resolved && lfs::core::native_fs::is_regular_file(*resolved) &&
                lfs::io::Loader::isDatasetPath(*resolved)) {
                resolved = lfs::io::resolve_dataset_root(*resolved);
            }
            if (!resolved || !lfs::core::native_fs::is_directory(*resolved)) {
                return std::nullopt;
            }
            return *resolved;
        }

        std::vector<std::pair<std::filesystem::path, std::string>>
        datasetFiles(const std::filesystem::path& directory,
                     const std::string_view kind) {
            std::vector<std::pair<std::filesystem::path, std::string>> result;
            if (!lfs::core::native_fs::is_directory(directory)) {
                return result;
            }
            std::error_code error;
            for (std::filesystem::recursive_directory_iterator it(lfs::core::native_fs::traversal_path(directory), error), end;
                 !error && it != end; it.increment(error)) {
                if (it->is_regular_file(error) && !error) {
                    result.emplace_back(lfs::core::native_fs::entry_path(directory, it->path()), std::string(kind));
                }
            }
            return result;
        }

        std::vector<std::pair<std::filesystem::path, std::string>>
        discoverDatasetFiles(const std::filesystem::path& root,
                             const std::string& configured_images,
                             std::string& images_folder,
                             const std::filesystem::path& explicit_dataset_path = {}) {
            auto info = lfs::io::detect_dataset_info(root);
            std::filesystem::path explicit_opf_manifest;
            if (!explicit_dataset_path.empty() &&
                lfs::io::detail::has_opf_extension(explicit_dataset_path)) {
                if (const auto anchored = root / explicit_dataset_path.filename();
                    lfs::core::native_fs::is_regular_file(anchored)) {
                    explicit_opf_manifest = anchored;
                }
            }
            const auto dataset_type = !explicit_opf_manifest.empty()
                                          ? lfs::io::DatasetType::OPF
                                          : lfs::io::Loader::getDatasetType(root);
            const bool opf_dataset = dataset_type == lfs::io::DatasetType::OPF;
            const bool scan_all_sidecar_folders =
                dataset_type == lfs::io::DatasetType::Transforms || opf_dataset;
            // Embed the images folder the project was loaded with (e.g. images_2).
            // Detection alone would take the first well-known folder, usually the
            // full-resolution "images", even when training used a downscaled one.
            if (!configured_images.empty() && configured_images != ".") {
                const auto configured =
                    root / lfs::core::utf8_to_path(configured_images);
                if (lfs::core::native_fs::is_directory(configured)) {
                    info.images_path = configured;
                }
            }
            images_folder = lfs::core::path_to_generic_utf8(info.images_path.lexically_relative(root));
            std::vector<std::pair<std::filesystem::path, std::string>> result;
            const auto append = [&](const auto& directory, const std::string_view kind) {
                auto files = datasetFiles(directory, kind);
                result.insert(result.end(), files.begin(), files.end());
            };
            append(info.images_path, "image");
            if (info.has_masks) {
                if (scan_all_sidecar_folders) {
                    for (const auto* folder : lfs::io::MASK_SEARCH_FOLDERS)
                        append(root / folder, "mask");
                } else {
                    append(info.masks_path, "mask");
                }
            }
            if (info.has_depths) {
                if (scan_all_sidecar_folders) {
                    for (const auto* folder : lfs::io::DEPTH_SEARCH_FOLDERS)
                        append(root / folder, "depth");
                } else {
                    append(info.depths_path, "depth");
                }
            }
            if (info.has_normals) {
                if (scan_all_sidecar_folders) {
                    for (const auto* folder : lfs::io::NORMAL_SEARCH_FOLDERS)
                        append(root / folder, "normal");
                } else {
                    append(info.normals_path, "normal");
                }
            }
            if (!opf_dataset) {
                append(info.sparse_path, "sparse");
            }
            for (const auto name : {"project.ini", "transforms.json",
                                    "transforms_train.json", "transforms_test.json",
                                    "transforms_val.json"}) {
                if (opf_dataset && std::string_view(name) != "project.ini") {
                    continue;
                }
                const auto path = root / name;
                if (lfs::core::native_fs::is_regular_file(path)) {
                    result.emplace_back(path, "meta");
                }
            }
            if (opf_dataset) {
                auto opf_files = lfs::io::collect_opf_embeddable_files(
                    !explicit_opf_manifest.empty() ? explicit_opf_manifest : root,
                    configured_images);
                for (auto& entry : opf_files) {
                    result.push_back(std::move(entry));
                }
            }
            std::set<std::string> seen_paths;
            std::erase_if(result, [&](const auto& item) {
                return !seen_paths.insert(
                                      lfs::core::path_to_generic_utf8(item.first.lexically_relative(root)))
                            .second;
            });
            std::ranges::sort(result, {}, [&](const auto& item) {
                return lfs::core::path_to_generic_utf8(item.first.lexically_relative(root));
            });
            return result;
        }

        struct PersistedDatasetScene {
            bool has_training_model = false;
            bool has_dataset_node = false;
        };

        [[nodiscard]] PersistedDatasetScene
        inspectPersistedDatasetScene(
            const ProjectDocument& document) {
            PersistedDatasetScene result;
            if (const auto training =
                    document.scene_graph()
                        .training_model_uuid();
                training) {
                result.has_training_model =
                    training->has_value();
            } else {
                LOG_WARN(
                    "Persisted SCNG training_model_uuid is unreadable: {}",
                    developerError(
                        training.error()));
            }
            if (const auto nodes =
                    document.scene_graph().nodes();
                nodes) {
                result.has_dataset_node =
                    std::ranges::any_of(
                        *nodes, [](const auto& node) {
                            return node.type == "dataset";
                        });
            } else {
                LOG_WARN(
                    "Persisted SCNG nodes are unreadable: {}",
                    developerError(nodes.error()));
            }
            return result;
        }

        [[nodiscard]] std::optional<std::string>
        describeDatasetFolderProblem(
            const std::filesystem::path& root) {
            if (lfs::io::Loader::getDatasetType(root) !=
                lfs::io::DatasetType::Unknown) {
                return std::nullopt;
            }

            const auto info =
                lfs::io::detect_dataset_info(root);
            std::vector<std::string> missing;
            const bool has_images =
                lfs::io::safe_is_directory(
                    info.images_path) &&
                info.image_count > 0;
            if (!has_images) {
                missing.push_back(LOC(
                    lichtfeld::Strings::DatasetRelocate::
                        MISSING_IMAGES));
            }

            const bool has_transforms =
                lfs::io::safe_exists(
                    root / "transforms.json") ||
                lfs::io::safe_exists(
                    root / "transforms_train.json");
            const auto opf_lookup = lfs::io::find_opf_project_file(root);
            const bool has_opf = opf_lookup.found() || opf_lookup.ambiguous();
            bool has_colmap_cameras = false;
            std::filesystem::path sparse_dir;
            for (const auto& search :
                 lfs::io::get_colmap_search_paths(root)) {
                const bool has_camera_marker =
                    !lfs::io::find_file_ci(
                         search, "cameras.bin")
                         .empty() ||
                    !lfs::io::find_file_ci(
                         search, "cameras.txt")
                         .empty() ||
                    !lfs::io::find_file_ci(
                         search, "images.bin")
                         .empty() ||
                    !lfs::io::find_file_ci(
                         search, "images.txt")
                         .empty();
                if (has_camera_marker) {
                    has_colmap_cameras = true;
                    if (sparse_dir.empty()) {
                        sparse_dir = search;
                    }
                }
                if (search != root &&
                    lfs::io::safe_is_directory(search) &&
                    sparse_dir.empty()) {
                    sparse_dir = search;
                }
            }
            if (!has_colmap_cameras && !has_transforms && !has_opf) {
                missing.push_back(LOC(
                    lichtfeld::Strings::DatasetRelocate::
                        MISSING_CAMERAS));
            }
            if (!sparse_dir.empty()) {
                const bool has_points =
                    !lfs::io::find_file_ci(
                         sparse_dir, "points3D.bin")
                         .empty() ||
                    !lfs::io::find_file_ci(
                         sparse_dir, "points3D.txt")
                         .empty();
                if (!has_points) {
                    missing.push_back(LOC(
                        lichtfeld::Strings::
                            DatasetRelocate::
                                MISSING_POINT_CLOUD));
                }
            }

            if (missing.empty()) {
                return LOC(
                    lichtfeld::Strings::DatasetRelocate::
                        INVALID_MESSAGE);
            }
            std::string detail = missing.front();
            for (std::size_t i = 1; i < missing.size();
                 ++i) {
                detail += ", ";
                detail += missing[i];
            }
            return detail;
        }

        void revalidateHydratedCameraImages(
            SceneManager& scene_manager) {
            const auto missing =
                scene_manager.getScene()
                    .revalidateCameraImagePresence();
            lfs::io::notify_missing_dataset_images(
                missing);
        }

        using RestoreFailureHandler =
            std::function<void(const std::string&)>;

        void reportTrainerRestoreFailure(
            VisualizerImpl& viewer,
            const std::string& detail,
            const RestoreFailureHandler& on_failure) {
            if (on_failure) {
                on_failure(detail);
                return;
            }
            notifyTrainerRestoreFailure(viewer, detail);
        }

        void installCheckpointTrainerWithDatasetRoot(
            VisualizerImpl& viewer,
            SceneManager& scene_manager,
            ProjectDocument& document,
            const lfs::core::Uuid& checkpoint_uuid,
            lfs::core::param::TrainingParameters
                ckpt_params,
            const int expected_iteration,
            const std::filesystem::path& dataset_root,
            const RestoreFailureHandler& on_failure = {}) {
#if LFS_BUILD_TRAINER
            // The restore runs later than hydration, against the live scene.
            // A scene replaced since then (PLY load, clear) no longer holds
            // the cameras and training model this CKPT belongs to.
            const auto& live_scene = scene_manager.getScene();
            const auto bound_model = document.scene_graph().training_model_uuid();
            if (!live_scene.hasTrainingData(ckpt_params.temporal_training) || !bound_model ||
                !bound_model->has_value() ||
                **bound_model !=
                    live_scene.getTrainingModelNodeUuid()) {
                reportTrainerRestoreFailure(
                    viewer,
                    "The scene no longer holds the project's training cameras and model", on_failure);
                return;
            }

            const auto manifest_name = ckpt_params.dataset.data_path.filename();
            const bool resolved_manifest = ckpt_params.temporal_training && lfs::core::has_extension(dataset_root, ".json");
            const auto new_root =
                lfs::io::resolve_dataset_root(dataset_root);
            const auto camera_root = resolved_manifest ? new_root : dataset_root;
            const auto old_root =
                lfs::io::resolve_dataset_root(ckpt_params.dataset.data_path);
            if (!old_root.empty() &&
                old_root.lexically_normal() !=
                    new_root.lexically_normal()) {
                const auto rebased =
                    scene_manager.getScene()
                        .rebaseCameraAssetPaths(
                            old_root, new_root);
                if (!ckpt_params.overrides.has_dataset_key("camera_masks")) {
                    lfs::io::rebase_camera_mask_specs(
                        ckpt_params.dataset.camera_masks, old_root, new_root);
                }
                LOG_INFO(
                    "Rebased {} camera asset path(s) from {} to {}",
                    rebased,
                    lfs::core::path_to_utf8(old_root),
                    lfs::core::path_to_utf8(
                        new_root));
            }
            revalidateHydratedCameraImages(
                scene_manager);
            ckpt_params.dataset.data_path = ckpt_params.temporal_training && !resolved_manifest
                                                ? camera_root / manifest_name
                                                : dataset_root;

            // Reset path authority without re-applying
            // PRMS onto the live trainer (ownership
            // matrix rule 3).
            scene_manager.setDatasetPath(camera_root, ckpt_params.dataset.colmap_from_scene);
            if (auto* data_loader =
                    viewer.getDataLoader()) {
                auto loader_params =
                    data_loader->getParameters();
                loader_params.dataset.data_path =
                    ckpt_params.dataset.data_path;
                loader_params.dataset.camera_masks =
                    ckpt_params.dataset.camera_masks;
                if (!ckpt_params.dataset.output_path
                         .empty()) {
                    loader_params.dataset.output_path =
                        ckpt_params.dataset.output_path;
                }
                data_loader->setParameters(loader_params);
            }
            if (auto* param_mgr =
                    viewer.getParameterManager()) {
                param_mgr->setDatasetDataPathAndCameraMasks(
                    ckpt_params.dataset.data_path,
                    ckpt_params.dataset.camera_masks);
            }

            auto* trainer_manager =
                viewer.getTrainerManager();
            if (!trainer_manager) {
                reportTrainerRestoreFailure(
                    viewer,
                    "No trainer manager available", on_failure);
                return;
            }
            if (trainer_manager->hasTrainer()) {
                if (!trainer_manager->clearTrainer()) {
                    reportTrainerRestoreFailure(
                        viewer,
                        "Previous training worker is still stopping", on_failure);
                    return;
                }
            }

#if LFS_BUILD_TRAINER
            if (const auto unavailable = lfs::training::unavailable_training_reason(
                    ckpt_params, lfs::core::default_gpu_backend(),
                    lfs::training::training_loader_dependencies(ckpt_params))) {
                reportTrainerRestoreFailure(viewer, *unavailable, on_failure);
                return;
            }
#endif
            const lfs::core::GpuBackend training_backend = lfs::core::default_gpu_backend();
            const lfs::core::GpuBackendScope backend(training_backend);
            auto tensor_allocator = makeViewerSplatTensorAllocator();
            auto& scene = scene_manager.getScene();
            for (const auto& camera : scene.getAllCameras()) {
                if (camera) {
                    camera->to_backend(training_backend);
                }
            }
            if (auto* model = scene.getTrainingModel()) {
                if (auto migrated = lfs::training::migrateTrainingModelToAllocator(
                        ckpt_params, *model, tensor_allocator);
                    !migrated) {
                    reportTrainerRestoreFailure(viewer, migrated.error(), on_failure);
                    return;
                }
            }

            const auto source_name =
                document.source_path()
                    ? lfs::core::path_to_utf8(
                          *document.source_path())
                    : std::string{"project CKPT"};
            auto installed =
                lfs::training::
                    installTrainerFromProjectCheckpoint(
                        scene_manager.getScene(),
                        document,
                        checkpoint_uuid,
                        ckpt_params,
                        source_name,
                        expected_iteration,
                        std::nullopt,
                        std::move(tensor_allocator));
            if (!installed) {
                reportTrainerRestoreFailure(
                    viewer, installed.error(), on_failure);
                return;
            }
            trainer_manager->setScene(
                &scene_manager.getScene());
            trainer_manager->setTrainerFromCheckpoint(
                std::move(installed->trainer),
                installed->iteration);
            if (!trainer_manager->hasTrainer()) {
                reportTrainerRestoreFailure(
                    viewer,
                    "Checkpoint trainer install was rejected", on_failure);
                return;
            }
            if (auto* trainer =
                    trainer_manager->getTrainer()) {
                // The user opened this project; trainer
                // runs continue publishing generations
                // into it.
                trainer->set_trainer_project_save_policy({
                    .on_completion = true,
                    .on_stop_or_error = false,
                    .at_step_boundaries = true,
                });
                auto sync_restored_skybox = [&viewer]() {
                    auto* sm = viewer.getSceneManager();
                    auto* tm = viewer.getTrainerManager();
                    if (!sm || !tm) {
                        return;
                    }
                    sm->syncLearnedSkyboxNode();
                    if (auto* rendering = viewer.getRenderingManager()) {
                        if (const auto* active_trainer = tm->getTrainer();
                            active_trainer && active_trainer->skybox_active()) {
                            if (auto snap = active_trainer->skybox_snapshot()) {
                                rendering->setLearnedSkybox(std::move(snap), true, true);
                                return;
                            }
                        }
                        rendering->clearLearnedSkybox();
                        rendering->deactivateAutoSkyboxMode();
                    }
                };
                if (viewer.isOnViewerThread()) {
                    sync_restored_skybox();
                } else {
                    viewer.postWork({
                        .run = std::move(sync_restored_skybox),
                        .cancel = {},
                    });
                }
            }
            LOG_INFO(
                "Project trainer restored at iteration {} (dataset={})",
                installed->iteration,
                lfs::core::path_to_utf8(dataset_root));

#else
            reportTrainerRestoreFailure(viewer, "Training is not included in this build", on_failure);
#endif
        }

        // A temporal project trains from its capture manifest. A relocated
        // folder keeps the manifest name the project was saved with.
        [[nodiscard]] std::optional<std::filesystem::path>
        temporalTrainingSource(const std::filesystem::path& dataset_root,
                               const std::filesystem::path& saved_source) {
            if (lfs::core::has_extension(dataset_root, ".json"))
                return dataset_root;
            if (lfs::core::has_extension(saved_source, ".json"))
                return dataset_root / saved_source.filename();
            return lfs::training::temporal_capture_manifest_in_directory(dataset_root);
        }

        // Pre-training (and relocated-dataset) projects have cameras in
        // the already-hydrated SCNG. Do not LoadFile/re-import: that
        // rebuilds cameras from the folder and drops node-level
        // training_enabled / visible. Missing-image cameras stay
        // Camera::has_image, never a user disable.
        void installTrainerFromHydratedDatasetScene(
            VisualizerImpl& viewer,
            SceneManager& scene_manager,
            const ProjectDocument& document,
            const std::filesystem::path& dataset_root,
            const std::filesystem::path& output_path,
            const std::filesystem::path& rebase_from =
                {},
            const RestoreFailureHandler& on_failure = {}) {
#if LFS_BUILD_TRAINER
            const bool temporal = scene_manager.hasTemporalCapture();
            const bool resolved_manifest = temporal && lfs::core::has_extension(dataset_root, ".json");
            const auto new_root = lfs::io::resolve_dataset_root(dataset_root);
            const auto camera_root = resolved_manifest ? new_root : dataset_root;
            const auto training_source =
                temporal ? temporalTrainingSource(dataset_root, rebase_from) : std::optional(dataset_root);
            if (!training_source) {
                reportTrainerRestoreFailure(viewer, "The temporal dataset folder is missing its capture manifest", on_failure);
                return;
            }
            const auto old_root = lfs::io::resolve_dataset_root(rebase_from);
            if (!old_root.empty() &&
                old_root.lexically_normal() !=
                    new_root.lexically_normal()) {
                const auto rebased =
                    scene_manager.getScene()
                        .rebaseCameraAssetPaths(
                            old_root, new_root);
                LOG_INFO(
                    "Rebased {} camera asset path(s) from {} to {}",
                    rebased,
                    lfs::core::path_to_utf8(
                        old_root),
                    lfs::core::path_to_utf8(
                        new_root));
            }
            revalidateHydratedCameraImages(
                scene_manager);

            auto* const parameter_manager =
                viewer.getParameterManager();
            auto* const trainer_manager =
                viewer.getTrainerManager();
            auto* const data_loader =
                viewer.getDataLoader();
            if (!parameter_manager ||
                !trainer_manager) {
                reportTrainerRestoreFailure(
                    viewer,
                    "Project has no trainer manager or parameter manager", on_failure);
                return;
            }
            if (!data_loader) {
                reportTrainerRestoreFailure(
                    viewer,
                    "Project dataset loader is unavailable", on_failure);
                return;
            }
            if (!scene_manager.getScene()
                     .hasTrainingData(temporal)) {
                reportTrainerRestoreFailure(
                    viewer,
                    "Hydrated scene has no cameras", on_failure);
                return;
            }
            if (trainer_manager->hasTrainer()) {
                if (!trainer_manager->clearTrainer()) {
                    reportTrainerRestoreFailure(
                        viewer,
                        "Previous training worker is still stopping", on_failure);
                    return;
                }
            }

            auto params =
                parameter_manager->createForDataset(
                    *training_source, output_path);
            if (!old_root.empty() &&
                old_root.lexically_normal() !=
                    new_root.lexically_normal()) {
                lfs::io::rebase_camera_mask_specs(
                    params.dataset.camera_masks, old_root, new_root);
                parameter_manager->setDatasetCameraMasks(
                    params.dataset.camera_masks);
            }
            if (temporal) {
                params.temporal_training = true;
                params.apply_temporal_defaults();
            }
            auto initialization = document.project().training_initialization();
            if (!initialization) {
                reportTrainerRestoreFailure(viewer, developerError(initialization.error()), on_failure);
                return;
            }
            if (*initialization) {
                auto& scene = scene_manager.getScene();
                const auto& origin = (*initialization)->data_origin;
                scene.setTrainingDataOrigin({origin[0], origin[1], origin[2]});
                if (const auto& center = (*initialization)->scene_center) {
                    scene.setSceneCenter(lfs::core::Tensor::from_vector(
                        std::vector<float>(center->begin(), center->end()), {3}, lfs::core::Device::CPU));
                }
                if (const auto& uuid = (*initialization)->init_reference_uuid) {
                    const auto path = lfs::io::project::resolve_path_reference(
                        document.references(), projectRootFor(document), *uuid);
                    std::error_code error;
                    if (path && lfs::core::native_fs::is_regular_file(*path, error)) {
                        params.init_path = lfs::core::path_to_utf8(*path);
                    } else {
                        const auto message = LOCF("runtime.training_init_unavailable",
                                                  path ? lfs::core::path_to_utf8(*path) : uuid->to_string());
                        LOG_WARN("{}", message);
                        publishProjectToast(lfs::make_error(lfs::ErrorInit{
                                                .code = lfs::ErrorCode::NotFound,
                                                .domain = lfs::ErrorDomain::Training,
                                                .severity = lfs::Severity::Warning,
                                                .retryability = lfs::Retryability::NotRetryable,
                                                .operation_id = {},
                                                .user_message = message,
                                                .detail = {},
                                                .detection = LFS_SOURCE_SITE_CURRENT(),
                                                .fields = {},
                                                .native = std::nullopt,
                                            }),
                                            "project.restore_training_init");
                    }
                }
            }
            data_loader->setParameters(params);
            scene_manager.setDatasetPath(camera_root, params.dataset.colmap_from_scene);
            parameter_manager->bindTrainingDataset(params.dataset, params.temporal_training, true);

            try {
                auto trainer = std::make_unique<
                    lfs::training::Trainer>(
                    scene_manager.getScene());
                if (auto updated = trainer->setParams(params); !updated) {
                    reportTrainerRestoreFailure(
                        viewer, std::string(updated.error().user_message()), on_failure);
                    return;
                }
                trainer_manager->setScene(
                    &scene_manager.getScene());
                // Bind the saved schedule before the first Ready reconciliation.
                auto suspension = trainer_manager->suspendAutoScheduleReconciliation(true);
                trainer_manager->setTrainer(std::move(trainer));
                trainer_manager->preserveStaticScheduleOnReset();
            } catch (const std::exception& error) {
                // LFS-CENSUS-OK(empty-catch): trainer-restore failure is notified; the hydrated display model is kept.
                reportTrainerRestoreFailure(
                    viewer, error.what(), on_failure);
                return;
            }
            if (!trainer_manager->hasTrainer()) {
                reportTrainerRestoreFailure(
                    viewer,
                    "Hydrated dataset trainer install was rejected", on_failure);
                return;
            }
            LOG_INFO(
                "Project trainer restored from hydrated scene cameras (dataset={})",
                lfs::core::path_to_utf8(
                    dataset_root));

#else
            reportTrainerRestoreFailure(viewer, "Training is not included in this build", on_failure);
#endif
        }

    } // namespace

    // After display hydration, stream CKPT into a
    // Trainer and install it as Paused. Soft-fails:
    // keeps the display model, never dirties the
    // document.
    void ProjectLifecycle::tryInstallTrainerFromHydratedProject(
        SceneManager& scene_manager,
        lfs::io::project::ProjectDocument& document,
        const lfs::io::project::
            ProjectDocumentHydrationReport&
                report,
        const std::function<void(const std::string&)>& on_failure) {
        const auto report_failure = [&](const std::string& detail) {
            if (on_failure)
                on_failure(detail);
            else
                notifyTrainerRestoreFailure(viewer_, detail);
        };
        if (!report.trainer_state_pending ||
            !report.checkpoint_uuid ||
            !report.checkpoint_header) {
            const auto persisted_dataset =
                inspectPersistedDatasetScene(document);
            if (!persisted_dataset.has_dataset_node) {
                if (persisted_dataset.has_training_model) {
                    report_failure(
                        "Project has a training model but no checkpoint to resume");
                }
                return;
            }

            const auto dataset =
                document.project().dataset_reference();
            if (!dataset || !*dataset) {
                report_failure(
                    "Project dataset reference is missing");
                return;
            }

            auto* const parameter_manager =
                viewer_.getParameterManager();
            auto* const trainer_manager =
                viewer_.getTrainerManager();
            if (!parameter_manager || !trainer_manager) {
                report_failure(
                    "Project has no trainer manager or parameter manager");
                return;
            }

            std::filesystem::path rebase_from;
            auto dataset_root =
                resolveDatasetRootForTrainer(
                    document, {}, &rebase_from);
            if (!dataset_root || dataset_root->empty() ||
                !lfs::core::native_fs::exists(*dataset_root)) {
                if (dataset_root && !dataset_root->empty()) {
                    armMissingDatasetReload(
                        *dataset_root,
                        report.pending_parameters.dataset
                            .output_path,
                        rebase_from);
                } else {
                    report_failure(
                        "Project dataset reference could not be resolved");
                }
                return;
            }

            installTrainerFromHydratedDatasetScene(
                viewer_, scene_manager, document, *dataset_root,
                report.pending_parameters.dataset
                    .output_path,
                rebase_from, on_failure);
            return;
        }
        if (report.checkpoint_header->iteration < 0) {
            report_failure("Project CKPT iteration is negative");
            return;
        }
        const auto* checkpoint =
            document.find_checkpoint(*report.checkpoint_uuid);
        if (!checkpoint) {
            report_failure("Project CKPT handle disappeared");
            return;
        }

        auto parsed_params = checkpointParamsFromReportOrStream(
            report, *checkpoint);
        if (!parsed_params) {
            report_failure(developerError(parsed_params.error()));
            return;
        }
        auto ckpt_params = std::move(*parsed_params);
        ckpt_params.resume_checkpoint.reset();
        if (const auto source = document.source_path()) {
            ckpt_params.resume_project = *source;
        }

        const auto dataset_root = resolveDatasetRootForTrainer(
            document, ckpt_params.dataset.data_path);
        if (!dataset_root || dataset_root->empty() ||
            !lfs::core::native_fs::exists(*dataset_root)) {
            if (dataset_root && !dataset_root->empty()) {
                armMissingCheckpointDataset(
                    *dataset_root,
                    *report.checkpoint_uuid,
                    ckpt_params,
                    report.checkpoint_header->iteration);
            } else {
                report_failure(
                    "Project has no resolvable dataset root");
            }
            return;
        }
        installCheckpointTrainerWithDatasetRoot(
            viewer_,
            scene_manager,
            document,
            *report.checkpoint_uuid,
            std::move(ckpt_params),
            report.checkpoint_header->iteration,
            *dataset_root, on_failure);
    }

    void ProjectLifecycle::clearStoredTrainingSession() {
        stored_training_kind_ = StoredTrainingKind::None;
        stored_checkpoint_uuid_.reset();
        stored_dataset_output_path_.clear();
        stored_dataset_hint_.clear();
        stored_max_iterations_ = 0;
        stored_strategy_.clear();
        stored_raster_backend_.clear();
        stored_completed_ = false;
        training_session_hydrated_.store(
            false, std::memory_order_release);
        training_session_restoring_.store(
            false, std::memory_order_release);
        restore_then_start_.store(
            false, std::memory_order_release);
        {
            std::lock_guard lock(training_session_mutex_);
            training_session_error_.clear();
        }
        if (auto* trainer_manager = viewer_.getTrainerManager()) {
            trainer_manager->publishStoredSessionPresentation();
        }
    }

    void ProjectLifecycle::abandonStoredTrainingSession() {
        ++training_session_generation_;
        pending_dataset_relocation_.reset();
        viewer_.gui_session_restore_.discardPendingMetrics();
        viewer_.retained_project_session_.metrics = {};
        clearStoredTrainingSession();
        cached_bound_checkpoint_iteration_.reset();
    }

    bool ProjectLifecycle::hydrationInFlight() const {
        const auto hydration = hydration_.load(std::memory_order_acquire);
        return hydration == Hydration::ShellReady || hydration == Hydration::Hydrating;
    }

    bool ProjectLifecycle::storedSessionCurrent(const std::uint64_t epoch, const std::uint64_t session) const {
        return epoch_.load(std::memory_order_acquire) == epoch && training_session_generation_ == session;
    }

    lfs::Result<ProjectLifecycle::TrainingResetSource>
    ProjectLifecycle::resolveTrainingResetSource() const {
        const auto* const manager = viewer_.getSceneManager();
        if (!manager || !manager->hasDataset()) {
            return fail<TrainingResetSource>(
                lfs::ErrorCode::FailedPrecondition,
                "Load a dataset first.",
                "Reset needs the dataset the current cameras were loaded from",
                "training.reset");
        }
        TrainingResetSource source;
        const auto* const loader = viewer_.getDataLoader();
#if LFS_BUILD_TRAINER
        if (const auto* const trainer = viewer_.getTrainer()) {
            source.params = trainer->getParams();
        } else
#endif
            if (loader && !loader->getParameters().dataset.data_path.empty()) {
            source.params = loader->getParameters();
        } else {
            // A stored session that was never resumed: the saved settings split its cameras.
            source.params.temporal_training = manager->hasTemporalCapture();
            if (document_) {
                if (auto saved = document_->parameters().snapshot()) {
                    source.params.optimization = saved->active_optimization();
                    source.params.dataset = std::move(saved->dataset);
                }
            }
        }
        auto established = source.params.temporal_training ? source.params.dataset.data_path
                                                           : manager->getDatasetPath();
        if (!established.empty() && lfs::core::native_fs::exists(established)) {
            source.path = std::move(established);
            return source;
        }

        // Hydration normally establishes the source, and a moved dataset leaves it stale.
        // Resolve it as Resume would, honoring relocation, embedded extraction, temporal
        // manifests and the stored checkpoint's own dataset path.
        std::filesystem::path saved_source;
        const auto root = document_ ? resolveDatasetRootForTrainer(*document_, stored_dataset_hint_, &saved_source)
                                    : std::nullopt;
        // The live cameras name the root they were loaded from.
        if (!established.empty())
            saved_source = std::move(established);
        if (!root || root->empty() || !lfs::core::native_fs::exists(*root)) {
            return fail<TrainingResetSource>(
                lfs::ErrorCode::NotFound,
                "The project's dataset was not found.",
                std::format("Reset could not resolve the project dataset root '{}'",
                            root ? lfs::core::path_to_utf8(*root) : std::string{}),
                "training.reset");
        }
        auto path = source.params.temporal_training ? temporalTrainingSource(*root, saved_source)
                                                    : std::optional(*root);
        if (!path) {
            return fail<TrainingResetSource>(
                lfs::ErrorCode::NotFound,
                "The temporal dataset folder is missing its capture manifest.",
                "Reset found no capture manifest in the resolved temporal dataset root",
                "training.reset");
        }
        source.path = std::move(*path);
        auto saved_root = lfs::io::resolve_dataset_root(saved_source);
        auto reload_root = lfs::io::resolve_dataset_root(source.path);
        if (!saved_root.empty() && saved_root.lexically_normal() != reload_root.lexically_normal()) {
            source.moved_from = std::move(saved_root);
            source.moved_to = std::move(reload_root);
        }
        return source;
    }

    bool ProjectLifecycle::keepStoredCheckpointChapters() const {
        return stored_training_kind_ ==
                   StoredTrainingKind::Checkpoint &&
               !training_session_hydrated_.load(
                   std::memory_order_acquire);
    }

    bool ProjectLifecycle::isHydrating() const {
        const auto hydration = hydration_.load(std::memory_order_acquire);
        return hydration == Hydration::ShellReady || hydration == Hydration::Hydrating;
    }

    ProjectLifecycle::TrainingSessionState
    ProjectLifecycle::trainingSessionState() const {
        TrainingSessionState state;
        state.hydrated = training_session_hydrated_.load(
            std::memory_order_acquire);
        state.restoring = training_session_restoring_.load(
            std::memory_order_acquire);
        {
            std::lock_guard lock(training_session_mutex_);
            state.error = training_session_error_;
            state.max_iterations = stored_max_iterations_;
            state.strategy = stored_strategy_;
            state.raster_backend = stored_raster_backend_;
            state.completed = stored_completed_;
        }
        if (stored_training_kind_ ==
            StoredTrainingKind::None) {
            return state;
        }
        state.available = true;
        if (cached_bound_checkpoint_iteration_) {
            state.iteration =
                *cached_bound_checkpoint_iteration_;
        }
        return state;
    }

    bool ProjectLifecycle::captureStoredTrainingSession(
        const lfs::io::project::
            ProjectDocumentHydrationReport& report) {
        stored_training_kind_ = StoredTrainingKind::None;
        stored_checkpoint_uuid_.reset();
        stored_dataset_output_path_.clear();
        stored_dataset_hint_.clear();
        stored_max_iterations_ = 0;
        stored_strategy_.clear();
        stored_raster_backend_.clear();
        stored_completed_ = false;
        training_session_hydrated_.store(
            false, std::memory_order_release);
        {
            std::lock_guard lock(training_session_mutex_);
            training_session_error_.clear();
        }
        const auto fill_facts = [&] {
            const auto& params = report.pending_parameters.active_optimization();
            std::string strategy(
                lfs::core::param::canonical_strategy_name(
                    report.pending_parameters.active_strategy));
            if (strategy.empty()) {
                strategy = report.pending_parameters.active_strategy;
            }
            const int iteration =
                cached_bound_checkpoint_iteration_.value_or(0);
            const int max_iterations =
                params.resolved_total_iterations();
            const bool completed = storedSessionCompleted(
                iteration,
                max_iterations,
                report.pending_session.metrics.finish_reason);
            std::lock_guard lock(training_session_mutex_);
            stored_max_iterations_ = max_iterations;
            stored_strategy_ = std::move(strategy);
            // A checkpoint's backend belongs to the saved run, not the next-run preset.
            if (report.checkpoint_params) {
                stored_raster_backend_ = lfs::core::param::training_backend_descriptor(
                                             report.checkpoint_params->optimization.raster_backend())
                                             .wire_name;
            } else if (!report.trainer_state_pending) {
                stored_raster_backend_ = lfs::core::param::training_backend_descriptor(
                                             params.raster_backend())
                                             .wire_name;
            }
            stored_completed_ = completed;
        };
        struct PresentationGuard {
            VisualizerImpl& viewer;
            ~PresentationGuard() {
                if (auto* trainer_manager =
                        viewer.getTrainerManager()) {
                    trainer_manager
                        ->publishStoredSessionPresentation();
                }
            }
        } presentation_guard{viewer_};
        if (!document_) {
            return false;
        }
        if (report.trainer_state_pending &&
            report.checkpoint_uuid &&
            report.checkpoint_header) {
            stored_training_kind_ =
                StoredTrainingKind::Checkpoint;
            stored_checkpoint_uuid_ = report.checkpoint_uuid;
            if (report.checkpoint_header->iteration >= 0) {
                cached_bound_checkpoint_iteration_ =
                    report.checkpoint_header->iteration;
            }
            stored_dataset_output_path_ =
                report.pending_parameters.dataset
                    .output_path;
            stored_dataset_hint_ = report.checkpoint_params ? report.checkpoint_params->dataset.data_path
                                                            : report.pending_parameters.dataset.data_path;
            fill_facts();
            if (report.checkpoint_header->iteration < 0) {
                std::lock_guard lock(training_session_mutex_);
                training_session_error_ =
                    "Project CKPT iteration is negative";
                return false;
            }
            const auto* checkpoint =
                document_->find_checkpoint(
                    *report.checkpoint_uuid);
            if (!checkpoint) {
                std::lock_guard lock(training_session_mutex_);
                training_session_error_ =
                    "Project CKPT handle disappeared";
                return false;
            }
            const auto dataset_root =
                resolveDatasetRootForTrainer(
                    *document_,
                    report.pending_parameters.dataset
                        .data_path);
            if (dataset_root && !dataset_root->empty() &&
                lfs::core::native_fs::exists(*dataset_root)) {
                // A SLAM project already has the cameras needed for export in the hydrated scene.
                if (report.pending_parameters.dataset.colmap_from_scene) {
                    if (auto* manager = viewer_.getSceneManager())
                        manager->setDatasetPath(*dataset_root, true);
                }
                return false;
            }
            auto parsed_params = checkpointParamsFromReportOrStream(
                report, *checkpoint);
            if (!parsed_params) {
                std::lock_guard lock(training_session_mutex_);
                training_session_error_ =
                    developerError(parsed_params.error());
                return false;
            }
            auto ckpt_params = std::move(*parsed_params);
            stored_dataset_hint_ = ckpt_params.dataset.data_path;
            const auto ckpt_dataset_root =
                resolveDatasetRootForTrainer(
                    *document_,
                    ckpt_params.dataset.data_path);
            if (ckpt_dataset_root &&
                !ckpt_dataset_root->empty() &&
                !lfs::core::native_fs::exists(
                    *ckpt_dataset_root)) {
                armMissingCheckpointDataset(
                    *ckpt_dataset_root,
                    *report.checkpoint_uuid,
                    ckpt_params,
                    report.checkpoint_header->iteration);
            }
            return false;
        }

        const auto persisted_dataset =
            inspectPersistedDatasetScene(*document_);
        if (!persisted_dataset.has_dataset_node) {
            return false;
        }
        stored_training_kind_ =
            StoredTrainingKind::DatasetScene;
        stored_dataset_output_path_ =
            report.pending_parameters.dataset.output_path;
        fill_facts();
        const auto dataset =
            document_->project().dataset_reference();
        if (!dataset || !*dataset) {
            return false;
        }
        std::filesystem::path rebase_from;
        auto dataset_root = resolveDatasetRootForTrainer(
            *document_, {}, &rebase_from);
        if (!dataset_root || dataset_root->empty() ||
            !lfs::core::native_fs::exists(*dataset_root)) {
            if (dataset_root && !dataset_root->empty()) {
                armMissingDatasetReload(
                    *dataset_root,
                    report.pending_parameters.dataset
                        .output_path,
                    rebase_from);
            }
            return false;
        }
        return true;
    }

    void ProjectLifecycle::launchStoredTrainingSessionRestore(
        const std::uint64_t epoch) {
        auto* manager = viewer_.getSceneManager();
        auto document = document_;
        if (!manager || !document) {
            training_session_restoring_.store(
                false, std::memory_order_release);
            {
                std::lock_guard lock(training_session_mutex_);
                training_session_error_ =
                    "Project has no trainer manager or document";
            }
            notifyTrainerRestoreFailure(
                viewer_,
                "Project has no trainer manager or document");
            return;
        }
        const auto kind = stored_training_kind_;
        const auto checkpoint_uuid = stored_checkpoint_uuid_;
        const auto expected_iteration =
            cached_bound_checkpoint_iteration_.value_or(-1);
        const auto output_path = stored_dataset_output_path_;
        const auto session = training_session_generation_;
        std::lock_guard lock(thread_mutex_);
        hydration_threads_.emplace_back(
            [this, epoch, session, document, kind, checkpoint_uuid,
             expected_iteration, output_path](
                const std::stop_token stop) {
                const auto complete = [this, epoch, document](
                                          const bool installed,
                                          std::string error,
                                          const bool notify = false) {
                    (void)viewer_.postWork({
                        .run = [this, epoch, document, installed, notify,
                                error = std::move(error)] {
                            if (epoch_.load(std::memory_order_acquire) != epoch ||
                                document_ != document)
                                return;
                            if (notify)
                                notifyTrainerRestoreFailure(viewer_, error);
                            training_session_hydrated_.store(
                                installed, std::memory_order_release);
                            training_session_restoring_.store(
                                false, std::memory_order_release);
                            {
                                std::lock_guard lock(training_session_mutex_);
                                training_session_error_ = installed ? "" : error;
                                if (!installed && training_session_error_.empty())
                                    training_session_error_ = "Project trainer restore failed";
                            }
                            if (auto* manager = viewer_.getTrainerManager())
                                manager->publishStoredSessionPresentation();
                        },
                        .cancel = {},
                    });
                };
                if (stop.stop_requested() ||
                    epoch_.load(std::memory_order_acquire) !=
                        epoch) {
                    complete(false, "Project trainer restore cancelled");
                    return;
                }
#if LFS_HAS_CUDA
                if (lfs::core::configured_gpu_backend() == lfs::core::GpuBackend::CUDA)
                    lfs::core::activate_selected_cuda_device();
#endif
                auto* scene_manager =
                    viewer_.getSceneManager();
                if (!scene_manager || !document) {
                    const std::string error =
                        "The scene manager became unavailable while restoring the training session.";
                    complete(false, error, true);
                    return;
                }
                lfs::io::project::ProjectDocumentHydrationReport
                    report;
                report.trainer_state_pending =
                    kind == StoredTrainingKind::Checkpoint;
                report.checkpoint_uuid = checkpoint_uuid;
                if (expected_iteration >= 0) {
                    lfs::core::CheckpointHeader header{};
                    header.iteration = expected_iteration;
                    report.checkpoint_header = header;
                }
                report.pending_parameters.dataset.output_path =
                    output_path;
                std::string restore_notification;
                const auto capture_failure = [&](const std::string& detail) {
                    restore_notification = detail;
                };
                // Nothing may escape this thread: an exception here
                // would terminate the application.
                try {
                    tryInstallTrainerFromHydratedProject(
                        *scene_manager, *document, report, capture_failure);
                } catch (const std::exception& error) {
                    // LFS-CENSUS-OK(empty-catch): trainer-restore failure is notified; the hydrated display model is kept.
                    restore_notification = error.what();
                }
                const bool installed =
                    viewer_.getTrainerManager() &&
                    viewer_.getTrainerManager()->hasTrainer();
                std::string restore_error;
                {
                    std::lock_guard error_lock(
                        training_session_mutex_);
                    restore_error = training_session_error_;
                }
                if (restore_error.empty())
                    restore_error = restore_notification;
                if (!installed && restore_error.empty())
                    restore_error = "Project trainer restore failed";
                const bool then_start =
                    restore_then_start_.exchange(
                        false, std::memory_order_acq_rel);
                complete(installed, std::move(restore_error),
                         !restore_notification.empty());
                if (!installed) {
                    return;
                }
                viewer_.postWork({
                    .run = [this, epoch, document] {
                        if (epoch_.load(std::memory_order_acquire) != epoch || document_ != document)
                            return;
#if LFS_BUILD_TRAINER
                        if (auto* manager = viewer_.getSceneManager();
                            manager && manager->appearanceUsesTrainingViewport()) {
                            // Finish any viewport use before releasing the stored copy.
                            lfs::core::TensorCompletion completion;
                            completion.include_current_gpu();
                            completion.wait();
                            manager->clearAppearanceModel();
                        }
#endif
                    },
                    .cancel = {},
                });
                if (!then_start) {
                    return;
                }
                viewer_.postWork({
                    .run =
                        [this, epoch, session] {
                            // A Reset after the restore completed replaced this trainer.
                            if (!storedSessionCurrent(epoch, session)) {
                                return;
                            }
                            if (auto started =
                                    viewer_.startTraining();
                                !started) {
                                const auto session =
                                    trainingSessionState();
                                if (session.completed) {
                                    LOG_WARN(
                                        "Training start after session restore was not accepted: {}",
                                        started.error());
                                } else {
                                    LOG_ERROR(
                                        "Failed to start training after session restore: {}",
                                        started.error());
                                }
                            }
                        },
                    .cancel = {},
                });
            });
    }

    lfs::Result<void>
    ProjectLifecycle::restoreTrainingSession(
        const bool then_start) {
        TrainingAdmission admission(*this);
        if (!admission)
            return fail<void>(lfs::ErrorCode::FailedPrecondition, "Training session is busy.",
                              "Reset or restore already owns training admission", "training.restore");
#if LFS_BUILD_TRAINER
        if (!training_session_hydrated_.load(std::memory_order_acquire) && stored_training_kind_ != StoredTrainingKind::None) {
            if (const auto* trainer = viewer_.getTrainerManager()) {
                if (const auto blocked = trainer->getResourceBlockedReason(TrainingAction::Resume);
                    !blocked.empty())
                    return fail<void>(lfs::ErrorCode::FailedPrecondition, std::string(blocked),
                                      "Stored trainer restoration refused before resource allocation", "training.restore");
            }
        }
        if (then_start) {
            restore_then_start_.store(
                true, std::memory_order_release);
        }
        if (training_session_hydrated_.load(
                std::memory_order_acquire)) {
            if (then_start) {
                restore_then_start_.store(
                    false, std::memory_order_release);
            }
            return {};
        }
        if (stored_training_kind_ ==
            StoredTrainingKind::None) {
            restore_then_start_.store(
                false, std::memory_order_release);
            return {};
        }
        if (training_session_restoring_.exchange(
                true, std::memory_order_acq_rel)) {
            return {};
        }
        {
            std::lock_guard lock(training_session_mutex_);
            training_session_error_.clear();
        }
        if (auto* trainer_manager = viewer_.getTrainerManager())
            trainer_manager->publishStoredSessionPresentation();
        if (hydration_.load(std::memory_order_acquire) !=
            Hydration::Complete) {
            return {};
        }
        launchStoredTrainingSessionRestore(
            epoch_.load(std::memory_order_acquire));
        return {};

#else
        return fail<void>(lfs::ErrorCode::Unavailable,
                          "Training is not included in this build.",
                          "Rebuild with LFS_BUILD_TRAINER=ON to resume training",
                          "training.restore");
#endif
    }

    namespace {

        void bindRolePathReference(
            lfs::io::project::ReferencesChapter&
                references,
            const std::filesystem::path& project_root,
            const std::filesystem::path& live_path,
            const std::string_view key,
            const std::string_view kind,
            std::optional<lfs::core::Uuid>& binding) {
            if (live_path.empty()) {
                binding = std::nullopt;
                return;
            }
            auto minted =
                lfs::io::project::upsert_path_reference(
                    references, project_root, live_path,
                    key, kind, binding);
            if (minted) {
                binding = *minted;
            }
        }

        // Keeps the init file, training origin and scene center, so an untrained reopen starts
        // training from the same initialization.
        [[nodiscard]] lfs::Result<void> captureTrainingInitialization(
            lfs::io::project::ProjectChapter& project,
            lfs::io::project::ReferencesChapter& references,
            const std::filesystem::path& project_root,
            const lfs::core::Scene& scene,
            const std::optional<std::string>& init_path) {
            auto current = project.training_initialization();
            if (!current) {
                return lfs::Status::failure(std::move(current).error());
            }
            const bool has_init = init_path && !init_path->empty();
            if (!has_init && !*current) {
                return {};
            }
            auto initialization = current->value_or(lfs::io::project::ProjectTrainingInitialization{});
            const auto origin = scene.getTrainingDataOrigin();
            initialization.data_origin = {origin.x, origin.y, origin.z};
            initialization.scene_center.reset();
            if (const auto& center = scene.getSceneCenter(); center.is_valid() && center.numel() == 3) {
                const auto cpu = center.cpu();
                const auto* values = cpu.ptr<float>();
                initialization.scene_center = std::array{values[0], values[1], values[2]};
            }
            if (has_init) {
                auto minted = lfs::io::project::upsert_path_reference(
                    references, project_root, lfs::core::utf8_to_path(*init_path),
                    "training_init", "training_init", initialization.init_reference_uuid);
                if (minted) {
                    initialization.init_reference_uuid = *minted;
                } else {
                    LOG_WARN("Could not record training initialization file '{}': {}",
                             *init_path, developerError(minted.error()));
                }
            }
            return project.set_training_initialization(initialization);
        }

        void mintParameterPathReferences(
            lfs::io::project::ReferencesChapter&
                references,
            const std::filesystem::path& project_root,
            lfs::io::project::ParameterManagerSnapshot&
                snapshot) {
            using Role = std::tuple<
                lfs::core::param::OptimizationParameters*,
                lfs::io::project::
                    ParameterManagerSnapshot::
                        ReferenceBindings*,
                std::string_view>;
            const std::array roles{
                Role{&snapshot.mcmc_session,
                     &snapshot.mcmc_session_references,
                     "mcmc.session"},
                Role{&snapshot.mrnf_session,
                     &snapshot.mrnf_session_references,
                     "mrnf.session"},
                Role{&snapshot.igs_session,
                     &snapshot.igs_session_references,
                     "igs+.session"},
                Role{&snapshot.mcmc_current,
                     &snapshot.mcmc_current_references,
                     "mcmc.current"},
                Role{&snapshot.mrnf_current,
                     &snapshot.mrnf_current_references,
                     "mrnf.current"},
                Role{&snapshot.igs_current,
                     &snapshot.igs_current_references,
                     "igs+.current"},
            };
            for (const auto& [params, bindings, role] :
                 roles) {
                bindRolePathReference(
                    references, project_root,
                    params->bg_image_path,
                    std::format(
                        "presets.{}.background_image",
                        role),
                    "background_image",
                    bindings->background_image_reference);
                bindRolePathReference(
                    references, project_root,
                    params->ppisp_sidecar_path,
                    std::format(
                        "presets.{}.ppisp_sidecar",
                        role),
                    "ppisp_sidecar",
                    bindings->ppisp_reference);
            }
        }

        [[nodiscard]] std::vector<lfs::core::Uuid>
        selectedNodeUuids(VisualizerImpl& viewer);

#if LFS_BUILD_TRAINER
        [[nodiscard]] lfs::Result<
            lfs::io::project::EmbeddedPayloadProvenance>
        payloadProvenance(
            const SceneManager& manager,
            const lfs::core::SceneNode& node,
            const std::string& fourcc);

        [[nodiscard]] bool hasMatchingEmbeddedDecision(
            const lfs::io::project::ProjectChapter& project,
            const lfs::core::Uuid& node_uuid,
            const std::string_view fourcc) {
            const auto decisions = project.embed_decisions();
            if (!decisions) {
                return false;
            }
            return std::ranges::any_of(*decisions, [&](const auto& decision) {
                return decision.node_uuid == node_uuid &&
                       decision.payload_fourcc == fourcc &&
                       decision.decision == "embedded" &&
                       !decision.reference_uuid;
            });
        }

        [[nodiscard]] bool hasMatchingEmbeddedProvenance(
            const lfs::io::project::ProjectChapter& project,
            const lfs::core::Uuid& node_uuid,
            const std::string_view fourcc) {
            const auto provenance = project.embedded_payload_provenance();
            if (!provenance) {
                return false;
            }
            return std::ranges::any_of(*provenance, [&](const auto& record) {
                return record.node_uuid == node_uuid &&
                       record.fourcc == fourcc;
            });
        }

        [[nodiscard]] lfs::Result<
            lfs::training::
                ProjectSnapshotDocumentContext>
        captureTrainingDocumentContext(
            VisualizerImpl& viewer,
            const ProjectDocument& document,
            const lfs::io::project::CommitKind
                durable_commit_kind,
            const bool payload_dirty,
            std::optional<
                lfs::io::project::WriterLockLease>
                writer_lock_lease =
                    std::nullopt) {
            const auto project_root =
                projectRootFor(document);
            // Mutable REFS for minting; training context
            // carries the updated chapter.
            auto references = document.references();
            auto session = viewer.captureProjectSession(
                &references, project_root);
            if (!session) {
                return std::move(session).error();
            }
            auto* const parameter_manager =
                viewer.getParameterManager();
            if (!parameter_manager) {
                return fail<lfs::training::
                                ProjectSnapshotDocumentContext>(
                    lfs::ErrorCode::Unavailable,
                    "The parameter manager is unavailable.",
                    "Training project snapshots require live role-qualified parameters",
                    "project.parameters");
            }
            auto parameters = parameter_manager
                                  ->capturePendingProjectState();
            if (!parameters) {
                return std::move(parameters).error();
            }
            lfs::training::absolutize_dataset_path_for_snapshot(
                parameters->dataset.data_path);
            mintParameterPathReferences(
                references, project_root, *parameters);
            auto project = document.project();
            std::filesystem::path dataset_path;
            if (const auto* trainer =
                    viewer.getTrainer()) {
                dataset_path =
                    trainer->getParams()
                        .dataset.data_path;
                if (auto captured = captureTrainingInitialization(
                        project, references, project_root, viewer.getScene(), trainer->getParams().init_path);
                    !captured) {
                    return std::move(captured).error();
                }
            }
            if (dataset_path.empty()) {
                dataset_path =
                    parameters->dataset.data_path;
            }
            lfs::training::absolutize_dataset_path_for_snapshot(
                dataset_path);
            if (!dataset_path.empty()) {
                std::optional<lfs::core::Uuid>
                    existing;
                if (auto current =
                        project.dataset_reference();
                    current && *current) {
                    existing = **current;
                }
                const auto dataset_ref_path =
                    projectDatasetReferencePath(dataset_path, viewer.getSceneManager());
                if (auto minted =
                        lfs::io::project::
                            upsert_path_reference(
                                references,
                                project_root,
                                dataset_ref_path,
                                "dataset",
                                "dataset",
                                existing);
                    minted) {
                    if (auto set =
                            project
                                .set_dataset_reference(
                                    *minted);
                        !set) {
                        LOG_WARN(
                            "Could not bind dataset reference: {}",
                            developerError(
                                set.error()));
                    }
                } else {
                    LOG_WARN(
                        "Could not mint dataset path reference: {}",
                        developerError(
                            minted.error()));
                }
            }
            const auto& scene = viewer.getScene();
            const lfs::io::project::CaptureOmitFilter omit_filter(scene, {});
            decltype(lfs::training::ProjectSnapshotDocumentContext::camera_mask_sources) mask_sources;
            std::unordered_set<lfs::core::Uuid> mask_assets;
            for (const auto* node : scene.getNodes()) {
                if (!node || omit_filter.omits(node->uuid) || !node->camera || !node->camera->mask_asset_uuid())
                    continue;
                const auto asset = *node->camera->mask_asset_uuid();
                if (!mask_assets.insert(asset).second)
                    continue;
                const auto* source = document.find_dataset_source(asset);
                if (!source)
                    return fail<lfs::training::ProjectSnapshotDocumentContext>(
                        lfs::ErrorCode::DataLoss, "A saved camera mask is missing.",
                        "Training snapshot camera mask has no DSRC payload", "camera.mask");
                auto shared = source->share();
                if (!shared)
                    return std::move(shared).error();
                mask_sources.emplace_back(asset, std::make_shared<const lfs::io::project::LazyChunkValue>(std::move(*shared)));
            }
            auto existing_nodes = document.scene_graph().nodes();
            if (!existing_nodes) {
                return std::move(existing_nodes).error();
            }
            const auto training_uuid = scene.getTrainingModelNodeUuid();
            const auto* const scene_manager = viewer.getSceneManager();
            lfs::io::project::ScenePayloadBindings payload_bindings;
            for (const auto& record : *existing_nodes) {
                if (record.uuid != training_uuid && record.payload &&
                    !omit_filter.omits(record.uuid)) {
                    payload_bindings.emplace(record.uuid, *record.payload);
                }
            }
            decltype(lfs::training::ProjectSnapshotDocumentContext::splat_payloads) splat_payloads;
            decltype(lfs::training::ProjectSnapshotDocumentContext::point_cloud_payloads) point_cloud_payloads;
            decltype(lfs::training::ProjectSnapshotDocumentContext::mesh_payloads) mesh_payloads;
            const auto* const source_reader = document.source_reader();
            const auto has_live_source_chunk = [&](const lfs::io::project::Fourcc fourcc,
                                                   const lfs::core::Uuid& uuid) {
                if (!document.source_path() || !source_reader) {
                    return false;
                }
                const auto* row = source_reader->find(fourcc, uuid);
                return row != nullptr && row->is_live();
            };
            const bool document_dirty = document.dirty();
            for (const auto* node : scene.getNodes()) {
                if (!node || omit_filter.omits(node->uuid) || node->uuid == training_uuid) {
                    continue;
                }
                const bool geometry =
                    node->type == lfs::core::NodeType::SPLAT ||
                    node->type == lfs::core::NodeType::POINTCLOUD ||
                    node->type == lfs::core::NodeType::MESH;
                if (!geometry) {
                    continue;
                }
                auto binding = payload_bindings.find(node->uuid);
                if (binding == payload_bindings.end()) {
                    std::string fourcc;
                    std::string source_kind;
                    if (node->type == lfs::core::NodeType::SPLAT) {
                        fourcc = "SPLT";
                        source_kind = "generated";
                    } else if (node->type == lfs::core::NodeType::POINTCLOUD) {
                        fourcc = "PCLD";
                        source_kind = "pointcloud";
                    } else {
                        fourcc = "MESH";
                        source_kind = "mesh";
                    }
                    binding = payload_bindings
                                  .emplace(
                                      node->uuid,
                                      lfs::io::project::PayloadBinding{
                                          .fourcc = std::move(fourcc),
                                          .instance_uuid = node->uuid,
                                          .reference_uuid = std::nullopt,
                                          .source_kind = std::move(source_kind),
                                      })
                                  .first;
                } else if (node->type == lfs::core::NodeType::SPLAT &&
                           binding->second.fourcc == "DSRC" &&
                           node->payload_hydration == lfs::core::PayloadHydrationState::Loaded &&
                           (payload_dirty || node->payload_diverged)) {
                    binding->second = lfs::io::project::PayloadBinding{
                        .fourcc = "SPLT",
                        .instance_uuid = node->uuid,
                        .reference_uuid = std::nullopt,
                        .source_kind = "generated",
                    };
                }
                const auto& fourcc = binding->second.fourcc;
                const auto instance_uuid = binding->second.instance_uuid;
                if (fourcc == "DSRC") {
                    if (!has_live_source_chunk(lfs::io::project::FOURCC_DSRC, instance_uuid) &&
                        mask_assets.insert(instance_uuid).second) {
                        const auto* source = document.find_dataset_source(instance_uuid);
                        if (!source) {
                            return fail<lfs::training::ProjectSnapshotDocumentContext>(
                                lfs::ErrorCode::DataLoss,
                                "An embedded splat payload is missing.",
                                std::format("Training snapshot splat {} has no DSRC payload",
                                            instance_uuid.to_string()),
                                "DSRC");
                        }
                        auto shared = source->share();
                        if (!shared) {
                            return std::move(shared).error();
                        }
                        mask_sources.emplace_back(
                            instance_uuid,
                            std::make_shared<const lfs::io::project::LazyChunkValue>(std::move(*shared)));
                    }
                    continue;
                }
                if (fourcc != "SPLT" && fourcc != "PCLD" && fourcc != "MESH") {
                    continue;
                }
                const auto fourcc_tag = fourcc == "SPLT"   ? lfs::io::project::FOURCC_SPLT
                                        : fourcc == "PCLD" ? lfs::io::project::FOURCC_PCLD
                                                           : lfs::io::project::FOURCC_MESH;
                const bool in_memory_on_document =
                    (fourcc == "SPLT" && document.find_splat(instance_uuid) != nullptr) ||
                    (fourcc == "PCLD" && document.find_point_cloud(instance_uuid) != nullptr) ||
                    (fourcc == "MESH" && document.find_mesh(instance_uuid) != nullptr);
                const bool on_disk = has_live_source_chunk(fourcc_tag, instance_uuid);
                const bool loaded = node->payload_hydration == lfs::core::PayloadHydrationState::Loaded;
                const bool live_payload_dirty = loaded && payload_dirty;
                const bool clean_on_disk =
                    !live_payload_dirty && on_disk && (!in_memory_on_document || !document_dirty);
                if (!clean_on_disk) {
                    if (fourcc == "SPLT") {
                        if (!live_payload_dirty && document.find_splat(instance_uuid)) {
                            splat_payloads.emplace_back(
                                instance_uuid,
                                std::make_shared<const lfs::io::project::SplatChapterPayload>(
                                    *document.find_splat(instance_uuid)));
                        } else if (loaded) {
                            std::unique_ptr<lfs::core::SplatData> extracted_model;
                            const lfs::core::SplatData* model = node->model.get();
                            if (!model) {
                                extracted_model = scene.extractConsolidatedNodeModel(node->uuid);
                                model = extracted_model.get();
                            }
                            if (!model) {
                                return fail<lfs::training::ProjectSnapshotDocumentContext>(
                                    lfs::ErrorCode::DataLoss,
                                    "A loaded splat node has no model.",
                                    node->uuid.to_string(),
                                    "SPLT");
                            }
                            auto captured = lfs::io::project::SplatChapterPayload::capture(
                                *model, lfs::io::project::SplatSourceKind::Generated, false);
                            if (!captured) {
                                return std::move(captured).error();
                            }
                            splat_payloads.emplace_back(
                                instance_uuid,
                                std::make_shared<const lfs::io::project::SplatChapterPayload>(
                                    std::move(*captured)));
                        } else {
                            return fail<lfs::training::ProjectSnapshotDocumentContext>(
                                lfs::ErrorCode::FailedPrecondition,
                                "An unloaded node has no clean project payload.",
                                std::format("SPLT node {} cannot be written as empty",
                                            node->uuid.to_string()),
                                "project.partial_save");
                        }
                    } else if (fourcc == "PCLD") {
                        if (!live_payload_dirty && document.find_point_cloud(instance_uuid)) {
                            point_cloud_payloads.emplace_back(instance_uuid, *document.find_point_cloud(instance_uuid));
                        } else if (loaded && node->point_cloud) {
                            point_cloud_payloads.emplace_back(
                                instance_uuid, lfs::io::project::PointCloudPayload::capture(*node->point_cloud));
                        } else {
                            return fail<lfs::training::ProjectSnapshotDocumentContext>(
                                lfs::ErrorCode::FailedPrecondition,
                                "An unloaded node has no clean project payload.",
                                std::format("PCLD node {} cannot be written as empty",
                                            node->uuid.to_string()),
                                "project.partial_save");
                        }
                    } else {
                        if (!live_payload_dirty && document.find_mesh(instance_uuid)) {
                            mesh_payloads.emplace_back(instance_uuid, *document.find_mesh(instance_uuid));
                        } else if (loaded && node->mesh) {
                            mesh_payloads.emplace_back(
                                instance_uuid, lfs::io::project::MeshPayload(node->mesh));
                        } else {
                            return fail<lfs::training::ProjectSnapshotDocumentContext>(
                                lfs::ErrorCode::FailedPrecondition,
                                "An unloaded node has no clean project payload.",
                                std::format("MESH node {} cannot be written as empty",
                                            node->uuid.to_string()),
                                "project.partial_save");
                        }
                    }
                }
                if (!hasMatchingEmbeddedDecision(project, node->uuid, fourcc)) {
                    const std::string reason =
                        node->type == lfs::core::NodeType::SPLAT &&
                                lfs::core::is_skybox_background_node_name(node->name)
                            ? "generated skysphere background shell"
                            : "project-owned scene payload";
                    if (auto decision = project.upsert_embed_decision({
                            .uuid = node->uuid,
                            .node_uuid = node->uuid,
                            .payload_fourcc = fourcc,
                            .decision = "embedded",
                            .reference_uuid = std::nullopt,
                            .reason = reason,
                        });
                        !decision) {
                        return std::move(decision).error();
                    }
                }
                if (!hasMatchingEmbeddedProvenance(project, node->uuid, fourcc)) {
                    lfs::io::project::EmbeddedPayloadProvenance provenance{
                        .uuid = node->uuid,
                        .node_uuid = node->uuid,
                        .fourcc = fourcc,
                        .import_locator = {.preferred = std::format("generated:{}", node->uuid.to_string()),
                                           .base = lfs::io::project::LocatorBase::Absolute,
                                           .absolute_fallback = std::nullopt},
                        .import_fingerprint = {},
                        .content_xxh3_128 = {},
                    };
                    if (scene_manager) {
                        auto resolved = payloadProvenance(*scene_manager, *node, fourcc);
                        if (!resolved) {
                            return std::move(resolved).error();
                        }
                        provenance = std::move(*resolved);
                    }
                    if (auto recorded = project.upsert_embedded_payload_provenance(provenance); !recorded) {
                        return std::move(recorded).error();
                    }
                }
            }
            return lfs::training::
                ProjectSnapshotDocumentContext{
                    .project_uuid =
                        document.project_uuid(),
                    .source_path =
                        document.source_path(),
                    .retained_source = document.source_reader()
                                           ? std::make_shared<lfs::io::project::ProjectReader>(document.source_reader()->share())
                                           : nullptr,
                    .project = std::move(project),
                    .references =
                        std::move(references),
                    .gui_layout =
                        std::move(
                            session->gui_layout),
                    .view =
                        std::move(session->view),
                    .shaders = std::move(session->shaders),
                    .editor =
                        std::move(session->editor),
                    .sequencer =
                        std::move(
                            session->sequencer),
                    .nodes =
                        std::move(session->nodes),
                    .metrics =
                        std::move(session->metrics),
                    .selected_node_uuids =
                        selectedNodeUuids(viewer),
                    .parameters =
                        std::move(*parameters),
                    .durable_commit_kind =
                        durable_commit_kind,
                    .shader_token = session->shader_token,
                    .writer_lock_lease =
                        std::move(
                            writer_lock_lease),
                    .camera_mask_sources = std::move(mask_sources),
                    .payload_bindings = std::move(payload_bindings),
                    .splat_payloads = std::move(splat_payloads),
                    .point_cloud_payloads = std::move(point_cloud_payloads),
                    .mesh_payloads = std::move(mesh_payloads),
                };
        }

#endif

        [[nodiscard]] std::uint64_t unixTimeNs() {
            return static_cast<std::uint64_t>(
                std::chrono::duration_cast<
                    std::chrono::nanoseconds>(
                    std::chrono::system_clock::now()
                        .time_since_epoch())
                    .count());
        }

        [[nodiscard]] bool isLichtExtension(
            const std::filesystem::path& path) {
            std::string extension =
                lfs::core::path_to_utf8(path.extension());
            std::ranges::transform(
                extension, extension.begin(),
                [](const unsigned char value) {
                    return static_cast<char>(
                        std::tolower(value));
                });
            return extension == ".licht";
        }

        [[nodiscard]] bool isLichtPath(
            const std::filesystem::path& path) {
            return lfs::core::project::isPublishedLichtPath(
                path);
        }

        [[nodiscard]] lfs::Result<
            std::filesystem::path>
        resolveLichtFilePath(
            const std::filesystem::path& path) {
            if (path.empty() || !isLichtExtension(path)) {
                return fail<std::filesystem::path>(
                    lfs::ErrorCode::InvalidArgument,
                    "A project path must end in .licht.",
                    std::format(
                        "received '{}'", lfs::core::path_to_utf8(path)),
                    "project.path");
            }
            std::error_code error;
            auto absolute =
                std::filesystem::absolute(path, error);
            if (error) {
                return fail<std::filesystem::path>(
                    lfs::ErrorCode::InvalidArgument,
                    "The project path could not be resolved.",
                    error.message(), "project.path");
            }
            return absolute.lexically_normal();
        }

        [[nodiscard]] lfs::Result<
            std::filesystem::path>
        normalizedProjectPath(
            const std::filesystem::path& path) {
            auto resolved = resolveLichtFilePath(path);
            if (!resolved) {
                return resolved;
            }
            if (!isLichtPath(path)) {
                return fail<std::filesystem::path>(
                    lfs::ErrorCode::InvalidArgument,
                    lfs::core::project::
                        unpublishedLichtUserMessage(
                            path),
                    std::format(
                        "received '{}'", lfs::core::path_to_utf8(path)),
                    "project.path");
            }
            return resolved;
        }

        [[nodiscard]] std::string sanitizedProjectFileStem(
            const std::string& value) {
            std::string sanitized;
            sanitized.reserve(value.size());
            for (const unsigned char character : value) {
                if (character == '/' || character == '\\') {
                    continue;
                }
                const bool invalid =
                    character < 0x20 || character == '<' ||
                    character == '>' || character == ':' ||
                    character == '"' || character == '|' ||
                    character == '?' || character == '*';
                sanitized.push_back(invalid ? '-' : static_cast<char>(character));
            }
            while (!sanitized.empty() &&
                   (std::isspace(static_cast<unsigned char>(
                        sanitized.back())) ||
                    sanitized.back() == '.')) {
                sanitized.pop_back();
            }
            std::size_t first = 0;
            while (first < sanitized.size() &&
                   (std::isspace(static_cast<unsigned char>(
                        sanitized[first])) ||
                    sanitized[first] == '.')) {
                ++first;
            }
            if (first != 0) {
                sanitized.erase(0, first);
            }
            const auto uppercase = [](const unsigned char character) {
                return static_cast<char>(std::toupper(character));
            };
            std::string device_name;
            device_name.reserve(sanitized.size());
            std::ranges::transform(
                sanitized, std::back_inserter(device_name), uppercase);
            const bool reserved_device =
                device_name == "CON" || device_name == "PRN" ||
                device_name == "AUX" || device_name == "NUL" ||
                (device_name.size() == 4 &&
                 (device_name.starts_with("COM") ||
                  device_name.starts_with("LPT")) &&
                 device_name.back() >= '1' &&
                 device_name.back() <= '9');
            if (reserved_device) {
                sanitized += "-project";
            }
            return sanitized.empty() ? "untitled" : sanitized;
        }

        [[nodiscard]] bool sameBytes(
            const std::span<const std::byte> lhs,
            const std::span<const std::byte> rhs) {
            return lhs.size() == rhs.size() &&
                   std::ranges::equal(lhs, rhs);
        }

        [[nodiscard]] bool sameBytes(
            const std::vector<std::byte>& lhs,
            const std::vector<std::byte>& rhs) {
            return sameBytes(
                std::span<const std::byte>(lhs),
                std::span<const std::byte>(rhs));
        }

        [[nodiscard]] bool sameUuidSet(
            const std::span<const lfs::core::Uuid> lhs,
            const std::span<const lfs::core::Uuid> rhs) {
            if (lhs.size() != rhs.size()) {
                return false;
            }
            return std::ranges::all_of(
                lhs, [&](const auto& uuid) {
                    return std::ranges::find(
                               rhs, uuid) !=
                           rhs.end();
                });
        }

        [[nodiscard]] bool isSessionSoftDirtyChapter(
            const std::string_view fourcc) {
            return fourcc == "GUIL" || fourcc == "VIEW" ||
                   fourcc == "EDTR" || fourcc == "SEQR" || fourcc == "NODE" ||
                   fourcc == "METR";
        }

        struct DirtyChapterSummary {
            bool hard = false;
            bool soft = false;
        };

        [[nodiscard]] DirtyChapterSummary summarizeDirtyChapters(
            const lfs::io::project::ProjectDocument&
                document) {
            DirtyChapterSummary summary;
            if (!document.source_path()) {
                summary.hard = document.dirty();
                return summary;
            }
            const auto dirty_chapters = document.dirty_chapters();
            for (const auto& chapter : dirty_chapters) {
                if (isSessionSoftDirtyChapter(chapter)) {
                    summary.soft = true;
                } else {
                    summary.hard = true;
                }
            }
            return summary;
        }

        [[nodiscard]] bool hasPersistentSceneNodes(const core::Scene& scene) {
            // A transient root and its descendants are omitted from project saves.
            return std::ranges::any_of(scene.getRootNodes(), [&scene](const auto id) {
                const auto* node = scene.getNodeById(id);
                return node && !node->transient;
            });
        }

        [[nodiscard]] bool hasHardDirtyChapters(
            const lfs::io::project::ProjectDocument&
                document) {
            return summarizeDirtyChapters(document).hard;
        }

        [[nodiscard]] bool hasUntitledCrashDirtyChapters(
            const lfs::io::project::ProjectDocument&
                document) {
            const auto files = document.editor().dom().get_json("open_files");
            if (files && std::ranges::any_of(*files, [](const auto& file) { return file.contains("kind") && file["kind"] == "shader"; }))
                return true;
            for (const auto& chapter : document.dirty_chapters()) {
                if (!isSessionSoftDirtyChapter(chapter)) {
                    return true;
                }
            }
            return false;
        }

        [[nodiscard]] std::string formatRecoverySavedTime(
            const std::uint64_t wallclock_unix_ns,
            const std::filesystem::path& path) {
            std::time_t unix_seconds = 0;
            if (wallclock_unix_ns != 0) {
                unix_seconds = static_cast<std::time_t>(
                    wallclock_unix_ns / 1'000'000'000ull);
            } else {
                std::error_code error;
                const auto file_time =
                    lfs::core::native_fs::last_write_time(
                        path, error);
                if (!error) {
                    const auto system_time = core::file_time_to_system_clock(file_time);
                    unix_seconds =
                        std::chrono::system_clock::to_time_t(
                            std::chrono::time_point_cast<std::chrono::system_clock::duration>(system_time));
                }
            }
            if (unix_seconds == 0) {
                return "—";
            }
            std::tm local{};
#ifdef _WIN32
            if (localtime_s(&local, &unix_seconds) != 0) {
                return "—";
            }
#else
            if (localtime_r(&unix_seconds, &local) ==
                nullptr) {
                return "—";
            }
#endif
            char buffer[32];
            if (std::strftime(
                    buffer, sizeof(buffer),
                    "%Y-%m-%d %H:%M", &local) == 0) {
                return "—";
            }
            return buffer;
        }

        [[nodiscard]] bool hasSessionSoftDirtyChapters(
            const lfs::io::project::ProjectDocument&
                document) {
            return summarizeDirtyChapters(document).soft;
        }

        [[nodiscard]] std::vector<lfs::core::Uuid>
        selectedNodeUuids(
            VisualizerImpl& viewer) {
            std::vector<lfs::core::Uuid> result;
            const auto* manager =
                viewer.getSceneManager();
            if (!manager) {
                return result;
            }
            const auto& scene = manager->getScene();
            for (const auto& name :
                 manager->getSelectedNodeNames()) {
                const auto* node = scene.getNode(name);
                if (node) {
                    result.push_back(node->uuid);
                }
            }
            std::ranges::sort(
                result, {}, [](const auto& uuid) {
                    return uuid.bytes;
                });
            result.erase(
                std::unique(result.begin(), result.end()),
                result.end());
            return result;
        }

        [[nodiscard]] lfs::io::project::
            ReferenceFingerprint
            syntheticFingerprint() {
            return {
                .kind = lfs::io::project::
                    FingerprintKind::File,
                .size = 0,
                .mtime_unix_ns = 0,
                .head_xxh3 = {},
                .tail_xxh3 = {},
                .full_xxh3 = std::nullopt,
            };
        }

        [[nodiscard]] lfs::Result<
            lfs::io::project::
                EmbeddedPayloadProvenance>
        payloadProvenance(
            const SceneManager& manager,
            const lfs::core::SceneNode& node,
            const std::string& fourcc) {
            auto fingerprint =
                syntheticFingerprint();
            std::string locator =
                std::format(
                    "generated:{}", node.uuid.to_string());
            if (const auto source =
                    manager.getPlyPath(node.uuid);
                source && !source->empty()) {
                locator =
                    lfs::core::path_to_utf8(*source);
                auto observed =
                    lfs::io::project::fingerprint_path(
                        *source);
                if (observed) {
                    fingerprint = std::move(*observed);
                }
            }
            return lfs::io::project::
                EmbeddedPayloadProvenance{
                    .uuid = node.uuid,
                    .node_uuid = node.uuid,
                    .fourcc = fourcc,
                    .import_locator =
                        {
                            .preferred =
                                std::move(locator),
                            .base =
                                lfs::io::project::
                                    LocatorBase::Absolute,
                            .absolute_fallback =
                                std::nullopt,
                        },
                    .import_fingerprint =
                        std::move(fingerprint),
                    .content_xxh3_128 = {},
                };
        }

        [[nodiscard]] SceneManager::ContentType
        inferContentType(const lfs::core::Scene& scene) {
            if (!scene.hasNodes()) {
                return SceneManager::ContentType::Empty;
            }
            const bool has_editable_splats = scene.getTrainingModelNodeUuid().is_nil() &&
                                             std::ranges::any_of(scene.getNodes(), [](const auto* node) {
                                                 return node && node->type == lfs::core::NodeType::SPLAT;
                                             });
            if (!has_editable_splats && std::ranges::any_of(
                                            scene.getNodes(), [](const auto* node) {
                                                return node &&
                                                       node->type ==
                                                           lfs::core::NodeType::DATASET;
                                            })) {
                return SceneManager::ContentType::Dataset;
            }
            return SceneManager::ContentType::SplatFiles;
        }

        void ensureHydratedSplatShNExportable(
            lfs::core::Scene& scene,
            const std::filesystem::path& path) {
            for (const auto* node : scene.getNodes()) {
                if (!node ||
                    node->type !=
                        lfs::core::NodeType::SPLAT) {
                    continue;
                }
                auto* live = scene.getNodeById(node->id);
                if (!live || !live->model) {
                    continue;
                }
                lfs::vis::ensureViewerSplatShNExportable(
                    path, *live->model);
            }
        }

        void pngWriteCallback(
            void* context, void* bytes, const int size) {
            auto& destination =
                *static_cast<std::vector<std::byte>*>(
                    context);
            const auto* begin =
                static_cast<const std::byte*>(bytes);
            destination.insert(
                destination.end(), begin, begin + size);
        }

    } // namespace

    lfs::Result<ProjectLifecycleSettings>
    loadProjectLifecycleSettings(
        const std::filesystem::path& path) {
        ProjectLifecycleSettings settings;
        std::error_code error;
        if (!lfs::core::native_fs::exists(path, error)) {
            if (error) {
                return fail<ProjectLifecycleSettings>(
                    lfs::ErrorCode::PermissionDenied,
                    "Project lifecycle settings could not be inspected.",
                    error.message(), "settings.path");
            }
            return settings;
        }
        try {
            std::ifstream stream(lfs::core::native_fs::native_path(path), std::ios::binary);
            if (!stream) {
                return fail<ProjectLifecycleSettings>(
                    lfs::ErrorCode::PermissionDenied,
                    "Project lifecycle settings could not be opened.",
                    lfs::core::path_to_utf8(path), "settings.path");
            }
            const Json json = Json::parse(stream);
            if (!json.is_object()) {
                return fail<ProjectLifecycleSettings>(
                    lfs::ErrorCode::DataLoss,
                    "Project lifecycle settings are invalid.",
                    "expected an object",
                    "settings.version");
            }
            const auto version = lfs::core::persisted_settings::field<std::uint64_t>(json, "version", 2);
            if (version > 2)
                LOG_WARN("Reading newer project lifecycle settings version {}", version);
            settings.reopen_last_project =
                lfs::core::persisted_settings::field<bool>(json, "reopen_last_project", true);
            // Version 1 defaulted auto_save_on_close to true.
            // Migrate once to the prompt-first default (false);
            // only an explicit re-enable under version 2 survives.
            if (version == 1) {
                settings.auto_save_on_close = false;
            } else {
                settings.auto_save_on_close =
                    lfs::core::persisted_settings::field<bool>(json, "auto_save_on_close", false);
            }
            settings.embed_dataset_by_default =
                lfs::core::persisted_settings::field<bool>(json, "embed_dataset_by_default", false);
            settings.autosave_interval_seconds =
                lfs::core::persisted_settings::field<std::uint64_t>(json, "autosave_interval_seconds", 5 * 60);
            settings
                .autosave_dirty_epoch_threshold =
                std::max<std::uint64_t>(
                    1,
                    lfs::core::persisted_settings::field<std::uint64_t>(json, "autosave_dirty_epoch_threshold", 20));
            settings.autosave_quiet_seconds =
                lfs::core::persisted_settings::field<std::uint64_t>(json, "autosave_quiet_seconds", 2);
            const auto entries = json.find("mru");
            if (entries != json.end()) {
                if (!entries->is_array())
                    LOG_WARN("Invalid recent-project list in settings; using an empty list");
                if (entries->is_array())
                    for (const auto& entry : *entries) {
                        if (!entry.is_object()) {
                            LOG_WARN("Invalid recent-project entry in settings; skipping it");
                            continue;
                        }
                        const auto uuid =
                            lfs::core::Uuid::from_string(
                                lfs::core::persisted_settings::field<std::string>(entry, "project_uuid", {}));
                        const auto path_text =
                            lfs::core::persisted_settings::field<std::string>(entry, "last_known_path", {});
                        if (!uuid || uuid->is_nil() ||
                            path_text.empty()) {
                            LOG_WARN("Invalid recent-project identity or path in settings; skipping it");
                            continue;
                        }
                        settings.mru.push_back({
                            .project_uuid = *uuid,
                            .last_known_path =
                                lfs::core::utf8_to_path(
                                    path_text),
                        });
                    }
            }
            const auto dismissed =
                json.find("dismissed_recovery");
            if (dismissed != json.end()) {
                if (!dismissed->is_array())
                    LOG_WARN("Invalid dismissed-recovery list in settings; using an empty list");
                if (dismissed->is_array())
                    for (const auto& entry : *dismissed) {
                        if (!entry.is_object()) {
                            LOG_WARN("Invalid dismissed-recovery entry in settings; skipping it");
                            continue;
                        }
                        const auto path_text =
                            lfs::core::persisted_settings::field<std::string>(entry, "sidecar_path", {});
                        if (path_text.empty()) {
                            LOG_WARN("Invalid dismissed-recovery path in settings; skipping it");
                            continue;
                        }
                        DismissedRecoveryEntry item;
                        item.sidecar_path =
                            lfs::core::utf8_to_path(
                                path_text)
                                .lexically_normal();
                        item.autosave_sequence =
                            lfs::core::persisted_settings::field<std::uint64_t>(entry, "autosave_sequence", 0);
                        if (const auto commit =
                                lfs::core::Uuid::from_string(
                                    lfs::core::persisted_settings::field<std::string>(entry, "commit_uuid", {}));
                            commit) {
                            item.commit_uuid = *commit;
                        }
                        settings.dismissed_recovery.push_back(
                            std::move(item));
                    }
            }
            return settings;
        } catch (const std::exception& exception) {
            // LFS-CENSUS-OK(empty-catch): JSON exceptions are converted to a typed settings error.
            return fail<ProjectLifecycleSettings>(
                lfs::ErrorCode::DataLoss,
                "Project lifecycle settings are invalid.",
                exception.what(), "settings");
        }
    }

    lfs::Result<void>
    saveProjectLifecycleSettings(
        const std::filesystem::path& path,
        const ProjectLifecycleSettings& settings) {
        try {
            Json entries = Json::array();
            for (const auto& entry : settings.mru) {
                entries.push_back({
                    {"project_uuid",
                     entry.project_uuid.to_string()},
                    {"last_known_path",
                     lfs::core::path_to_utf8(
                         entry.last_known_path)},
                });
            }
            Json dismissed = Json::array();
            for (const auto& entry :
                 settings.dismissed_recovery) {
                dismissed.push_back({
                    {"sidecar_path",
                     lfs::core::path_to_utf8(
                         entry.sidecar_path)},
                    {"autosave_sequence",
                     entry.autosave_sequence},
                    {"commit_uuid",
                     entry.commit_uuid.to_string()},
                });
            }
            const Json updates{
                {"version", 2},
                {"reopen_last_project",
                 settings.reopen_last_project},
                {"auto_save_on_close",
                 settings.auto_save_on_close},
                {"embed_dataset_by_default",
                 settings.embed_dataset_by_default},
                {"autosave_interval_seconds",
                 settings
                     .autosave_interval_seconds},
                {"autosave_dirty_epoch_threshold",
                 settings
                     .autosave_dirty_epoch_threshold},
                {"autosave_quiet_seconds",
                 settings
                     .autosave_quiet_seconds},
                {"mru", std::move(entries)},
                {"dismissed_recovery",
                 std::move(dismissed)},
            };
            const Json json = lfs::core::persisted_settings::mergeForWrite(
                path, updates, "version", 2, nullptr,
                {{"mru", "project_uuid"}, {"dismissed_recovery", "sidecar_path"}});
            if (const auto written = lfs::core::writeTextFileAtomically(
                    path, json.dump(2) + '\n');
                !written) {
                return fail<void>(
                    lfs::ErrorCode::Unavailable,
                    "Project lifecycle settings could not be published.",
                    developerError(written.error()), "settings.path");
            }
            return {};
        } catch (const std::exception& exception) {
            // LFS-CENSUS-OK(empty-catch): filesystem exceptions are converted to a typed settings error.
            return fail<void>(
                lfs::ErrorCode::Unavailable,
                "Project lifecycle settings could not be saved.",
                exception.what(), "settings");
        }
    }

    std::filesystem::path resolveProjectMruPath(
        const std::filesystem::path& path) {
        std::error_code error;
        auto absolute_path =
            std::filesystem::absolute(path, error);
        if (error) {
            absolute_path = path;
            error.clear();
        }

        auto resolved = lfs::core::native_fs::weakly_canonical(
            absolute_path, error);
        return error ? absolute_path.lexically_normal()
                     : resolved;
    }

    namespace {
        [[nodiscard]] bool isStaleAutosaveBasePublicationError(
            const std::string& formatted) {
            return formatted.find(
                       "The autosave base changed before publication.") !=
                   std::string::npos;
        }

        [[nodiscard]] bool documentMatchesOpenedHead(
            const lfs::io::project::ProjectDocument& current,
            const lfs::io::project::ProjectDocument& opened) {
            const auto* current_reader =
                current.source_reader();
            const auto* opened_reader =
                opened.source_reader();
            if (!current_reader || !opened_reader) {
                return false;
            }
            return current.project_uuid() ==
                       opened.project_uuid() &&
                   current_reader->superblock()
                           .file_uuid ==
                       opened_reader->superblock()
                           .file_uuid &&
                   current_reader->commit()
                           .commit_uuid ==
                       opened_reader->commit()
                           .commit_uuid;
        }

        [[nodiscard]] bool projectMruPathsEqual(
            const std::filesystem::path& lhs,
            const std::filesystem::path& rhs) {
#ifdef _WIN32
            const auto lowercase = [](std::wstring value) {
                std::transform(
                    value.begin(), value.end(),
                    value.begin(), [](const wchar_t character) {
                        return static_cast<wchar_t>(
                            std::towlower(character));
                    });
                return value;
            };
            return lowercase(lhs.generic_wstring()) ==
                   lowercase(rhs.generic_wstring());
#else
            return lhs == rhs;
#endif
        }

        // Untitled crash files inside a configured project location. The leading dot
        // keeps the Asset Manager folder scan out of it.
        constexpr const char* PROJECT_LOCATION_SCRATCH_DIRECTORY = ".lichtfeld-tmp";

        [[nodiscard]] std::filesystem::path freezeNormalizedPath(
            const std::filesystem::path& path) {
            if (path.empty()) {
                return {};
            }
            std::error_code error;
            auto absolute_path =
                std::filesystem::absolute(path, error);
            if (error) {
                absolute_path = path;
                error.clear();
            }
            auto resolved = lfs::core::native_fs::weakly_canonical(
                absolute_path, error);
            return error ? absolute_path.lexically_normal()
                         : resolved;
        }

        // Absolute and normalized without touching the disk, for folders on a project
        // location that may be a slow or disconnected share.
        [[nodiscard]] std::filesystem::path lexicalAbsolutePath(
            const std::filesystem::path& path) {
            std::error_code error;
            const auto absolute_path = std::filesystem::absolute(path, error);
            return (error ? path : absolute_path).lexically_normal();
        }

        // Windows does not treat a leading dot as hidden.
        void hideDirectory([[maybe_unused]] const std::filesystem::path& directory) {
#ifdef _WIN32
            const auto native = lfs::core::native_fs::native_path(directory);
            const DWORD attributes = GetFileAttributesW(native.c_str());
            if (attributes == INVALID_FILE_ATTRIBUTES ||
                !SetFileAttributesW(native.c_str(), attributes | FILE_ATTRIBUTE_HIDDEN)) {
                LOG_WARN("Could not hide {}: Windows error {}",
                         lfs::core::path_to_utf8(directory), GetLastError());
            }
#endif
        }

        void pruneUnlockedScratchFiles(
            const std::vector<std::filesystem::path>& directories,
            const std::filesystem::path& project_location_preference,
            const std::optional<std::filesystem::path>& keep) {
            const auto project_location =
                freezeNormalizedPath(project_location_preference);
            std::optional<std::filesystem::path> keep_normalized;
            if (keep && !keep->empty()) {
                keep_normalized = freezeNormalizedPath(*keep);
            }
            for (const auto& directory : directories) {
                if (!project_location.empty() &&
                    freezeNormalizedPath(directory) == project_location) {
                    continue;
                }
                std::error_code error;
                if (!lfs::core::native_fs::is_directory(directory, error) ||
                    error) {
                    continue;
                }
                std::vector<std::filesystem::path> candidates;
                for (std::filesystem::directory_iterator
                         iterator(lfs::core::native_fs::traversal_path(directory), error),
                     end;
                     !error && iterator != end;
                     iterator.increment(error)) {
                    std::error_code type_error;
                    if (!iterator->is_regular_file(type_error) ||
                        type_error) {
                        continue;
                    }
                    const auto entry = lfs::core::native_fs::entry_path(directory, iterator->path());
                    if (!lfs::io::project::is_scratch_autosave_path(
                            entry, directory)) {
                        continue;
                    }
                    candidates.push_back(entry);
                }
                for (const auto& scratch : candidates) {
                    if (keep_normalized &&
                        freezeNormalizedPath(scratch) ==
                            *keep_normalized) {
                        continue;
                    }
                    const auto sidecar =
                        lfs::io::project::autosave_sidecar_path(
                            scratch);
                    if (auto removed =
                            lfs::io::project::remove_autosave_artifacts(
                                scratch);
                        !removed) {
                        if (removed.error().code() ==
                            lfs::ErrorCode::Unavailable) {
                            continue;
                        }
                    }
                    if (auto removed =
                            lfs::io::project::remove_scratch_autosave(
                                scratch);
                        !removed) {
                        if (removed.error().code() ==
                            lfs::ErrorCode::Unavailable) {
                            continue;
                        }
                        LOG_WARN(
                            "Could not prune scratch autosave {}: {}",
                            lfs::core::path_to_utf8(scratch),
                            developerError(removed.error()));
                        continue;
                    }
                    LOG_INFO(
                        "Pruned leftover untitled scratch {}",
                        lfs::core::path_to_utf8(scratch));
                    std::error_code ignored;
                    lfs::core::native_fs::remove(sidecar, ignored);
                }
            }
        }
    } // namespace

    void pruneMissingMruEntries(
        ProjectLifecycleSettings& settings) {
        settings.mru.erase(
            std::remove_if(
                settings.mru.begin(), settings.mru.end(),
                [](const ProjectMruEntry& entry) {
                    std::error_code error;
                    const bool exists =
                        lfs::core::native_fs::exists(
                            entry.last_known_path, error);
                    return error || !exists ||
                           !lfs::core::project::
                               isPublishedLichtPath(
                                   entry.last_known_path);
                }),
            settings.mru.end());
    }

    void rememberProject(
        ProjectLifecycleSettings& settings,
        const lfs::core::Uuid& project_uuid,
        const std::filesystem::path& path) {
        if (!lfs::core::project::isPublishedLichtPath(path)) {
            return;
        }
        const auto resolved = resolveProjectMruPath(path);
        settings.mru.erase(
            std::remove_if(
                settings.mru.begin(), settings.mru.end(),
                [&](const ProjectMruEntry& entry) {
                    return entry.project_uuid ==
                               project_uuid ||
                           projectMruPathsEqual(
                               resolveProjectMruPath(
                                   entry.last_known_path),
                               resolved);
                }),
            settings.mru.end());
        pruneMissingMruEntries(settings);
        settings.mru.insert(
            settings.mru.begin(),
            ProjectMruEntry{
                .project_uuid = project_uuid,
                .last_known_path = resolved,
            });
        constexpr std::size_t MAX_MRU = 12;
        if (settings.mru.size() > MAX_MRU) {
            settings.mru.resize(MAX_MRU);
        }
    }

    ProjectLifecycle::ProjectLifecycle(
        VisualizerImpl& viewer,
        std::optional<std::filesystem::path>
            settings_path)
        : viewer_(viewer),
          settings_path_([&settings_path] {
              if (settings_path)
                  return *settings_path;
              const auto paths = lfs::core::UserPaths::resolve();
              if (!paths) {
                  LOG_WARN("Unable to resolve project lifecycle settings path: {}",
                           developerError(paths.error()));
                  return std::filesystem::path{};
              }
              return paths->projectLifecycleFile();
          }()),
          isolated_scratch_storage_(settings_path.has_value()),
          settings_persistence_enabled_(
              !lfs::core::environment::flag("LFS_SAFE_MODE", false) &&
              !settings_path_.empty()) {
        scratch_location_probe_ = probeProjectLocation;
        freezeTempProjectDirectory();
        resetMaintenanceClocks();
        if (settings_persistence_enabled_) {
            if (auto loaded =
                    loadProjectLifecycleSettings(
                        settings_path_);
                loaded) {
                settings_ = std::move(*loaded);
            } else {
                LOG_WARN(
                    "Ignoring invalid project lifecycle settings: {}",
                    developerError(loaded.error()));
            }
        }
        auto created =
            ProjectDocument::create(
                lfs::core::generate_uuid_v4());
        if (created) {
            document_ =
                std::make_shared<ProjectDocument>(
                    std::move(*created));
            last_captured_selection_serial_.reset();
            captured_splat_serials_.clear();
        } else {
            LOG_ERROR(
                "Cannot create initial project document: {}",
                developerError(created.error()));
        }
    }

    ProjectLifecycle::~ProjectLifecycle() {
        recovery_actions_.reset();
        if (pending_collision_open_) {
            pending_collision_open_->worker.request_stop();
            pending_collision_open_.reset(); // join before the viewer or candidate is destroyed
        }
#if LFS_BUILD_TRAINER
        cancelTrainingStartPreparation();
        if (auto* manager = viewer_.getTrainerManager()) {
            if (auto* trainer = manager->getTrainer()) {
                trainer->set_live_project_snapshot(
                    std::nullopt, {});
            }
        }
#endif
        recovery_prompt_pending_ = false;
        epoch_.fetch_add(1, std::memory_order_acq_rel);
        pending_dataset_relocation_.reset();
        project_write_thread_.request_stop();
        if (project_write_thread_.joinable()) {
            project_write_thread_.join();
        }
        startup_recovery_scan_thread_.request_stop();
        if (startup_recovery_scan_thread_.joinable()) {
            startup_recovery_scan_thread_.join();
        }
        joinScratchPrune();
        stopHydrationThreads();
        std::optional<std::filesystem::path> discard_master;
        if (close_discard_requested_) {
            if (recovered_master_path_) {
                discard_master = *recovered_master_path_;
            } else if (document_ && document_->source_path()) {
                discard_master = *document_->source_path();
            }
        }
        clearPendingExplicitPreview();
        document_.reset();
        cleanupRecoverySession();
        // The user discarded unsaved changes at exit, or closed a clean
        // session; delete the autosave overlay only after the write thread
        // has joined and the document/recovery locks are released.
        // Emergency ForceExit paths (X11 error, interrupt) never set
        // close_discard_requested_, so crash recovery survives.
        if (discard_master) {
            removeDiscardedAutosaveArtifacts(
                *discard_master);
        }
        if (close_discard_requested_) {
            removeScratchAutosave();
        }
    }

    void ProjectLifecycle::stopHydrationThreads(
        const bool cancel_open_job) {
        std::vector<std::jthread> hydration_threads;
        {
            std::lock_guard lock(thread_mutex_);
            for (auto& thread : hydration_threads_) {
                thread.request_stop();
            }
            hydration_threads.swap(
                hydration_threads_);
        }
        hydration_threads.clear();
        if (cancel_open_job && project_open_job_) {
            if (auto job = viewer_.jobs().peek(*project_open_job_);
                job && job->running()) {
                viewer_.jobs().canceled(*project_open_job_);
                viewer_.jobs().free(*project_open_job_);
            }
            project_open_job_.reset();
        }
    }

    std::string ProjectLifecycle::hydrationName(
        const Hydration state) {
        switch (state) {
        case Hydration::Empty:
            return "empty";
        case Hydration::ShellReady:
            return "shell_ready";
        case Hydration::Hydrating:
            return "hydrating";
        case Hydration::Complete:
            return "complete";
        case Hydration::Failed:
            return "failed";
        }
        return "failed";
    }

    lfs::Result<void>
    ProjectLifecycle::persistSettings() {
        if (!settings_persistence_enabled_)
            return {};
        ProjectLifecycleSettings settings;
        {
            const std::lock_guard lock(
                settings_mutex_);
            pruneMissingMruEntries(settings_);
            settings = settings_;
        }
        return saveProjectLifecycleSettings(
            settings_path_, settings);
    }

    lfs::Result<void>
    ProjectLifecycle::preflightSwitch(
        const ProjectSwitchDisposition disposition,
        const bool allow_active_training) {
        if (pending_collision_open_) {
            return fail<void>(lfs::ErrorCode::FailedPrecondition,
                              "A project is still being opened.",
                              "Wait for collision payload preparation or cancel opening", "project.open");
        }
        if (pending_training_start_) {
            return fail<void>(lfs::ErrorCode::FailedPrecondition,
                              "The training project is still being prepared.",
                              "Project switching waits for training preparation", "project.training");
        }
        if (close_save_state_.load(
                std::memory_order_acquire) ==
            CloseSaveState::Saving) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The current project is still being saved.",
                "Project switching is blocked until the close save finishes",
                "project.save");
        }
        if (viewer_.jobs().anyRunning(JobType::ProjectWrite) ||
            viewer_.jobs().anyRunning(JobType::DatasetEmbed)) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "A project write is still running.",
                "Project switching waits for save, autosave, or compaction",
                "project.job");
        }
        if (const auto* trainer =
                viewer_.getTrainerManager();
            trainer) {
            const bool publish_in_flight =
                trainer->isCompletionPending() &&
                !trainer->isTrainingActive();
            const bool training_active =
                trainer->isTrainingActive();
            if (publish_in_flight ||
                (training_active &&
                 !allow_active_training)) {
                return fail<void>(
                    lfs::ErrorCode::FailedPrecondition,
                    "Stop training before switching projects.",
                    "Project switching is blocked while training is active",
                    kProjectSwitchTrainingActiveField);
            }
        }
        if (disposition ==
                ProjectSwitchDisposition::RequireClean &&
            hasDirtyProject()) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The current project has unsaved changes.",
                "Save the current project or retry with explicit discard authorization",
                kProjectSwitchDirtyField);
        }
        return {};
    }

    bool ProjectLifecycle::collisionSwitchPending() const {
        auto* gui = viewer_.getGuiManager();
        return pending_collision_open_ || (gui && gui->asyncTasks().sceneReplacementPending());
    }

    bool ProjectLifecycle::deferCollisionSwitch(lfs::core::MoveOnlyFunction<lfs::Result<void>()>&& retry) {
        auto* gui = viewer_.getGuiManager();
        if (!gui || !gui->asyncTasks().sceneReplacementRequired())
            return false;
        return gui->asyncTasks().deferSceneReplacement([retry = std::move(retry)]() mutable {
            if (auto result = retry(); !result) {
                LOG_ERROR("Deferred project switch failed: {}", developerError(result.error()));
                publishProjectToast(std::move(result).error(), gui::error_op::kOpenProject);
            }
        });
    }

    std::optional<std::filesystem::path>
    ProjectLifecycle::pendingDatasetRelocationPath()
        const {
        if (!isDatasetRelocationCurrent(
                epoch_.load(std::memory_order_acquire))) {
            return std::nullopt;
        }
        return pending_dataset_relocation_->missing_path;
    }

    bool ProjectLifecycle::relocateProjectDataset(
        const std::filesystem::path& new_root,
        std::string* error_message) {
        const auto set_error = [&](std::string message) {
            if (error_message) {
                *error_message = std::move(message);
            }
        };
        const auto epoch =
            epoch_.load(std::memory_order_acquire);
        if (!pending_dataset_relocation_) {
            set_error(LOC(
                lichtfeld::Strings::DatasetRelocate::
                    UNAVAILABLE));
            return false;
        }
        if (pending_dataset_relocation_->open_epoch !=
            epoch) {
            pending_dataset_relocation_.reset();
            set_error(LOC(
                lichtfeld::Strings::DatasetRelocate::
                    UNAVAILABLE));
            return false;
        }
        auto source = new_root;
        if (const auto& manifest = pending_dataset_relocation_->temporal_manifest) {
            if (manifest->empty()) {
                const auto discovered = lfs::training::temporal_capture_manifest_in_directory(new_root);
                if (!discovered) {
                    set_error(LOC(lichtfeld::Strings::DatasetRelocate::UNAVAILABLE));
                    return false;
                }
                source = *discovered;
            } else {
                source /= *manifest;
            }
            if (const auto capture = lfs::training::read_temporal_capture(source, new_root); !capture) {
                set_error(std::string(capture.error().user_message()));
                return false;
            }
        } else if (auto problem = describeDatasetFolderProblem(new_root)) {
            set_error(std::move(*problem));
            return false;
        }
        auto retry =
            std::move(pending_dataset_relocation_->retry);
        pending_dataset_relocation_.reset();
        retry(source);
        return true;
    }

    bool ProjectLifecycle::isDatasetRelocationCurrent(
        const std::uint64_t epoch) const {
        return pending_dataset_relocation_ &&
               pending_dataset_relocation_->open_epoch ==
                   epoch &&
               epoch_.load(std::memory_order_acquire) ==
                   epoch;
    }

    void ProjectLifecycle::beginPendingDatasetRelocation(
        std::filesystem::path missing_path,
        std::optional<std::filesystem::path> temporal_manifest,
        std::function<void(const std::filesystem::path&)>
            retry) {
        const auto epoch =
            epoch_.load(std::memory_order_acquire);
        pending_dataset_relocation_ =
            PendingDatasetRelocation{
                .missing_path = std::move(missing_path),
                .temporal_manifest = std::move(temporal_manifest),
                .open_epoch = epoch,
                .retry = std::move(retry),
            };
        LOG_WARN(
            "Project dataset root is missing; offering a relocation prompt (missing={})",
            lfs::core::path_to_utf8(
                pending_dataset_relocation_
                    ->missing_path));
        if (viewer_.getGuiManager()) {
            enqueueMissingDatasetDialog(epoch);
            return;
        }
        notifyTrainerRestoreFailure(
            viewer_,
            std::format(
                "Dataset path does not exist: {}",
                lfs::core::path_to_utf8(
                    pending_dataset_relocation_
                        ->missing_path)));
    }

    void ProjectLifecycle::armMissingDatasetReload(
        std::filesystem::path missing_path,
        std::filesystem::path output_path,
        std::filesystem::path rebase_from) {
        const auto epoch =
            epoch_.load(std::memory_order_acquire);
        const auto session = training_session_generation_;
        if (rebase_from.empty()) {
            rebase_from = missing_path;
        }
        const auto* scene_manager = viewer_.getSceneManager();
        std::optional<std::filesystem::path> manifest;
        if (scene_manager && scene_manager->hasTemporalCapture())
            manifest = lfs::core::has_extension(rebase_from, ".json") ? rebase_from.filename() : std::filesystem::path{};
        beginPendingDatasetRelocation(
            std::move(missing_path), std::move(manifest),
            [this, epoch, session,
             output_path = std::move(output_path),
             old_root = std::move(rebase_from)](
                const std::filesystem::path& new_root) {
                if (!viewer_.postWork({
                        .run =
                            [this, epoch, session, output_path,
                             old_root, new_root] {
                                if (!storedSessionCurrent(epoch, session)) {
                                    return;
                                }
                                auto* scene_manager =
                                    viewer_
                                        .getSceneManager();
                                if (!scene_manager) {
                                    notifyTrainerRestoreFailure(
                                        viewer_,
                                        "Project dataset loader is unavailable");
                                    return;
                                }
                                installTrainerFromHydratedDatasetScene(
                                    viewer_,
                                    *scene_manager,
                                    *document_,
                                    new_root,
                                    output_path,
                                    old_root);
                                training_session_hydrated_.store(
                                    viewer_.getTrainerManager() &&
                                        viewer_.getTrainerManager()
                                            ->hasTrainer(),
                                    std::memory_order_release);
                            },
                        .cancel = {},
                    })) {
                    notifyTrainerRestoreFailure(
                        viewer_,
                        "Project dataset loader is unavailable");
                }
            });
    }

    void ProjectLifecycle::armMissingCheckpointDataset(
        std::filesystem::path missing_path,
        lfs::core::Uuid checkpoint_uuid,
        const lfs::core::param::TrainingParameters&
            ckpt_params,
        const int expected_iteration) {
        const auto epoch =
            epoch_.load(std::memory_order_acquire);
        const auto session = training_session_generation_;
        beginPendingDatasetRelocation(
            std::move(missing_path), ckpt_params.temporal_training ? std::optional(ckpt_params.dataset.data_path.filename()) : std::nullopt,
            [this, epoch, session, checkpoint_uuid, ckpt_params,
             expected_iteration](
                const std::filesystem::path& new_root) {
                if (!viewer_.postWork({
                        .run =
                            [this, epoch, session, checkpoint_uuid,
                             ckpt_params,
                             expected_iteration,
                             new_root] {
                                if (!storedSessionCurrent(epoch, session)) {
                                    return;
                                }
                                if (!document_ ||
                                    !document_
                                         ->find_checkpoint(
                                             checkpoint_uuid)) {
                                    notifyTrainerRestoreFailure(
                                        viewer_,
                                        "Project CKPT handle disappeared");
                                    return;
                                }
                                auto* scene_manager =
                                    viewer_
                                        .getSceneManager();
                                if (!scene_manager) {
                                    notifyTrainerRestoreFailure(
                                        viewer_,
                                        "No trainer manager available");
                                    return;
                                }
                                installCheckpointTrainerWithDatasetRoot(
                                    viewer_,
                                    *scene_manager,
                                    *document_,
                                    checkpoint_uuid,
                                    ckpt_params,
                                    expected_iteration,
                                    new_root);
                                training_session_hydrated_.store(
                                    viewer_.getTrainerManager() &&
                                        viewer_.getTrainerManager()
                                            ->hasTrainer(),
                                    std::memory_order_release);
                            },
                        .cancel = {},
                    })) {
                    notifyTrainerRestoreFailure(
                        viewer_,
                        "No trainer manager available");
                }
            });
    }

    void ProjectLifecycle::cancelPendingDatasetRelocation(
        const std::uint64_t epoch) {
        if (!isDatasetRelocationCurrent(epoch)) {
            return;
        }
        const auto missing_path =
            pending_dataset_relocation_->missing_path;
        pending_dataset_relocation_.reset();
        notifyTrainerRestoreFailure(
            viewer_,
            std::format(
                "Dataset path does not exist: {}",
                lfs::core::path_to_utf8(missing_path)));
    }

    void ProjectLifecycle::enqueueMissingDatasetDialog(
        const std::uint64_t epoch) {
        auto* gui = viewer_.getGuiManager();
        if (!gui || !isDatasetRelocationCurrent(epoch)) {
            return;
        }
        namespace Keys = lichtfeld::Strings::DatasetRelocate;
        const auto missing_utf8 = lfs::core::path_to_utf8(
            pending_dataset_relocation_->missing_path);
        lfs::core::ModalRequest request;
        request.title = LOC(Keys::TITLE);
        request.body_rml = std::format(
            "<div>{}</div>"
            "<div class=\"content-row\"><span class=\"dim-text\">{} </span>{}</div>",
            lfs::vis::gui::escapeRmlText(LOC(Keys::MESSAGE)),
            lfs::vis::gui::escapeRmlText(
                LOC(Keys::EXPECTED_LABEL)),
            lfs::vis::gui::escapeRmlText(missing_utf8));
        request.style = lfs::core::ModalStyle::Warning;
        request.width_dp = 520;
        request.buttons = {
            {LOC(lichtfeld::Strings::Common::CANCEL),
             "secondary"},
            {LOC(Keys::LOCATE), "primary"},
        };
        request.on_result =
            [this, epoch](const lfs::core::ModalResult&
                              result) {
                if (!isDatasetRelocationCurrent(epoch)) {
                    return;
                }
                if (result.button_label ==
                    LOC(lichtfeld::Strings::DatasetRelocate::
                            LOCATE)) {
                    handleLocateDatasetPicker(epoch);
                    return;
                }
                cancelPendingDatasetRelocation(epoch);
            };
        request.on_cancel = [this, epoch] {
            cancelPendingDatasetRelocation(epoch);
        };
        gui->enqueueModal(std::move(request));
    }

    void ProjectLifecycle::enqueueInvalidDatasetDialog(
        const std::uint64_t epoch,
        const std::filesystem::path& chosen_path,
        const std::string& detail) {
        auto* gui = viewer_.getGuiManager();
        if (!gui || !isDatasetRelocationCurrent(epoch)) {
            return;
        }
        namespace Keys = lichtfeld::Strings::DatasetRelocate;
        lfs::core::ModalRequest request;
        request.title = LOC(Keys::INVALID_TITLE);
        request.body_rml = std::format(
            "<div>{}</div>"
            "<div class=\"content-row\"><span class=\"dim-text\">{} </span>{}</div>"
            "<div class=\"content-row\"><span class=\"dim-text\">{}</span></div>",
            lfs::vis::gui::escapeRmlText(
                LOC(Keys::INVALID_MESSAGE)),
            lfs::vis::gui::escapeRmlText(
                LOC(Keys::MISSING_LABEL)),
            lfs::vis::gui::escapeRmlText(detail),
            lfs::vis::gui::escapeRmlText(
                lfs::core::path_to_utf8(chosen_path)));
        request.style = lfs::core::ModalStyle::Error;
        request.width_dp = 520;
        request.buttons = {
            {LOC(lichtfeld::Strings::Common::CANCEL),
             "secondary"},
            {LOC(Keys::CHOOSE_AGAIN), "primary"},
        };
        request.on_result =
            [this, epoch](const lfs::core::ModalResult&
                              result) {
                if (!isDatasetRelocationCurrent(epoch)) {
                    return;
                }
                if (result.button_label ==
                    LOC(lichtfeld::Strings::DatasetRelocate::
                            CHOOSE_AGAIN)) {
                    handleLocateDatasetPicker(epoch);
                    return;
                }
                cancelPendingDatasetRelocation(epoch);
            };
        request.on_cancel = [this, epoch] {
            cancelPendingDatasetRelocation(epoch);
        };
        gui->enqueueModal(std::move(request));
    }

    void ProjectLifecycle::handleLocateDatasetPicker(
        const std::uint64_t epoch) {
        if (!isDatasetRelocationCurrent(epoch)) {
            return;
        }
        const auto default_path =
            pending_dataset_relocation_->missing_path
                .parent_path();
        const auto chosen =
            lfs::vis::gui::OpenDatasetFolderDialog(
                default_path);
        if (chosen.empty()) {
            enqueueMissingDatasetDialog(epoch);
            return;
        }
        std::string error_message;
        if (relocateProjectDataset(
                chosen, &error_message)) {
            return;
        }
        if (!isDatasetRelocationCurrent(epoch)) {
            return;
        }
        enqueueInvalidDatasetDialog(
            epoch, chosen, error_message);
    }

    lfs::Result<void>
    ProjectLifecycle::setReopenLastProject(
        const bool enabled) {
        bool previous = false;
        {
            const std::lock_guard lock(
                settings_mutex_);
            if (settings_.reopen_last_project ==
                enabled) {
                return {};
            }
            previous =
                settings_.reopen_last_project;
            settings_.reopen_last_project =
                enabled;
        }
        if (auto saved = persistSettings(); !saved) {
            const std::lock_guard lock(
                settings_mutex_);
            settings_.reopen_last_project =
                previous;
            return saved;
        }
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::setAutoSaveOnClose(
        const bool enabled) {
        bool previous = false;
        {
            const std::lock_guard lock(
                settings_mutex_);
            if (settings_.auto_save_on_close ==
                enabled) {
                return {};
            }
            previous =
                settings_.auto_save_on_close;
            settings_.auto_save_on_close =
                enabled;
        }
        if (auto saved = persistSettings(); !saved) {
            const std::lock_guard lock(
                settings_mutex_);
            settings_.auto_save_on_close =
                previous;
            return saved;
        }
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::setEmbedDatasetByDefault(const bool enabled) {
        bool previous = false;
        {
            const std::lock_guard lock(settings_mutex_);
            if (settings_.embed_dataset_by_default == enabled) {
                return {};
            }
            previous = settings_.embed_dataset_by_default;
            settings_.embed_dataset_by_default = enabled;
        }
        if (auto saved = persistSettings(); !saved) {
            const std::lock_guard lock(settings_mutex_);
            settings_.embed_dataset_by_default = previous;
            return saved;
        }
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::clearRecentProjects() {
        std::vector<ProjectMruEntry> previous;
        {
            const std::lock_guard lock(
                settings_mutex_);
            if (settings_.mru.empty()) {
                return {};
            }
            previous = settings_.mru;
            settings_.mru.clear();
        }
        if (auto saved = persistSettings(); !saved) {
            const std::lock_guard lock(
                settings_mutex_);
            settings_.mru = std::move(previous);
            return saved;
        }
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::removeRecentProject(
        const std::filesystem::path& path) {
        std::vector<ProjectMruEntry> previous;
        {
            const std::lock_guard lock(
                settings_mutex_);
            previous = settings_.mru;
            const auto new_end = std::remove_if(
                settings_.mru.begin(),
                settings_.mru.end(),
                [&](const ProjectMruEntry& entry) {
                    return projectMruPathsEqual(
                        resolveProjectMruPath(
                            entry.last_known_path),
                        resolveProjectMruPath(path));
                });
            if (new_end == settings_.mru.end()) {
                return {};
            }
            settings_.mru.erase(
                new_end, settings_.mru.end());
        }
        if (auto saved = persistSettings(); !saved) {
            const std::lock_guard lock(
                settings_mutex_);
            settings_.mru = std::move(previous);
            return saved;
        }
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::setAutosaveIntervalSeconds(
        const std::uint64_t seconds) {
        std::uint64_t previous = 0;
        {
            const std::lock_guard lock(
                settings_mutex_);
            previous =
                settings_.autosave_interval_seconds;
            settings_.autosave_interval_seconds =
                seconds;
        }
        if (auto saved = persistSettings(); !saved) {
            const std::lock_guard lock(
                settings_mutex_);
            settings_
                .autosave_interval_seconds =
                previous;
            return saved;
        }
        last_autosave_at_ =
            std::chrono::steady_clock::now();
        return {};
    }

    void ProjectLifecycle::resetMaintenanceClocks() {
        const auto now =
            std::chrono::steady_clock::now();
        last_autosave_at_ = now;
        last_mutation_at_ = now;
        next_storage_check_at_ = now;
        if (document_) {
            last_autosaved_dirty_epoch_ =
                document_->dirty_epoch();
        }
        last_autosaved_scene_serial_ =
            scene_mutation_serial_.load(
                std::memory_order_acquire);
        last_autosaved_parameter_serial_.reset();
        autosave_quiesce_logged_ = false;
        clearAutosaveFailureBackoff();
    }

    void ProjectLifecycle::resetSaveRecovery() {
        recovery_actions_.reset();
        autosave_failure_destination_.reset();
        autosave_failure_prompts_suppressed_ = false;
        clearAutosaveFailureBackoff();
    }

    void ProjectLifecycle::publishSaveFailure(const lfs::Error& cause, SaveIntent intent) {
        using namespace lichtfeld::Strings;
        const auto detail = developerError(cause);
        if (cause.code() == lfs::ErrorCode::Cancelled ||
            (intent.autosave && isStaleAutosaveBasePublicationError(detail)))
            return;

        const bool disk_full = lfs::core::is_disk_space_save_error(detail) ||
                               lfs::core::is_disk_space_save_error(cause.user_message());
        if (intent.autosave) {
            scheduleAutosaveFailureBackoff();
            LOG_WARN("Autosave deferred: {}", detail);
            if (cause.code() == lfs::ErrorCode::ResourceExhausted && !disk_full) {
                if (!autosave_memory_warning_published_ && !autosave_failure_prompts_suppressed_) {
                    publishAutosaveMemoryWarning(cause);
                    autosave_memory_warning_published_ = true;
                }
                return;
            }
            if (autosave_failure_prompts_suppressed_ || autosave_failure_destination_ == intent.destination)
                return;
            autosave_failure_destination_ = intent.destination;
        } else {
            LOG_ERROR("Project save failed: {}", detail);
            if (application_close_pending_ || viewer_.pending_training_action_ == VisualizerImpl::PendingTrainingAction::CloseSave)
                lfs::core::events::cmd::CancelExit{}.emit();
        }

        if (intent.destination.empty() && document_)
            intent.destination = recovered_master_path_.value_or(document_->source_path().value_or(std::filesystem::path{}));
#if LFS_BUILD_TRAINER
        if (intent.destination.empty() && viewer_.getTrainer())
            intent.destination = viewer_.getTrainer()->bound_project_path().value_or(std::filesystem::path{});
#endif
        const auto folder = lfs::core::path_to_utf8(intent.destination.parent_path());
        auto message = intent.autosave ? LOCF(Runtime::AUTOSAVE_RECOVERY, folder)
                                       : LOCF(Runtime::PROJECT_SAVE_RECOVERY, intent.destination.empty() ? std::string(LOC("python_console.untitled")) : lfs::core::path_to_utf8(intent.destination));
        lfs::SmallFields fields;
        if (disk_full) {
            message += "\n";
            message += intent.autosave ? LOCF("runtime.autosave_no_disk_space", folder) : LOC("disk_space_dialog.title");
            const auto add_size = [&](std::string_view key, const char* label) {
                if (const auto bytes = errorFieldBytes(cause, key)) {
                    fields.add(key, static_cast<std::uint64_t>(bytes));
                    message += std::format("\n{} {:.2f} MiB", LOC(label), bytes / (1024.0 * 1024.0));
                }
            };
            add_size("required_bytes", DiskSpaceDialog::REQUIRED_LABEL);
            add_size("available_bytes", DiskSpaceDialog::AVAILABLE_LABEL);
            message += "\n";
            message += LOC(DiskSpaceDialog::INSTRUCTION);
        }
        message += "\n\n";
        message += LOC(Runtime::SAVE_RECOVERY_CONTINUE);

        if (!recovery_actions_)
            recovery_actions_ = std::make_shared<int>(0);
        const auto current = [this, lifetime = std::weak_ptr(recovery_actions_), document = std::weak_ptr(document_), epoch = documentEpoch()] {
            return !lifetime.expired() && documentEpoch() == epoch && document.lock() == document_;
        };
        using Kind = lfs::ErrorActionKind;
        std::vector<lfs::ErrorAction> actions{
            {Kind::ChoosePath, LOC(ErrorActions::SAVE_ELSEWHERE), [current](lfs::OperationId) {
                 if (current())
                     lfs::core::events::cmd::ProjectSaveAs{}.emit();
             }},
            {Kind::Retry, LOC(ErrorActions::RETRY), [this, current, intent](lfs::OperationId) {
                 if (current())
                     retryFailedSave(intent);
             }},
            {Kind::Dismiss, LOC("unsaved_work.continue_without_saving"), [this, current](lfs::OperationId) {
                 if (current())
                     autosave_failure_prompts_suppressed_ = true;
             }},
        };
        auto error = lfs::make_error(lfs::ErrorInit{
            .code = cause.code(),
            .domain = lfs::ErrorDomain::IO,
            .user_message = std::move(message),
            .detail = detail,
            .detection = LFS_SOURCE_SITE_CURRENT(),
            .fields = std::move(fields),
            .native = cause.native()});
        lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
            .error = std::move(error).with_context(gui::error_op::kSave, LFS_SOURCE_SITE_CURRENT()),
            .surface = lfs::ErrorSurface::Modal,
            .actions = std::move(actions),
            .operation_id = lfs::OperationId::generate()});
    }

    void ProjectLifecycle::retryFailedSave(const SaveIntent& intent) {
        if (intent.autosave) {
            clearAutosaveFailureBackoff();
            autosave_failure_destination_.reset();
            if (!isBackgroundAutosaveSuppressed() && !viewer_.jobs().anyRunning(JobType::DatasetEmbed) &&
                (!isTrainingWriteWindowOpen() || (viewer_.getTrainerManager() && viewer_.getTrainerManager()->isTrainingActive())))
                attemptAutosave();
            return;
        }
        if (!intent.save_as && !hasSourcePath()) {
            lfs::core::events::cmd::ProjectSaveAs{}.emit();
            return;
        }
        auto saved = intent.save_as ? saveAs(intent.destination, intent.regenerate_preview, intent.replace_approved, intent.fresh_training_start)
                                    : save(intent.regenerate_preview);
        if (!saved)
            publishSaveFailure(saved.error(), intent);
    }

    void ProjectLifecycle::attemptAutosave() {
        if (auto started = startAutosave(); !started) {
            last_project_write_error_ = developerError(started.error());
            const auto destination = document_->source_path()
                                         ? lfs::io::project::autosave_sidecar_path(recovered_master_path_.value_or(*document_->source_path()))
                                         : lfs::io::project::scratch_autosave_path(scratchAutosaveDirectory(), document_->project_uuid());
            publishSaveFailure(started.error(), {.destination = destination, .autosave = true});
        }
    }

    void ProjectLifecycle::clearAutosaveFailureBackoff() {
        autosave_failure_backoff_seconds_ = 0;
        autosave_retry_not_before_ = {};
        autosave_memory_warning_published_ = false;
    }

    void ProjectLifecycle::scheduleAutosaveFailureBackoff() {
        constexpr std::uint64_t kMinBackoffSeconds =
            60;
        constexpr std::uint64_t kMaxBackoffSeconds =
            600;
        if (autosave_failure_backoff_seconds_ ==
            0) {
            autosave_failure_backoff_seconds_ =
                kMinBackoffSeconds;
        } else {
            autosave_failure_backoff_seconds_ =
                std::min(
                    autosave_failure_backoff_seconds_ *
                        2,
                    kMaxBackoffSeconds);
        }
        autosave_retry_not_before_ =
            std::chrono::steady_clock::now() +
            std::chrono::seconds(
                autosave_failure_backoff_seconds_);
    }

    bool ProjectLifecycle::
        isBackgroundAutosaveSuppressed() const {
        // Payload capture can touch CUDA while the first training step is compiling.
        if (application_close_pending_ || pending_collision_open_ || viewer_.trainingPreviewDeferred()) {
            return true;
        }
        if (close_save_state_.load(
                std::memory_order_acquire) !=
            CloseSaveState::Idle) {
            return true;
        }
        if (const auto* window =
                viewer_.getWindowManager();
            window && window->shouldClose()) {
            return true;
        }
        return false;
    }

    bool ProjectLifecycle::
        isTrainingWriteWindowOpen() const {
        const auto* manager =
            viewer_.getTrainerManager();
        if (!manager) {
            return false;
        }
        return manager->isTrainingActive() ||
               manager->isCompletionPending() ||
               manager->getState() ==
                   TrainingState::Stopping;
    }

    void ProjectLifecycle::
        cancelBackgroundAutosaveIfRunning() {
        if (project_write_purpose_ !=
                ProjectWritePurpose::Autosave &&
            project_write_purpose_ !=
                ProjectWritePurpose::
                    TrainingAutosave) {
            return;
        }
        if (project_write_job_) {
            viewer_.jobs().requestCancel(
                *project_write_job_,
                "Cancelling autosave for exit");
        }
        if (project_write_thread_.joinable()) {
            project_write_thread_.request_stop();
        }
    }

    lfs::Result<void>
    ProjectLifecycle::
        waitOutBackgroundAutosaveForExplicitSave() {
        if (!viewer_.jobs().anyRunning(
                JobType::ProjectWrite) &&
            !viewer_.jobs().anyRunning(JobType::DatasetEmbed)) {
            return {};
        }
        if (project_write_purpose_ !=
                ProjectWritePurpose::Autosave &&
            project_write_purpose_ !=
                ProjectWritePurpose::TrainingAutosave &&
            project_write_purpose_ !=
                ProjectWritePurpose::GeometryCapture &&
            project_write_purpose_ != ProjectWritePurpose::DatasetEmbed) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "A project write is already in progress.",
                "Manual save, autosave, and compaction share one exclusive job slot",
                "project.job");
        }
        // Join and settle background writes before capturing a Save / Save As
        // context. Dataset embedding advances the master generation too;
        // waiting only after snapshot capture leaves stale clean proofs.
        const bool geometry_capture =
            project_write_purpose_ ==
            ProjectWritePurpose::GeometryCapture;
        joinPendingWrite();
        if (geometry_capture &&
            !last_project_write_error_.empty()) {
            return fail<void>(
                last_project_write_error_code_.value_or(
                    lfs::ErrorCode::Unavailable),
                "The geometry snapshot could not be captured.",
                last_project_write_error_, "project.capture");
        }
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::
        waitOutTrainerPublishForExplicitSave() {
#if LFS_BUILD_TRAINER
        auto* trainer = viewer_.getTrainer();
        if (!trainer) {
            return {};
        }
        trainer->join_finished_project_writer();
        if (trainer->get_project_snapshot_metrics().writer_in_flight) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The project save is waiting for the training snapshot.",
                "The trainer project writer is still in flight",
                "project.training_snapshot");
        }
        return {};

#else
        return {};
#endif
    }

    bool ProjectLifecycle::queueExplicitSaveIfTrainerWriterInFlight(
        const bool regenerate_preview) {
#if LFS_BUILD_TRAINER
        auto* const trainer = viewer_.getTrainer();
        if (!trainer) {
            return false;
        }
        trainer->join_finished_project_writer();
        if (!trainer->get_project_snapshot_metrics().writer_in_flight) {
            return false;
        }
        if (!pending_explicit_save_regenerate_preview_) {
            pending_explicit_save_regenerate_preview_ = regenerate_preview;
            LOG_INFO("Project save queued until the training snapshot writer finishes");
        } else {
            LOG_DEBUG("Ignoring duplicate project save while a training snapshot save is queued");
        }
        return true;

#else
        return false;
#endif
    }

    bool ProjectLifecycle::queueExplicitSaveIfNonWaitableProjectWriteInFlight(
        const bool regenerate_preview) {
        if (!viewer_.jobs().anyRunning(JobType::ProjectWrite) &&
            !viewer_.jobs().anyRunning(JobType::DatasetEmbed)) {
            return false;
        }
        if (project_write_purpose_ == ProjectWritePurpose::Autosave ||
            project_write_purpose_ ==
                ProjectWritePurpose::TrainingAutosave ||
            project_write_purpose_ ==
                ProjectWritePurpose::GeometryCapture ||
            project_write_purpose_ == ProjectWritePurpose::DatasetEmbed) {
            return false;
        }
        if (!pending_explicit_save_regenerate_preview_) {
            pending_explicit_save_regenerate_preview_ = regenerate_preview;
            LOG_INFO(
                "Project save queued until the in-flight project write finishes");
        } else if (regenerate_preview) {
            pending_explicit_save_regenerate_preview_ = true;
        }
        return true;
    }

    void ProjectLifecycle::processPendingThumbnailWrite() {
        if (pending_preview_png_.empty() ||
            viewer_.jobs().anyRunning(JobType::ProjectWrite) ||
            close_save_state_.load(std::memory_order_acquire) ==
                CloseSaveState::Saving) {
            return;
        }
        if (auto started = startThumbnailWrite(); !started) {
            LOG_ERROR(
                "Queued thumbnail write failed: {}",
                developerError(started.error()));
            publishProjectToast(
                started.error(), gui::error_op::kSave);
            last_project_write_error_ = developerError(started.error());
            last_project_write_error_code_ = started.error().code();
            clearPendingExplicitPreview();
        }
    }

    void ProjectLifecycle::processPendingExplicitSave() {
        if (!pending_explicit_save_regenerate_preview_ ||
            viewer_.jobs().anyRunning(JobType::ProjectWrite)) {
            return;
        }
#if LFS_BUILD_TRAINER
        if (auto* const trainer = viewer_.getTrainer()) {
            trainer->join_finished_project_writer();
            if (trainer->get_project_snapshot_metrics().writer_in_flight) {
                return;
            }
        }
#endif

        const bool regenerate_preview = *pending_explicit_save_regenerate_preview_;
        pending_explicit_save_regenerate_preview_.reset();
        if (auto saved = save(regenerate_preview); !saved) {
            publishSaveFailure(saved.error(), {.regenerate_preview = regenerate_preview});
        }
    }

    lfs::Result<std::vector<std::byte>>
    ProjectLifecycle::explicitSavePreviewPng(
        const bool regenerate_preview) {
        if (!pending_preview_png_.empty()) {
            in_flight_preview_generation_ = pending_preview_generation_;
            return pending_preview_png_;
        }
        in_flight_preview_generation_ = 0;
        if (regenerate_preview && !projectHasPreview(document_.get())) {
            return capturePreviewPng();
        }
        return std::vector<std::byte>{};
    }

    void ProjectLifecycle::clearPendingExplicitPreview() {
        pending_preview_png_.clear();
        pending_preview_path_.clear();
        pending_preview_project_uuid_.clear();
        pending_preview_generation_ = 0;
        in_flight_preview_generation_ = 0;
    }

    lfs::Result<void> ProjectLifecycle::thumbnailWriteAllowed() const {
        if (isTrainingWriteWindowOpen()) {
            return fail<void>(lfs::ErrorCode::FailedPrecondition,
                              "Stop training before updating the project thumbnail.",
                              "Thumbnail writes cannot overlap the training snapshot writer",
                              "project.training_snapshot");
        }
#if LFS_BUILD_TRAINER
        if (auto* trainer = viewer_.getTrainer();
            trainer && trainer->get_project_snapshot_metrics().writer_in_flight) {
            return fail<void>(lfs::ErrorCode::FailedPrecondition,
                              "Wait for the training save before updating the project thumbnail.",
                              "The training snapshot writer still owns the project",
                              "project.training_snapshot");
        }
#endif
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::startThumbnailWrite() {
        if (pending_preview_png_.empty()) {
            return {};
        }
        if (viewer_.jobs().anyRunning(JobType::ProjectWrite) ||
            viewer_.jobs().anyRunning(JobType::DatasetEmbed)) {
            return {};
        }
        if (!document_ ||
            !document_->source_path() ||
            isScratchBoundSession()) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "This project has no path; use Save As.",
                "A thumbnail-only write requires a bound project path",
                "project.path");
        }
        if (auto allowed = thumbnailWriteAllowed(); !allowed) {
            return allowed;
        }
        if (auto adopted = adoptSettledTrainerPublishOntoCurrentMaster(); !adopted) {
            return adopted;
        }
        if (document_->source_path()->lexically_normal() != pending_preview_path_ ||
            document_->project_uuid().to_string() != pending_preview_project_uuid_) {
            return fail<void>(lfs::ErrorCode::FailedPrecondition,
                              "The captured thumbnail no longer belongs to this project.",
                              "The project identity changed while the thumbnail was queued",
                              "project.uuid");
        }
        in_flight_preview_generation_ = pending_preview_generation_;
        ProjectDocumentSaveOptions options;
        options.commit.kind =
            lfs::io::project::CommitKind::Explicit;
        options.regenerate_dataset_preview = false;
        options.preview_png = pending_preview_png_;
        if (recovery_session_ && recovered_master_path_ &&
            document_->source_path()->lexically_normal() ==
                recovered_master_path_->lexically_normal()) {
            options.writer_lock_lease =
                recovery_session_->writer_lock();
        }
        auto started = startDocumentWrite(
            ProjectWritePurpose::Thumbnail, document_,
            *document_->source_path(), options);
        if (!started) {
            in_flight_preview_generation_ = 0;
        }
        return started;
    }

    lfs::Result<void>
    ProjectLifecycle::ensureDocumentMatchesBoundMaster() {
        if (!document_ || !document_->source_path()) {
            return {};
        }
        const auto path = *document_->source_path();
        // The head slots name the current commit; reopening the whole project is
        // only needed when another writer moved the master past the held source.
        if (const auto* source = document_->source_reader()) {
            const auto head = lfs::io::project::ProjectReader::read_head_identity(path);
            if (head && head->project_uuid == document_->project_uuid() &&
                head->commit_uuid == source->commit().commit_uuid) {
                return {};
            }
        }
        auto opened = ProjectDocument::open(
            path,
            {
                .reader = {},
                .geometry = {},
                .defer_geometry_payloads = true,
            });
        if (!opened) {
            if (opened.error().code() == lfs::ErrorCode::NotFound && document_->source_reader()) {
                std::error_code error;
                if (!lfs::core::native_fs::exists(path, error) && !error) {
                    // The document still owns the removed file's payloads.
                    // Keep that reader so an explicit save can recover them.
                    return {};
                }
            }
            return lfs::Status::failure(
                std::move(opened).error());
        }
        if (documentMatchesOpenedHead(
                *document_, *opened)) {
            return {};
        }
        document_ =
            std::make_shared<ProjectDocument>(
                std::move(*opened));
        epoch_.fetch_add(1, std::memory_order_acq_rel);
        last_captured_selection_serial_.reset();
        captured_splat_serials_.clear();
        cached_project_info_.reset();
        cached_bound_checkpoint_iteration_.reset();
        clearStoredTrainingSession();
        hydration_.store(
            Hydration::Complete,
            std::memory_order_release);
        hydration_error_.clear();
        LOG_INFO(
            "Rebased project document onto current master head {} generation {}",
            lfs::core::path_to_utf8(path),
            document_->generation());
        bindTrainerSnapshotTarget();
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::rebaseOntoCurrentMasterHead() {
        if (auto waited =
                waitOutTrainerPublishForExplicitSave();
            !waited) {
            return waited;
        }
        if (auto adopted =
                adoptCompletedTrainingSnapshot(TrainingSnapshotAdoption::BeforeExplicitSave);
            !adopted) {
            if (canFlushFinishedTrainerSnapshot()) {
                LOG_WARN(
                    "Discarding unadoptable training snapshot; a finished trainer can still flush: {}",
                    developerError(adopted.error()));
            } else {
                return lfs::Status::failure(
                    std::move(adopted).error());
            }
        }
        return ensureDocumentMatchesBoundMaster();
    }

    void ProjectLifecycle::cleanupRecoverySession() {
        if (recovery_session_) {
            const bool document_still_sources_temporary =
                recovery_session_path_ && document_ &&
                document_->source_path() &&
                document_->source_path()
                        ->lexically_normal() ==
                    recovery_session_path_
                        ->lexically_normal();
            LFS_DEBUG_ASSERT_MSG(
                !document_still_sources_temporary,
                "Recovery cleanup requires document replacement or durable rebinding first");
            if (document_still_sources_temporary) {
                LOG_ERROR(
                    "Refusing to release recovered-session staging file {} while the live project document still sources it",
                    lfs::core::path_to_utf8(
                        *recovery_session_path_));
                return;
            }
            recovery_session_->detach_document();
            if (auto released =
                    recovery_session_->release();
                !released) {
                LOG_WARN(
                    "Could not release recovered-session staging file: {}",
                    developerError(
                        released.error()));
            }
            recovery_session_.reset();
        } else if (recovery_session_path_) {
            std::error_code error;
            lfs::core::native_fs::remove(
                *recovery_session_path_, error);
            if (error) {
                LOG_WARN(
                    "Could not remove recovered-session staging file {}: {}",
                    lfs::core::path_to_utf8(
                        *recovery_session_path_),
                    error.message());
            }
        }
        recovery_session_path_.reset();
        recovered_master_path_.reset();
    }

    lfs::Result<void>
    ProjectLifecycle::startDocumentWrite(
        const ProjectWritePurpose purpose,
        std::shared_ptr<ProjectDocument> document,
        std::filesystem::path destination,
        ProjectDocumentSaveOptions options,
        std::optional<
            lfs::io::project::
                ProjectDocumentAutosaveOptions>
            autosave) {
        if (hydration_.load(std::memory_order_acquire) ==
            Hydration::Failed) {
            return lfs::Status::failure(
                failedHydrationWriteError(hydration_error_));
        }
        const auto start_write_started =
            std::chrono::steady_clock::now();
        auto license = document->project().license();
        if (!license) {
            return lfs::Status::failure(std::move(license).error());
        }
        if (!cached_project_info_) {
            cached_project_info_ =
                ProjectInfo{
                    .path =
                        recovered_master_path_
                            ? recovered_master_path_
                            : document
                                  ->source_path(),
                    .project_uuid =
                        document
                            ->project_uuid()
                            .to_string(),
                    .license_identifier =
                        license->has_value()
                            ? (*license)->identifier
                            : std::string{},
                    .generation =
                        document->generation(),
                    .dirty =
                        hasHardDirtyChapters(
                            *document),
                    .session_dirty =
                        hasSessionSoftDirtyChapters(
                            *document),
                    .dirty_chapters =
                        document
                            ->dirty_chapters(),
                    .hydration_state =
                        pending_collision_open_ ? "preparing" : hydrationName(hydration_.load(std::memory_order_acquire)),
                    .payloads = {},
                    .contains_embedded_secrets =
                        containsEmbeddedSecrets(),
                    .reopen_last_project = [&] {
                        const std::lock_guard lock(
                            settings_mutex_);
                        return settings_.reopen_last_project; }(),
                    .auto_save_on_close = [&] {
                        const std::lock_guard lock(
                            settings_mutex_);
                        return settings_.auto_save_on_close; }(),
                    .embed_dataset_by_default = [&] {
                        const std::lock_guard lock(
                            settings_mutex_);
                        return settings_.embed_dataset_by_default; }(),
                    .dataset_external_available = false,
                    .embedded_dataset_complete = false,
                    .embedded_dataset_entries = 0,
                    .autosave_interval_seconds =
                        settings_
                            .autosave_interval_seconds,
                    .autosave_dirty_epoch_threshold =
                        settings_
                            .autosave_dirty_epoch_threshold,
                    .project_write_running =
                        true,
                    .project_write_stage =
                        autosave
                            ? "Preparing autosave"
                            : "Preparing project save",
                    .project_write_progress =
                        0.0F,
                    .project_write_error =
                        {},
                    .project_write_error_code =
                        std::nullopt,
                    .autosave_sequence =
                        autosave_sequence_,
                    .recovery_session =
                        recovered_master_path_
                            .has_value(),
                    .compaction_suggested =
                        compaction_suggested_,
                    .physical_bytes =
                        storage_stats_
                            .physical_bytes,
                    .estimated_live_bytes =
                        storage_stats_
                            .estimated_live_bytes,
                    .dead_bytes =
                        storage_stats_.dead_bytes,
                    .dead_ratio =
                        storage_stats_.dead_ratio,
                    .hydration_error =
                        hydration_error_,
                    .recent_projects =
                        {},
                };
        }
        auto& jobs = viewer_.jobs();
        if (jobs.anyRunning(JobType::DatasetEmbed)) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "A dataset embed is already running.",
                "Project saves wait for dataset embedding to finish",
                "project.job");
        }
        auto handle = jobs.init(
            JobType::ProjectWrite,
            purpose == ProjectWritePurpose::Thumbnail
                ? "Preparing project thumbnail"
            : autosave ? "Preparing autosave"
                       : "Preparing project save");
        if (!handle) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Another project write is already running.",
                "Project save, autosave, and compaction share one exclusive job slot",
                "project.job");
        }
        if (project_write_thread_.joinable()) {
            project_write_thread_.join();
        }
        project_write_job_ = *handle;
        project_write_purpose_ = purpose;
        project_write_intent_ = {};
        project_write_shader_token_ = captured_shader_token_;
        project_write_destination_ =
            destination;
        project_write_scene_serial_ =
            scene_mutation_serial_.load(
                std::memory_order_acquire);
        project_write_parameter_serial_ =
            viewer_.getParameterManager()
                ? viewer_.getParameterManager()
                      ->dirtySerial()
                : 0;
        last_project_write_error_.clear();
        last_project_write_error_code_.reset();
        last_project_write_typed_error_.reset();
        std::vector<std::byte> owned_preview(
            options.preview_png.begin(),
            options.preview_png.end());
        try {
            project_write_thread_ =
                std::jthread(
                    [this, handle = *handle,
                     write_purpose = purpose,
                     document =
                         std::move(document),
                     destination =
                         std::move(destination),
                     options =
                         std::move(options),
                     owned_preview =
                         std::move(
                             owned_preview),
                     autosave =
                         std::move(autosave)](
                        const std::stop_token stop) mutable {
                        auto& registry =
                            viewer_.jobs();
                        options.preview_png =
                            owned_preview;
                        registry.work(handle);
                        registry.report(
                            handle, 0.05F,
                            write_purpose ==
                                    ProjectWritePurpose::
                                        Thumbnail
                                ? "Writing project thumbnail"
                            : autosave
                                ? "Writing autosave sidecar"
                                : "Writing project");
                        const std::lock_guard
                            document_lock(
                                document_access_mutex_);
                        lfs::Result<
                            lfs::io::project::
                                ProjectDocumentSaveReport>
                            saved =
                                write_purpose ==
                                        ProjectWritePurpose::
                                            Thumbnail
                                    ? document->save_preview(
                                          owned_preview, options)
                                : autosave
                                    ? document
                                          ->save_autosave(
                                              destination,
                                              *autosave)
                                    : (document
                                                   ->source_path() &&
                                               document
                                                       ->source_path()
                                                       ->lexically_normal() ==
                                                   destination
                                                       .lexically_normal()
                                           ? document
                                                 ->save(
                                                     destination,
                                                     options)
                                           : document
                                                 ->save_as(
                                                     destination,
                                                     options));
                        std::string error;
                        std::optional<lfs::ErrorCode> error_code;
                        std::optional<lfs::Error> typed_error;
                        if (!saved) {
                            error_code = saved.error().code();
                            typed_error = saved.error();
                            error =
                                developerError(
                                    saved.error());
                        } else {
                            registry.report(
                                handle, 0.95F,
                                "Verifying published project");
                        }
                        registry.finishWork(
                            handle,
                            stop.stop_requested(),
                            std::move(error),
                            error_code,
                            std::move(typed_error),
                            saved.has_value());
                        queueProjectWriteSettlement(
                            handle);
                    });
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): thread construction failure is returned as a typed job error.
            jobs.failed(
                *handle, error.what());
            jobs.free(*handle);
            project_write_job_.reset();
            project_write_purpose_ =
                ProjectWritePurpose::None;
            return fail<void>(
                lfs::ErrorCode::Unavailable,
                "The project writer could not start.",
                error.what(), "project.job");
        }
        const auto start_write_finished =
            std::chrono::steady_clock::now();
        LOG_DEBUG(
            "Project GUI save stages: purpose={} worker_start={:.3f} ms destination={}",
            static_cast<int>(purpose),
            std::chrono::duration<double, std::milli>(
                start_write_finished - start_write_started)
                .count(),
            lfs::core::path_to_utf8(project_write_destination_));
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::startAsyncSplatCaptures(
        std::vector<PendingSplatCapture> captures,
        const std::uint64_t scene_serial) {
        auto& jobs = viewer_.jobs();
        auto handle = jobs.init(
            JobType::ProjectWrite, "Preparing geometry snapshot");
        if (!handle) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Another project write is already running.",
                "Geometry snapshot capture shares the project-write job slot",
                "project.job");
        }
        if (project_write_thread_.joinable()) {
            project_write_thread_.join();
        }
        project_write_job_ = *handle;
        project_write_purpose_ = ProjectWritePurpose::GeometryCapture;
        project_write_scene_serial_ = scene_serial;
        project_write_parameter_serial_ =
            viewer_.getParameterManager()
                ? viewer_.getParameterManager()->dirtySerial()
                : 0;
        project_write_destination_.clear();
        last_project_write_error_.clear();
        last_project_write_error_code_.reset();
        last_project_write_typed_error_.reset();
        {
            const std::lock_guard lock(pending_splat_capture_mutex_);
            completed_splat_captures_.clear();
        }
        try {
            project_write_thread_ = std::jthread(
                [this, handle = *handle,
                 captures = std::move(captures)](
                    const std::stop_token stop) mutable {
                    auto& registry = viewer_.jobs();
                    registry.work(handle);
                    std::vector<CompletedSplatCapture> completed;
                    completed.reserve(captures.size());
                    std::string error;
                    std::optional<lfs::ErrorCode> error_code;
                    std::optional<lfs::Error> typed_error;
                    for (std::size_t i = 0; i < captures.size(); ++i) {
                        if (stop.stop_requested() ||
                            registry.cancelRequested(handle)) {
                            break;
                        }
                        registry.report(
                            handle,
                            0.05F + 0.90F *
                                        static_cast<float>(i) /
                                        static_cast<float>(captures.size()),
                            "Downloading geometry snapshot");
                        auto payload = captures[i].capture->complete();
                        if (!payload) {
                            error_code = payload.error().code();
                            typed_error = payload.error();
                            error = developerError(payload.error());
                            break;
                        }
                        completed.push_back({
                            .uuid = captures[i].uuid,
                            .payload_serial = captures[i].payload_serial,
                            .payload = std::move(*payload),
                        });
                    }
                    {
                        const std::lock_guard lock(
                            pending_splat_capture_mutex_);
                        completed_splat_captures_ = std::move(completed);
                    }
                    registry.finishWork(
                        handle,
                        stop.stop_requested() ||
                            registry.cancelRequested(handle),
                        std::move(error), error_code,
                        std::move(typed_error));
                    queueProjectWriteSettlement(handle);
                });
        } catch (const std::exception& error) {
            jobs.failed(*handle, error.what());
            jobs.free(*handle);
            project_write_job_.reset();
            project_write_purpose_ = ProjectWritePurpose::None;
            return fail<void>(
                lfs::ErrorCode::Unavailable,
                "The geometry snapshot worker could not start.",
                error.what(), "project.job");
        }
        return {};
    }

    lfs::Result<void> ProjectLifecycle::startDatasetEmbed() {
        if (!document_ || !hasSourcePath()) {
            return reportDatasetEmbedStartFailure(fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The active project is not bound to a .licht file.",
                "Dataset embedding requires a titled project",
                "project.dataset_embed"));
        }
        if (auto supported = document_->validate_dataset_embedding(isTemporalTraining(viewer_)); !supported)
            return reportDatasetEmbedStartFailure(std::move(supported));
        if (isTrainingWriteWindowOpen()) {
            return reportDatasetEmbedStartFailure(fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Stop training before embedding the dataset.",
                "The training write window is closed",
                "project.dataset_embed"));
        }
        if (viewer_.jobs().anyRunning(JobType::ProjectWrite) ||
            viewer_.jobs().anyRunning(JobType::DatasetEmbed)) {
            return reportDatasetEmbedStartFailure(fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Another project write is already running.",
                "Dataset embedding requires an exclusive project write slot",
                "project.dataset_embed"));
        }
        auto document = document_;
        auto dataset_reference = document->project().dataset_reference();
        if (!dataset_reference) {
            return reportDatasetEmbedStartFailure(
                lfs::Result<void>::failure(
                    std::move(dataset_reference).error()));
        }
        const auto* const parameter_manager = viewer_.getParameterManager();
        const bool needs_project_save =
            !*dataset_reference ||
            scene_dirty_.load(std::memory_order_acquire) ||
            payload_dirty_.load(std::memory_order_acquire) ||
            hasHardDirtyChapters(*document) ||
            (parameter_manager && parameter_manager->isDirty());
        if (needs_project_save) {
            // save() performs the existing synchronization step before starting
            // the writer; joinPendingWrite() makes the reference durable before
            // the DatasetEmbed worker resolves it.
            if (auto saved = save(false); !saved) {
                return reportDatasetEmbedStartFailure(std::move(saved));
            }
            joinPendingWrite();
            if (!last_project_write_error_.empty()) {
                return reportDatasetEmbedStartFailure(fail<void>(
                    last_project_write_error_code_.value_or(
                        lfs::ErrorCode::Unavailable),
                    "The project could not be synchronized before embedding.",
                    last_project_write_error_, "project.dataset_embed"));
            }
            document = document_;
        }
        const auto root = resolveExternalDatasetRoot(*document);
        std::string configured_images;
        std::filesystem::path explicit_dataset_path = loadedDatasetPath();
        if (const auto snapshot = document->parameters().snapshot(); snapshot) {
            configured_images = snapshot->dataset.images;
            if (explicit_dataset_path.empty()) {
                explicit_dataset_path = snapshot->dataset.data_path;
            }
        }
        if (!root || root->empty() || !lfs::core::native_fs::is_directory(*root)) {
            return reportDatasetEmbedStartFailure(fail<void>(
                lfs::ErrorCode::NotFound,
                "The external dataset could not be found.",
                root ? root->string() : "dataset reference did not resolve",
                "project.dataset_embed"));
        }
        auto handle = viewer_.jobs().init(
            JobType::DatasetEmbed,
            LOC("status.dataset_embed_prepare"));
        if (!handle) {
            return reportDatasetEmbedStartFailure(fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Another dataset embed is already running.",
                "The dataset embed job slot is occupied",
                "project.dataset_embed"));
        }
        if (project_write_thread_.joinable()) {
            project_write_thread_.join();
        }
        project_write_job_ = *handle;
        project_write_purpose_ = ProjectWritePurpose::DatasetEmbed;
        project_write_destination_ = *document->source_path();
        const auto destination = project_write_destination_;
        last_project_write_error_.clear();
        last_project_write_error_code_.reset();
        last_project_write_typed_error_.reset();
        try {
            project_write_thread_ = std::jthread(
                [this, document = std::move(document), root = *root,
                 configured_images = std::move(configured_images),
                 explicit_dataset_path = std::move(explicit_dataset_path),
                 destination, handle = *handle](const std::stop_token stop) mutable {
                    auto& jobs = viewer_.jobs();
                    jobs.work(handle);
                    jobs.report(handle, 0.01F,
                                LOC("status.dataset_embed_scanning"));
                    const auto fail_worker = [&](const lfs::Error& error) {
                        const auto detail = developerError(error);
                        LOG_ERROR("Dataset embed failed: {}", detail);
                        jobs.finishWork(
                            handle, false, detail, error.code(), error);
                        queueProjectWriteSettlement(handle);
                    };
                    std::string images_folder;
                    const auto discovered =
                        discoverDatasetFiles(root, configured_images, images_folder,
                                             explicit_dataset_path);
                    EmbeddedDatasetManifest final_manifest{
                        .schema_version = 1,
                        .images_folder = std::move(images_folder),
                        .complete = true,
                        .entries = {},
                    };
                    std::vector<DatasetEmbedSource> pending;
                    std::uint64_t total_bytes = 0;
                    for (const auto& [path, kind] : discovered) {
                        if (stop.stop_requested() || jobs.cancelRequested(handle)) {
                            jobs.finishWork(handle, true);
                            queueProjectWriteSettlement(handle);
                            return;
                        }
                        std::error_code error;
                        const auto size = lfs::core::native_fs::file_size(path, error);
                        if (error) {
                            fail_worker(lifecycleError(
                                lfs::ErrorCode::DataLoss,
                                "A dataset file could not be inspected.",
                                std::format("{}: {}", lfs::core::path_to_utf8(path), error.message()),
                                "project.dataset_embed"));
                            return;
                        }
                        auto hash = lfs::io::project::hash_dataset_file(path);
                        if (!hash) {
                            fail_worker(hash.error());
                            return;
                        }
                        auto previous = document->parameters().embedded_dataset();
                        if (!previous) {
                            fail_worker(previous.error());
                            return;
                        }
                        const auto rel = lfs::core::path_to_generic_utf8(path.lexically_relative(root));
                        const EmbeddedDatasetEntry* old = nullptr;
                        if (previous->has_value()) {
                            const auto old_it = std::ranges::find_if(
                                (*previous)->entries,
                                [&](const auto& entry) {
                                    return entry.rel_path == rel && entry.kind == kind;
                                });
                            if (old_it != (*previous)->entries.end()) {
                                old = &*old_it;
                            }
                        }
                        EmbeddedDatasetEntry entry;
                        if (old && old->bytes == size && old->xxh3_128 == *hash &&
                            document->find_dataset_source(old->chunk_uuid)) {
                            entry = *old;
                        } else {
                            entry = EmbeddedDatasetEntry{
                                .rel_path = rel,
                                .kind = kind,
                                .chunk_uuid = lfs::core::generate_uuid_v4(),
                                .bytes = size,
                                .xxh3_128 = *hash,
                            };
                            pending.push_back({.entry = entry, .source_path = path});
                        }
                        final_manifest.entries.push_back(entry);
                        total_bytes += size;
                    }
                    LOG_INFO(
                        "Dataset embed started: {} files, {} bytes, destination {}",
                        discovered.size(), total_bytes,
                        lfs::core::path_to_utf8(destination));
                    EmbeddedDatasetManifest committed_manifest{
                        .schema_version = final_manifest.schema_version,
                        .images_folder = final_manifest.images_folder,
                        .complete = false,
                        .entries = {},
                    };
                    if (auto previous = document->parameters().embedded_dataset();
                        previous && *previous) {
                        for (const auto& entry : (*previous)->entries) {
                            if (document->find_dataset_source(entry.chunk_uuid) &&
                                std::ranges::any_of(final_manifest.entries,
                                                    [&](const auto& current) {
                                                        return current.chunk_uuid == entry.chunk_uuid;
                                                    })) {
                                committed_manifest.entries.push_back(entry);
                            }
                        }
                    }
                    constexpr std::uint64_t default_batch_limit = 512ull * 1024 * 1024;
                    const auto batch_limit =
                        lfs::core::environment::unsigned_integer<std::uint64_t>(
                            "LFS_DATASET_EMBED_BATCH_BYTES")
                            .value_or(default_batch_limit);
                    const auto batch_pause_ms =
                        lfs::core::environment::unsigned_integer<std::uint64_t>(
                            "LFS_DATASET_EMBED_BATCH_PAUSE_MS");
                    std::uint64_t done_bytes = 0;
                    std::size_t pending_index = 0;
                    while (pending_index < pending.size()) {
                        std::vector<DatasetEmbedSource> batch;
                        std::uint64_t batch_bytes = 0;
                        while (pending_index < pending.size()) {
                            const auto bytes = pending[pending_index].entry.bytes;
                            if (!batch.empty() && batch_bytes + bytes > batch_limit) {
                                break;
                            }
                            batch_bytes += bytes;
                            batch.push_back(pending[pending_index++]);
                        }
                        for (const auto& item : batch) {
                            committed_manifest.entries.push_back(item.entry);
                        }
                        committed_manifest.images_folder = final_manifest.images_folder;
                        committed_manifest.complete = pending_index == pending.size();
                        {
                            const std::lock_guard lock(document_access_mutex_);
                            auto saved = document->embed_dataset_batch(
                                committed_manifest, batch,
                                ProjectDocumentSaveOptions{});
                            if (!saved) {
                                fail_worker(saved.error());
                                return;
                            }
                        }
                        LOG_INFO(
                            "Dataset embed batch committed: {} files, {} bytes, destination {}",
                            pending_index, batch_bytes,
                            lfs::core::path_to_utf8(destination));
                        done_bytes += batch_bytes;
                        jobs.report(handle,
                                    total_bytes == 0
                                        ? 1.0F
                                        : static_cast<float>(done_bytes) /
                                              static_cast<float>(total_bytes),
                                    std::format(
                                        "{} ({}/{} files)",
                                        LOC("status.dataset_embed_batch"),
                                        pending_index, pending.size()));
                        if (batch_pause_ms && *batch_pause_ms > 0) {
                            std::this_thread::sleep_for(
                                std::chrono::milliseconds(*batch_pause_ms));
                        }
                        if (stop.stop_requested() || jobs.cancelRequested(handle)) {
                            LOG_INFO(
                                "Dataset embed canceled between batches: {} of {} files committed",
                                pending_index, pending.size());
                            jobs.finishWork(handle, true);
                            queueProjectWriteSettlement(handle);
                            return;
                        }
                    }
                    const bool needs_final_commit =
                        pending.empty() &&
                        (!committed_manifest.complete ||
                         committed_manifest.entries != final_manifest.entries ||
                         committed_manifest.images_folder != final_manifest.images_folder);
                    if (needs_final_commit) {
                        committed_manifest = final_manifest;
                        const std::lock_guard lock(document_access_mutex_);
                        auto saved = document->embed_dataset_batch(
                            committed_manifest, {}, ProjectDocumentSaveOptions{});
                        if (!saved) {
                            fail_worker(saved.error());
                            return;
                        }
                    }
                    LOG_INFO(
                        "Dataset embed completed: {} files, {} bytes, destination {}",
                        final_manifest.entries.size(), total_bytes,
                        lfs::core::path_to_utf8(destination));
                    jobs.report(handle, 1.0F,
                                LOC("status.dataset_embed_complete"));
                    jobs.finishWork(handle, false);
                    queueProjectWriteSettlement(handle);
                });
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): worker startup failure is returned as a typed lifecycle error.
            viewer_.jobs().failed(*handle, error.what());
            viewer_.jobs().free(*handle);
            project_write_job_.reset();
            project_write_purpose_ = ProjectWritePurpose::None;
            return reportDatasetEmbedStartFailure(fail<void>(lfs::ErrorCode::Unavailable,
                                                             "The dataset embed worker could not start.",
                                                             error.what(), "project.dataset_embed"));
        }
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::startTrainingWrite(
        const ProjectWritePurpose purpose,
        const std::uint64_t request_id,
        std::filesystem::path master_path,
        const std::uint64_t dirty_epoch,
        const std::uint64_t scene_serial) {
#if LFS_BUILD_TRAINER
        auto trainer = viewer_.getTrainerManager() ? viewer_.getTrainerManager()->retainTrainerForProjectWrite() : nullptr;
        if (!trainer || request_id == 0) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The training snapshot request could not start.",
                "Trainer and nonzero request identity are required",
                "project.training_snapshot");
        }
        auto handle = viewer_.jobs().init(
            JobType::ProjectWrite,
            purpose ==
                    ProjectWritePurpose::
                        TrainingAutosave
                ? "Waiting for training autosave safe point"
                : "Waiting for training save safe point");
        if (!handle) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Another project write is already running.",
                "Training snapshots share project-write exclusivity",
                "project.job");
        }
        if (project_write_thread_.joinable()) {
            project_write_thread_.join();
        }
        training_write_owner_ = trainer;
        project_write_job_ = *handle;
        project_write_purpose_ = purpose;
        project_write_intent_ = {};
        project_write_shader_token_ = captured_shader_token_;
        project_write_destination_ =
            std::move(master_path);
        project_write_dirty_epoch_ =
            dirty_epoch;
        project_write_scene_serial_ =
            scene_serial;
        project_write_parameter_serial_ =
            viewer_.getParameterManager()
                ? viewer_.getParameterManager()
                      ->dirtySerial()
                : 0;
        last_project_write_error_.clear();
        last_project_write_error_code_.reset();
        last_project_write_typed_error_.reset();
        try {
            project_write_thread_ =
                std::jthread(
                    [this, trainer,
                     handle = *handle,
                     request_id](
                        const std::stop_token stop) {
                        auto& jobs =
                            viewer_.jobs();
                        jobs.work(handle);
                        std::string error;
                        std::optional<lfs::ErrorCode> error_code;
                        std::optional<lfs::Error> typed_error;
                        bool canceled = false;
                        while (true) {
                            if (stop.stop_requested() ||
                                jobs.cancelRequested(
                                    handle)) {
                                canceled = true;
                                auto cancellation =
                                    lifecycleError(
                                        lfs::ErrorCode::
                                            Cancelled,
                                        "The training snapshot wait was canceled.",
                                        std::format(
                                            "Lifecycle cancellation terminalized trainer request {} before settlement",
                                            request_id),
                                        "project.training_snapshot");
                                trainer
                                    ->cancel_project_snapshot_request(
                                        request_id,
                                        cancellation);
                                error_code = cancellation.code();
                                error = developerError(
                                    cancellation);
                                typed_error = std::move(cancellation);
                                break;
                            }
                            const auto metrics =
                                trainer
                                    ->get_project_snapshot_metrics();
                            if (metrics
                                    .last_failed_request_id >=
                                request_id) {
                                // A newer request can finish before this monitor wakes. Its
                                // diagnostics must never become this request's recovery prompt.
                                if (metrics.last_failed_request_id != request_id || metrics.last_writer_error.empty()) {
                                    canceled = true;
                                    break;
                                }
                                typed_error = metrics.last_writer_typed_error;
                                if (typed_error) {
                                    error_code = typed_error->code();
                                }
                                error = metrics.last_writer_error;
                                break;
                            }
                            if (metrics
                                    .last_completed_request_id >=
                                request_id) {
                                break;
                            }
                            jobs.report(
                                handle,
                                metrics
                                        .writer_in_flight
                                    ? 0.7F
                                    : 0.25F,
                                metrics
                                        .writer_in_flight
                                    ? "Writing captured training snapshot"
                                    : "Waiting for training safe point");
                            std::this_thread::
                                sleep_for(
                                    std::chrono::
                                        milliseconds(
                                            5));
                        }
                        jobs.finishWork(
                            handle,
                            canceled,
                            std::move(error),
                            error_code,
                            std::move(typed_error));
                        queueProjectWriteSettlement(
                            handle);
                    });
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): thread construction failure is returned as a typed job error.
            viewer_.jobs().failed(
                *handle, error.what());
            viewer_.jobs().free(*handle);
            training_write_owner_.reset();
            project_write_job_.reset();
            project_write_purpose_ =
                ProjectWritePurpose::None;
            return fail<void>(
                lfs::ErrorCode::Unavailable,
                "The training snapshot monitor could not start.",
                error.what(),
                "project.training_snapshot");
        }
        return {};

#else
        return fail<void>(lfs::ErrorCode::Unavailable,
                          "Training is not included in this build.",
                          "This operation requires LFS_BUILD_TRAINER=ON",
                          "project.training_snapshot");
#endif
    }

    void ProjectLifecycle::bindTrainerSnapshotTarget(
        std::optional<std::filesystem::path> destination,
        const bool allow_existing_destination_replacement) {
#if LFS_BUILD_TRAINER
        auto* trainer = viewer_.getTrainer();
        if (!trainer) {
            return;
        }
        std::optional<std::filesystem::path> path =
            std::move(destination);
        if (!path && document_ && document_->source_path()) {
            path = recovered_master_path_.value_or(
                *document_->source_path());
        }
        trainer->set_live_project_snapshot(
            std::move(path),
            [this, allow_existing_destination_replacement]()
                -> std::optional<
                    lfs::training::
                        ProjectSnapshotDocumentContext> {
                const std::lock_guard document_lock(
                    document_access_mutex_);
                if (!document_) {
                    return std::nullopt;
                }
                const auto dest =
                    recovered_master_path_.value_or(
                        document_->source_path().value_or(
                            std::filesystem::path{}));
                auto context =
                    captureTrainingDocumentContext(
                        viewer_, *document_,
                        recovered_master_path_
                            ? lfs::io::project::
                                  CommitKind::Recovered
                            : lfs::io::project::
                                  CommitKind::Explicit,
                        payload_dirty_.load(
                            std::memory_order_acquire),
                        snapshotWriterLease(dest));
                if (!context) {
                    LOG_WARN(
                        "Live training snapshot context failed: {}",
                        developerError(
                            context.error()));
                    return std::nullopt;
                }
                captured_shader_token_ = context->shader_token;
                context->allow_existing_destination_replacement =
                    allow_existing_destination_replacement;
                return std::move(*context);
            });

#endif
    }

    lfs::Result<void>
    ProjectLifecycle::prepareTrainingStartProject() {
        return prepareTrainingStartProject(true);
    }

    lfs::Result<void>
    ProjectLifecycle::prepareTrainingStartProject(const bool wait_for_write) {
#if LFS_BUILD_TRAINER
        if (training_admission_.test())
            return fail<void>(lfs::ErrorCode::FailedPrecondition, "Training session is busy.",
                              "Reset or restore owns training admission", "project.training");
        if (pending_collision_open_) {
            return fail<void>(lfs::ErrorCode::FailedPrecondition,
                              "Wait for project opening before starting training.",
                              "Collision payload preparation owns the project switch", "project.open");
        }
        if (!pending_preview_png_.empty() ||
            project_write_purpose_ == ProjectWritePurpose::Thumbnail) {
            return fail<void>(lfs::ErrorCode::FailedPrecondition,
                              "Wait for the thumbnail update before starting training.",
                              "A thumbnail write owns the project publication slot",
                              "project.job");
        }
        auto* trainer = viewer_.getTrainer();
        if (!trainer) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Training cannot start without a trainer.",
                "A trainer must be installed before a project can be prepared",
                "project.training");
        }

        const auto dataset = trainer->getParams().dataset;
        if (dataset.output_path_explicit &&
            !dataset.output_path.empty()) {
            std::error_code create_error;
            lfs::core::native_fs::create_directories(
                dataset.output_path, create_error);
            if (create_error) {
                return fail<void>(
                    lfs::ErrorCode::PermissionDenied,
                    "The training output folder could not be created.",
                    create_error.message(),
                    "project.training");
            }
            const auto destination = dataset.project_file();
            std::error_code abs_error;
            const auto absolute_destination =
                std::filesystem::absolute(
                    destination, abs_error);
            const bool already_bound_there =
                !abs_error && hasSourcePath() &&
                document_ && document_->source_path() &&
                document_->source_path()
                        ->lexically_normal() ==
                    absolute_destination.lexically_normal();
            if (!already_bound_there) {
                if (auto saved = saveAs(
                        destination, false, true);
                    !saved) {
                    return saved;
                }
                if (!wait_for_write) {
                    return {};
                }
                if (project_write_thread_.joinable()) {
                    project_write_thread_.join();
                    settleProjectWrite();
                }
                if (!hasSourcePath()) {
                    return fail<void>(
                        lfs::ErrorCode::Unavailable,
                        "The training project could not be created.",
                        last_project_write_error_.empty()
                            ? "CLI output path first bind did not set a source path"
                            : last_project_write_error_,
                        "project.training");
                }
            }
        } else if (!hasSourcePath()) {
            const auto location = loadProjectLocationPreference();
            std::error_code create_error;
            lfs::core::native_fs::create_directories(
                location, create_error);
            if (create_error) {
                return fail<void>(
                    lfs::ErrorCode::PermissionDenied,
                    "The Project location could not be created.",
                    create_error.message(),
                    "project.project_location");
            }
            const auto dataset_name = trainer->getParams().temporal_training
                                          ? dataset.data_path.parent_path().filename()
                                          : dataset.data_path.filename();
            const auto stem = sanitizedProjectFileStem(lfs::core::path_to_utf8(dataset_name));
            lfs::Error last_error = lifecycleError(
                lfs::ErrorCode::Unavailable,
                "The training project could not be created.",
                "no available project location candidate",
                "project.project_location");
            bool bound = false;
            for (int attempt = 0; attempt <= 1000; ++attempt) {
                const auto suffix =
                    attempt == 0
                        ? std::string{}
                        : std::format("-{}", attempt + 1);
                const auto candidate =
                    location / (stem + suffix + ".licht");
                auto lock_path = candidate;
                lock_path += ".lock";
                std::error_code exists_error;
                const bool exists =
                    lfs::core::native_fs::exists(candidate, exists_error) ||
                    lfs::core::native_fs::exists(lock_path, exists_error);
                if (exists_error) {
                    return fail<void>(
                        lfs::ErrorCode::PermissionDenied,
                        "The Project location could not be inspected.",
                        exists_error.message(),
                        "project.project_location");
                }
                if (exists) {
                    continue;
                }
                auto bound_result =
                    bindUntitledSessionToMaster(candidate, false, wait_for_write);
                if (bound_result) {
                    if (!wait_for_write) {
                        return {};
                    }
                    bound = true;
                    break;
                }
                last_error = bound_result.error();
                if (last_error.code() !=
                    lfs::ErrorCode::AlreadyExists) {
                    return bound_result;
                }
                if (attempt == 1000) {
                    return lfs::Status::failure(
                        std::move(last_error));
                }
            }
            if (!bound) {
                return lfs::Status::failure(
                    std::move(last_error));
            }
        }

        bindTrainerSnapshotTarget();
        trainer->set_trainer_project_save_policy({
            .on_completion = true,
            .on_stop_or_error = false,
            .at_step_boundaries = true,
        });
        return {};

#else
        return fail<void>(lfs::ErrorCode::Unavailable,
                          "Training is not included in this build.",
                          "This operation requires LFS_BUILD_TRAINER=ON",
                          "project.training_snapshot");
#endif
    }

    lfs::Result<void>
    ProjectLifecycle::prepareTrainingStartProjectAsync(std::function<lfs::Result<void>()> on_ready) {
#if LFS_BUILD_TRAINER
        if (training_admission_.test())
            return fail<void>(lfs::ErrorCode::FailedPrecondition, "Training session is busy.",
                              "Reset or restore owns training admission", "project.training");
        if (pending_collision_open_) {
            return fail<void>(lfs::ErrorCode::FailedPrecondition,
                              "Wait for project opening before starting training.",
                              "Collision payload preparation owns the project switch", "project.open");
        }
        if (pending_training_start_) {
            return {};
        }
        if (application_close_pending_) {
            return fail<void>(lfs::ErrorCode::Cancelled,
                              "Training cannot start while the application is closing.",
                              "Project training preparation rejected during close", "project.training");
        }
        // Never enter the synchronous save preflight while a background write
        // is running. Maintenance settles it before capturing the next save.
        const bool busy = viewer_.jobs().anyRunning(JobType::ProjectWrite) ||
                          viewer_.jobs().anyRunning(JobType::DatasetEmbed);
        if (busy && project_write_purpose_ != ProjectWritePurpose::Autosave &&
            project_write_purpose_ != ProjectWritePurpose::TrainingAutosave &&
            project_write_purpose_ != ProjectWritePurpose::GeometryCapture &&
            project_write_purpose_ != ProjectWritePurpose::DatasetEmbed) {
            return fail<void>(lfs::ErrorCode::FailedPrecondition,
                              "A project write is already in progress.",
                              "Training preparation cannot replace a manual project write", "project.job");
        }
        auto* const manager = viewer_.getTrainerManager();
        manager->beginTrainingStartPreparation();
        if (!busy) {
            if (auto prepared = prepareTrainingStartProject(false); !prepared) {
                manager->finishTrainingStartPreparation(prepared.error());
                return prepared;
            }
            if (!project_write_job_) {
                auto result = on_ready();
                manager->finishTrainingStartPreparation(
                    result ? std::nullopt : std::optional{result.error()});
                return result;
            }
        }
        pending_training_start_ = std::move(on_ready);
        pending_training_document_ = document_;
        pending_training_trainer_generation_ = viewer_.getTrainerManager()->trainerGeneration();
        pending_training_write_started_ = !busy;
        pending_training_bind_attempts_ = 0;
        pending_training_error_.reset();
        pending_training_start_active_.store(true, std::memory_order_release);
        publishTrainingPreparation(viewer_, true);
        return {};
#else
        static_cast<void>(on_ready);
        return fail<void>(lfs::ErrorCode::Unavailable,
                          "Training is not included in this build.",
                          "This operation requires LFS_BUILD_TRAINER=ON",
                          "project.training");
#endif
    }

    bool ProjectLifecycle::cancelTrainingStartPreparation() {
#if LFS_BUILD_TRAINER
        if (!pending_training_start_) {
            return false;
        }
        pending_training_start_ = {};
        pending_training_start_active_.store(false, std::memory_order_release);
        publishTrainingPreparation(viewer_, false);
        viewer_.getTrainerManager()->finishTrainingStartPreparation(lifecycleError(
            lfs::ErrorCode::Cancelled, "Training preparation was canceled.",
            "The pending training start was canceled before initialization", "project.training"));
        pending_training_cancel_settlement_ = true;
        if (pending_training_write_started_ && project_write_job_) {
            viewer_.jobs().requestCancel(*project_write_job_);
        }
        return true;
#else
        return false;
#endif
    }

    void ProjectLifecycle::processPendingTrainingStart() {
#if LFS_BUILD_TRAINER
        if (!pending_training_start_) {
            return;
        }
        if (application_close_pending_ ||
            pending_training_document_.lock() != document_ ||
            pending_training_trainer_generation_ != viewer_.getTrainerManager()->trainerGeneration()) {
            cancelTrainingStartPreparation();
            return;
        }
        if (viewer_.jobs().anyRunning(JobType::ProjectWrite) ||
            viewer_.jobs().anyRunning(JobType::DatasetEmbed) || project_write_job_) {
            return;
        }
        const auto fail_pending = [this](lfs::Error error) {
            pending_training_start_ = {};
            pending_training_start_active_.store(false, std::memory_order_release);
            publishTrainingPreparation(viewer_, false);
            viewer_.getTrainerManager()->finishTrainingStartPreparation(error);
            LOG_ERROR("Training project preparation failed: {}", developerError(error));
            publishProjectToast(std::move(error), "training.start");
        };
        if (pending_training_error_) {
            // A competing creator may win the untitled filename race. Preserve
            // the synchronous path's bounded retry with a new unused candidate.
            if (!pending_training_write_started_ ||
                viewer_.getTrainer()->getParams().dataset.output_path_explicit ||
                pending_training_error_->code() != lfs::ErrorCode::AlreadyExists ||
                ++pending_training_bind_attempts_ > 1000) {
                fail_pending(std::move(*pending_training_error_));
                return;
            }
            pending_training_error_.reset();
        }
        if (auto prepared = prepareTrainingStartProject(false); !prepared) {
            fail_pending(std::move(prepared).error());
            return;
        }
        if (project_write_job_) {
            pending_training_write_started_ = true;
            return;
        }
        // Clear the request before invoking user code, which can re-enter the
        // lifecycle through training events. The project is durable and bound.
        auto ready = std::exchange(pending_training_start_, {});
        pending_training_start_active_.store(false, std::memory_order_release);
        publishTrainingPreparation(viewer_, false);
        auto result = ready();
        viewer_.getTrainerManager()->finishTrainingStartPreparation(
            result ? std::nullopt : std::optional{result.error()});
        if (!result) {
            publishProjectToast(std::move(result).error(), "training.start");
        }
#endif
    }

    std::optional<int>
    ProjectLifecycle::trainingStartOverwriteConflict() {
#if LFS_BUILD_TRAINER
        static_cast<void>(adoptCompletedTrainingSnapshot());
        auto* trainer = viewer_.getTrainer();
        if (!trainer) {
            return std::nullopt;
        }
        // A finished trainer is a new run, not a resume. Iteration above
        // zero still needs overwrite consent before Start is accepted.
        if (auto* const manager = viewer_.getTrainerManager();
            manager && manager->isFinished() &&
            trainer->get_current_iteration() > 0) {
            return trainer->get_current_iteration();
        }
        if (trainer->get_current_iteration() > 0) {
            return std::nullopt;
        }
        if (hasSourcePath() && document_) {
            const auto bound = document_->bound_checkpoint_uuid();
            if (!bound) {
                return -1;
            }
            if (*bound) {
                if (cached_bound_checkpoint_iteration_) {
                    return *cached_bound_checkpoint_iteration_;
                }
                const auto* checkpoint =
                    document_->find_checkpoint(**bound);
                if (!checkpoint) {
                    return std::nullopt;
                }
                const auto stored_iteration =
                    readBoundCheckpointHeaderIteration(
                        *checkpoint);
                if (!stored_iteration) {
                    return std::nullopt;
                }
                cached_bound_checkpoint_iteration_ =
                    stored_iteration;
                return stored_iteration;
            }

            const auto master_path =
                recovered_master_path_.value_or(
                    *document_->source_path());
            try {
                auto opened = ProjectDocument::open(
                    master_path,
                    {
                        .reader = {},
                        .geometry = {},
                        .defer_geometry_payloads = true,
                    });
                if (!opened) {
                    return -1;
                }
                const auto disk_bound =
                    opened->bound_checkpoint_uuid();
                if (!disk_bound) {
                    return -1;
                }
                if (!*disk_bound) {
                    return std::nullopt;
                }
                const auto* checkpoint =
                    opened->find_checkpoint(**disk_bound);
                if (!checkpoint) {
                    return -1;
                }
                const auto stored_iteration =
                    readBoundCheckpointHeaderIteration(
                        *checkpoint);
                if (!stored_iteration) {
                    return -1;
                }
                return stored_iteration;
            } catch (const lfs::Exception& exception) {
                LOG_WARN(
                    "Training start overwrite probe failed to inspect {}: {}",
                    lfs::core::path_to_utf8(master_path),
                    developerError(exception.error()));
                return -1;
            } catch (const std::exception& exception) {
                LOG_WARN(
                    "Training start overwrite probe failed to inspect {}: {}",
                    lfs::core::path_to_utf8(master_path),
                    exception.what());
                return -1;
            }
        }

        return std::nullopt;

#else
        return std::nullopt;
#endif
    }

    bool ProjectLifecycle::isTrainingCheckpointStale()
        const {
#if LFS_BUILD_TRAINER
        auto* trainer = viewer_.getTrainer();
        if (!trainer || !document_) {
            return false;
        }
        const auto live_training_uuid =
            viewer_.getScene().getTrainingModelNodeUuid();
        if (!live_training_uuid.is_nil()) {
            const auto stored_training_uuid =
                document_->scene_graph().training_model_uuid();
            if (!stored_training_uuid || !*stored_training_uuid ||
                **stored_training_uuid != live_training_uuid) {
                return true;
            }
        }
        // A paused training loop points at the next iteration, while its
        // checkpoint contains the last completed iteration. Compare using
        // the same iteration that the snapshot writer records.
        if (cached_bound_checkpoint_iteration_) {
            return *cached_bound_checkpoint_iteration_ !=
                   trainer->project_snapshot_iteration();
        }
        const auto bound = document_->bound_checkpoint_uuid();
        if (!bound || !*bound) {
            return true;
        }
        const auto* checkpoint =
            document_->find_checkpoint(**bound);
        if (!checkpoint) {
            return true;
        }
        const auto stored_iteration =
            readBoundCheckpointHeaderIteration(*checkpoint);
        if (!stored_iteration) {
            return true;
        }
        cached_bound_checkpoint_iteration_ =
            stored_iteration;
        return *stored_iteration !=
               trainer->project_snapshot_iteration();

#else
        return false;
#endif
    }

    bool ProjectLifecycle::canFlushFinishedTrainerSnapshot()
        const {
#if LFS_BUILD_TRAINER
        auto* trainer = viewer_.getTrainer();
        auto* manager = viewer_.getTrainerManager();
        return trainer && manager &&
               manager->isFinished() &&
               trainer->can_flush_project_snapshot() &&
               isTrainingCheckpointStale();

#else
        return false;
#endif
    }

    lfs::Result<void>
    ProjectLifecycle::startLiveTrainingSnapshotWrite(
        const ProjectWritePurpose purpose,
        const bool regenerate_preview) {
#if LFS_BUILD_TRAINER
        auto trainer = viewer_.getTrainerManager() ? viewer_.getTrainerManager()->retainTrainerForProjectWrite() : nullptr;
        if (!trainer || !document_ ||
            !document_->source_path()) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The training snapshot request could not start.",
                "A live trainer and project path are required",
                "project.training_snapshot");
        }
        if (auto rebased = rebaseOntoCurrentMasterHead();
            !rebased) {
            return rebased;
        }
        bindTrainerSnapshotTarget();
        const auto snapshot_destination =
            recovered_master_path_.value_or(
                *document_->source_path());
        auto context = captureTrainingDocumentContext(
            viewer_, *document_,
            recovered_master_path_
                ? lfs::io::project::
                      CommitKind::Recovered
                : lfs::io::project::
                      CommitKind::Explicit,
            payload_dirty_.load(
                std::memory_order_acquire),
            snapshotWriterLease(snapshot_destination));
        if (!context) {
            return lfs::Status::failure(
                std::move(context).error());
        }
        captured_shader_token_ = context->shader_token;
        auto preview = explicitSavePreviewPng(regenerate_preview);
        if (!preview) {
            return lfs::Status::failure(
                std::move(preview).error());
        }
        const auto destination =
            recovered_master_path_.value_or(
                *document_->source_path());
        const auto request_id =
            trainer->request_project_save(
                destination, std::move(*preview),
                std::move(*context));
        auto* const manager = viewer_.getTrainerManager();
        if (manager && !manager->hasLiveTrainingThread() &&
            trainer->can_flush_project_snapshot()) {
            trainer->consume_requested_project_snapshot(
                trainer->project_snapshot_iteration());
        }
        auto started = startTrainingWrite(
            purpose, request_id, destination,
            document_->dirty_epoch(),
            scene_mutation_serial_.load(
                std::memory_order_acquire));
        if (started)
            project_write_intent_.regenerate_preview = regenerate_preview;
        return started;

#else
        return fail<void>(lfs::ErrorCode::Unavailable,
                          "Training is not included in this build.",
                          "This operation requires LFS_BUILD_TRAINER=ON",
                          "project.training_snapshot");
#endif
    }

    lfs::Result<void>
    ProjectLifecycle::startAutosave() {
        if (hydration_.load(std::memory_order_acquire) ==
            Hydration::Failed) {
            return lfs::Status::failure(
                failedHydrationWriteError(hydration_error_));
        }
        if (!document_) {
            return {};
        }
        const bool untitled =
            !document_->source_path();
        if (viewer_.jobs().anyRunning(
                JobType::ProjectWrite)) {
            return {};
        }
#if LFS_BUILD_TRAINER
        if (auto* trainer = viewer_.getTrainer();
            trainer &&
            trainer->get_project_snapshot_metrics()
                .writer_in_flight) {
            // Sidecar create requires the on-disk master
            // commit to match the held source UUID.
            return {};
        }
#endif
        if (auto adopted =
                adoptSettledTrainerPublishOntoCurrentMaster();
            !adopted) {
            return adopted;
        }
        // Sidecar publication re-opens the master and
        // rejects a stale base commit. Explicit save
        // already rebases; light autosave must too.
        if (auto rebased =
                ensureDocumentMatchesBoundMaster();
            !rebased) {
            return rebased;
        }
        const auto hydration = hydration_.load(
            std::memory_order_acquire);
        if (hydration != Hydration::Empty &&
            hydration != Hydration::Complete) {
            return {};
        }
        if (untitled && isBlankUntitledSession()) {
            last_autosave_at_ =
                std::chrono::steady_clock::now();
            return {};
        }

        const bool training =
            viewer_.getTrainer() &&
            viewer_.getTrainerManager() &&
            viewer_.getTrainerManager()
                ->isTrainingActive();
        if (auto synchronized =
                synchronizeDocumentFromViewer(
                    training
                        ? DocumentSyncMode::
                              LightTrainingAutosave
                        : DocumentSyncMode::
                              Autosave);
            !synchronized) {
            return synchronized;
        }
        // Synchronization may queue an asynchronous geometry capture in the
        // same exclusive ProjectWrite slot. Autosave can continue only after
        // that capture has settled; do not attempt the document write in the
        // same tick and turn the expected overlap into an error.
        if (viewer_.jobs().anyRunning(JobType::ProjectWrite)) {
            return {};
        }
        const bool untitled_crash_dirty =
            untitled &&
            (hasUntitledCrashDirtyChapters(
                 *document_) ||
             scene_dirty_.load(
                 std::memory_order_acquire) ||
             payload_dirty_.load(
                 std::memory_order_acquire));
        if (untitled ? !untitled_crash_dirty
                     : document_->dirty_chapters()
                           .empty()) {
            last_autosave_at_ =
                std::chrono::steady_clock::now();
            return {};
        }

        const auto sequence =
            autosave_sequence_ + 1;
        const auto dirty_epoch =
            document_->dirty_epoch();
        const auto scene_serial =
            scene_mutation_serial_.load(
                std::memory_order_acquire);

        if (untitled) {
            if (auto locked = lockScratchAutosave();
                !locked) {
                return locked;
            }
            lfs::io::project::
                ProjectDocumentSaveOptions options;
            options.commit.kind =
                lfs::io::project::CommitKind::
                    Explicit;
            options.commit.commit_uuid =
                lfs::core::generate_uuid_v4();
            options.file_uuid =
                lfs::core::generate_uuid_v4();
            options.index_compression =
                lfs::io::project::
                    IndexCompression::Zstd;
            options.disk_reserve_bytes =
                64ull * 1024 * 1024;
            options.allow_existing_destination_replacement =
                true;
            options.leave_unbound = true;
            options.writer_lock_lease = scratch_lock_;
            auto started = startDocumentWrite(
                ProjectWritePurpose::Autosave,
                document_, *scratch_autosave_path_,
                std::move(options));
            if (!started) {
                return started;
            }
            project_write_autosave_sequence_ =
                sequence;
            project_write_dirty_epoch_ =
                dirty_epoch;
            project_write_scene_serial_ =
                scene_serial;
            return {};
        }

        const auto autosave_base_path =
            recovered_master_path_.value_or(
                *document_->source_path());
        auto base_commit_uuid =
            recovered_master_path_
                ? std::optional<lfs::core::Uuid>{}
                : document_->source_commit_uuid();
        if (recovered_master_path_) {
            auto master =
                lfs::io::project::ProjectReader::open(
                    autosave_base_path);
            if (!master) {
                return lfs::Status::failure(
                    std::move(master).error());
            }
            base_commit_uuid = master->commit().commit_uuid;
        }
        if (!base_commit_uuid) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The open project has no in-memory source commit.",
                "Autosave requires the already-held source reader",
                "project.source_reader");
        }
        std::error_code exists_error;
        if (!lfs::core::native_fs::exists(
                autosave_base_path,
                exists_error) ||
            exists_error) {
            return fail<void>(
                lfs::ErrorCode::NotFound,
                "The project file is no longer available for autosave.",
                exists_error
                    ? exists_error.message()
                    : "The master path disappeared after the project was opened",
                "project.source_path");
        }
        const auto sidecar =
            lfs::io::project::
                autosave_sidecar_path(
                    autosave_base_path);
        auto started = startDocumentWrite(
            ProjectWritePurpose::Autosave,
            document_, sidecar, {},
            lfs::io::project::
                ProjectDocumentAutosaveOptions{
                    .file_uuid =
                        lfs::core::
                            generate_uuid_v4(),
                    .base_explicit_commit_uuid =
                        *base_commit_uuid,
                    .autosave_sequence =
                        sequence,
                    .snapshot_uuid = {},
                    .index_compression =
                        lfs::io::project::
                            IndexCompression::Zstd,
                    .disk_reserve_bytes =
                        64ull * 1024 * 1024,
                    .writer_lock_lease =
                        snapshotWriterLease(
                            autosave_base_path),
                    .recovery_base_path =
                        recovered_master_path_,
                    .boundary_observer = {},
                });
        if (!started) {
            return started;
        }
        project_write_autosave_sequence_ =
            sequence;
        project_write_dirty_epoch_ =
            dirty_epoch;
        project_write_scene_serial_ =
            scene_serial;
        return {};
    }

    void ProjectLifecycle::refreshStorageStats() {
        const auto* reader =
            document_ ? document_->source_reader()
                      : nullptr;
        if (!reader) {
            if (!document_ ||
                !document_->source_path()) {
                storage_stats_ = {};
                compaction_suggested_ = false;
            }
            return;
        }
        auto stats =
            lfs::io::project::
                project_storage_stats(*reader);
        if (!stats) {
            LOG_WARN(
                "Could not inspect .licht dead bytes: {}",
                developerError(stats.error()));
            return;
        }
        storage_stats_ = *stats;
        compaction_suggested_ =
            storage_stats_.dead_ratio >= 0.50;
        if (compaction_suggested_ &&
            !compaction_suggestion_reported_) {
            compaction_suggestion_reported_ =
                true;
            LOG_INFO(
                "Project compaction suggested: {} dead bytes ({:.1f}%)",
                storage_stats_.dead_bytes,
                storage_stats_.dead_ratio *
                    100.0);
        }
        if (!compaction_suggested_) {
            compaction_suggestion_reported_ =
                false;
        }
    }

    lfs::Result<void>
    ProjectLifecycle::startCompaction(
        const bool clean,
        const std::filesystem::path& destination, const lfs::core::Uuid& expected_commit) {
        if (clean && viewer_.getTrainerManager() && viewer_.getTrainerManager()->isTrainingActive()) {
            return fail<void>(lfs::ErrorCode::FailedPrecondition,
                              "Stop training before cleaning the project.",
                              "cleanup must retain a stable training resume point", "clean.training");
        }
        if (!document_ ||
            !document_->source_path() ||
            isScratchBoundSession()) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "This project has no durable master to compact.",
                "Save the project before compacting it",
                "project.path");
        }
        if (recovered_master_path_) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Save or discard the recovered state before compacting.",
                "Compaction cannot make the recovery base unreachable",
                "project.recovery");
        }
        // Empty after first save is already bound; Complete is opened-from-disk.
        const auto hydration = hydration_.load(
            std::memory_order_acquire);
        if (hydration != Hydration::Empty &&
            hydration != Hydration::Complete) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                hydration == Hydration::Failed
                    ? "The project did not finish opening."
                    : "Wait for project opening to finish before compacting.",
                "Compaction requires a fully opened project",
                "project.hydration");
        }
        if (viewer_.jobs().anyRunning(
                JobType::ProjectWrite)) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Another project write is already running.",
                "Project save, autosave, and compaction are exclusive",
                "project.job");
        }
        if (hasDirtyProject()) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Save the project before compacting it.",
                "Compaction only rewrites a durable clean head",
                "project.dirty");
        }
        auto recovery =
            lfs::io::project::
                inspect_autosave_recovery(
                    *document_->source_path());
        if (!recovery) {
            return lfs::Status::failure(
                std::move(recovery).error());
        }
        if (recovery->disposition ==
            lfs::io::project::
                RecoveryDisposition::Offer) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Recover or discard the autosave before compacting.",
                "The sidecar base must remain reachable until a recovery decision is made",
                "project.recovery");
        }
        auto handle = viewer_.jobs().init(
            JobType::ProjectWrite,
            "Compacting project");
        if (!handle) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Another project write is already running.",
                "Project-write exclusivity was lost before compaction",
                "project.job");
        }
        if (project_write_thread_.joinable()) {
            project_write_thread_.join();
        }
        const auto path =
            *document_->source_path();
        cleanup_in_progress_ = clean;
        project_write_job_ = *handle;
        project_write_purpose_ =
            ProjectWritePurpose::Compaction;
        project_write_destination_ = path;
        last_project_write_error_.clear();
        last_project_write_error_code_.reset();
        last_project_write_typed_error_.reset();
        try {
            project_write_thread_ =
                std::jthread(
                    [this, handle = *handle,
                     path, clean, destination, expected_commit](
                        const std::stop_token stop) {
                        auto& jobs =
                            viewer_.jobs();
                        jobs.work(handle);
                        auto compacted = [&]() -> lfs::Result<void> {
                            if (clean) {
                                auto result = lfs::io::project::clean_project_file(path, destination, expected_commit, [&jobs, handle](float value, const std::string& stage) { jobs.report(handle, value, stage); }, [&jobs, handle, &stop] { return stop.stop_requested() || jobs.cancelRequested(handle); });
                                if (!result)
                                    return lfs::Result<void>::failure(std::move(result).error());
                                return {};
                            }
                            return lfs::io::project::
                                ProjectWriter::compact(
                                    path,
                                    lfs::io::project::
                                        CompactionOptions{
                                            .compatibility =
                                                {},
                                            .new_file_uuid =
                                                lfs::core::
                                                    generate_uuid_v4(),
                                            .commit_uuid =
                                                lfs::core::
                                                    generate_uuid_v4(),
                                            .snapshot_uuid =
                                                {},
                                            .creation_time_unix_ns =
                                                unixTimeNs(),
                                            .wallclock_unix_ns =
                                                unixTimeNs(),
                                            .disk_reserve_bytes =
                                                64ull *
                                                1024 *
                                                1024,
                                            .boundary_observer =
                                                [this, handle](
                                                    const lfs::io::project::
                                                        CommitBoundary
                                                            boundary) {
                                                    const auto value =
                                                        static_cast<float>(
                                                            static_cast<int>(
                                                                boundary));
                                                    viewer_.jobs().report(
                                                        handle,
                                                        value /
                                                            static_cast<
                                                                float>(
                                                                static_cast<
                                                                    int>(
                                                                    lfs::io::project::
                                                                        CommitBoundary::
                                                                            Committed)),
                                                        "Building and verifying compact project");
                                                },
                                        });
                        }();
                        const auto compact_error_code =
                            compacted
                                ? std::optional<lfs::ErrorCode>{}
                                : std::optional{
                                      compacted.error().code()};
                        const auto compact_typed_error =
                            compacted
                                ? std::optional<lfs::Error>{}
                                : std::optional{compacted.error()};
                        jobs.finishWork(
                            handle,
                            stop.stop_requested(),
                            compacted
                                ? std::string{}
                                : developerError(
                                      compacted
                                          .error()),
                            compact_error_code,
                            compact_typed_error,
                            clean && compacted.has_value());
                        queueProjectWriteSettlement(
                            handle);
                    });
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): thread construction failure is returned as a typed job error.
            viewer_.jobs().failed(
                *handle, error.what());
            viewer_.jobs().free(*handle);
            project_write_job_.reset();
            project_write_purpose_ =
                ProjectWritePurpose::None;
            return fail<void>(
                lfs::ErrorCode::Unavailable,
                "The compaction worker could not start.",
                error.what(), "project.job");
        }
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::compact() {
        return startCompaction();
    }

    void ProjectLifecycle::cancelCleanup() {
        if (cleanup_in_progress_ && project_write_job_ && project_write_purpose_ == ProjectWritePurpose::Compaction)
            viewer_.jobs().requestCancel(*project_write_job_, "Canceling cleanup");
    }

    lfs::Result<void> ProjectLifecycle::clean(
        const std::filesystem::path& destination, const lfs::core::Uuid& expected_commit) {
        return startCompaction(true, destination, expected_commit);
    }

    void ProjectLifecycle::joinPendingWrite() {
        // Blocks until the in-flight project write settles.
        if (project_write_thread_.joinable()) {
            project_write_thread_.join();
        }
        // The worker queues its viewer-side publication through postWork. Give
        // explicit Save/Save As callers the same ownership boundary as a
        // regular frame before falling back to direct settlement for shutdown.
        viewer_.pumpPostedWorkForProjectWrite();
        settleProjectWrite();
        if (!application_close_pending_) {
            processPendingThumbnailWrite();
        }
        if (project_write_thread_.joinable()) {
            project_write_thread_.join();
            viewer_.pumpPostedWorkForProjectWrite();
            settleProjectWrite();
        }
        if (!application_close_pending_) {
            processPendingExplicitSave();
        }
        if (project_write_thread_.joinable()) {
            project_write_thread_.join();
            viewer_.pumpPostedWorkForProjectWrite();
            settleProjectWrite();
        }
    }

    void ProjectLifecycle::queueProjectWriteSettlement(
        const JobHandle handle) {
        const auto settle =
            [this, handle] {
                if (project_write_job_ &&
                    *project_write_job_ == handle) {
                    settleProjectWrite();
                }
            };
        if (!viewer_.postWork({
                .run = settle,
                .cancel = settle,
            })) {
            viewer_.wakeMainLoop();
        }
    }

    void ProjectLifecycle::settleProjectWrite() {
        if (!project_write_job_) {
            return;
        }
        auto& jobs = viewer_.jobs();
        const auto snapshot =
            jobs.update(*project_write_job_);
        if (!snapshot ||
            snapshot->status !=
                JobStatus::CompletionPending) {
            return;
        }
        if (pending_training_start_ && pending_training_write_started_ &&
            jobs.cancelRequested(*project_write_job_)) {
            // Keep a late published save durable, but honor cancellation of
            // the training request before the trainer is allowed to start.
            pending_training_error_ = lifecycleError(
                lfs::ErrorCode::Cancelled, "Training preparation was canceled.",
                "The project write was canceled before training started", "project.training");
        }
        if (project_write_thread_.joinable()) {
            project_write_thread_.join();
        }

        std::string error = snapshot->error;
        last_project_write_error_code_ = snapshot->error_code;
        last_project_write_typed_error_ = snapshot->typed_error;
        if (snapshot->worker_canceled &&
            error.empty()) {
            last_project_write_error_code_ =
                lfs::ErrorCode::Cancelled;
            error =
                "The project write was canceled.";
            last_project_write_typed_error_ = lifecycleError(
                lfs::ErrorCode::Cancelled,
                error,
                "Project write worker reported cancellation",
                "project.job");
        }
        if (project_write_purpose_ ==
            ProjectWritePurpose::GeometryCapture) {
            if (error.empty()) {
                std::vector<CompletedSplatCapture> completed;
                {
                    const std::lock_guard lock(
                        pending_splat_capture_mutex_);
                    completed = std::move(completed_splat_captures_);
                }
                const std::lock_guard document_lock(
                    document_access_mutex_);
                for (auto& item : completed) {
                    if (auto set = document_->set_splat(
                            item.uuid, std::move(item.payload));
                        !set) {
                        last_project_write_error_code_ = set.error().code();
                        last_project_write_typed_error_ = set.error();
                        error = developerError(set.error());
                        break;
                    }
                    captured_splat_serials_[item.uuid] = item.payload_serial;
                }
            }
            if (error.empty()) {
                jobs.completed(*project_write_job_);
            } else if (snapshot->worker_canceled) {
                jobs.canceled(*project_write_job_);
            } else {
                jobs.failed(*project_write_job_, error);
            }
            if (!error.empty()) {
                last_project_write_error_ = error;
                if (pending_training_start_) {
                    pending_training_error_ = last_project_write_typed_error_.value_or(lifecycleError(
                        last_project_write_error_code_.value_or(lfs::ErrorCode::Unavailable),
                        "The geometry snapshot could not be captured.", error, "project.capture"));
                }
            }
            jobs.free(*project_write_job_);
            project_write_job_.reset();
            project_write_purpose_ = ProjectWritePurpose::None;
            project_write_destination_.clear();
            cached_project_info_.reset();
            return;
        }
        if (!error.empty() &&
            project_write_purpose_ ==
                ProjectWritePurpose::DatasetEmbed) {
            LOG_ERROR(
                "Dataset embed settlement failed: {}",
                error);
        }
        if (error.empty() &&
            (project_write_purpose_ ==
                 ProjectWritePurpose::
                     ExplicitSave ||
             project_write_purpose_ ==
                 ProjectWritePurpose::SaveAs ||
             project_write_purpose_ ==
                 ProjectWritePurpose::CloseSave ||
             project_write_purpose_ ==
                 ProjectWritePurpose::
                     TrainingExplicitSave ||
             project_write_purpose_ ==
                 ProjectWritePurpose::
                     TrainingCloseSave)) {
            if (project_write_purpose_ ==
                    ProjectWritePurpose::
                        TrainingExplicitSave ||
                project_write_purpose_ ==
                    ProjectWritePurpose::
                        TrainingCloseSave) {
                if (auto adopted =
                        adoptCompletedTrainingSnapshot(TrainingSnapshotAdoption::WriteSettlement);
                    !adopted) {
                    last_project_write_error_code_ =
                        adopted.error().code();
                    last_project_write_typed_error_ =
                        adopted.error();
                    error =
                        developerError(
                            adopted.error());
                }
            }
        }
        if (error.empty() &&
            project_write_purpose_ ==
                ProjectWritePurpose::
                    TrainingAutosave) {
            if (auto adopted =
                    adoptSettledTrainerPublishOntoCurrentMaster();
                !adopted) {
                last_project_write_error_code_ =
                    adopted.error().code();
                last_project_write_typed_error_ =
                    adopted.error();
                error =
                    developerError(
                        adopted.error());
            }
        }
        const bool dest_is_scratch =
            isScratchPath(project_write_destination_);
        if (error.empty() &&
            !dest_is_scratch &&
            (project_write_purpose_ ==
                 ProjectWritePurpose::
                     ExplicitSave ||
             project_write_purpose_ ==
                 ProjectWritePurpose::SaveAs ||
             project_write_purpose_ ==
                 ProjectWritePurpose::CloseSave ||
             project_write_purpose_ ==
                 ProjectWritePurpose::
                     TrainingExplicitSave ||
             project_write_purpose_ ==
                 ProjectWritePurpose::
                     TrainingCloseSave)) {
            std::string cleanup_warning;
            if (recovery_session_) {
                // ProjectDocument::save_as (or the training-snapshot
                // adoption path) has rebound every lazy source row to the
                // durable destination before the worker reports success.
                recovery_session_->detach_document();
                if (auto released =
                        recovery_session_
                            ->release();
                    !released) {
                    cleanup_warning =
                        developerError(
                            released.error());
                }
            }
            if (auto removed =
                    lfs::io::project::
                        remove_autosave_artifacts(
                            project_write_destination_);
                !removed) {
                if (!cleanup_warning.empty()) {
                    cleanup_warning += "; ";
                }
                cleanup_warning +=
                    developerError(
                        removed.error());
            }
            removeScratchAutosave();
            declined_recovery_.reset();
            if (!cleanup_warning.empty()) {
                LOG_WARN(
                    "Project save is durable, but autosave cleanup failed: {}",
                    cleanup_warning);
                if (auto* gui =
                        viewer_.getGuiManager()) {
                    gui->enqueueToast({
                        .title =
                            "Project saved with a cleanup warning",
                        .message =
                            "The project is safely saved. A stale autosave file could not be removed and will be retried on the next open.",
                        .level =
                            lfs::vis::gui::
                                ErrorNoticeLevel::
                                    Warning,
                        .fingerprint =
                            std::hash<std::string>{}(
                                "project-autosave-cleanup-warning"),
                    });
                }
            }
        }
        if (error.empty() &&
            project_write_purpose_ ==
                ProjectWritePurpose::Compaction) {
            auto reopened =
                ProjectDocument::open(
                    project_write_destination_,
                    {
                        .reader = {},
                        .geometry = {},
                        .defer_geometry_payloads =
                            true,
                    });
            if (!reopened) {
                last_project_write_error_code_ =
                    reopened.error().code();
                last_project_write_typed_error_ =
                    reopened.error();
                error = developerError(
                    reopened.error());
            } else {
                document_ =
                    std::make_shared<
                        ProjectDocument>(
                        std::move(*reopened));
                epoch_.fetch_add(1, std::memory_order_acq_rel);
                last_captured_selection_serial_.reset();
                captured_splat_serials_.clear();
                cached_bound_checkpoint_iteration_
                    .reset();
            }
        }

        if (pending_training_start_ && !pending_training_error_ && !error.empty() &&
            (pending_training_write_started_ ||
             project_write_purpose_ == ProjectWritePurpose::GeometryCapture)) {
            pending_training_error_ = last_project_write_typed_error_.value_or(lifecycleError(
                last_project_write_error_code_.value_or(lfs::ErrorCode::Unavailable),
                "The training project could not be prepared.", error, "project.training"));
        }
        const bool was_thumbnail = project_write_purpose_ == ProjectWritePurpose::Thumbnail;
        const bool was_autosave =
            project_write_purpose_ ==
                ProjectWritePurpose::Autosave ||
            project_write_purpose_ ==
                ProjectWritePurpose::
                    TrainingAutosave;
        const bool rebases_project_dirty_state =
            project_write_purpose_ ==
                ProjectWritePurpose::ExplicitSave ||
            project_write_purpose_ ==
                ProjectWritePurpose::SaveAs ||
            project_write_purpose_ ==
                ProjectWritePurpose::CloseSave ||
            project_write_purpose_ ==
                ProjectWritePurpose::TrainingExplicitSave ||
            project_write_purpose_ ==
                ProjectWritePurpose::TrainingCloseSave;
        if (error.empty()) {
            if (rebases_project_dirty_state) {
                if (auto* service = viewer_.getShaderService())
                    service->clearDirtyIfUnchanged(project_write_shader_token_);
                const bool write_inputs_unchanged =
                    scene_mutation_serial_.load(
                        std::memory_order_acquire) ==
                    project_write_scene_serial_;
                if (write_inputs_unchanged) {
                    scene_dirty_.store(
                        false, std::memory_order_release);
                    payload_dirty_.store(
                        false, std::memory_order_release);
                }
                if (auto* parameter_manager =
                        viewer_.getParameterManager()) {
                    parameter_manager->clearDirtyIfUnchanged(
                        project_write_parameter_serial_);
                }
            }
            jobs.completed(*project_write_job_);
            if (was_autosave || rebases_project_dirty_state)
                resetSaveRecovery();
            if (was_autosave) {
                last_autosaved_shader_token_ = project_write_shader_token_;
                autosave_sequence_ = std::max(
                    autosave_sequence_,
                    project_write_autosave_sequence_);
                last_autosaved_dirty_epoch_ =
                    project_write_dirty_epoch_;
                last_autosaved_scene_serial_ =
                    project_write_scene_serial_;
                last_autosaved_parameter_serial_ =
                    project_write_parameter_serial_;
                last_autosave_at_ =
                    std::chrono::steady_clock::
                        now();
                autosave_quiesce_logged_ = false;
            } else if (
                !dest_is_scratch &&
                (project_write_purpose_ ==
                     ProjectWritePurpose::
                         ExplicitSave ||
                 project_write_purpose_ ==
                     ProjectWritePurpose::
                         SaveAs ||
                 project_write_purpose_ ==
                     ProjectWritePurpose::
                         CloseSave ||
                 project_write_purpose_ ==
                     ProjectWritePurpose::
                         TrainingExplicitSave ||
                 project_write_purpose_ ==
                     ProjectWritePurpose::
                         TrainingCloseSave)) {
                {
                    const std::lock_guard lock(
                        settings_mutex_);
                    rememberProject(
                        settings_,
                        document_->project_uuid(),
                        project_write_destination_);
                }
                if (auto persisted =
                        persistSettings();
                    !persisted) {
                    LOG_WARN(
                        "Project saved, but MRU settings failed: {}",
                        developerError(
                            persisted.error()));
                }
                cleanupRecoverySession();
                resetMaintenanceClocks();
                if (project_write_purpose_ == ProjectWritePurpose::ExplicitSave ||
                    project_write_purpose_ == ProjectWritePurpose::SaveAs ||
                    project_write_purpose_ == ProjectWritePurpose::CloseSave) {
#if LFS_BUILD_TRAINER
                    if (auto* trainer = viewer_.getTrainer()) {
                        const auto completed =
                            trainer->get_project_snapshot_metrics().capture.completed_snapshots;
                        resetAdoptedSnapshotCountOnServiceRestart(completed);
                        if (const auto superseded =
                                trainer->acknowledge_superseded_unpublished_writer_failure(
                                    adopted_training_snapshot_count_)) {
                            adopted_training_snapshot_count_ =
                                std::max(adopted_training_snapshot_count_, *superseded);
                        }
                    }
#endif
                }
                bindTrainerSnapshotTarget();
            } else if (
                project_write_purpose_ ==
                ProjectWritePurpose::
                    Compaction) {
                LOG_INFO(
                    "Project compaction completed: {}",
                    lfs::core::path_to_utf8(
                        project_write_destination_));
                resetMaintenanceClocks();
            }
        } else {
            if (snapshot->worker_canceled) {
                jobs.canceled(
                    *project_write_job_);
            } else {
                jobs.failed(
                    *project_write_job_, error);
            }
            last_project_write_error_ =
                error;
            if (snapshot->worker_canceled) {
                LOG_INFO(
                    "Project background write canceled: {}",
                    error);
            } else if (
                was_autosave &&
                isStaleAutosaveBasePublicationError(
                    error)) {
                // Trainer step-boundary publish can advance
                // the on-disk master after this sidecar was
                // bound. The next autosave rebases and retries.
                LOG_INFO(
                    "Autosave skipped because the master moved: {}",
                    error);
            } else if (was_autosave || rebases_project_dirty_state) {
                auto intent = project_write_intent_;
                intent.destination = project_write_destination_;
                intent.autosave = was_autosave;
                if (project_write_purpose_ == ProjectWritePurpose::CloseSave)
                    intent.regenerate_preview = false;
                if (!last_project_write_typed_error_)
                    last_project_write_typed_error_ = lifecycleError(
                        last_project_write_error_code_.value_or(lfs::ErrorCode::Unavailable), {}, error);
                publishSaveFailure(*last_project_write_typed_error_, std::move(intent));
            } else if (last_project_write_typed_error_) {
                publishProjectToast(*last_project_write_typed_error_, gui::error_op::kSave);
            } else {
                publishProjectToast(last_project_write_error_code_.value_or(lfs::ErrorCode::Unavailable), lfs::ErrorDomain::IO, error, gui::error_op::kSave);
            }
        }
        const bool close_save =
            project_write_purpose_ ==
                ProjectWritePurpose::CloseSave ||
            project_write_purpose_ ==
                ProjectWritePurpose::
                    TrainingCloseSave;
        if (close_save) {
            {
                std::lock_guard lock(
                    close_save_mutex_);
                close_save_error_ = error;
            }
            // CancelExit during Saving clears the close
            // latch but does not abort the writer. A
            // sticky Succeeded would skip later dirty
            // checks, so settle to Idle when close is
            // no longer wanted.
            if (!application_close_pending_) {
                close_save_state_.store(
                    CloseSaveState::Idle,
                    std::memory_order_release);
            } else {
                close_save_state_.store(
                    error.empty()
                        ? CloseSaveState::Succeeded
                        : CloseSaveState::Failed,
                    std::memory_order_release);
            }
        }
        jobs.free(*project_write_job_);
        training_write_owner_.reset();
        project_write_job_.reset();
        project_write_purpose_ =
            ProjectWritePurpose::None;
        project_write_destination_.clear();
        project_write_autosave_sequence_ = 0;
        if ((error.empty() || was_thumbnail) &&
            in_flight_preview_generation_ != 0 &&
            in_flight_preview_generation_ ==
                pending_preview_generation_) {
            pending_preview_png_.clear();
        }
        in_flight_preview_generation_ = 0;
        cached_project_info_.reset();
        if (!(was_autosave && !error.empty())) {
            refreshStorageStats();
        }
        if (auto panel = gui::PanelRegistry::instance().get_panel_instance("lfs.asset_manager"))
            panel->on_content_changed();
        if (application_close_pending_) {
            viewer_.requestApplicationClose();
        }
    }

    void ProjectLifecycle::updateMaintenance() {
        settleCollisionOpen();
        applyStartupRecoveryScan();
        settleScratchLocationCheck();
        settleProjectWrite();
        // With no training thread, Save and Save As run the trainer's save themselves and no
        // step is left to run its save hooks: a frame runs them, the end once the writer is
        // done. Before a pending training start, so a save's hooks come before training's.
#if LFS_BUILD_TRAINER
        if (auto* const trainer = viewer_.getTrainer()) {
            if (auto failure = trainer->take_scheduled_save_failure())
                publishSaveFailure(failure->error, {.destination = failure->destination});
            if (const auto* const manager = viewer_.getTrainerManager();
                !manager || !manager->hasLiveTrainingThread()) {
                trainer->run_save_hooks();
            }
        }
#endif
        processPendingTrainingStart();
        if (pending_training_cancel_settlement_ && !pending_training_start_ &&
            !project_write_job_ && !viewer_.jobs().anyRunning(JobType::DatasetEmbed)) {
            pending_training_cancel_settlement_ = false;
            if (viewer_.pending_training_action_ != VisualizerImpl::PendingTrainingAction::None) {
                if (viewer_.shouldDeferProjectSwitchForTraining())
                    viewer_.requestStopThenPendingAction();
                else
                    viewer_.schedulePendingTrainingAction();
            }
        }
        processPendingThumbnailWrite();
        processPendingExplicitSave();
        if (!viewer_.jobs().anyRunning(
                JobType::ProjectWrite)) {
            if (auto adopted =
                    adoptSettledTrainerPublishOntoCurrentMaster();
                !adopted) {
                const auto warning =
                    developerError(adopted.error());
                if (warning !=
                    last_unadoptable_training_snapshot_warning_) {
                    last_unadoptable_training_snapshot_warning_ =
                        warning;
                    LOG_WARN(
                        "Could not adopt the settled training project generation: {}",
                        warning);
                }
            }
        }
        if (!document_ ||
            viewer_.jobs().anyRunning(
                JobType::ProjectWrite) ||
            viewer_.jobs().anyRunning(JobType::DatasetEmbed)) {
            return;
        }
        if (isBlankUntitledSession()) {
            return;
        }
        const auto dirty_chapters =
            summarizeDirtyChapters(*document_);
        const auto now =
            std::chrono::steady_clock::now();
        const bool training =
            viewer_.getTrainerManager() &&
            viewer_.getTrainerManager()
                ->isTrainingActive();
        const bool training_write_window =
            isTrainingWriteWindowOpen();
        const auto scene_serial =
            scene_mutation_serial_.load(
                std::memory_order_acquire);
        const auto* const parameter_manager =
            viewer_.getParameterManager();
        const auto parameter_serial =
            parameter_manager
                ? parameter_manager->dirtySerial()
                : 0;
        const auto* shaders = viewer_.getShaderService();
        const auto shader_token = shaders ? shaders->projectToken() : std::array<std::uint64_t, 2>{};
        const bool plausibly_dirty = (shaders && shaders->dirty()) ||
                                     scene_dirty_.load(
                                         std::memory_order_acquire) ||
                                     payload_dirty_.load(
                                         std::memory_order_acquire) ||
                                     (parameter_manager &&
                                      parameter_manager->isDirty()) ||
                                     dirty_chapters.hard || dirty_chapters.soft;
        if (!plausibly_dirty) {
            return;
        }
        const bool timer_due =
            settings_.autosave_interval_seconds !=
                0 &&
            now - last_autosave_at_ >=
                std::chrono::seconds(
                    settings_
                        .autosave_interval_seconds);
        const auto threshold_reached =
            [](const std::uint64_t current,
               const std::uint64_t previous,
               const std::uint64_t threshold) {
                return current >= previous &&
                       current - previous >= threshold;
            };
        const bool epoch_due =
            threshold_reached(
                document_->dirty_epoch(),
                last_autosaved_dirty_epoch_,
                settings_
                    .autosave_dirty_epoch_threshold) ||
            threshold_reached(
                scene_serial,
                last_autosaved_scene_serial_,
                settings_
                    .autosave_dirty_epoch_threshold);
        if (!(timer_due || epoch_due)) {
            return;
        }
        if (shader_token == last_autosaved_shader_token_ && last_autosaved_parameter_serial_ &&
            document_->dirty_epoch() ==
                last_autosaved_dirty_epoch_ &&
            scene_serial ==
                last_autosaved_scene_serial_ &&
            !scene_dirty_.load(
                std::memory_order_acquire) &&
            !payload_dirty_.load(
                std::memory_order_acquire) &&
            parameter_serial ==
                *last_autosaved_parameter_serial_) {
            if (!autosave_quiesce_logged_) {
                LOG_DEBUG(
                    "Autosave skipped: no changes since sequence {}",
                    autosave_sequence_);
                autosave_quiesce_logged_ = true;
            }
            return;
        }
        if (isBackgroundAutosaveSuppressed()) {
            return;
        }
        if (training_write_window && !training) {
            return;
        }
        if (autosave_failure_backoff_seconds_ !=
                0 &&
            now < autosave_retry_not_before_) {
            return;
        }
        if (settings_.autosave_quiet_seconds !=
                0 &&
            now - last_mutation_at_ <
                std::chrono::seconds(
                    settings_
                        .autosave_quiet_seconds)) {
            return;
        }
        attemptAutosave();
    }

    void ProjectLifecycle::noteProjectFrameRendered(
        const double render_ms) {
        if (!project_first_render_pending_) {
            return;
        }
        project_first_render_pending_ = false;
        const auto rendered_at =
            std::chrono::steady_clock::now();
        const double commit_to_present_ms =
            std::chrono::duration<double, std::milli>(
                rendered_at -
                hydration_committed_at_)
                .count();
        const double open_to_present_ms =
            std::chrono::duration<double, std::milli>(
                rendered_at -
                project_open_started_at_)
                .count();
        LOG_DEBUG(
            "Project first render stages: wait_after_hydration={:.3f} ms render_present={:.3f} ms open_to_present={:.3f} ms",
            std::max(
                0.0,
                commit_to_present_ms - render_ms),
            render_ms, open_to_present_ms);
    }

    std::shared_ptr<op::CameraMaskAssetSnapshot> ProjectLifecycle::retainCameraMaskAsset(const core::Uuid& asset_uuid) {
        const auto* payload = document_ ? document_->find_dataset_source(asset_uuid) : nullptr;
        if (!payload)
            throw std::runtime_error("Camera mask payload is missing from its project");
        auto retained = payload->share();
        if (!retained)
            throw std::runtime_error(developerError(retained.error()));
        auto owner = std::make_shared<io::project::LazyChunkValue>(std::move(*retained));
        const auto document = document_;
        auto snapshot = std::make_shared<op::CameraMaskAssetSnapshot>();
        snapshot->bytes = owner->size();
        snapshot->restore = [this, origin = document, asset_uuid, owner] {
            const auto document = document_;
            if (!document || (document != origin && document->project_uuid() != origin->project_uuid()))
                throw op::HistoryStaleEntryError("Camera mask belongs to a replaced project");
            auto shared = owner->share();
            if (!shared)
                throw std::runtime_error(developerError(shared.error()));
            if (auto stored = document->set_dataset_source(asset_uuid, std::move(*shared)); !stored)
                throw std::runtime_error(developerError(stored.error()));
            if (auto file = document->resolve_camera_mask(asset_uuid); !file)
                throw std::runtime_error(developerError(file.error()));
        };
        return snapshot;
    }

    lfs::Result<io::project::ResolvedCameraMask> ProjectLifecycle::materializeCameraMask(const core::Uuid& asset_uuid) const {
        if (!document_)
            return fail<io::project::ResolvedCameraMask>(lfs::ErrorCode::FailedPrecondition, LOC("image_preview.sam_apply_failed"), "No project document", "camera.mask");
        return document_->resolve_camera_mask(asset_uuid);
    }

    lfs::Result<void> ProjectLifecycle::applyCameraMask(
        const core::Uuid& uuid, const std::filesystem::path& image, std::shared_ptr<const std::vector<std::byte>> png, int mask_width, int mask_height) {
        auto* manager = viewer_.getSceneManager();
        auto* trainer = viewer_.getTrainerManager();
        if (project_write_job_)
            return fail<void>(lfs::ErrorCode::FailedPrecondition, LOC("project_cleanup.wait"), "Camera-mask edit requires an idle project writer", "camera.mask");
        if (!document_ || !manager || project_open_job_ ||
            viewer_.isTrainingStartPending() || (trainer && !trainer->isDatasetEditable()) || trainerInitialized(trainer))
            return fail<void>(lfs::ErrorCode::FailedPrecondition, "The image mask cannot be changed now.", "Apply requires an editable dataset and an idle project", "camera.mask");
        auto& scene = manager->getScene();
        auto* node = scene.getNodeByUuid(uuid);
        if (node && node->isExternalPreview())
            return fail<void>(lfs::ErrorCode::FailedPrecondition, LOC("external_training.read_only"), "External trainer cameras cannot own project masks", "camera.mask");
        std::error_code ec;
        if (!node || !node->camera || !core::native_fs::equivalent(node->camera->image_path(), image, ec) || ec)
            return fail<void>(lfs::ErrorCode::FailedPrecondition, "The source camera has changed.", "Mask target no longer matches the source image", "camera.mask");
        try {
            const auto [width, height, channels] = core::probe_image_info(image);
            if (!png || png->empty() || png->size() > 256ull * 1024 * 1024 || mask_width != width || mask_height != height)
                return fail<void>(lfs::ErrorCode::InvalidArgument, "The image mask has invalid dimensions or format.", "Expected an original-resolution encoded mask", "camera.mask");
            const auto asset = core::generate_uuid_v4();
            auto value = io::project::LazyChunkValue::from_owned(std::move(png), asset);
            if (!value)
                return lfs::Status::failure(std::move(value).error());
            struct MaskState {
                std::filesystem::path path;
                std::optional<core::Uuid> asset;
                std::shared_ptr<io::project::LazyChunkValue> payload;
                core::Tensor raw;
            };
            auto& camera = *node->camera;
            MaskState before{camera.mask_path(), camera.mask_asset_uuid(), {}, camera.raw_mask_tensor()};
            // History owns a CPU snapshot; GPU memory must remain reclaimable before training.
            if (before.raw.is_valid())
                before.raw = before.raw.device() == core::Device::GPU ? before.raw.cpu().contiguous() : before.raw.clone();
            if (before.asset) {
                const auto* old = document_->find_dataset_source(*before.asset);
                if (!old)
                    return fail<void>(lfs::ErrorCode::DataLoss, "The previous camera mask is missing.", "Cannot retain the previous DSRC mask for undo", "camera.mask");
                auto shared = old->share();
                if (!shared)
                    return lfs::Status::failure(std::move(shared).error());
                before.payload = std::make_shared<io::project::LazyChunkValue>(std::move(*shared));
            }
            MaskState after{{}, asset, std::make_shared<io::project::LazyChunkValue>(std::move(*value)), {}};
            const auto document = document_;
            const auto apply = [this, origin = document, uuid](const MaskState& state) {
                auto* manager = viewer_.getSceneManager();
                auto* trainer = viewer_.getTrainerManager();
                if (project_write_job_)
                    throw std::runtime_error(LOC("project_cleanup.wait"));
                if (trainerInitialized(trainer))
                    throw std::runtime_error(LOC("image_preview.sam_reset_training"));
                if (project_open_job_ || viewer_.isTrainingStartPending() ||
                    (trainer && !trainer->isDatasetEditable()))
                    throw std::runtime_error(LOC("image_preview.sam_unavailable"));
                const auto document = document_;
                if (!document || !manager || (document != origin && document->project_uuid() != origin->project_uuid()))
                    throw op::HistoryStaleEntryError("Camera-mask edit is no longer applicable");
                auto& scene = manager->getScene();
                auto* node = scene.getNodeByUuid(uuid);
                if (!node || !node->camera)
                    throw op::HistoryStaleEntryError("Camera-mask target is no longer available");
                auto path = state.path;
                std::shared_ptr<const void> owner;
                if (state.asset) {
                    auto payload = state.payload->share();
                    if (!payload)
                        throw op::HistoryCorruptionError(lfs::format_for_developer(payload.error()));
                    auto stored = document->set_dataset_source(*state.asset, std::move(*payload));
                    if (!stored)
                        throw op::HistoryCorruptionError(lfs::format_for_developer(stored.error()));
                    auto materialized = document->resolve_camera_mask(*state.asset);
                    if (!materialized) {
                        (void)document->remove_dataset_source(*state.asset);
                        throw op::HistoryCorruptionError(lfs::format_for_developer(materialized.error()));
                    }
                    path = std::move(materialized->path);
                    owner = std::move(materialized->owner);
                }
                const auto old = node->camera->mask_asset_uuid();
                node->camera->set_mask_path(path, state.asset, std::move(owner));
                if (state.raw.is_valid())
                    node->camera->set_mask_tensor(state.raw);
                node->mask_path = core::path_to_utf8(path);
                if (old && old != state.asset && std::ranges::none_of(scene.getNodes(), [&](const auto* n) {
                        return n && n->camera && n->camera->mask_asset_uuid() == old;
                    }))
                    (void)document->remove_dataset_source(*old);
                scene.notifyMutation(core::Scene::MutationType::CAMERA_MASK_CHANGED);
            };
            class MaskUndo final : public op::UndoEntry {
            public:
                MaskUndo(std::function<void(bool)> apply, size_t bytes) : apply_(std::move(apply)), bytes_(bytes) {}
                void undo() override { apply_(false); }
                void redo() override { apply_(true); }
                std::string name() const override { return LOC("image_preview.mask"); }
                size_t estimatedBytes() const override { return bytes_; }
                DirtyMask dirtyFlags() const override { return DirtyFlag::OVERLAY; }

            private:
                std::function<void(bool)> apply_;
                size_t bytes_;
            };
            const size_t retained = after.payload->size() + (before.payload ? before.payload->size() : 0) +
                                    (before.raw.is_valid() ? before.raw.bytes() : 0);
            auto undo = std::make_unique<MaskUndo>([apply, before, after](bool redo) { apply(redo ? after : before); }, retained);
            undo->redo();
            op::undoHistory().push(std::move(undo));
            return {};
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): convert legacy image I/O and undo exceptions at the project boundary.
            return fail<void>(lfs::ErrorCode::Unavailable, "The image mask could not be applied.", error.what(), "camera.mask");
        }
    }

    void ProjectLifecycle::markSceneMutation(
        const std::uint32_t mutation_flags) {
        cached_project_info_.reset();
        last_mutation_at_ =
            std::chrono::steady_clock::now();
        scene_mutation_serial_.fetch_add(
            1, std::memory_order_acq_rel);
        const auto selection_flag =
            static_cast<std::uint32_t>(
                lfs::core::Scene::MutationType::
                    SELECTION_CHANGED);
        if ((mutation_flags & selection_flag) != 0) {
            selection_mutation_serial_.fetch_add(
                1, std::memory_order_acq_rel);
        }
        if (mutation_flags != 0) {
            scene_dirty_.store(
                true, std::memory_order_release);
        }
        const auto model_flag =
            static_cast<std::uint32_t>(
                lfs::core::Scene::MutationType::
                    MODEL_CHANGED);
        if ((mutation_flags & model_flag) != 0) {
            payload_dirty_.store(
                true, std::memory_order_release);
            payload_mutation_serial_.fetch_add(
                1, std::memory_order_acq_rel);
        }
    }

    void ProjectLifecycle::markSessionChapterCommitted(
        const std::string_view chapter) {
        if (!document_ || !isSessionSoftDirtyChapter(chapter)) {
            return;
        }
        if (chapter == "VIEW") {
            (void)document_->edit_view();
        } else if (chapter == "GUIL") {
            (void)document_->edit_gui_layout();
        } else if (chapter == "EDTR") {
            (void)document_->edit_editor();
        } else if (chapter == "SEQR") {
            (void)document_->edit_sequencer();
        } else if (chapter == "METR") {
            (void)document_->edit_metrics();
        }
        cached_project_info_.reset();
        last_mutation_at_ = std::chrono::steady_clock::now();
    }

    lfs::Result<void>
    ProjectLifecycle::adoptCompletedTrainingSnapshot(
        const TrainingSnapshotAdoption reason) {
#if LFS_BUILD_TRAINER
        if (reason == TrainingSnapshotAdoption::Automatic && training_admission_.test())
            return {};
        auto* trainer = viewer_.getTrainer();
        if (!trainer)
            return {};
        PreparedTrainingSnapshot prepared;
        if (auto result = prepareTrainingSnapshot(trainer->get_project_snapshot_metrics(), reason, prepared); !result)
            return result;
        commitTrainingSnapshot(std::move(prepared));
#endif
        return {};
    }

    template <typename SnapshotMetrics>
    lfs::Result<void>
    ProjectLifecycle::prepareTrainingSnapshot(
        const SnapshotMetrics& metrics, const TrainingSnapshotAdoption reason, PreparedTrainingSnapshot& prepared) {
        prepared.count = adopted_training_snapshot_count_;
        // ForceExit still suppresses adoption. Close-pending
        // only blocks *silent* snapshot adoption (info /
        // hasDirtyProject) so a background trainer write
        // cannot clear the exit gate. Settlement of a
        // GUI-requested training write must still rebase
        // the in-memory document onto the published head.
        if (suppress_training_adoption_ ||
            (application_close_pending_ &&
             reason != TrainingSnapshotAdoption::WriteSettlement)) {
            return {};
        }
        if (metrics.capture.completed_snapshots < prepared.count)
            prepared.count = 0;
        if (metrics.writer_in_flight || metrics.last_path.empty() || metrics.capture.completed_snapshots <= prepared.count)
            return {};
        if (metrics.writer_failed_before_publish || !metrics.last_writer_error.empty()) {
            // Capture can finish before publication fails. The caller still
            // validates the existing master before starting the replacement.
            if (reason == TrainingSnapshotAdoption::BeforeExplicitSave && metrics.writer_failed_before_publish)
                return {};
            // A failed first write has no published head to adopt. The write
            // job reports the error, and the next Save As can retry the bind.
            if (reason == TrainingSnapshotAdoption::BeforeExplicitSave &&
                document_ && !hasSourcePath() &&
                metrics.last_completed_request_id == 0 &&
                metrics.last_failed_request_id > 0) {
                return {};
            }
            return fail<void>(
                lfs::ErrorCode::Unavailable,
                "The latest training project generation failed.",
                metrics.last_writer_error,
                "project.training_snapshot");
        }
        auto opened = ProjectDocument::open(
            metrics.last_path,
            {
                .reader = {},
                .geometry = {},
                .defer_geometry_payloads = true,
            });
        if (!opened)
            return lfs::Status::failure(std::move(opened).error());
        prepared.adopted = true;
        prepared.count = metrics.capture.completed_snapshots;
        if (document_ && document_->source_path() &&
            projectMruPathsEqual(document_->source_path()->lexically_normal(), metrics.last_path.lexically_normal()) &&
            documentMatchesOpenedHead(*document_, *opened))
            return {};
        prepared.path = metrics.last_path;
        prepared.document = std::make_shared<ProjectDocument>(std::move(*opened));
        return {};
    }

    void ProjectLifecycle::commitTrainingSnapshot(PreparedTrainingSnapshot prepared, const bool replacing) {
        if (prepared.adopted)
            resetSaveRecovery();
        // The incoming snapshot service starts its own counter at zero.
        adopted_training_snapshot_count_ = replacing ? 0 : prepared.count;
        if (!prepared.document) {
            if (replacing)
                abandonStoredTrainingSession();
            return;
        }
        const bool adopts_pending_preparation = pending_training_start_ &&
                                                pending_training_write_started_ &&
                                                project_write_purpose_ == ProjectWritePurpose::TrainingExplicitSave &&
                                                pending_training_document_.lock() == document_ &&
                                                pending_training_trainer_generation_ == viewer_.getTrainerManager()->trainerGeneration();
        document_ = std::move(prepared.document);
        epoch_.fetch_add(1, std::memory_order_acq_rel);
        if (adopts_pending_preparation)
            pending_training_document_ = document_;
        last_captured_selection_serial_.reset();
        captured_splat_serials_.clear();
        cached_project_info_.reset();
        cached_bound_checkpoint_iteration_.reset();
        if (replacing)
            abandonStoredTrainingSession();
        else
            clearStoredTrainingSession();
        hydration_.store(
            Hydration::Complete,
            std::memory_order_release);
        hydration_error_.clear();
        try {
            if (!isScratchPath(prepared.path)) {
                {
                    const std::lock_guard lock(
                        settings_mutex_);
                    rememberProject(
                        settings_,
                        document_->project_uuid(),
                        prepared.path);
                }
                if (auto persisted = persistSettings();
                    !persisted) {
                    LOG_WARN(
                        "Training project generation was adopted, but MRU settings failed: {}",
                        developerError(persisted.error()));
                }
            }
        } catch (const std::exception& error) {
            LOG_WARN("Could not update recent projects after snapshot adoption: {}", error.what());
        }
        if (!replacing)
            bindTrainerSnapshotTarget();
    }

    void ProjectLifecycle::
        resetAdoptedSnapshotCountOnServiceRestart(
            const std::uint64_t completed_snapshots) {
        // A new trainer / snapshot service starts this
        // counter at 0. Comparing it with a previous
        // run's adopted count skips the new head.
        if (completed_snapshots <
            adopted_training_snapshot_count_) {
            adopted_training_snapshot_count_ = 0;
        }
    }

    lfs::Result<void>
    ProjectLifecycle::
        adoptSettledTrainerPublishOntoCurrentMaster() {
#if LFS_BUILD_TRAINER
        // Step-boundary / sparsity publishes complete on the
        // trainer writer, not through TrainingExplicitSave.
        // Rebase only a successful append onto the bound master;
        // Save As already rebinds via adopt(true) on settlement.
        auto* trainer = viewer_.getTrainer();
        if (!trainer || !document_ ||
            !document_->source_path()) {
            return {};
        }
        const auto metrics =
            trainer->get_project_snapshot_metrics();
        resetAdoptedSnapshotCountOnServiceRestart(
            metrics.capture.completed_snapshots);
        if (metrics.writer_in_flight ||
            metrics.last_path.empty() || metrics.writer_failed_before_publish ||
            !metrics.last_writer_error.empty()) {
            return {};
        }
        if (metrics.capture.completed_snapshots <=
            adopted_training_snapshot_count_) {
            return {};
        }
        if (!projectMruPathsEqual(
                document_->source_path()
                    ->lexically_normal(),
                metrics.last_path.lexically_normal())) {
            return {};
        }
        return adoptCompletedTrainingSnapshot();

#else
        return {};
#endif
    }

    lfs::Result<void>
    ProjectLifecycle::prepareForEditModeTransition() {
        if (const auto* scene = viewer_.getSceneManager(); scene && !scene->canDetachTrainingMotion()) {
            return fail<void>(lfs::ErrorCode::FailedPrecondition, LOC("training_panel.temporal_edit_unavailable"),
                              "Edit Mode cannot preserve temporal motion when detaching the trainer",
                              "project.temporal_training");
        }
        return prepareForTrainerRelease();
    }

    lfs::Result<ProjectLifecycle::PreparedTrainingSnapshot>
    ProjectLifecycle::prepareTrainerReplacement() {
        if (isTrainingStartPending() || training_write_owner_ || hydrationInFlight() ||
            training_session_restoring_.load(std::memory_order_acquire))
            return fail<PreparedTrainingSnapshot>(lfs::ErrorCode::FailedPrecondition, "Training session is busy.",
                                                  "Training preparation, restore or project write still owns the session", "training.reset");
        PreparedTrainingSnapshot prepared;
#if LFS_BUILD_TRAINER
        if (const auto* trainer = viewer_.getTrainer()) {
            const auto metrics = trainer->get_project_snapshot_metrics();
            if (metrics.request_pending || metrics.writer_failed_before_publish || !metrics.last_writer_error.empty())
                return fail<PreparedTrainingSnapshot>(lfs::ErrorCode::FailedPrecondition,
                                                      "The latest training snapshot is pending or failed.", metrics.last_writer_error, "project.training_snapshot");
            if (auto result = prepareTrainingSnapshot(metrics, TrainingSnapshotAdoption::Automatic, prepared); !result)
                return std::move(result).error();
            if (metrics.capture.completed_snapshots > prepared.count)
                return fail<PreparedTrainingSnapshot>(lfs::ErrorCode::FailedPrecondition,
                                                      "The final training snapshot is not ready yet.", "Unadopted trainer generation", "project.training_snapshot");
        }
#endif
        return prepared;
    }

    lfs::Result<void>
    ProjectLifecycle::prepareForTrainerRelease() {
#if LFS_BUILD_TRAINER
        auto* const trainer = viewer_.getTrainer();
        if (!trainer) {
            return {};
        }
        const auto before =
            trainer->get_project_snapshot_metrics();
        if (training_write_owner_ || before.request_pending) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Wait for the final training snapshot to finish.",
                "The trainer cannot be released while its project writer still owns the next durable generation",
                "project.training_snapshot");
        }
        if (auto adopted =
                adoptCompletedTrainingSnapshot();
            !adopted) {
            return adopted;
        }
        const auto after =
            trainer->get_project_snapshot_metrics();
        if (after.capture.completed_snapshots >
            adopted_training_snapshot_count_) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The final training snapshot is not ready yet.",
                "A completed trainer generation remains unadopted; retaining the trainer prevents stale clean proofs",
                "project.training_snapshot");
        }
        return {};

#else
        return {};
#endif
    }

    lfs::Result<void>
    ProjectLifecycle::synchronizeDocumentFromViewer() {
        return synchronizeDocumentFromViewer(
            DocumentSyncMode::Default);
    }

    lfs::Result<void>
    ProjectLifecycle::synchronizeDocumentFromViewer(
        const DocumentSyncMode mode) try {
        const auto sync_started = std::chrono::steady_clock::now();
        const auto sync_scene_serial = scene_mutation_serial_.load(
            std::memory_order_acquire);
        const auto sync_payload_serial = payload_mutation_serial_.load(
            std::memory_order_acquire);
        auto scene_capture_finished = sync_started;
        auto payload_capture_finished = sync_started;
        auto selection_capture_finished = sync_started;
        if (!document_) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "There is no active project document.",
                "Project lifecycle initialization failed",
                "project.document");
        }
        auto* manager = viewer_.getSceneManager();
        if (!manager) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The scene is not available.",
                "Project capture requires SceneManager",
                "project.scene");
        }
        auto& scene = manager->getScene();

        auto existing_nodes =
            document_->scene_graph().nodes();
        if (!existing_nodes) {
            return lfs::Status::failure(
                std::move(existing_nodes).error());
        }
        const lfs::io::project::CaptureOmitFilter
            omit_filter(scene, {});
        lfs::io::project::ScenePayloadBindings
            bindings;
        for (const auto& record : *existing_nodes) {
            if (record.payload &&
                !omit_filter.omits(record.uuid)) {
                bindings.emplace(
                    record.uuid, *record.payload);
            }
        }

        std::unordered_map<lfs::core::Uuid, lfs::core::Uuid> sequence_frame_owners;
        if (const auto* gui = viewer_.getGuiManager()) {
            for (const auto* clip : gui->sequencerUI().numberedPlyClips()) {
                const auto* container = scene.getNodeByUuid(clip->node_uuid);
                if (!container || omit_filter.omits(container->uuid))
                    continue;
                for (const auto& frame : clip->frames) {
                    const auto* node = scene.getNodeByUuid(frame.node_uuid);
                    if (node && node->parent_id == container->id && !node->payload_diverged &&
                        lfs::io::project::isPortablePlySequenceLocator(lfs::core::path_to_utf8(frame.path.filename())))
                        sequence_frame_owners.emplace(node->uuid, container->uuid);
                }
            }
        }

        const auto training_uuid =
            scene.getTrainingModelNodeUuid();
        std::vector<lfs::core::Uuid>
            omitted_nodes;
        for (const auto* node : scene.getNodes()) {
            if (!node) {
                continue;
            }
            if (node->transient) {
                omitted_nodes.push_back(
                    node->uuid);
                continue;
            }
            if (omit_filter.omits(node->uuid)) {
                continue;
            }
            const bool geometry =
                node->type ==
                    lfs::core::NodeType::SPLAT ||
                node->type ==
                    lfs::core::NodeType::POINTCLOUD ||
                node->type ==
                    lfs::core::NodeType::MESH;
            if (!geometry) {
                continue;
            }
            // A streamed node holds only the drawn tiles, so the project references
            // its source file instead of embedding the current cut.
            if (const auto tileset = manager->tileStreamPath(node->uuid)) {
                std::optional<lfs::core::Uuid> previous;
                if (const auto bound = bindings.find(node->uuid);
                    bound != bindings.end() && bound->second.fourcc == "REFS") {
                    previous = bound->second.reference_uuid;
                }
                auto reference = lfs::io::project::upsert_path_reference(
                    document_->edit_references(), projectRootFor(*document_), *tileset,
                    std::format("tiles3d:{}", node->uuid.to_string()), "tiles3d", previous);
                if (!reference) {
                    return lfs::Status::failure(std::move(reference).error());
                }
                bindings.insert_or_assign(node->uuid, PayloadBinding{.fourcc = "REFS",
                                                                     .instance_uuid = *reference,
                                                                     .reference_uuid = *reference,
                                                                     .source_kind = "tiles3d"});
                if (auto decision = document_->edit_project().upsert_embed_decision(
                        {.uuid = node->uuid,
                         .node_uuid = node->uuid,
                         .payload_fourcc = "REFS",
                         .decision = "external",
                         .reference_uuid = *reference,
                         .reason = "streamed model file"});
                    !decision) {
                    return decision;
                }
                continue;
            }
            const auto existing = bindings.find(node->uuid);
            const auto frame_owner = sequence_frame_owners.find(node->uuid);
            if (node->type == lfs::core::NodeType::SPLAT && node->uuid != training_uuid &&
                frame_owner != sequence_frame_owners.end() &&
                (existing == bindings.end() || existing->second.fourcc == "SEQR")) {
                bindings.insert_or_assign(node->uuid, PayloadBinding{
                                                          .fourcc = "SEQR",
                                                          .instance_uuid = frame_owner->second,
                                                          .source_kind = "ply_sequence_frame"});
                continue;
            }
            if (existing != bindings.end() && existing->second.fourcc == "REFS" &&
                existing->second.source_kind == "tiles3d" &&
                node->payload_hydration == lfs::core::PayloadHydrationState::Loaded) {
                // Reopened without streaming (full detail fit the GPU): embed like any splat.
                existing->second = PayloadBinding{.fourcc = "SPLT",
                                                  .instance_uuid = node->uuid,
                                                  .reference_uuid = std::nullopt,
                                                  .source_kind = "generated"};
                continue;
            }
            if (existing != bindings.end()) {
                if (existing->second.fourcc == "SEQR" && !viewer_.isProjectSessionRestorePending()) {
                    existing->second = PayloadBinding{
                        .fourcc = "SPLT",
                        .instance_uuid = node->uuid,
                        .source_kind = "generated"};
                    continue;
                }
                // Keep the original encoding for view-only saves. Geometry edits
                // must capture the current resident splats instead of reusing the
                // uploaded DSRC bytes and silently losing those edits on reopen.
                if (node->type == lfs::core::NodeType::SPLAT && existing->second.fourcc == "DSRC" &&
                    node->payload_hydration == lfs::core::PayloadHydrationState::Loaded &&
                    (payload_dirty_.load(std::memory_order_acquire) || node->payload_diverged)) {
                    existing->second = PayloadBinding{
                        .fourcc = "SPLT",
                        .instance_uuid = node->uuid,
                        .reference_uuid = std::nullopt,
                        .source_kind = "generated"};
                }
                continue;
            }
            if (node->uuid == training_uuid) {
                if (mode ==
                        DocumentSyncMode::
                            LightTrainingAutosave &&
                    !keepStoredCheckpointChapters()) {
                    omitted_nodes.push_back(
                        node->uuid);
                    continue;
                }
                return fail<void>(
                    lfs::ErrorCode::FailedPrecondition,
                    "The training model needs a safe-point project snapshot.",
                    "A new training node has no CKPT binding; save while the "
                    "trainer is active or after its terminal snapshot",
                    "SCNG.training_model_uuid");
            }
            std::string fourcc;
            std::string source_kind;
            if (node->type ==
                lfs::core::NodeType::SPLAT) {
                fourcc = "SPLT";
                source_kind = "generated";
            } else if (
                node->type ==
                lfs::core::NodeType::POINTCLOUD) {
                fourcc = "PCLD";
                source_kind = "pointcloud";
            } else {
                fourcc = "MESH";
                source_kind = "mesh";
            }
            bindings.emplace(
                node->uuid,
                PayloadBinding{
                    .fourcc = std::move(fourcc),
                    .instance_uuid = node->uuid,
                    .reference_uuid = std::nullopt,
                    .source_kind =
                        std::move(source_kind),
                });
        }

        auto captured_state =
            lfs::io::project::capture_scene_graph_state(
                scene, bindings,
                omitted_nodes);
        if (!captured_state)
            return lfs::Status::failure(std::move(captured_state).error());
        auto collisions = std::move(captured_state->collisions);
        std::unordered_set<lfs::core::Uuid>
            captured_scene_uuids;
        captured_scene_uuids.reserve(captured_state->nodes.size());
        for (const auto& node : captured_state->nodes) {
            captured_scene_uuids.insert(node.uuid);
        }
        const auto old_training_uuid =
            document_->scene_graph().training_model_uuid();
        if (!old_training_uuid) {
            return lfs::Status::failure(
                std::move(old_training_uuid).error());
        }
        // Records round-trip through SCNG exactly, so comparing them replaces
        // serializing both chapters: an unchanged scene skips the rebuild and an
        // edit rewrites only the changed nodes.
        if (captured_state->training_model_uuid != *old_training_uuid) {
            auto captured_scene = lfs::io::project::materialize_scene_graph_chapter(std::move(*captured_state));
            if (!captured_scene) {
                return lfs::Status::failure(
                    std::move(captured_scene).error());
            }
            document_->edit_scene_graph() =
                std::move(*captured_scene);
        } else if (captured_state->nodes != *existing_nodes) {
            if (auto updated = document_->edit_scene_graph().update_nodes(captured_state->nodes); !updated)
                return updated;
        }
        scene_capture_finished = std::chrono::steady_clock::now();
        if (auto synced = lfs::io::project::sync_sfm_observations(
                *document_, lfs::io::project::capture_sfm_observation_cameras(scene));
            !synced) {
            return synced;
        }
        // Entering Edit Mode clears the SCNG training binding. Existing CKPT
        // chapters remain live historical data (not resumable without a
        // binding) and survive saves and compaction.
        if ((mode == DocumentSyncMode::Default ||
             mode == DocumentSyncMode::Autosave) &&
            training_uuid.is_nil()) {
            cached_bound_checkpoint_iteration_.reset();
            clearStoredTrainingSession();
        }
        // Same bookkeeping as the trainer writer after a
        // wholesale SCNG install: drop SPLT/PCLD/MESH/COLV
        // payloads the captured scene no longer binds.
        std::vector<core::Uuid> previous_camera_masks;
        for (const auto& node : *existing_nodes) {
            if (node.camera && node.camera->mask_asset_uuid)
                previous_camera_masks.push_back(*node.camera->mask_asset_uuid);
        }
        document_->remove_geometry_payloads_not_bound_by_scene(previous_camera_masks);
        for (const auto& [uuid, volume] : collisions) {
            if (auto stored = document_->set_collision(uuid, volume); !stored)
                return stored;
        }

        std::unordered_set<lfs::core::Uuid>
            live_splats;
        std::unordered_set<lfs::core::Uuid>
            live_points;
        std::unordered_set<lfs::core::Uuid>
            live_meshes;
        const bool capture_payloads =
            payload_dirty_.load(
                std::memory_order_acquire) ||
            !document_->source_path();

        std::vector<PendingSplatCapture> async_captures;
        if (!viewer_.jobs().anyRunning(
                JobType::ProjectWrite)) {
            for (const auto* node : scene.getNodes()) {
                if (!node || node->type != lfs::core::NodeType::SPLAT ||
                    node->payload_hydration !=
                        lfs::core::PayloadHydrationState::Loaded) {
                    continue;
                }
                const auto binding = bindings.find(node->uuid);
                if (binding == bindings.end() ||
                    binding->second.fourcc != "SPLT") {
                    continue;
                }
                const bool already_present =
                    document_->find_splat(node->uuid) ||
                    std::ranges::any_of(
                        document_->payload_states(),
                        [&](const auto& state) {
                            return state.instance_uuid == node->uuid &&
                                   state.fourcc.to_string() == "SPLT";
                        });
                if (already_present && !capture_payloads) {
                    continue;
                }
                // Scene-graph edits never touch the captured bytes; only a
                // payload mutation since the last capture makes them stale.
                const auto captured = captured_splat_serials_.find(node->uuid);
                if (already_present && captured != captured_splat_serials_.end() &&
                    captured->second >= sync_payload_serial) {
                    continue;
                }

                std::unique_ptr<lfs::core::SplatData> extracted_model;
                const lfs::core::SplatData* model = node->model.get();
                if (!model) {
                    extracted_model = scene.extractConsolidatedNodeModel(
                        node->uuid);
                    model = extracted_model.get();
                }
                if (!model) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "A loaded splat node has no model.",
                        node->uuid.to_string(), "SPLT");
                }
                auto async = lfs::io::project::SplatChapterPayload::
                    start_async_capture(
                        *model,
                        lfs::io::project::SplatSourceKind::Generated,
                        false,
                        mode == DocumentSyncMode::Autosave || mode == DocumentSyncMode::LightTrainingAutosave
                            ? lfs::io::project::SplatCaptureFallback::Defer
                            : lfs::io::project::SplatCaptureFallback::Synchronous);
                if (!async) {
                    // Keep snapshots already queued: the existing worker installs
                    // this partial batch before the next autosave retries the rest.
                    if (!async_captures.empty() &&
                        async.error().retryability() == lfs::Retryability::RetryableWithBackoff) {
                        break;
                    }
                    return lfs::Status::failure(std::move(async).error());
                } else if (*async) {
                    async_captures.push_back({
                        .uuid = node->uuid,
                        .payload_serial = sync_payload_serial,
                        .capture = std::move(*async),
                    });
                }
            }
        }
        if (!async_captures.empty()) {
            if (auto started = startAsyncSplatCaptures(
                    std::move(async_captures), sync_scene_serial);
                !started) {
                return started;
            }
            // Autosave resumes on the next viewer maintenance tick after the
            // posted worker settlement. Explicit callers join the same worker
            // below and then repeat synchronization.
            if (mode == DocumentSyncMode::Autosave ||
                mode == DocumentSyncMode::LightTrainingAutosave) {
                return {};
            }
            joinPendingWrite();
            if (!last_project_write_error_.empty()) {
                return fail<void>(
                    last_project_write_error_code_.value_or(
                        lfs::ErrorCode::Unavailable),
                    "The geometry snapshot could not be captured.",
                    last_project_write_error_, "project.capture");
            }
            return synchronizeDocumentFromViewer(mode);
        }

        for (const auto* node : scene.getNodes()) {
            if (!node) {
                continue;
            }
            const auto binding =
                bindings.find(node->uuid);
            if (binding == bindings.end()) {
                continue;
            }
            const auto& fourcc =
                binding->second.fourcc;
            if (fourcc == "SPLT") {
                live_splats.insert(node->uuid);
            } else if (fourcc == "PCLD") {
                live_points.insert(node->uuid);
            } else if (fourcc == "MESH") {
                live_meshes.insert(node->uuid);
            } else {
                continue;
            }
            const bool already_present =
                (fourcc == "SPLT" &&
                 document_->find_splat(node->uuid)) ||
                (fourcc == "PCLD" &&
                 document_->find_point_cloud(
                     node->uuid)) ||
                (fourcc == "MESH" &&
                 document_->find_mesh(node->uuid)) ||
                std::ranges::any_of(
                    document_->payload_states(),
                    [&](const auto& state) {
                        return state.instance_uuid ==
                                   node->uuid &&
                               state.fourcc.to_string() ==
                                   fourcc;
                    });
            const auto captured_splat = captured_splat_serials_.find(node->uuid);
            const bool splat_already_captured =
                fourcc == "SPLT" && already_present &&
                captured_splat != captured_splat_serials_.end() &&
                // Scene-graph edits can advance the scene serial while a capture
                // finishes. Its bytes are still current when no payload mutation
                // followed, and its provenance must still be recorded.
                (captured_splat->second >= sync_payload_serial || !capture_payloads);
            // An async capture has already installed the SPLT bytes, but its
            // provenance is still registered by this synchronization pass.
            // Do not let the clean-payload fast path skip that metadata.
            if (already_present && !capture_payloads &&
                !splat_already_captured) {
                continue;
            }
            if (node->payload_hydration !=
                lfs::core::PayloadHydrationState::Loaded) {
                if (!already_present) {
                    return fail<void>(
                        lfs::ErrorCode::FailedPrecondition,
                        "An unloaded node has no clean project payload.",
                        std::format(
                            "{} node {} cannot be written as empty",
                            fourcc, node->uuid.to_string()),
                        "project.partial_save");
                }
                continue;
            }

            if (splat_already_captured) {
                // The payload was installed by the posted capture settlement.
            } else if (fourcc == "SPLT") {
                std::unique_ptr<lfs::core::SplatData>
                    extracted_model;
                const lfs::core::SplatData* model =
                    node->model.get();
                if (!model) {
                    extracted_model =
                        scene.extractConsolidatedNodeModel(
                            node->uuid);
                    model = extracted_model.get();
                }
                if (!model) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "A loaded splat node has no model.",
                        node->uuid.to_string(),
                        "SPLT");
                }
                auto payload =
                    lfs::io::project::
                        SplatChapterPayload::capture(
                            *model,
                            lfs::io::project::
                                SplatSourceKind::Generated,
                            false);
                if (!payload) {
                    return lfs::Status::failure(
                        std::move(payload).error());
                }
                if (auto set =
                        document_->set_splat(
                            node->uuid,
                            std::move(*payload));
                    !set) {
                    return set;
                }
                // The synchronous fallback (CPU models, no VRAM headroom) is
                // recorded too, so it does not repeat on every autosave.
                captured_splat_serials_[node->uuid] = sync_payload_serial;
            } else if (fourcc == "PCLD") {
                if (!node->point_cloud) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "A loaded point-cloud node has no payload.",
                        node->uuid.to_string(),
                        "PCLD");
                }
                if (auto set =
                        document_->set_point_cloud(
                            node->uuid,
                            lfs::io::project::
                                PointCloudPayload::capture(
                                    *node->point_cloud));
                    !set) {
                    return set;
                }
            } else if (fourcc == "MESH") {
                if (!node->mesh) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "A loaded mesh node has no payload.",
                        node->uuid.to_string(),
                        "MESH");
                }
                if (auto set =
                        document_->set_mesh(
                            node->uuid,
                            lfs::io::project::
                                MeshPayload(node->mesh));
                    !set) {
                    return set;
                }
            }
            auto provenance =
                payloadProvenance(
                    *manager, *node, fourcc);
            if (!provenance) {
                return lfs::Status::failure(
                    std::move(provenance).error());
            }
            auto& project =
                document_->edit_project();
            if (auto decision =
                    project.upsert_embed_decision(
                        {
                            .uuid = node->uuid,
                            .node_uuid = node->uuid,
                            .payload_fourcc = fourcc,
                            .decision = "embedded",
                            .reference_uuid =
                                std::nullopt,
                            .reason =
                                "project-owned scene payload",
                        });
                !decision) {
                return decision;
            }
            if (auto recorded =
                    project
                        .upsert_embedded_payload_provenance(
                            *provenance);
                !recorded) {
                return recorded;
            }
        }
        for (const auto& uuid :
             document_->splat_uuids()) {
            if (!live_splats.contains(uuid)) {
                static_cast<void>(
                    document_->remove_splat(uuid));
            }
        }
        for (const auto& uuid :
             document_->point_cloud_uuids()) {
            if (!live_points.contains(uuid)) {
                static_cast<void>(
                    document_->remove_point_cloud(
                        uuid));
            }
        }
        for (const auto& uuid :
             document_->mesh_uuids()) {
            if (!live_meshes.contains(uuid)) {
                static_cast<void>(
                    document_->remove_mesh(uuid));
            }
        }
        payload_capture_finished = std::chrono::steady_clock::now();

        const bool all_geometry_loaded =
            std::ranges::all_of(
                scene.getNodes(), [](const auto* node) {
                    if (!node) {
                        return true;
                    }
                    const bool geometry =
                        node->type ==
                            lfs::core::NodeType::SPLAT ||
                        node->type ==
                            lfs::core::NodeType::
                                POINTCLOUD ||
                        node->type ==
                            lfs::core::NodeType::MESH;
                    return !geometry ||
                           node->payload_hydration ==
                               lfs::core::
                                   PayloadHydrationState::
                                       Loaded;
                });
        const auto selection_serial =
            selection_mutation_serial_.load(
                std::memory_order_acquire);
        const bool automatic_save =
            mode == DocumentSyncMode::Autosave ||
            mode == DocumentSyncMode::
                        LightTrainingAutosave;
        const auto live_selected_nodes =
            selectedNodeUuids(viewer_);
        // Node selection does not bump
        // selection_mutation_serial_.
        const bool skip_selection_capture =
            automatic_save &&
            last_captured_selection_serial_ ==
                selection_serial &&
            sameUuidSet(
                live_selected_nodes,
                document_->selection()
                    .selected_node_uuids());
        if (!skip_selection_capture) {
            auto captured_selection =
                lfs::io::project::
                    capture_selection_chapter(
                        scene, live_selected_nodes,
                        omitted_nodes);
            if (!captured_selection) {
                return lfs::Status::failure(
                    std::move(captured_selection)
                        .error());
            }
            lfs::io::project::SelectionChapter
                selection =
                    all_geometry_loaded
                        ? std::move(*captured_selection)
                        : document_->selection();
            if (!all_geometry_loaded) {
                if (auto groups = selection.set_groups(
                        captured_selection->groups(),
                        captured_selection
                            ->active_group_id(),
                        captured_selection
                            ->next_group_id());
                    !groups) {
                    return groups;
                }
                if (auto selected_result =
                        selection
                            .set_selected_node_uuids(
                                captured_selection
                                    ->selected_node_uuids());
                    !selected_result) {
                    return selected_result;
                }

                for (const auto* node :
                     scene.getNodes()) {
                    if (!node) {
                        continue;
                    }
                    const bool geometry =
                        node->type ==
                            lfs::core::NodeType::SPLAT ||
                        node->type ==
                            lfs::core::NodeType::
                                POINTCLOUD ||
                        node->type ==
                            lfs::core::NodeType::MESH;
                    if (!geometry) {
                        continue;
                    }
                    if (node->payload_hydration !=
                        lfs::core::
                            PayloadHydrationState::
                                Loaded) {
                        continue;
                    }
                    static_cast<void>(
                        selection.remove_slice(
                            node->uuid,
                            lfs::core::
                                SelectionDomain::Splat));
                    static_cast<void>(
                        selection.remove_slice(
                            node->uuid,
                            lfs::core::
                                SelectionDomain::
                                    PointCloud));
                    for (const auto& slice :
                         captured_selection->slices()) {
                        if (slice.node_uuid ==
                            node->uuid) {
                            if (auto upsert =
                                    selection.upsert_slice(
                                        slice);
                                !upsert) {
                                return upsert;
                            }
                        }
                    }
                }
                const auto old_slices =
                    selection.slices();
                for (const auto& slice :
                     old_slices) {
                    if (!captured_scene_uuids.contains(
                            slice.node_uuid)) {
                        static_cast<void>(
                            selection.remove_slice(
                                slice.node_uuid,
                                slice.domain));
                    }
                }
            }
            auto old_selection =
                lfs::io::project::
                    encode_selection_chapter(
                        document_->selection());
            auto new_selection =
                lfs::io::project::
                    encode_selection_chapter(
                        selection);
            if (!old_selection) {
                return lfs::Status::failure(
                    std::move(old_selection).error());
            }
            if (!new_selection) {
                return lfs::Status::failure(
                    std::move(new_selection).error());
            }
            if (!sameBytes(
                    *old_selection, *new_selection)) {
                document_->edit_selection() =
                    std::move(selection);
            }
            last_captured_selection_serial_ =
                selection_serial;
        }
        selection_capture_finished = std::chrono::steady_clock::now();

        const auto project_root =
            projectRootFor(*document_);
        auto staged_references =
            document_->references();
        if (auto* parameters =
                viewer_.getParameterManager()) {
            auto snapshot =
                parameters
                    ->capturePendingProjectState();
            if (!snapshot) {
                return lfs::Status::failure(
                    std::move(snapshot).error());
            }
            auto dataset_path = loadedDatasetPath();
#if LFS_BUILD_TRAINER
            if (const auto* trainer = viewer_.getTrainer(); trainer && trainer->getParams().temporal_training)
                dataset_path = trainer->getParams().dataset.data_path;
#endif
            lfs::training::absolutize_dataset_path_for_snapshot(
                dataset_path);
            if (!dataset_path.empty()) {
                snapshot->dataset.data_path =
                    dataset_path;

                auto staged_project =
                    document_->project();
                std::optional<lfs::core::Uuid>
                    existing;
                if (const auto current =
                        staged_project
                            .dataset_reference();
                    current && *current) {
                    existing = **current;
                }
                const auto dataset_ref_path =
                    projectDatasetReferencePath(dataset_path, viewer_.getSceneManager());
                auto minted =
                    lfs::io::project::
                        upsert_path_reference(
                            staged_references,
                            project_root,
                            dataset_ref_path,
                            "dataset", "dataset",
                            existing);
                if (!minted) {
                    return lfs::Status::failure(
                        std::move(minted).error());
                }
                if (auto set =
                        staged_project
                            .set_dataset_reference(
                                *minted);
                    !set) {
                    return set;
                }
#if LFS_BUILD_TRAINER
                if (const auto* trainer = viewer_.getTrainer()) {
                    if (auto captured = captureTrainingInitialization(
                            staged_project, staged_references, project_root, scene, trainer->getParams().init_path);
                        !captured) {
                        return captured;
                    }
                }
#endif
                if (!sameBytes(
                        document_->project()
                            .to_bytes(),
                        staged_project.to_bytes())) {
                    document_->edit_project() =
                        std::move(staged_project);
                }
            }
            mintParameterPathReferences(
                staged_references, project_root,
                *snapshot);
            auto staged_parameters =
                document_->parameters();
            if (auto set =
                    staged_parameters.set_snapshot(
                        *snapshot);
                !set) {
                return set;
            }
            if (!sameBytes(
                    document_->parameters().to_bytes(),
                    staged_parameters.to_bytes())) {
                document_->edit_parameters() =
                    std::move(staged_parameters);
            }
        }

        // The prepared session remains authoritative until both GUI restore
        // gates have installed it. Capturing the still-default live owners
        // here would falsely dirty a read-only project and an early save or
        // close would permanently replace clean GUIL/VIEW/EDTR/SEQR/METR
        // chapters with those defaults.
        if (!viewer_.isProjectSessionRestorePending()) {
            auto session =
                viewer_.captureProjectSession(
                    &staged_references, project_root,
                    omitted_nodes);
            if (!session) {
                return lfs::Status::failure(
                    std::move(session).error());
            }
            captured_shader_token_ = session->shader_token;
            if (!sameBytes(document_->shaders().to_bytes(), session->shaders.to_bytes()))
                document_->edit_shaders() = std::move(session->shaders);
            if (!sameBytes(
                    document_->gui_layout().to_bytes(),
                    session->gui_layout.to_bytes())) {
                document_->edit_gui_layout() =
                    std::move(session->gui_layout);
            }
            if (!sameBytes(
                    document_->view().to_bytes(),
                    session->view.to_bytes())) {
                document_->edit_view() =
                    std::move(session->view);
            }
            if (!sameBytes(
                    document_->editor().to_bytes(),
                    session->editor.to_bytes())) {
                document_->edit_editor() =
                    std::move(session->editor);
            }
            if (!sameBytes(
                    document_->sequencer().to_bytes(),
                    session->sequencer.to_bytes())) {
                document_->edit_sequencer() =
                    std::move(session->sequencer);
            }
            if (!sameBytes(
                    document_->nodes().to_bytes(),
                    session->nodes.to_bytes())) {
                document_->edit_nodes() = std::move(session->nodes);
            }
            auto current_metrics =
                document_->metrics().to_bytes();
            auto captured_metrics =
                session->metrics.to_bytes();
            if (!current_metrics) {
                return lfs::Status::failure(
                    std::move(current_metrics).error());
            }
            if (!captured_metrics) {
                return lfs::Status::failure(
                    std::move(captured_metrics).error());
            }
            if (!sameBytes(
                    *current_metrics,
                    *captured_metrics)) {
                document_->edit_metrics() =
                    std::move(session->metrics);
            }
        }
        if (!sameBytes(
                document_->references().to_bytes(),
                staged_references.to_bytes())) {
            document_->edit_references() =
                std::move(staged_references);
        }

        const auto sync_scene_serial_end = scene_mutation_serial_.load(
            std::memory_order_acquire);
        scene_dirty_.store(
            sync_scene_serial_end != sync_scene_serial,
            std::memory_order_release);
        payload_dirty_.store(
            sync_scene_serial_end != sync_scene_serial,
            std::memory_order_release);
        const auto sync_finished = std::chrono::steady_clock::now();
        LOG_DEBUG(
            "Project document synchronization stages: mode={} scene_capture={:.3f} ms payload_capture={:.3f} ms selection_capture={:.3f} ms metadata_capture={:.3f} ms total={:.3f} ms",
            static_cast<int>(mode),
            std::chrono::duration<double, std::milli>(
                scene_capture_finished - sync_started)
                .count(),
            std::chrono::duration<double, std::milli>(
                payload_capture_finished - scene_capture_finished)
                .count(),
            std::chrono::duration<double, std::milli>(
                selection_capture_finished - payload_capture_finished)
                .count(),
            std::chrono::duration<double, std::milli>(
                sync_finished - selection_capture_finished)
                .count(),
            std::chrono::duration<double, std::milli>(
                sync_finished - sync_started)
                .count());
        return {};
    } catch (const std::exception& error) {
        // LFS-CENSUS-OK(empty-catch): capture failures settle the save request, never the frame loop.
        const bool exhausted = dynamic_cast<const std::bad_alloc*>(&error) || dynamic_cast<const std::length_error*>(&error);
        return fail<void>(exhausted ? lfs::ErrorCode::ResourceExhausted : lfs::ErrorCode::InvalidArgument,
                          "The project could not be captured.", error.what(), "project.capture");
    }

    lfs::Result<std::vector<std::byte>>
    ProjectLifecycle::capturePreviewPng() const {
        if (!viewer_.isOnViewerThread()) {
            LOG_ERROR(
                "capturePreviewPng called off the viewer thread; skipping viewport capture");
            return fail<std::vector<std::byte>>(
                lfs::ErrorCode::FailedPrecondition,
                "The viewport preview is unavailable off the viewer thread.",
                "Preview capture must be requested on the viewer thread",
                "THMB.thread");
        }
        auto captured = lfs::vis::capture_viewport_render();
        if (!captured || !captured->image) {
            // THMB is optional.  A new or otherwise frame-less project must
            // still be saveable; for an existing project, an empty span also
            // carries the previous preview forward.
            LOG_WARN("Viewport preview is unavailable; saving without regenerating THMB");
            return std::vector<std::byte>{};
        }
        auto image =
            captured->image->clone()
                .to(lfs::core::Device::CPU)
                .to(lfs::core::DataType::Float32);
        if (image.ndim() == 4) {
            image = image.squeeze(0);
        }
        if (image.ndim() != 3) {
            return fail<std::vector<std::byte>>(
                lfs::ErrorCode::DataLoss,
                "The viewport preview has an unsupported tensor shape.",
                "THMB capture requires a 3D image tensor",
                "THMB.tensor");
        }
        const auto layout =
            lfs::rendering::detectImageLayout(image);
        if (layout ==
            lfs::rendering::ImageLayout::CHW) {
            image = image.permute({1, 2, 0});
        } else if (
            layout ==
            lfs::rendering::ImageLayout::Unknown) {
            return fail<std::vector<std::byte>>(
                lfs::ErrorCode::DataLoss,
                "The viewport preview has an unsupported layout.",
                "THMB capture requires HWC or CHW",
                "THMB.tensor");
        }
        image =
            (image.clamp(0, 1) * 255.0f)
                .to(lfs::core::DataType::UInt8)
                .contiguous();
        const int source_height =
            static_cast<int>(image.shape()[0]);
        const int source_width =
            static_cast<int>(image.shape()[1]);
        const int channels =
            static_cast<int>(image.shape()[2]);
        if (source_width <= 0 || source_height <= 0 ||
            channels < 1 || channels > 4) {
            return fail<std::vector<std::byte>>(
                lfs::ErrorCode::DataLoss,
                "The viewport preview dimensions are invalid.",
                std::format(
                    "{}x{}x{}", source_width,
                    source_height, channels),
                "THMB.tensor");
        }
        constexpr int LONG_EDGE = 256;
        const double scale =
            std::min(
                1.0,
                static_cast<double>(LONG_EDGE) /
                    std::max(source_width,
                             source_height));
        const int width =
            std::max(
                1, static_cast<int>(
                       std::lround(
                           source_width * scale)));
        const int height =
            std::max(
                1, static_cast<int>(
                       std::lround(
                           source_height * scale)));
        const auto* source =
            image.ptr<std::uint8_t>();
        std::vector<std::uint8_t> resized(
            static_cast<std::size_t>(width) *
            height * channels);
        for (int y = 0; y < height; ++y) {
            const int source_y =
                std::min(
                    source_height - 1,
                    y * source_height / height);
            for (int x = 0; x < width; ++x) {
                const int source_x =
                    std::min(
                        source_width - 1,
                        x * source_width / width);
                std::memcpy(
                    resized.data() +
                        (static_cast<std::size_t>(y) *
                             width +
                         x) *
                            channels,
                    source +
                        (static_cast<std::size_t>(
                             source_y) *
                             source_width +
                         source_x) *
                            channels,
                    static_cast<std::size_t>(
                        channels));
            }
        }
        std::vector<std::byte> png;
        if (!stbi_write_png_to_func(
                pngWriteCallback, &png, width, height,
                channels, resized.data(),
                width * channels)) {
            return fail<std::vector<std::byte>>(
                lfs::ErrorCode::Unavailable,
                "The project preview could not be encoded.",
                "stbi_write_png_to_func failed", "THMB");
        }
        return png;
    }

    lfs::Result<void>
    ProjectLifecycle::save(
        const bool regenerate_preview) {
        if (close_save_state_.load(
                std::memory_order_acquire) ==
            CloseSaveState::Saving) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "A project save is already in progress.",
                "Only one project save may run at a time",
                "project.save");
        }
        if (hydration_.load(std::memory_order_acquire) ==
            Hydration::Failed) {
            return lfs::Status::failure(
                failedHydrationWriteError(hydration_error_));
        }
        if (pending_explicit_save_regenerate_preview_) {
            return {};
        }
        if (!document_ ||
            !document_->source_path() ||
            isScratchBoundSession()) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "This project has no path; use Save As.",
                "An untitled project cannot be appended in place",
                "project.path");
        }
        if (queueExplicitSaveIfTrainerWriterInFlight(regenerate_preview)) {
            return {};
        }
        if (queueExplicitSaveIfNonWaitableProjectWriteInFlight(
                regenerate_preview)) {
            return {};
        }
        if (auto waited =
                waitOutBackgroundAutosaveForExplicitSave();
            !waited) {
            return waited;
        }
        if (auto rebased = rebaseOntoCurrentMasterHead();
            !rebased) {
            if (queueExplicitSaveIfTrainerWriterInFlight(regenerate_preview)) {
                return {};
            }
            return rebased;
        }
#if LFS_BUILD_TRAINER
        if (auto trainer = viewer_.getTrainerManager() ? viewer_.getTrainerManager()->retainTrainerForProjectWrite() : nullptr;
            trainer &&
            (viewer_.getTrainerManager()->hasLiveTrainingThread() ||
             trainer->can_flush_project_snapshot()) &&
            (viewer_.getTrainerManager()->isTrainingActive() ||
             viewer_.getTrainerManager()->isCompletionPending())) {
            if (viewer_.getTrainerManager()->isPublishingFinalSnapshot()) {
                return fail<void>(
                    lfs::ErrorCode::FailedPrecondition,
                    "Wait for training completion before saving.",
                    "The trainer is still publishing its final snapshot",
                    "project.training");
            }
            return startLiveTrainingSnapshotWrite(
                ProjectWritePurpose::
                    TrainingExplicitSave,
                regenerate_preview);
        }
#endif
        if (canFlushFinishedTrainerSnapshot()) {
            return startLiveTrainingSnapshotWrite(
                ProjectWritePurpose::
                    TrainingExplicitSave,
                regenerate_preview);
        }
        if (auto synchronized =
                synchronizeDocumentFromViewer();
            !synchronized) {
            return lfs::Status::failure(
                std::move(synchronized).error());
        }
        auto preview = explicitSavePreviewPng(regenerate_preview);
        if (!preview) {
            return lfs::Status::failure(
                std::move(preview).error());
        }
        const auto destination =
            recovered_master_path_
                .value_or(
                    *document_->source_path());
        const auto purpose =
            recovered_master_path_
                ? ProjectWritePurpose::SaveAs
                : ProjectWritePurpose::
                      ExplicitSave;
        auto started = startDocumentWrite(
            purpose, document_, destination,
            ProjectDocumentSaveOptions{
                .commit =
                    {
                        .kind =
                            recovered_master_path_
                                ? lfs::io::project::
                                      CommitKind::Recovered
                                : lfs::io::project::
                                      CommitKind::Explicit,
                        .commit_uuid =
                            lfs::core::
                                generate_uuid_v4(),
                        .snapshot_uuid = {},
                        .wallclock_unix_ns =
                            unixTimeNs(),
                        .extra_reader_capabilities =
                            {},
                        .extra_writer_capabilities =
                            {},
                    },
                .file_uuid =
                    lfs::core::generate_uuid_v4(),
                .index_compression =
                    lfs::io::project::
                        IndexCompression::Zstd,
                .disk_reserve_bytes =
                    64ull * 1024 * 1024,
                .preview_png = *preview,
                .writer_lock_lease =
                    recovery_session_
                        ? std::optional{
                              recovery_session_
                                  ->writer_lock()}
                        : std::nullopt,
            });
        if (!started) {
            return started;
        }
        project_write_intent_.regenerate_preview = regenerate_preview;
        close_save_state_.store(
            CloseSaveState::Idle,
            std::memory_order_release);
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::saveAs(
        const std::filesystem::path& path,
        const bool regenerate_preview,
        const bool allow_existing_destination_replacement,
        const bool fresh_training_start) {
        if (close_save_state_.load(
                std::memory_order_acquire) ==
            CloseSaveState::Saving) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "A project save is already in progress.",
                "Only one project save may run at a time",
                "project.save");
        }
        if (auto waited =
                waitOutBackgroundAutosaveForExplicitSave();
            !waited) {
            return waited;
        }
        if (auto rebased = rebaseOntoCurrentMasterHead();
            !rebased) {
            return rebased;
        }
        auto normalized =
            normalizedProjectPath(path);
        if (!normalized) {
            return lfs::Status::failure(
                std::move(normalized).error());
        }
        const SaveIntent intent{.destination = *normalized, .save_as = true, .regenerate_preview = regenerate_preview, .replace_approved = allow_existing_destination_replacement, .fresh_training_start = fresh_training_start};
        lfs::core::Uuid save_as_project_uuid;
        const auto current_project_path =
            recovered_master_path_
                ? recovered_master_path_
                : document_->source_path();
        if (hasSourcePath() &&
            current_project_path &&
            current_project_path
                    ->lexically_normal() !=
                normalized->lexically_normal()) {
            save_as_project_uuid =
                lfs::core::generate_uuid_v4();
        }
#if LFS_BUILD_TRAINER
        if (auto trainer = viewer_.getTrainerManager() ? viewer_.getTrainerManager()->retainTrainerForProjectWrite() : nullptr;
            trainer &&
            (viewer_.getTrainerManager()->hasLiveTrainingThread() ||
             trainer->can_flush_project_snapshot()) &&
            (viewer_.getTrainerManager()->isTrainingActive() ||
             viewer_.getTrainerManager()->isCompletionPending() ||
             canFlushFinishedTrainerSnapshot())) {
            if (viewer_.getTrainerManager()->isPublishingFinalSnapshot()) {
                return fail<void>(
                    lfs::ErrorCode::FailedPrecondition,
                    "Wait for training completion before saving.",
                    "The trainer is still publishing its final snapshot",
                    "project.training");
            }
            auto context =
                captureTrainingDocumentContext(
                    viewer_, *document_,
                    recovered_master_path_
                        ? lfs::io::project::
                              CommitKind::Recovered
                        : lfs::io::project::
                              CommitKind::Explicit,
                    payload_dirty_.load(
                        std::memory_order_acquire),
                    recovery_session_ &&
                            recovered_master_path_ &&
                            normalized->lexically_normal() ==
                                recovered_master_path_
                                    ->lexically_normal()
                        ? std::optional{
                              recovery_session_
                                  ->writer_lock()}
                        : std::nullopt);
            if (!context) {
                return lfs::Status::failure(
                    std::move(context).error());
            }
            context->allow_existing_destination_replacement =
                allow_existing_destination_replacement;
            captured_shader_token_ = context->shader_token;
            context->save_as_project_uuid =
                save_as_project_uuid;
            auto preview = explicitSavePreviewPng(regenerate_preview);
            if (!preview) {
                return lfs::Status::failure(
                    std::move(preview).error());
            }
            const auto request_id =
                trainer
                    ->request_project_save(
                        *normalized,
                        std::move(*preview),
                        std::move(*context));
            if (!viewer_.getTrainerManager()
                     ->hasLiveTrainingThread() &&
                trainer->can_flush_project_snapshot()) {
                trainer
                    ->consume_requested_project_snapshot(
                        trainer
                            ->project_snapshot_iteration());
            }
            auto started = startTrainingWrite(
                ProjectWritePurpose::
                    TrainingExplicitSave,
                request_id, *normalized,
                document_->dirty_epoch(),
                scene_mutation_serial_.load(
                    std::memory_order_acquire));
            if (started)
                project_write_intent_ = intent;
            return started;
        }
#endif
        if (auto synchronized =
                synchronizeDocumentFromViewer();
            !synchronized) {
            return lfs::Status::failure(
                std::move(synchronized).error());
        }
        std::vector<lfs::core::Uuid> excluded_checkpoints;
        if (fresh_training_start) {
            excluded_checkpoints =
                document_->checkpoint_uuids();
        }
        auto preview = explicitSavePreviewPng(regenerate_preview);
        if (!preview) {
            return lfs::Status::failure(
                std::move(preview).error());
        }
        auto started = startDocumentWrite(
            ProjectWritePurpose::SaveAs,
            document_, *normalized,
            ProjectDocumentSaveOptions{
                .commit =
                    {
                        .kind =
                            recovered_master_path_
                                ? lfs::io::project::
                                      CommitKind::Recovered
                                : lfs::io::project::
                                      CommitKind::Explicit,
                        .commit_uuid =
                            lfs::core::
                                generate_uuid_v4(),
                        .snapshot_uuid = {},
                        .wallclock_unix_ns =
                            unixTimeNs(),
                        .extra_reader_capabilities =
                            {},
                        .extra_writer_capabilities =
                            {},
                    },
                .file_uuid =
                    lfs::core::generate_uuid_v4(),
                .save_as_project_uuid =
                    save_as_project_uuid,
                .save_as_excluded_checkpoints =
                    std::move(excluded_checkpoints),
                .index_compression =
                    lfs::io::project::
                        IndexCompression::Zstd,
                .disk_reserve_bytes =
                    64ull * 1024 * 1024,
                .allow_existing_destination_replacement =
                    allow_existing_destination_replacement,
                .preview_png = *preview,
                .remove_preview = fresh_training_start,
                .omit_metrics = fresh_training_start,
                .writer_lock_lease =
                    recovery_session_ &&
                            recovered_master_path_ &&
                            normalized->lexically_normal() ==
                                recovered_master_path_
                                    ->lexically_normal()
                        ? std::optional{
                              recovery_session_
                                  ->writer_lock()}
                        : std::nullopt,
            });
        if (!started) {
            return started;
        }
        project_write_intent_ = intent;
        close_save_state_.store(
            CloseSaveState::Idle,
            std::memory_order_release);
        return {};
    }

    lfs::Result<ProjectOpenOutcome>
    ProjectLifecycle::open(
        const std::filesystem::path& path,
        const ProjectSwitchDisposition disposition) {
        const auto open_started =
            std::chrono::steady_clock::now();
        project_open_started_at_ = open_started;
        project_first_render_pending_ = false;
        recovery_prompt_pending_ = false;
        if (auto preflight =
                preflightSwitch(disposition);
            !preflight) {
            return std::move(preflight).error();
        }
        if (viewer_.jobs().anyRunning(
                JobType::ProjectWrite)) {
            return fail<ProjectOpenOutcome>(
                lfs::ErrorCode::FailedPrecondition,
                "A project write is still running.",
                "Wait for save, autosave, or compaction before opening another project",
                "project.job");
        }
        const auto preflight_finished =
            std::chrono::steady_clock::now();
        auto normalized =
            normalizedProjectPath(path);
        if (!normalized) {
            return std::move(normalized).error();
        }
        const auto normalized_at =
            std::chrono::steady_clock::now();
        const bool opening_scratch =
            isScratchPath(*normalized);
        auto inspection =
            opening_scratch
                ? lfs::io::project::
                      inspect_scratch_autosave(
                          *normalized,
                          {.verify_payloads = false})
                : lfs::io::project::
                      inspect_autosave_recovery(
                          *normalized,
                          {},
                          {.verify_payloads = false});
        if (!inspection) {
            return std::move(inspection).error();
        }
        const auto recovery_inspected_at =
            std::chrono::steady_clock::now();
        const auto previous_autosave_sequence =
            autosave_sequence_;
        autosave_sequence_ =
            std::max(
                autosave_sequence_,
                inspection
                    ->autosave_sequence);
        if (inspection->disposition ==
                lfs::io::project::
                    RecoveryDisposition::Offer &&
            inspection->selected_path) {
            RecoveryCandidate candidate{
                .master_path =
                    opening_scratch
                        ? std::filesystem::path{}
                        : *normalized,
                .selected_path =
                    inspection->selected_path
                        ->lexically_normal(),
                .autosave_sequence =
                    inspection->autosave_sequence,
                .commit_uuid =
                    inspection->commit_uuid,
                .snapshot_uuid =
                    inspection->snapshot_uuid,
                .wallclock_unix_ns =
                    inspection->wallclock_unix_ns,
                .untitled_scratch = opening_scratch ||
                                    inspection
                                        ->untitled_scratch,
            };
            const DeclinedRecoveryIdentity
                offered_identity{
                    .sidecar_path =
                        candidate.selected_path,
                    .autosave_sequence =
                        candidate.autosave_sequence,
                    .commit_uuid =
                        candidate.commit_uuid,
                };
            if (isRecoveryDismissed(
                    offered_identity)) {
                if (candidate.untitled_scratch) {
                    return collisionSwitchPending() ? ProjectOpenOutcome::Deferred : ProjectOpenOutcome::Opened;
                }
                auto opened = openMaster(
                    *normalized, disposition);
                if (!opened) {
                    return std::move(opened).error();
                }
                return collisionSwitchPending() ? ProjectOpenOutcome::Deferred : ProjectOpenOutcome::Opened;
            }
            // The offered sidecar is the unsaved state
            // the user just authorized discarding for
            // this project. Prompting Recover? right
            // after Discard? is the #1641 confusion.
            // Do not set declined_recovery_ here:
            // openMaster's discard cleanup deletes the
            // sidecar instead.
            const auto current_master =
                recovered_master_path_
                    ? recovered_master_path_
                    : (document_
                           ? document_->source_path()
                           : std::nullopt);
            if (!candidate.untitled_scratch &&
                disposition ==
                    ProjectSwitchDisposition::
                        DiscardChanges &&
                current_master &&
                current_master->lexically_normal() ==
                    normalized->lexically_normal()) {
                auto opened = openMaster(
                    *normalized, disposition);
                if (!opened) {
                    return std::move(opened).error();
                }
                return collisionSwitchPending() ? ProjectOpenOutcome::Deferred : ProjectOpenOutcome::Opened;
            }
            auto* gui =
                viewer_.getGuiManager();
            if (!gui) {
                return fail<ProjectOpenOutcome>(
                    lfs::ErrorCode::
                        FailedPrecondition,
                    "A recoverable autosave is available.",
                    "Headless project resume performs recovery automatically",
                    "project.recovery");
            }
            enqueueRecoveryPrompt(
                std::move(candidate),
                disposition,
                previous_autosave_sequence);
            return ProjectOpenOutcome::
                RecoveryPromptPending;
        }
        auto opened = openMaster(
            *normalized, disposition);
        if (!opened) {
            return std::move(opened).error();
        }
        const auto open_finished =
            std::chrono::steady_clock::now();
        const auto milliseconds =
            [](const auto begin, const auto end) {
                return std::chrono::duration<double, std::milli>(
                           end - begin)
                    .count();
            };
        LOG_DEBUG(
            "Project open dispatch stages: path={} preflight={:.3f} ms normalize={:.3f} ms recovery_scan={:.3f} ms master_open={:.3f} ms total={:.3f} ms",
            lfs::core::path_to_utf8(*normalized),
            milliseconds(
                open_started,
                preflight_finished),
            milliseconds(
                preflight_finished,
                normalized_at),
            milliseconds(
                normalized_at,
                recovery_inspected_at),
            milliseconds(
                recovery_inspected_at,
                open_finished),
            milliseconds(open_started, open_finished));
        return collisionSwitchPending() ? ProjectOpenOutcome::Deferred : ProjectOpenOutcome::Opened;
    }

    lfs::Result<void>
    ProjectLifecycle::openRecovered(
        const std::filesystem::path& master_path,
        const std::filesystem::path& sidecar_path,
        const ProjectSwitchDisposition disposition) {
        auto session =
            lfs::io::project::
                begin_recovery_session(
                    master_path,
                    sidecar_path);
        if (!session) {
            return lfs::Status::failure(
                std::move(session).error());
        }
        const auto temporary =
            lfs::io::project::
                recovery_session_temp_path(
                    master_path);
        if (auto materialized =
                lfs::io::project::
                    materialize_recovered_project(
                        master_path,
                        sidecar_path,
                        temporary, *session);
            !materialized) {
            return materialized;
        }
        return openMaster(temporary, disposition,
                          [this, master_path, sidecar_path, temporary, session = std::move(*session)]() mutable {
                              return finishRecovered(master_path, sidecar_path, temporary, std::move(session));
                          });
    }

    lfs::Result<void> ProjectLifecycle::finishRecovered(
        const std::filesystem::path& master_path, const std::filesystem::path& sidecar_path,
        const std::filesystem::path& temporary, lfs::io::project::RecoverySession session) {
        session.attach_document();
        recovered_master_path_ =
            master_path;
        recovery_session_path_ =
            temporary;
        recovery_session_ =
            std::move(session);
        if (auto prepared =
                document_->prepare_recovery_autosave(
                    sidecar_path);
            !prepared) {
            return prepared;
        }
        // Recovered content is not the durable master yet.
        scene_dirty_.store(
            true, std::memory_order_release);
        if (!isScratchPath(master_path)) {
            {
                const std::lock_guard lock(
                    settings_mutex_);
                rememberProject(
                    settings_,
                    document_->project_uuid(),
                    master_path);
            }
            if (auto persisted = persistSettings();
                !persisted) {
                LOG_WARN(
                    "Recovered project opened, but MRU settings failed: {}",
                    developerError(
                        persisted.error()));
            }
        }
        resetMaintenanceClocks();
        LOG_INFO(
            "Recovered autosave {} over master {}",
            lfs::core::path_to_utf8(
                sidecar_path),
            lfs::core::path_to_utf8(
                master_path));
        if (isScratchPath(master_path)) {
            return adoptRecoveredScratchAsTempSession();
        }
        return {};
    }

    struct ProjectLifecycle::PreparedOpen {
        std::shared_ptr<ProjectDocument> candidate;
        std::unique_ptr<lfs::core::Scene> shell;
        PreparedGuiSessionRestore session;
        lfs::io::project::ParameterManagerSnapshot parameters;
        std::optional<std::filesystem::path> discard_master;
        ProjectSwitchDisposition disposition;
        lfs::core::MoveOnlyFunction<lfs::Result<void>()> after_open;
        std::array<std::chrono::steady_clock::time_point, 6> stages;
    };

    lfs::Result<void>
    ProjectLifecycle::openMaster(
        const std::filesystem::path& path,
        const ProjectSwitchDisposition disposition,
        lfs::core::MoveOnlyFunction<lfs::Result<void>()> after_open) {
        recovery_prompt_pending_ = false;
        if (auto preflight =
                preflightSwitch(disposition);
            !preflight) {
            return preflight;
        }
        std::optional<std::filesystem::path> discard_master;
        if (disposition ==
            ProjectSwitchDisposition::DiscardChanges) {
            if (recovered_master_path_) {
                discard_master = *recovered_master_path_;
            } else if (document_ &&
                       document_->source_path()) {
                discard_master =
                    *document_->source_path();
            }
        }
        const auto started =
            std::chrono::steady_clock::now();
        auto normalized =
            resolveLichtFilePath(path);
        if (!normalized) {
            return lfs::Status::failure(
                std::move(normalized).error());
        }
        const auto normalized_at =
            std::chrono::steady_clock::now();
        auto opened = ProjectDocument::open(
            *normalized,
            {
                .reader = {},
                .geometry = {},
                .defer_geometry_payloads = true,
            });
        if (!opened)
            return lfs::Status::failure(std::move(opened).error());
        auto candidate =
            std::make_shared<ProjectDocument>(
                std::move(*opened));
        const auto document_opened_at =
            std::chrono::steady_clock::now();
        const auto project_root =
            projectRootFor(*candidate);
        auto session =
            prepareGuiSessionRestore(
                {
                    .gui_layout =
                        candidate->gui_layout(),
                    .editor = candidate->editor(),
                    .view = candidate->view(),
                    .sequencer =
                        candidate->sequencer(),
                    .nodes = candidate->nodes(),
                    .metrics = candidate->metrics(),
                    .shaders = candidate->shaders(),
                },
                &candidate->references(),
                project_root);
        if (!session) {
            return lfs::Status::failure(
                std::move(session).error());
        }
        const auto session_prepared_at =
            std::chrono::steady_clock::now();
        auto parameters =
            candidate->parameters().snapshot();
        if (!parameters) {
            return lfs::Status::failure(
                std::move(parameters).error());
        }
        lfs::io::project::resolve_parameter_path_references(
            candidate->references(), project_root,
            *parameters);
        auto* parameter_manager =
            viewer_.getParameterManager();
        if (!parameter_manager) {
            return fail<void>(
                lfs::ErrorCode::Unavailable,
                "The parameter manager is unavailable.",
                "The visualizer has not initialized its parameter manager",
                "project.parameters");
        }
        if (auto valid =
                ParameterManager::
                    validatePendingProjectState(
                        *parameters);
            !valid) {
            return valid;
        }
        const auto parameters_ready_at =
            std::chrono::steady_clock::now();
        auto* manager = viewer_.getSceneManager();
        if (!manager) {
            return fail<void>(
                lfs::ErrorCode::Unavailable,
                "The scene manager is unavailable.",
                "The visualizer has not initialized its scene manager",
                "project.open");
        }
        const bool preload_collisions = candidate->has_deferred_collision_payloads();
        auto worker_candidate = candidate;
        lfs::core::MoveOnlyFunction<lfs::Result<void>()> install =
            [this, candidate = std::move(candidate), session = std::move(*session),
             parameters = std::move(*parameters), discard_master = std::move(discard_master),
             disposition, after_open = std::move(after_open), started, normalized_at,
             document_opened_at, session_prepared_at, parameters_ready_at]() mutable -> lfs::Result<void> {
            auto* manager = viewer_.getSceneManager();
            if (!manager)
                return fail<void>(lfs::ErrorCode::Unavailable, "The scene manager is unavailable.",
                                  "Cannot install prepared project", "project.open");
            auto shell = candidate->stage_shell(manager->getScene());
            if (!shell)
                return lfs::Status::failure(std::move(shell).error());
            const auto shell_staged_at = std::chrono::steady_clock::now();
            lfs::core::MoveOnlyFunction<lfs::Result<void>()> commit =
                [this, prepared = PreparedOpen{
                           std::move(candidate), std::move(*shell), std::move(session),
                           std::move(parameters), std::move(discard_master), disposition, std::move(after_open),
                           std::array{started, normalized_at, document_opened_at, session_prepared_at, parameters_ready_at, shell_staged_at}}]() mutable { return commitOpen(std::move(prepared)); };
            return deferCollisionSwitch(std::move(commit)) ? lfs::Result<void>{} : commit();
        };
        if (!preload_collisions)
            return install();

        auto pending = std::make_unique<PendingCollisionOpen>();
        auto job = viewer_.jobs().init(JobType::ProjectOpen, "Reading collision volumes...");
        if (!job)
            return fail<void>(lfs::ErrorCode::Unavailable, "Project opening could not be started.",
                              "The project-open job registry has no available slot", "project.open.job");
        pending->install = std::move(install);
        pending->job = *job;
        pending->epoch = epoch_.load(std::memory_order_acquire);
        pending->scene_serial = scene_mutation_serial_.load(std::memory_order_acquire);
        pending->parameter_serial = parameter_manager->dirtySerial();
        if (const auto* shaders = viewer_.getShaderService())
            pending->shader_token = shaders->projectToken();
        auto* state = pending.get();
        try {
            pending->worker = std::jthread([this, state, candidate = std::move(worker_candidate)](std::stop_token stop) {
                viewer_.jobs().work(state->job);
                try {
                    state->result = candidate->preload_collision_payloads([&] {
                        return stop.stop_requested() || viewer_.jobs().cancelRequested(state->job);
                    });
                } catch (const std::bad_alloc& error) {
                    state->result = fail<void>(lfs::ErrorCode::ResourceExhausted, "Project opening failed.", error.what(), "COLV");
                } catch (const std::exception& error) {
                    LOG_ERROR("Collision payload preparation failed: {}", error.what());
                    state->result = fail<void>(lfs::ErrorCode::Internal, "Project opening failed.", error.what(), "COLV");
                } catch (...) {
                    LOG_ERROR("Collision payload preparation failed with an unknown exception");
                    state->result = fail<void>(lfs::ErrorCode::Internal, "Project opening failed.", "Unknown collision reader exception", "COLV");
                }
                state->done.store(true, std::memory_order_release);
                viewer_.wakeMainLoop();
            });
        } catch (const std::exception& error) {
            LOG_ERROR("Collision payload worker could not start: {}", error.what());
            viewer_.jobs().failed(*job, error.what());
            viewer_.jobs().free(*job);
            return fail<void>(lfs::ErrorCode::ResourceExhausted, "Project opening could not be started.", error.what(), "COLV");
        }
        pending_collision_open_ = std::move(pending);
        cached_project_info_.reset();
        return {};
    }

    void ProjectLifecycle::settleCollisionOpen() {
        if (!pending_collision_open_ || !pending_collision_open_->done.load(std::memory_order_acquire))
            return;
        auto pending = std::move(pending_collision_open_);
        pending->worker.join();
        cached_project_info_.reset();
        if (viewer_.jobs().cancelRequested(pending->job)) {
            viewer_.jobs().canceled(pending->job);
            viewer_.jobs().free(pending->job);
            if (application_close_pending_)
                viewer_.requestApplicationClose();
            return;
        }
        auto* parameters = viewer_.getParameterManager();
        const auto* shaders = viewer_.getShaderService();
        const auto shader_token = shaders ? shaders->projectToken() : std::array<std::uint64_t, 2>{};
        if (pending->result &&
            (pending->epoch != epoch_.load(std::memory_order_acquire) ||
             pending->scene_serial != scene_mutation_serial_.load(std::memory_order_acquire) ||
             !parameters || pending->parameter_serial != parameters->dirtySerial() ||
             pending->shader_token != shader_token)) {
            pending->result = fail<void>(lfs::ErrorCode::FailedPrecondition,
                                         "The current project changed while opening. Open the project again.",
                                         "Prepared collision open is stale; preserving the current scene", "project.open");
        }
        if (!pending->result) {
            viewer_.jobs().failed(pending->job, developerError(pending->result.error()));
            viewer_.jobs().free(pending->job);
            publishProjectToast(std::move(pending->result).error(), gui::error_op::kOpenProject);
            return;
        }
        viewer_.jobs().completed(pending->job);
        viewer_.jobs().free(pending->job);
        if (auto installed = pending->install(); !installed) {
            publishProjectToast(std::move(installed).error(), gui::error_op::kOpenProject);
        }
    }

    lfs::Result<void> ProjectLifecycle::commitOpen(PreparedOpen&& prepared) {
        auto& [candidate, shell, session, parameters, discard_master, disposition, after_open, stages] = prepared;
        const auto& normalized = candidate->source_path();
        const auto& [started, normalized_at, document_opened_at, session_prepared_at, parameters_ready_at, shell_staged_at] = stages;
        if (auto preflight = preflightSwitch(disposition); !preflight)
            return preflight;
        auto* manager = viewer_.getSceneManager();
        auto* parameter_manager = viewer_.getParameterManager();
        if (auto valid = candidate->source_reader()->validate_source_identity(); !valid)
            return lfs::Result<void>::failure(std::move(valid).error().with_context("prepared_project", LFS_SOURCE_SITE_CURRENT(),
                                                                                    lfs::SmallFields{}.add("message_key", std::string_view("collision.source_unavailable"))));
        stopHydrationThreads();
        if (auto* trainer_manager = viewer_.getTrainerManager();
            trainer_manager && trainer_manager->hasTrainer() &&
            !trainer_manager->clearTrainer()) {
            return fail<void>(
                lfs::ErrorCode::Unavailable,
                "The previous training session could not be cleared.",
                "Project switching requires the trainer to reach its terminal state",
                "project.training");
        }
        const auto opening_stage = std::format(
            "Opening {}…",
            lfs::core::path_to_utf8(
                normalized->filename()));
        project_open_job_ = viewer_.jobs().init(
            JobType::ProjectOpen, opening_stage);
        if (!project_open_job_) {
            return fail<void>(
                lfs::ErrorCode::Unavailable,
                "Project opening could not be started.",
                "The project-open job registry has no available slot",
                "project.open.job");
        }
        // Every project-open entry point reaches this committed switch boundary.
        if (auto* loader = viewer_.getDataLoader())
            loader->rejectPendingImports(LOC("file_drop.cancelled_by_project_switch"));
        if (auto* gui = viewer_.getGuiManager())
            gui->asyncTasks().cancelImport(false);
        viewer_.deactivateProjectTools();
        viewer_.resetProjectState();
        manager->setDatasetPath({});
        manager->drainGpuForTensorRelease();
        retireSceneAsync(manager->getScene().commitRestoreStage(
            std::move(shell)));
        manager->changeContentType(
            inferContentType(
                manager->getScene()));
        parameter_manager
            ->installValidatedPendingProjectState(
                parameters);
        active_restore_ticket_ =
            viewer_.stagePreparedProjectSessionRestore(
                std::move(session));
        const auto shell_committed_at =
            std::chrono::steady_clock::now();

        cached_project_info_.reset();
        cached_bound_checkpoint_iteration_.reset();
        clearStoredTrainingSession();
        clearPendingExplicitPreview();
        document_ = candidate;
        last_captured_selection_serial_.reset();
        captured_splat_serials_.clear();
        bindTrainerSnapshotTarget();
        cleanupRecoverySession();
        // Removal runs only after the replacement
        // document is installed and
        // cleanupRecoverySession() has released the
        // old recovery session's writer lock. Every
        // failure path of openMaster returns before
        // this point, so a failed switch never
        // deletes the old project's recovery
        // artifacts
        // (FailedNewProjectKeepsRecoveredSessionTemp
        // relies on that). Capture happens before
        // cleanupRecoverySession() because it resets
        // recovered_master_path_.
        if (discard_master) {
            removeDiscardedAutosaveArtifacts(
                *discard_master);
        }
        adopted_training_snapshot_count_ = 0;
        resetSaveRecovery();
        application_close_pending_ = false;
        suppress_training_adoption_ = false;
        close_save_state_.store(
            CloseSaveState::Idle,
            std::memory_order_release);
        op::undoHistory().clear();
        const auto epoch =
            epoch_.fetch_add(
                1, std::memory_order_acq_rel) +
            1;
        pending_dataset_relocation_.reset();
        hydration_.store(
            Hydration::ShellReady,
            std::memory_order_release);
        hydration_error_.clear();
        lfs::core::events::state::SceneChanged{
            .mutation_flags =
                static_cast<std::uint32_t>(
                    lfs::core::Scene::MutationType::
                        CLEARED) |
                static_cast<std::uint32_t>(
                    lfs::core::Scene::MutationType::
                        NODE_ADDED)}
            .emit();
        scene_dirty_.store(
            false, std::memory_order_release);
        payload_dirty_.store(
            false, std::memory_order_release);
        const auto shell_selection_serial =
            selection_mutation_serial_.load(
                std::memory_order_acquire);
        const auto shell_selected_nodes =
            selectedNodeUuids(viewer_);
        const bool opened_scratch =
            isScratchPath(*normalized);
        if (!opened_scratch) {
            removeScratchAutosave();
            const std::lock_guard lock(
                settings_mutex_);
            rememberProject(
                settings_,
                candidate->project_uuid(),
                *normalized);
        }
        if (!opened_scratch) {
            if (auto persisted = persistSettings();
                !persisted) {
                LOG_WARN(
                    "Project opened, but MRU settings failed: {}",
                    developerError(persisted.error()));
            }
        }
        const auto lifecycle_installed_at =
            std::chrono::steady_clock::now();
        if (!project_open_job_) {
            markHydrationFailed(
                epoch,
                "The project-open progress job could not be started.");
            return fail<void>(
                lfs::ErrorCode::Unavailable,
                "Project opening could not be started.",
                "The project-open job registry has no available slot",
                "project.open.job");
        }
        if (auto launched =
                launchHydration(
                    candidate, epoch,
                    shell_selection_serial,
                    shell_selected_nodes,
                    active_restore_ticket_);
            !launched) {
            markHydrationFailed(
                epoch,
                developerError(launched.error()),
                std::string(launched.error().user_message()));
        }
        const auto hydration_launched_at =
            std::chrono::steady_clock::now();
        const auto shell_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() -
                started)
                .count();
        const auto milliseconds =
            [](const auto begin, const auto end) {
                return std::chrono::duration<double, std::milli>(
                           end - begin)
                    .count();
            };
        LOG_DEBUG(
            "Project shell stages: path={} normalize={:.3f} ms document_open={:.3f} ms session_restore={:.3f} ms parameters={:.3f} ms shell_stage={:.3f} ms shell_commit={:.3f} ms lifecycle_install={:.3f} ms hydration_launch={:.3f} ms total={:.3f} ms",
            lfs::core::path_to_utf8(*normalized),
            milliseconds(started, normalized_at),
            milliseconds(
                normalized_at,
                document_opened_at),
            milliseconds(
                document_opened_at,
                session_prepared_at),
            milliseconds(
                session_prepared_at,
                parameters_ready_at),
            milliseconds(
                parameters_ready_at,
                shell_staged_at),
            milliseconds(
                shell_staged_at,
                shell_committed_at),
            milliseconds(
                shell_committed_at,
                lifecycle_installed_at),
            milliseconds(
                lifecycle_installed_at,
                hydration_launched_at),
            milliseconds(started, hydration_launched_at));
        LOG_INFO(
            "Project shell ready in {:.3f} ms: {} (generation {}, {} payload units)",
            shell_ms,
            lfs::core::path_to_utf8(*normalized),
            candidate->generation(),
            candidate->payload_states().size());
        resetMaintenanceClocks();
        refreshStorageStats();
        return after_open ? after_open() : lfs::Result<void>{};
    }

    void ProjectLifecycle::recoverDeferredPayloadsAfterUndo(
        std::vector<lfs::core::Uuid> node_uuids) {
        if (hydration_.load(std::memory_order_acquire) != Hydration::Complete ||
            !document_ || !document_->source_path()) {
            return;
        }
        auto* manager = viewer_.getSceneManager();
        if (!manager) {
            return;
        }
        std::erase_if(node_uuids, [&](const lfs::core::Uuid& uuid) {
            const auto* node = manager->getScene().getNodeByUuid(uuid);
            return !node || node->payload_hydration !=
                                lfs::core::PayloadHydrationState::Unloaded;
        });
        if (node_uuids.empty()) {
            return;
        }
        const auto document = document_;
        const auto source_path = *document->source_path();
        const auto project_uuid = document->project_uuid();
        const auto minimum_generation = document->generation();
        const auto epoch = epoch_.load(std::memory_order_acquire);
        auto allocator = manager->makeExternalSplatAllocator();

        std::lock_guard lock(thread_mutex_);
        hydration_threads_.emplace_back(
            [this, document, source_path, project_uuid, minimum_generation,
             epoch, allocator = std::move(allocator),
             node_uuids = std::move(node_uuids)](const std::stop_token stop) mutable {
                if (stop.stop_requested()) {
                    return;
                }
                auto source = ProjectDocument::open(
                    source_path,
                    {.reader = {},
                     .geometry = {},
                     .defer_geometry_payloads = true,
                     .skip_validation = true});
                if (!source) {
                    LOG_ERROR("Undo payload recovery could not open its source: {}",
                              developerError(source.error()));
                    return;
                }
                if (source->project_uuid() != project_uuid ||
                    source->generation() < minimum_generation) {
                    LOG_ERROR("Undo payload recovery source changed during reload");
                    return;
                }
                if (stop.stop_requested() ||
                    epoch_.load(std::memory_order_acquire) != epoch) {
                    return;
                }
                auto* scene_manager = viewer_.getSceneManager();
                if (!scene_manager) {
                    return;
                }
                auto staged = source->stage_payload_hydration_for_nodes(
                    scene_manager->getScene(), node_uuids,
                    std::move(allocator));
                if (!staged) {
                    if (!stop.stop_requested()) {
                        LOG_ERROR("Undo payload recovery failed: {}",
                                  developerError(staged.error()));
                    }
                    return;
                }
                if (stop.stop_requested()) {
                    return;
                }
                auto plan = std::make_shared<std::optional<lfs::io::project::ProjectHydrationPlan>>(
                    std::move(*staged));
                viewer_.postWork({
                    .run = [this, document, epoch, plan, node_uuids] {
                        if (epoch_.load(std::memory_order_acquire) != epoch ||
                            document_ != document || !plan->has_value()) {
                            return;
                        }
                        auto* scene_manager = viewer_.getSceneManager();
                        if (!scene_manager) {
                            return;
                        }
                        const auto report = ProjectDocument::commit_partial_hydration(
                            scene_manager->getScene(), std::move(plan->value()), false);
                        plan->reset();
                        if (report.hydrated_payload_units > 0) {
                            op::undoHistory().bindHydratedPayloadStorage(node_uuids);
                            lfs::core::events::state::SceneChanged{
                                .mutation_flags = static_cast<std::uint32_t>(
                                    lfs::core::Scene::MutationType::MODEL_CHANGED)}
                                .emit();
                        }
                    },
                });
            });
    }

    lfs::Result<void>
    ProjectLifecycle::launchHydration(
        std::shared_ptr<ProjectDocument> document,
        const std::uint64_t epoch,
        const std::uint64_t selection_mutation_serial,
        std::vector<lfs::core::Uuid>
            selected_node_uuids,
        const std::uint64_t restore_ticket) {
        auto* manager = viewer_.getSceneManager();
        if (!manager) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Project hydration cannot start.",
                "SceneManager is unavailable",
                "hydrate");
        }
        if (!document->source_path()) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Project hydration cannot start.",
                "The active project has no immutable source generation",
                "hydrate.source");
        }
        auto source = document->source_reader()->share();
        hydration_.store(
            Hydration::Hydrating,
            std::memory_order_release);
        auto allocator =
            manager->makeExternalSplatAllocator();
        if (allocator) {
            manager->getScene().setCombinedModelAllocator(
                allocator);
        }
        std::lock_guard lock(thread_mutex_);
        try {
            hydration_threads_.emplace_back(
                [this, document = std::move(document),
                 source = std::move(source),
                 epoch, selection_mutation_serial,
                 restore_ticket,
                 selected_node_uuids =
                     std::move(selected_node_uuids),
                 allocator = std::move(allocator)](
                    const std::stop_token stop) mutable {
                    const auto project_open_job = project_open_job_;
                    if (project_open_job) {
                        viewer_.jobs().work(*project_open_job);
                        viewer_.jobs().report(
                            *project_open_job, 0.05F);
                    }
                    const auto hydration_started =
                        std::chrono::steady_clock::now();
                    if (stop.stop_requested() ||
                        (project_open_job &&
                         viewer_.jobs().cancelRequested(
                             *project_open_job))) {
                        return;
                    }
                    auto opened_source =
                        ProjectDocument::open(
                            source.path(),
                            {
                                .reader = {},
                                .geometry = {},
                                .defer_geometry_payloads =
                                    true,
                                .skip_validation = true,
                                .retained_source = &source,
                            });
                    if (!opened_source) {
                        if (!stop.stop_requested()) {
                            markHydrationFailed(
                                epoch,
                                developerError(
                                    opened_source
                                        .error()),
                                std::string(opened_source.error().user_message()));
                        }
                        return;
                    }
                    if (project_open_job) {
                        viewer_.jobs().report(
                            *project_open_job, 0.06F,
                            LOC("status.dataset_embed_extracting"));
                    }
                    auto extracted = lfs::io::project::extract_embedded_dataset_if_needed(
                        *opened_source,
                        [this, project_open_job, &stop](
                            const float progress) {
                            if (project_open_job) {
                                viewer_.jobs().report(
                                    *project_open_job,
                                    0.06F + 0.14F * progress,
                                    LOC("status.dataset_embed_extracting"));
                            }
                            return !stop.stop_requested() &&
                                   (!project_open_job ||
                                    !viewer_.jobs().cancelRequested(
                                        *project_open_job));
                        });
                    if (!extracted && !stop.stop_requested()) {
                        LOG_ERROR("Embedded dataset extraction failed: {}",
                                  developerError(extracted.error()));
                    }
                    if (stop.stop_requested() ||
                        (project_open_job &&
                         viewer_.jobs().cancelRequested(
                             *project_open_job))) {
                        return;
                    }
                    const auto source_opened_at =
                        std::chrono::steady_clock::now();
                    if (project_open_job) {
                        viewer_.jobs().report(
                            *project_open_job, 0.20F);
                    }
                    auto* scene_manager =
                        viewer_.getSceneManager();
                    if (!scene_manager) {
                        if (!stop.stop_requested()) {
                            markHydrationFailed(
                                epoch,
                                "The scene manager became unavailable during project hydration.");
                        }
                        return;
                    }
                    auto tiles3d = std::make_shared<Tiles3dHydration>();
                    // Built before the call: argument evaluation order would otherwise
                    // let the moved allocator reach the resolver empty.
                    const auto external_payloads = makeTiles3dResolver(*opened_source, allocator, tiles3d);
                    auto staged =
                        opened_source->stage_hydration(
                            scene_manager->getScene(),
                            external_payloads,
                            std::move(allocator),
                            [this, project_open_job](const std::size_t completed,
                                                     const std::size_t total) {
                                if (project_open_job && total != 0) {
                                    viewer_.jobs().report(
                                        *project_open_job,
                                        0.20F + 0.55F * static_cast<float>(completed) /
                                                    static_cast<float>(total));
                                }
                            },
                            lfs::core::CheckpointModelUse::RestoreTraining);
                    if (!staged) {
                        const auto detail =
                            developerError(staged.error());
                        if (!stop.stop_requested()) {
                            markHydrationFailed(
                                epoch, detail, std::string(staged.error().user_message()));
                        }
                        return;
                    }
#if LFS_BUILD_TRAINER
                    // Display correction is needed even while the training session
                    // remains stored. Read only appearance and skybox, on the hydration worker.
                    auto appearance = std::make_shared<lfs::training::CheckpointAppearance>();
                    std::shared_ptr<const lfs::core::SkyboxSHSnapshot> skybox_snapshot;
                    const auto& hydration_report = staged->report();
                    if (hydration_report.checkpoint_uuid && hydration_report.checkpoint_header &&
                        lfs::core::has_flag(hydration_report.checkpoint_header->flags,
                                            lfs::core::CheckpointFlags::HAS_PPISP) &&
                        (!hydration_report.checkpoint_params ||
                         hydration_report.checkpoint_params->optimization.ppisp_active())) {
                        if (const auto* checkpoint = opened_source->find_checkpoint(*hydration_report.checkpoint_uuid)) {
                            const auto loaded = checkpoint->visit_stream(
                                [&](std::istream& source, const std::uint64_t bytes) -> lfs::Result<void> {
                                    auto parsed = lfs::training::load_checkpoint_appearance(source, bytes);
                                    if (!parsed)
                                        return lfs::Result<void>::failure(std::move(parsed).error());
                                    *appearance = std::move(*parsed);
                                    return {};
                                });
                            if (!loaded) {
                                LOG_WARN("Project appearance restore failed: {}", developerError(loaded.error()));
                            } else if (hydration_report.checkpoint_params &&
                                       !hydration_report.checkpoint_params->optimization.ppisp_use_controller) {
                                appearance->controller.reset();
                            }
                        }
                    }
                    if (hydration_report.checkpoint_uuid && hydration_report.checkpoint_header) {
                        if (const auto* checkpoint = opened_source->find_checkpoint(*hydration_report.checkpoint_uuid)) {
                            const auto loaded = checkpoint->visit_stream(
                                [&](std::istream& source, const std::uint64_t bytes) -> lfs::Result<void> {
                                    if (auto parsed = lfs::training::load_checkpoint_skybox(
                                            source, bytes, *hydration_report.checkpoint_header)) {
                                        skybox_snapshot =
                                            std::make_shared<const lfs::core::SkyboxSHSnapshot>(std::move(*parsed));
                                    }
                                    return {};
                                });
                            if (!loaded) {
                                LOG_WARN("Project skybox restore failed: {}", developerError(loaded.error()));
                            }
                        }
                    }
                    const bool auto_enable_skybox_on_open =
                        !hydration_report.checkpoint_params ||
                        hydration_report.checkpoint_params->optimization.bg_mode ==
                            lfs::core::param::BackgroundMode::Skysphere;
#endif
                    const auto payload_staged_at =
                        std::chrono::steady_clock::now();
                    if (project_open_job) {
                        viewer_.jobs().report(
                            *project_open_job, 0.75F);
                    }
                    auto plan =
                        std::make_shared<
                            std::optional<
                                lfs::io::project::
                                    ProjectHydrationPlan>>(
                            std::move(*staged));
                    if (project_open_job) {
                        viewer_.jobs().finishWork(*project_open_job, false);
                    }
                    const auto queued_at =
                        std::chrono::steady_clock::now();
                    const bool posted =
                        viewer_.postWork({
                            .run =
                                [this, document, epoch,
                                 selection_mutation_serial,
                                 selected_node_uuids,
                                 restore_ticket,
                                 plan,
#if LFS_BUILD_TRAINER
                                 appearance, skybox_snapshot, auto_enable_skybox_on_open,
#endif
                                 hydration_started,
                                 source_opened_at,
                                 payload_staged_at,
                                 queued_at, project_open_job,
                                 tiles3d] {
                                    if (epoch_.load(
                                            std::memory_order_acquire) !=
                                            epoch ||
                                        document_ != document ||
                                        !plan->has_value()) {
                                        return;
                                    }
                                    auto* manager =
                                        viewer_.getSceneManager();
                                    if (!manager) {
                                        markHydrationFailed(
                                            epoch,
                                            "The scene manager became unavailable while committing project hydration.");
                                        return;
                                    }
                                    const auto commit_started =
                                        std::chrono::steady_clock::
                                            now();
                                    const bool install_selection =
                                        selection_mutation_serial_.load(
                                            std::memory_order_acquire) ==
                                            selection_mutation_serial &&
                                        selectedNodeUuids(viewer_) ==
                                            selected_node_uuids;
                                    const bool scene_was_dirty =
                                        scene_dirty_.load(
                                            std::memory_order_acquire);
                                    const bool payload_was_dirty =
                                        payload_dirty_.load(
                                            std::memory_order_acquire);
                                    const auto report =
                                        ProjectDocument::
                                            commit_partial_hydration(
                                                manager->getScene(),
                                                std::move(
                                                    plan->value()),
                                                install_selection);
                                    plan->reset();
#if LFS_BUILD_TRAINER
                                    if (appearance->ppisp) {
                                        manager->setAppearanceModel(std::move(appearance->ppisp),
                                                                    std::move(appearance->controller), true);
                                    }
                                    bool has_bg_shell =
                                        lfs::core::find_skybox_background_node(manager->getScene()) != nullptr;
                                    if (!has_bg_shell && skybox_snapshot && auto_enable_skybox_on_open &&
                                        lfs::core::skybox_snapshot_is_non_black(*skybox_snapshot)) {
                                        const auto view_mode =
                                            document->view().dom().get<int>("render_settings.environment_mode");
                                        const auto view_skysphere =
                                            document->view().dom().get<bool>("render_settings.environment_mode_skysphere");
                                        const auto view_explicit =
                                            document->view().dom().get<bool>("render_settings.environment_mode_explicit");
                                        const bool view_is_skysphere =
                                            (view_mode && *view_mode == 2) ||
                                            (view_skysphere.value_or(false) && (!view_mode || *view_mode == 0));
                                        const bool legacy_skybox_project =
                                            !view_explicit.has_value() ||
                                            (view_is_skysphere && !*view_explicit);
                                        if (legacy_skybox_project) {
                                            if (const auto bg_id = lfs::core::upsert_skybox_background_node(
                                                    manager->getScene(), *skybox_snapshot);
                                                bg_id != lfs::core::NULL_NODE) {
                                                has_bg_shell = true;
                                                if (const auto splat_allocator = makeViewerSplatTensorAllocator()) {
                                                    manager->getScene().setCombinedModelAllocator(splat_allocator);
                                                    if (auto* bg_node = manager->getScene().getNodeById(bg_id);
                                                        bg_node && bg_node->model &&
                                                        !lfs::io::splatTensorsRendererReady(*bg_node->model)) {
                                                        if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(
                                                                *bg_node->model, splat_allocator);
                                                            !migrated) {
                                                            LOG_WARN("Hydrated skysphere storage migration skipped: {}",
                                                                     migrated.error().format());
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if (auto* rendering = viewer_.getRenderingManager()) {
                                        if (skybox_snapshot) {
                                            rendering->setLearnedSkybox(
                                                std::move(skybox_snapshot),
                                                auto_enable_skybox_on_open && !has_bg_shell);
                                            if (has_bg_shell) {
                                                rendering->deactivateAutoSkyboxMode();
                                            }
                                        } else {
                                            rendering->clearLearnedSkybox();
                                        }
                                    }
#endif
                                    manager->changeContentType(
                                        inferContentType(
                                            manager->getScene()));
                                    const auto display_path =
                                        document->source_path()
                                            ? *document
                                                   ->source_path()
                                            : std::filesystem::
                                                  path{};
                                    ensureHydratedSplatShNExportable(
                                        manager->getScene(),
                                        display_path);
                                    // After the final hydrated models are installed: streamers
                                    // track the model they own.
                                    if (const auto nodes = document->scene_graph().nodes(); nodes) {
                                        std::lock_guard lock(tiles3d->mutex);
                                        for (const auto& node : *nodes) {
                                            if (!node.payload || node.payload->source_kind != "tiles3d" ||
                                                !node.payload->reference_uuid)
                                                continue;
                                            const auto stream = tiles3d->streams.find(*node.payload->reference_uuid);
                                            if (stream != tiles3d->streams.end())
                                                manager->attachTileStream(node.uuid, stream->second.source,
                                                                          stream->second.path);
                                        }
                                    }
                                    const auto scene_committed_at =
                                        std::chrono::steady_clock::
                                            now();
                                    if (report.selection_installed) {
                                        std::vector<
                                            lfs::core::NodeId>
                                            selected_ids;
                                        selected_ids.reserve(
                                            report.selection
                                                .selected_node_uuids
                                                .size());
                                        for (const auto& uuid :
                                             report.selection
                                                 .selected_node_uuids) {
                                            const auto id =
                                                manager->getScene()
                                                    .getNodeIdByUuid(
                                                        uuid);
                                            if (id !=
                                                lfs::core::
                                                    NULL_NODE) {
                                                selected_ids.push_back(
                                                    id);
                                            }
                                        }
                                        manager->clearSelection();
                                        if (!selected_ids.empty()) {
                                            manager->selectNodesById(
                                                selected_ids);
                                        }
                                    }
                                    viewer_.noteHydrationTerminalForRestoreTicket(
                                        restore_ticket);
                                    const auto selection_restored_at =
                                        std::chrono::steady_clock::
                                            now();
                                    // Display hydration is complete. A checkpoint
                                    // session stays stored until Resume/Start
                                    // (or another live-trainer operation) calls
                                    // restoreTrainingSession. A project that
                                    // never trained has nothing to resume, so
                                    // its trainer is built now and it opens
                                    // Ready, like a freshly loaded dataset.
                                    bool pending_restore =
                                        training_session_restoring_.load(
                                            std::memory_order_acquire);
                                    if (epoch_.load(
                                            std::memory_order_acquire) ==
                                            epoch &&
                                        document_ == document &&
                                        captureStoredTrainingSession(
                                            report) &&
                                        !training_session_restoring_.exchange(
                                            true, std::memory_order_acq_rel)) {
                                        pending_restore = true;
                                    }
                                    const auto trainer_restored_at =
                                        std::chrono::steady_clock::
                                            now();
                                    if (report
                                            .checkpoint_header) {
                                        cached_bound_checkpoint_iteration_ =
                                            report
                                                .checkpoint_header
                                                ->iteration;
                                    }
                                    if (pending_restore &&
                                        epoch_.load(
                                            std::memory_order_acquire) ==
                                            epoch &&
                                        document_ == document) {
                                        launchStoredTrainingSessionRestore(
                                            epoch);
                                    }
                                    hydration_.store(
                                        Hydration::Complete,
                                        std::memory_order_release);
                                    lfs::diagnostics::VramProfiler::instance().mark("project_load");
                                    hydration_error_.clear();
                                    if (report
                                            .hydrated_payload_units >
                                        0) {
                                        lfs::core::events::
                                            state::SceneChanged{
                                                .mutation_flags =
                                                    static_cast<
                                                        std::uint32_t>(
                                                        lfs::core::
                                                            Scene::
                                                                MutationType::
                                                                    MODEL_CHANGED)}
                                                .emit();
                                    }
                                    scene_dirty_.store(
                                        scene_was_dirty,
                                        std::memory_order_release);
                                    payload_dirty_.store(
                                        payload_was_dirty,
                                        std::memory_order_release);
                                    const auto hydration_finished =
                                        std::chrono::steady_clock::
                                            now();
                                    hydration_committed_at_ =
                                        hydration_finished;
                                    project_first_render_pending_ =
                                        true;
                                    if (project_open_job) {
                                        viewer_.jobs().completed(*project_open_job);
                                        viewer_.jobs().free(*project_open_job);
                                        project_open_job_.reset();
                                    }
                                    const auto milliseconds =
                                        [](const auto begin,
                                           const auto end) {
                                            return std::chrono::
                                                duration<double,
                                                         std::milli>(
                                                       end - begin)
                                                    .count();
                                        };
                                    LOG_DEBUG(
                                        "Project hydration stages: path={} source_reopen={:.3f} ms payload_stage={:.3f} ms queue_wait={:.3f} ms scene_commit={:.3f} ms selection_restore={:.3f} ms trainer_restore={:.3f} ms finalize={:.3f} ms total={:.3f} ms",
                                        document->source_path()
                                            ? lfs::core::
                                                  path_to_utf8(
                                                      *document
                                                           ->source_path())
                                            : std::string{
                                                  "<untitled>"},
                                        milliseconds(hydration_started, source_opened_at), milliseconds(source_opened_at, payload_staged_at), milliseconds(queued_at, commit_started), milliseconds(commit_started, scene_committed_at), milliseconds(scene_committed_at, selection_restored_at), milliseconds(selection_restored_at, trainer_restored_at), milliseconds(trainer_restored_at, hydration_finished), milliseconds(hydration_started, hydration_finished));
                                    LOG_DEBUG(
                                        "Project hydration substages: path={} splat_read={:.3f} ms splat_hash={:.3f} ms splat_copy={:.3f} ms splat_materialize={:.3f} ms trainer_restore={:.3f} ms",
                                        document->source_path()
                                            ? lfs::core::
                                                  path_to_utf8(
                                                      *document
                                                           ->source_path())
                                            : std::string{
                                                  "<untitled>"},
                                        report.splat_read_ms, report.splat_hash_ms, report.splat_copy_ms, report.splat_materialize_ms, milliseconds(selection_restored_at, trainer_restored_at));
                                    LOG_INFO(
                                        "Project background hydration complete: {} (hydrated={}, invalidated={}, selection={})",
                                        document->source_path()
                                            ? lfs::core::
                                                  path_to_utf8(
                                                      *document
                                                           ->source_path())
                                            : std::string{
                                                  "<untitled>"},
                                        report.hydrated_payload_units, report.invalidated_payload_units, report.selection_installed ? "restored" : "preserved-live");
                                },
                            .cancel =
                                [plan] {
                                    plan->reset();
                                },
                        });
                    if (!posted) {
                        plan->reset();
                        if (project_open_job) {
                            viewer_.jobs().finishWork(
                                *project_open_job, false,
                                "The project hydration work was canceled.");
                        }
                        if (!stop.stop_requested()) {
                            markHydrationFailed(
                                epoch,
                                "The project hydration work could not be queued.");
                        }
                    }
                });
        } catch (const std::bad_alloc& error) {
            hydration_.store(
                Hydration::Failed,
                std::memory_order_release);
            return fail<void>(
                lfs::ErrorCode::ResourceExhausted,
                "Project hydration could not start.",
                error.what(), "hydrate.thread");
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): mark hydration Failed and return a typed error.
            hydration_.store(
                Hydration::Failed,
                std::memory_order_release);
            return fail<void>(
                lfs::ErrorCode::Unavailable,
                "Project hydration could not start.",
                error.what(), "hydrate.thread");
        } catch (...) {
            // LFS-CENSUS-OK(empty-catch): mark hydration Failed and return a typed error.
            hydration_.store(
                Hydration::Failed,
                std::memory_order_release);
            return fail<void>(
                lfs::ErrorCode::Internal,
                "Project hydration could not start.",
                "unknown exception while creating hydration worker",
                "hydrate.thread");
        }
        return {};
    }

    void ProjectLifecycle::markHydrationFailed(
        const std::uint64_t epoch,
        const std::string& detail,
        std::string user_message) {
        viewer_.postWork({
            .run =
                [this, epoch, detail, user_message = std::move(user_message)] {
                    if (epoch_.load(
                            std::memory_order_acquire) !=
                        epoch) {
                        return;
                    }
                    hydration_error_ = detail;
                    if (project_open_job_) {
                        if (auto job = viewer_.jobs().peek(*project_open_job_);
                            job && job->running()) {
                            viewer_.jobs().failed(
                                *project_open_job_, detail, "Project open failed");
                            viewer_.jobs().free(*project_open_job_);
                        }
                        project_open_job_.reset();
                    }
                    hydration_.store(
                        Hydration::Failed,
                        std::memory_order_release);
                    viewer_.noteHydrationTerminalForRestoreTicket(
                        active_restore_ticket_);
                    const bool scene_was_dirty =
                        scene_dirty_.load(
                            std::memory_order_acquire);
                    const bool payload_was_dirty =
                        payload_dirty_.load(
                            std::memory_order_acquire);
                    if (auto* manager =
                            viewer_.getSceneManager()) {
                        auto& scene =
                            manager->getScene();
                        std::unordered_set<
                            lfs::core::Uuid>
                            project_payloads;
                        if (document_) {
                            for (const auto& state :
                                 document_
                                     ->payload_states()) {
                                project_payloads.insert(
                                    state.instance_uuid);
                            }
                        }
                        for (const auto* node :
                             scene.getNodes()) {
                            if (node &&
                                project_payloads
                                    .contains(
                                        node->uuid) &&
                                node->payload_hydration ==
                                    lfs::core::
                                        PayloadHydrationState::
                                            Unloaded) {
                                static_cast<void>(
                                    scene.setPayloadHydrationState(
                                        node->uuid,
                                        lfs::core::
                                            PayloadHydrationState::
                                                Failed));
                            }
                        }
                    }
                    scene_dirty_.store(
                        scene_was_dirty,
                        std::memory_order_release);
                    payload_dirty_.store(
                        payload_was_dirty,
                        std::memory_order_release);
                    LOG_ERROR(
                        "Project hydration failed; the coherent shell remains active: {}",
                        detail);
                    // The log keeps the developer detail; the toast shows the user message.
                    publishProjectToast(
                        lfs::ErrorCode::Unavailable,
                        lfs::ErrorDomain::IO,
                        user_message.empty() ? detail : user_message,
                        gui::error_op::kOpenProject);
                },
            .cancel = [] {},
        });
    }

    lfs::Result<void>
    ProjectLifecycle::newProject(
        const ProjectSwitchDisposition disposition, const NewProjectPurpose purpose) {
        if (auto preflight =
                preflightSwitch(disposition);
            !preflight) {
            return preflight;
        }
        std::optional<std::filesystem::path> discard_master;
        if (disposition ==
            ProjectSwitchDisposition::DiscardChanges) {
            if (recovered_master_path_) {
                discard_master = *recovered_master_path_;
            } else if (document_ &&
                       document_->source_path()) {
                discard_master =
                    *document_->source_path();
            }
        }
        auto created =
            ProjectDocument::create(
                lfs::core::generate_uuid_v4());
        if (!created) {
            return lfs::Status::failure(
                std::move(created).error());
        }
        if (deferCollisionSwitch([this, disposition, purpose] { return newProject(disposition, purpose); }))
            return {};
        if (!viewer_.getDataLoader() ||
            !viewer_.getDataLoader()->clearScene()) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The current scene could not be cleared.",
                "The scene clear request was rejected before switching projects",
                "project.new");
        }
        if (purpose == NewProjectPurpose::NewDocument)
            lfs::python::reset_slam_project();
        stopHydrationThreads();
        cached_project_info_.reset();
        cached_bound_checkpoint_iteration_.reset();
        clearStoredTrainingSession();
        clearPendingExplicitPreview();
        document_ =
            std::make_shared<ProjectDocument>(
                std::move(*created));
        last_captured_selection_serial_.reset();
        captured_splat_serials_.clear();
        cleanupRecoverySession();
        if (discard_master) {
            removeDiscardedAutosaveArtifacts(
                *discard_master);
        }
        removeScratchAutosave();
        freezeTempProjectDirectory();
        adopted_training_snapshot_count_ = 0;
        resetSaveRecovery();
        application_close_pending_ = false;
        suppress_training_adoption_ = false;
        close_save_state_.store(
            CloseSaveState::Idle,
            std::memory_order_release);
        viewer_.deactivateProjectTools();
        // A new document clears project-owned data, but it is not a workspace
        // preset. Preserve the live panel arrangement and desktop geometry.
        viewer_.resetProjectState(/*reset_panel_registry=*/false);
        if (auto* rendering = viewer_.getRenderingManager()) {
            rendering->clearLearnedSkybox();
            const auto live = rendering->getSettings();
            // Per-project fields are those VIEW.render_settings replaces on open.
            // A default document resets them; fields the chapter does not store stay.
            auto settings = live;
            if (auto reset = renderSettingsFromProjectJson(
                    renderSettingsToProjectJson(RenderSettings{}), live)) {
                settings = std::move(*reset);
            }
            (void)applyRenderingDefaults(settings, UserPreferences::instance().renderingDefaults());
            rendering->updateSettings(settings);
        }
        if (auto* input = viewer_.getInputController())
            input->applyNewProjectNavigationDefaults();
        active_restore_ticket_ = 0;
        recovery_prompt_pending_ = false;
        epoch_.fetch_add(
            1, std::memory_order_acq_rel);
        pending_dataset_relocation_.reset();
        hydration_.store(
            Hydration::Empty,
            std::memory_order_release);
        hydration_error_.clear();
        op::undoHistory().clear();
        scene_dirty_.store(
            false, std::memory_order_release);
        payload_dirty_.store(
            false, std::memory_order_release);
        storage_stats_ = {};
        compaction_suggested_ = false;
        autosave_sequence_ = 0;
        resetMaintenanceClocks();
        return {};
    }

    bool ProjectLifecycle::isDirty() {
        return hasDirtyProject();
    }

    lfs::Result<std::optional<lfs::io::project::ProjectLicense>>
    ProjectLifecycle::license() {
        if (!document_) {
            return fail<std::optional<lfs::io::project::ProjectLicense>>(
                lfs::ErrorCode::FailedPrecondition,
                "There is no active project document.",
                "Project lifecycle has not created or opened a document",
                "project.document");
        }
        const std::lock_guard document_lock(document_access_mutex_);
        return document_->project().license();
    }

    lfs::Result<void> ProjectLifecycle::setLicense(
        const lfs::io::project::ProjectLicense& license) {
        if (!document_) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "There is no active project document.",
                "Project lifecycle has not created or opened a document",
                "project.document");
        }
        const std::lock_guard document_lock(document_access_mutex_);
        cached_project_info_.reset();
        return document_->set_license(license);
    }

    lfs::Result<void> ProjectLifecycle::adoptImportLicense(
        const std::optional<std::vector<uint8_t>>& license_bytes) {
        if (!document_) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "There is no active project document.",
                "Project lifecycle has not created or opened a document",
                "project.document");
        }
        const std::lock_guard document_lock(document_access_mutex_);
        auto adopted = document_->adopt_import_license(license_bytes);
        if (adopted)
            cached_project_info_.reset();
        return adopted;
    }

    lfs::Result<void> ProjectLifecycle::clearLicense() {
        if (!document_) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "There is no active project document.",
                "Project lifecycle has not created or opened a document",
                "project.document");
        }
        const std::lock_guard document_lock(document_access_mutex_);
        cached_project_info_.reset();
        return document_->clear_license();
    }

    lfs::Result<void> ProjectLifecycle::setPreview(
        const std::span<const std::byte> png_bytes,
        const std::filesystem::path& expected_path,
        std::string expected_project_uuid) {
        if (png_bytes.empty()) {
            return fail<void>(
                lfs::ErrorCode::InvalidArgument,
                "The project preview is empty.",
                "An explicit thumbnail write requires preview bytes",
                "THMB");
        }
        if (auto allowed = thumbnailWriteAllowed(); !allowed) {
            return allowed;
        }
        auto active = info();
        if (!active) {
            return lfs::Result<void>::failure(std::move(active).error());
        }
        if (!active->path) {
            return fail<void>(lfs::ErrorCode::FailedPrecondition,
                              "This project has no path; use Save As.",
                              "An untitled project cannot receive a thumbnail write",
                              "project.path");
        }
        if (!expected_path.empty()) {
            auto expected = normalizedProjectPath(expected_path);
            if (!expected) {
                return lfs::Status::failure(
                    std::move(expected).error());
            }
            if (active->path->lexically_normal() !=
                expected->lexically_normal()) {
                return fail<void>(
                    lfs::ErrorCode::FailedPrecondition,
                    "The captured thumbnail no longer belongs to this project.",
                    "The active project path changed before the thumbnail write",
                    "project.path");
            }
        }
        if (!expected_project_uuid.empty()) {
            auto parsed = lfs::core::Uuid::from_string(
                expected_project_uuid);
            if (!parsed) {
                return fail<void>(
                    lfs::ErrorCode::InvalidArgument,
                    "The project identity is invalid.",
                    expected_project_uuid, "project.uuid");
            }
            if (active->project_uuid != parsed->to_string()) {
                return fail<void>(
                    lfs::ErrorCode::FailedPrecondition,
                    "The captured thumbnail no longer belongs to this project.",
                    "The active project identity changed before the thumbnail write",
                    "project.uuid");
            }
        }
        if (auto allowed = thumbnailWriteAllowed(); !allowed) {
            return allowed;
        }
        last_project_write_error_.clear();
        last_project_write_error_code_.reset();
        pending_preview_png_.assign(
            png_bytes.begin(), png_bytes.end());
        ++pending_preview_generation_;
        pending_preview_path_ = active->path->lexically_normal();
        pending_preview_project_uuid_ = active->project_uuid;
        if (close_save_state_.load(
                std::memory_order_acquire) ==
            CloseSaveState::Saving) {
            return {};
        }
        if (auto started = startThumbnailWrite(); !started) {
            clearPendingExplicitPreview();
            return started;
        }
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::preflightCreateDestination(
        const std::filesystem::path& path,
        const bool allow_existing_destination_replacement) {
        auto normalized = normalizedProjectPath(path);
        if (!normalized) {
            return lfs::Status::failure(
                std::move(normalized).error());
        }
        if (isScratchPath(*normalized)) {
            return fail<void>(
                lfs::ErrorCode::InvalidArgument,
                "A project cannot be created in scratch storage.",
                "the requested destination is reserved for crash recovery",
                "project.path");
        }
        if (auto preflight =
                lfs::io::project::preflight_first_save_destination(
                    *normalized,
                    allow_existing_destination_replacement);
            !preflight) {
            return lfs::Status::failure(
                std::move(preflight).error());
        }
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::bindUntitledSessionToMaster(
        const std::filesystem::path& destination,
        const bool allow_existing_destination_replacement,
        const bool wait_for_write) {
        if (auto waited =
                waitOutBackgroundAutosaveForExplicitSave();
            !waited) {
            return waited;
        }
        if (!document_) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The project document is unavailable.",
                "first project binding requires a live project document",
                "project.document");
        }
        auto started = [&]() -> lfs::Result<void> {
        // Standalone restores can carry a live model without a project CKPT.
        // Save As owns the decision to capture that trainer's snapshot.
#if LFS_BUILD_TRAINER
            if (const auto* trainer = viewer_.getTrainer(); trainer && trainer->getParams().resume_checkpoint) {
                return saveAs(destination, false, allow_existing_destination_replacement);
            }
#endif
            if (auto synchronized = synchronizeDocumentFromViewer();
                !synchronized) {
                return synchronized;
            }
            ProjectDocumentSaveOptions options;
            options.commit.kind =
                lfs::io::project::CommitKind::Explicit;
            options.commit.commit_uuid =
                lfs::core::generate_uuid_v4();
            options.file_uuid = lfs::core::generate_uuid_v4();
            options.index_compression =
                lfs::io::project::IndexCompression::Zstd;
            options.disk_reserve_bytes = 64ull * 1024 * 1024;
            options.allow_existing_destination_replacement =
                allow_existing_destination_replacement;
            options.leave_unbound = false;
            return startDocumentWrite(
                ProjectWritePurpose::SaveAs,
                document_, destination, std::move(options));
        }();
        if (!started) {
            return started;
        }
        if (!wait_for_write) {
            return {};
        }
        if (project_write_thread_.joinable()) {
            project_write_thread_.join();
            settleProjectWrite();
        }
        if (!hasSourcePath()) {
            return fail<void>(
                last_project_write_error_code_.value_or(
                    lfs::ErrorCode::Unavailable),
                "The project could not be created.",
                last_project_write_error_.empty()
                    ? "first project binding did not set a source path"
                    : last_project_write_error_,
                "project.path");
        }
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::createProjectAt(
        const std::filesystem::path& path,
        const ProjectSwitchDisposition disposition,
        const bool allow_existing_destination_replacement) {
        if (auto preflight = preflightCreateDestination(
                path, allow_existing_destination_replacement);
            !preflight) {
            return preflight;
        }
        auto normalized = normalizedProjectPath(path);
        if (!normalized) {
            return lfs::Status::failure(
                std::move(normalized).error());
        }
        if (auto preflight = preflightSwitch(disposition); !preflight)
            return preflight;
        if (deferCollisionSwitch([this] {
                viewer_.performPendingTrainingAction();
                return lfs::Result<void>{};
            })) {
            viewer_.pending_training_action_ = VisualizerImpl::PendingTrainingAction::CreateProject;
            viewer_.pending_create_project_path_ = path;
            viewer_.pending_create_allow_existing_destination_replacement_ = allow_existing_destination_replacement;
            viewer_.pending_new_project_disposition_ = disposition;
            return {};
        }
        if (auto created = newProject(disposition); !created) {
            return created;
        }
        std::error_code create_error;
        lfs::core::native_fs::create_directories(
            normalized->parent_path(), create_error);
        if (create_error) {
            return fail<void>(
                lfs::ErrorCode::PermissionDenied,
                "The project folder could not be created.",
                create_error.message(),
                "project.path");
        }
        return bindUntitledSessionToMaster(
            *normalized, allow_existing_destination_replacement);
    }

    bool ProjectLifecycle::hasSourcePath() const {
        if (recovered_master_path_) {
            return !isScratchPath(*recovered_master_path_);
        }
        return document_ && document_->source_path() &&
               !isScratchBoundSession();
    }

    std::optional<bool> ProjectLifecycle::dirtyProjectPreflight() const {
        if (const auto* shaders = viewer_.getShaderService(); shaders && shaders->dirty())
            return true;
        if (close_save_state_.load(
                std::memory_order_acquire) ==
            CloseSaveState::Saving) {
            return true;
        }
        if (viewer_.jobs().anyRunning(
                JobType::ProjectWrite)) {
            return true;
        }
        if (!document_) {
            return false;
        }
        return std::nullopt;
    }

    bool ProjectLifecycle::hasDirtyProject() {
        if (const auto dirty = dirtyProjectPreflight()) {
            return *dirty;
        }
        // Never let a silent training snapshot adoption
        // satisfy the exit gate as NotDirty.
        if (!application_close_pending_ &&
            !suppress_training_adoption_) {
            if (auto adopted =
                    adoptCompletedTrainingSnapshot();
                !adopted) {
                const auto warning =
                    developerError(adopted.error());
                if (warning !=
                    last_unadoptable_training_snapshot_warning_) {
                    last_unadoptable_training_snapshot_warning_ =
                        warning;
                    LOG_ERROR(
                        "Could not adopt the completed training project generation: {}",
                        warning);
                }
                return true;
            }
            last_unadoptable_training_snapshot_warning_
                .clear();
        }
        return hasDirtyProjectAfterPreflight();
    }

    bool ProjectLifecycle::hasDirtyProjectAfterPreflight() const {
        // Training requires camera nodes; scene teardown clears the trainer before
        // removing nodes. A blank untitled session has no nodes, so the active
        // training and blank-session returns are mutually exclusive. Keep the
        // save/exit ordering here for both callers.
        if (viewer_.getTrainer() &&
            viewer_.getTrainerManager() &&
            viewer_.getTrainerManager()
                ->isTrainingActive() &&
            !viewer_.getTrainerManager()
                 ->isPausedAtCheckpointBaseline() &&
            (!viewer_.getTrainerManager()->isPaused() ||
             isTrainingCheckpointStale())) {
            return true;
        }
        if (isBlankUntitledSession()) {
            return false;
        }
        if (isScratchBoundSession()) {
            return true;
        }
        if (!pending_preview_png_.empty()) {
            return true;
        }
        if (canFlushFinishedTrainerSnapshot()) {
            return true;
        }
        if (scene_dirty_.load(
                std::memory_order_acquire) ||
            payload_dirty_.load(
                std::memory_order_acquire)) {
            return true;
        }
        if (const auto* parameter_manager =
                viewer_.getParameterManager();
            parameter_manager && parameter_manager->isDirty()) {
            return true;
        }
        return hasHardDirtyChapters(*document_);
    }

    bool ProjectLifecycle::hasDirtyProjectForDisplay() const {
        if (const auto dirty = dirtyProjectPreflight()) {
            return *dirty;
        }
        return hasDirtyProjectAfterPreflight();
    }

    bool ProjectLifecycle::containsEmbeddedSecrets()
        const {
        if (!document_) {
            return false;
        }
        const auto value =
            document_->editor().dom().get_json(
                "contains_embedded_secrets");
        return value && value->is_boolean() &&
               value->get<bool>();
    }

    ProjectLifecycle::CloseSaveStatus
    ProjectLifecycle::beginOrPollCloseSave() {
        const bool closing = application_close_pending_;
        settleProjectWrite();
        if (closing && !application_close_pending_)
            return CloseSaveStatus::Saving; // Settlement cancelled this exit attempt.
        markApplicationClosePending();
        // Keep pumping the window while the reader finishes its current chunk.
        // Joining it in the destructor would make a normal Close look hung.
        if (pending_collision_open_) {
            settleCollisionOpen();
            if (pending_collision_open_)
                return CloseSaveStatus::Saving;
        }
        switch (close_save_state_.load(
            std::memory_order_acquire)) {
        case CloseSaveState::Saving:
            return CloseSaveStatus::Saving;
        case CloseSaveState::Succeeded:
            return CloseSaveStatus::Succeeded;
        case CloseSaveState::Failed:
            // Report this attempt once, then arm the state machine for a
            // subsequent titlebar/File close attempt. close_save_error_ stays
            // available for the fallback prompt until that attempt begins or
            // the user cancels it.
            close_save_state_.store(
                CloseSaveState::Idle,
                std::memory_order_release);
            return CloseSaveStatus::Failed;
        case CloseSaveState::Idle:
            break;
        }

        if (pending_explicit_save_regenerate_preview_) {
            return CloseSaveStatus::Saving;
        }

        if (!hasDirtyProject()) {
            // Window-close X / File-Exit of a clean session: Skip any
            // unanswered recovery offer and drop the untitled scratch.
            // Otherwise the session's own autosave holds nothing unsaved,
            // so teardown removes it like a Discard exit. Emergency
            // ForceExit never reaches this function, so crash files
            // survive an X11/interrupt teardown.
            if (recovery_prompt_pending_ &&
                pending_recovery_candidate_) {
                ++recovery_prompt_generation_;
                const auto candidate =
                    *pending_recovery_candidate_;
                handleRecoverySkip(candidate);
                recovery_prompt_pending_ = false;
            } else {
                markCloseDiscardRequested();
            }
            removeScratchAutosave();
            return CloseSaveStatus::NotDirty;
        }
        if (hydration_.load(std::memory_order_acquire) ==
            Hydration::Failed) {
            const auto error = failedHydrationWriteError(
                hydration_error_);
            {
                std::lock_guard lock(close_save_mutex_);
                close_save_error_ = developerError(error);
            }
            close_save_state_.store(
                CloseSaveState::Failed,
                std::memory_order_release);
            return CloseSaveStatus::Failed;
        }
        if (viewer_.jobs().anyRunning(
                JobType::ProjectWrite)) {
            cancelBackgroundAutosaveIfRunning();
            return CloseSaveStatus::Saving;
        }
        if (!settings_.auto_save_on_close ||
            !document_ ||
            !document_->source_path() ||
            isScratchBoundSession()) {
            return CloseSaveStatus::NeedsPrompt;
        }
        if (viewer_.getTrainer()) {
            auto* const manager =
                viewer_.getTrainerManager();
            const bool training_snapshot =
                (manager &&
                 (manager->isTrainingActive() ||
                  manager
                      ->isCompletionPending())) ||
                canFlushFinishedTrainerSnapshot();
            if (training_snapshot) {
                auto started =
                    startLiveTrainingSnapshotWrite(
                        ProjectWritePurpose::
                            TrainingCloseSave,
                        false);
                if (!started) {
                    {
                        std::lock_guard lock(
                            close_save_mutex_);
                        close_save_error_ =
                            developerError(
                                started.error());
                    }
                    close_save_state_.store(
                        CloseSaveState::Failed,
                        std::memory_order_release);
                    return CloseSaveStatus::Failed;
                }
                close_save_state_.store(
                    CloseSaveState::Saving,
                    std::memory_order_release);
                return CloseSaveStatus::Saving;
            }
        }
        if (auto synchronized =
                synchronizeDocumentFromViewer();
            !synchronized) {
            {
                std::lock_guard lock(
                    close_save_mutex_);
                close_save_error_ =
                    developerError(
                        synchronized.error());
            }
            close_save_state_.store(
                CloseSaveState::Failed,
                std::memory_order_release);
            return CloseSaveStatus::Failed;
        }

        const auto document = document_;
        const auto path =
            recovered_master_path_.value_or(
                *document_->source_path());
        const ProjectDocumentSaveOptions options{
            .commit =
                {
                    .kind =
                        recovered_master_path_
                            ? lfs::io::project::
                                  CommitKind::Recovered
                            : lfs::io::project::
                                  CommitKind::Explicit,
                    .commit_uuid =
                        lfs::core::
                            generate_uuid_v4(),
                    .snapshot_uuid = {},
                    .wallclock_unix_ns =
                        unixTimeNs(),
                    .extra_reader_capabilities =
                        {},
                    .extra_writer_capabilities =
                        {},
                },
            .file_uuid =
                lfs::core::generate_uuid_v4(),
            .index_compression =
                lfs::io::project::
                    IndexCompression::Zstd,
            .disk_reserve_bytes =
                64ull * 1024 * 1024,
            // Save-on-close is automatic: carry THMB
            // forward rather than issuing a render,
            // unless an explicit thumbnail is pending.
            .preview_png = pending_preview_png_,
            .writer_lock_lease =
                recovery_session_
                    ? std::optional{
                          recovery_session_->writer_lock()}
                    : std::nullopt,
        };
        if (!pending_preview_png_.empty()) {
            in_flight_preview_generation_ =
                pending_preview_generation_;
        }
        {
            std::lock_guard lock(
                close_save_mutex_);
            close_save_error_.clear();
        }
        auto started = startDocumentWrite(
            ProjectWritePurpose::CloseSave,
            document, path, options);
        if (!started) {
            {
                std::lock_guard lock(
                    close_save_mutex_);
                close_save_error_ =
                    developerError(
                        started.error());
            }
            close_save_state_.store(
                CloseSaveState::Failed,
                std::memory_order_release);
            return CloseSaveStatus::Failed;
        }
        close_save_state_.store(
            CloseSaveState::Saving,
            std::memory_order_release);
        return CloseSaveStatus::Saving;
    }

    void ProjectLifecycle::resetCloseSaveAttempt() {
        application_close_pending_ = false;
        suppress_training_adoption_ = false;
        if (close_save_state_.load(
                std::memory_order_acquire) ==
            CloseSaveState::Saving) {
            return;
        }
        {
            std::lock_guard lock(
                close_save_mutex_);
            close_save_error_.clear();
        }
        close_save_state_.store(
            CloseSaveState::Idle,
            std::memory_order_release);
    }

    std::string ProjectLifecycle::closeSaveError()
        const {
        std::lock_guard lock(close_save_mutex_);
        return close_save_error_;
    }

    bool ProjectLifecycle::isApplicationClosePending() const {
        return application_close_pending_;
    }

    void ProjectLifecycle::markApplicationClosePending() {
        if (pending_collision_open_) {
            pending_collision_open_->worker.request_stop();
            viewer_.jobs().requestCancel(pending_collision_open_->job);
        }
        if (auto* gui = viewer_.getGuiManager())
            gui->asyncTasks().dropSceneReplacement();
        application_close_pending_ = true;
        cancelTrainingStartPreparation();
    }

    void ProjectLifecycle::markCloseDiscardRequested() {
        close_discard_requested_ = true;
    }

    void ProjectLifecycle::removeDiscardedAutosaveArtifacts(
        const std::filesystem::path& master) {
        // Scratch/temp masters stay locked by scratch_lock_ until
        // removeScratchAutosave() releases the lease. That helper owns
        // sidecar + master cleanup; acquiring here only warns.
        if (isScratchPath(master)) {
            return;
        }
        if (auto removed =
                lfs::io::project::
                    remove_autosave_artifacts(
                        master);
            !removed) {
            LOG_WARN(
                "Discarded autosave cleanup failed for {}: {}",
                lfs::core::path_to_utf8(master),
                developerError(removed.error()));
        }
    }

    void ProjectLifecycle::setSuppressTrainingAdoption(
        const bool suppress) {
        suppress_training_adoption_ = suppress;
    }

    ProjectMenuInfo ProjectLifecycle::menuInfo()
        const {
        const std::lock_guard lock(
            settings_mutex_);
        ProjectMenuInfo result{
            .reopen_last_project =
                settings_.reopen_last_project,
            .auto_save_on_close =
                settings_.auto_save_on_close,
            .embed_dataset_by_default =
                settings_.embed_dataset_by_default,
            .autosave_interval_seconds =
                settings_.autosave_interval_seconds,
            .recent_projects = {},
        };
        result.recent_projects.reserve(
            settings_.mru.size());
        for (const auto& entry : settings_.mru) {
            result.recent_projects.push_back({
                .project_uuid =
                    entry.project_uuid.to_string(),
                .last_known_path =
                    entry.last_known_path,
            });
        }
        return result;
    }

    ProjectWritePoll ProjectLifecycle::pollWrite() {
        settleProjectWrite();
        ProjectWritePoll poll;
        poll.running = pending_explicit_save_regenerate_preview_.has_value() ||
                       !pending_preview_png_.empty();
        if (project_write_job_) {
            const auto job = viewer_.jobs().peek(
                *project_write_job_);
            poll.running = poll.running || !job || job->running();
            if (job) {
                poll.error = job->error;
                poll.error_code = job->error_code;
            }
        }
        if (project_write_job_ && cached_project_info_) {
            poll.generation = cached_project_info_->generation;
            poll.path = cached_project_info_->path;
        } else if (document_) {
            poll.generation = document_->generation();
            poll.path =
                isScratchBoundSession()
                    ? std::nullopt
                    : (recovered_master_path_
                           ? recovered_master_path_
                           : document_->source_path());
        }
        if (poll.error.empty()) {
            poll.error = last_project_write_error_;
            poll.error_code =
                last_project_write_error_code_;
        }
        return poll;
    }

    std::filesystem::path ProjectLifecycle::loadedDatasetPath() const {
        const auto* manager = viewer_.getSceneManager();
        if (!manager || !manager->hasDataset()) {
            return {};
        }
        auto path = manager->getDatasetPath();
        if (path.empty()) {
#if LFS_BUILD_TRAINER
            if (const auto* trainer = viewer_.getTrainer()) {
                path = trainer->getParams().dataset.data_path;
            }
#endif
        }
        return path;
    }

    lfs::Result<ProjectTrainingSource>
    ProjectLifecycle::trainingSource() {
        const auto* parameters = viewer_.getParameterManager();
        auto dataset_path = loadedDatasetPath();
        if (!parameters || dataset_path.empty()) {
            return fail<ProjectTrainingSource>(
                lfs::ErrorCode::FailedPrecondition,
                "Load a dataset first.",
                "a training project needs the loaded dataset's folder and its parameters",
                "project.training_source");
        }
        auto snapshot = parameters->capturePendingProjectState();
        if (!snapshot) {
            return std::move(snapshot).error();
        }
        // Record the dataset and initialization as a project save does.
        lfs::training::absolutize_dataset_path_for_snapshot(dataset_path);
        snapshot->dataset.data_path = dataset_path;
        std::optional<lfs::io::project::TrainingProjectInitialization> initialization;
#if LFS_BUILD_TRAINER
        if (const auto* trainer = viewer_.getTrainer()) {
            if (const auto& init_path = trainer->getParams().init_path; init_path && !init_path->empty()) {
                const auto& scene = viewer_.getScene();
                const auto origin = scene.getTrainingDataOrigin();
                auto& recorded = initialization.emplace();
                recorded.init_path = lfs::core::utf8_to_path(*init_path);
                recorded.data_origin = {origin.x, origin.y, origin.z};
                if (const auto& center = scene.getSceneCenter(); center.is_valid() && center.numel() == 3) {
                    const auto cpu = center.cpu();
                    const auto* values = cpu.ptr<float>();
                    recorded.scene_center = std::array{values[0], values[1], values[2]};
                }
            }
        }
#endif
        auto dataset_root =
            projectDatasetReferencePath(dataset_path, viewer_.getSceneManager());
        return ProjectTrainingSource{
            .parameters = std::move(*snapshot),
            .dataset_root = std::move(dataset_root),
            .initialization = std::move(initialization),
        };
    }

    lfs::Result<ProjectInfo>
    ProjectLifecycle::info() {
        settleProjectWrite();
        if (!document_) {
            return fail<ProjectInfo>(
                lfs::ErrorCode::FailedPrecondition,
                "There is no active project document.",
                "Project lifecycle has not created or opened a document",
                "project.document");
        }
        const bool close_save_running =
            close_save_state_.load(
                std::memory_order_acquire) ==
            CloseSaveState::Saving;
        if (close_save_running || project_write_job_ ||
            pending_explicit_save_regenerate_preview_) {
            auto result =
                cached_project_info_
                    .value_or(ProjectInfo{});
            const auto job = project_write_job_
                                 ? viewer_.jobs().peek(*project_write_job_)
                                 : std::nullopt;
            result.project_write_running =
                true;
            result.project_write_stage = job
                                             ? job->stage
                                             : (pending_explicit_save_regenerate_preview_
                                                    ? "Waiting for training snapshot"
                                                    : std::string{});
            result.project_write_progress =
                job ? job->progress : 0.0F;
            result.project_write_error =
                job ? job->error
                    : std::string{};
            result.project_write_error_code =
                job ? job->error_code
                    : std::nullopt;
            result.autosave_sequence =
                autosave_sequence_;
            result.recovery_session =
                recovered_master_path_
                    .has_value();
            result.compaction_suggested =
                compaction_suggested_;
            result.physical_bytes =
                storage_stats_.physical_bytes;
            result.estimated_live_bytes =
                storage_stats_
                    .estimated_live_bytes;
            result.dead_bytes =
                storage_stats_.dead_bytes;
            result.dead_ratio =
                storage_stats_.dead_ratio;
            return result;
        }
        const std::lock_guard document_lock(
            document_access_mutex_);
        if (auto adopted =
                adoptCompletedTrainingSnapshot();
            !adopted) {
            // Unadoptable last training generation must
            // not fail read surfaces; MCP save_as
            // preflights through info().
            const auto warning =
                developerError(adopted.error());
            if (warning !=
                last_unadoptable_training_snapshot_warning_) {
                last_unadoptable_training_snapshot_warning_ =
                    warning;
                LOG_WARN(
                    "Discarding unadoptable training snapshot; project info continues with the current document: {}",
                    warning);
            }
        } else {
            last_unadoptable_training_snapshot_warning_
                .clear();
        }
        const bool blank_untitled =
            isBlankUntitledSession();
        const auto* manager =
            viewer_.getSceneManager();
        const auto* trainer_manager =
            viewer_.getTrainerManager();
        const bool live_dataset_available = [&] {
            const auto dataset_path = loadedDatasetPath();
            if (dataset_path.empty())
                return false;
            const auto root = lfs::core::native_fs::is_regular_file(dataset_path) &&
                                      lfs::io::Loader::isDatasetPath(dataset_path)
                                  ? lfs::io::resolve_dataset_root(dataset_path)
                                  : dataset_path;
            return lfs::core::native_fs::is_directory(root);
        }();
        const bool training_active =
            viewer_.getTrainer() && trainer_manager &&
            trainer_manager->isTrainingActive();
        const bool training_forces_dirty =
            training_active &&
            !trainer_manager
                 ->isPausedAtCheckpointBaseline() &&
            (!trainer_manager->isPaused() ||
             isTrainingCheckpointStale());
        const bool parameter_dirty = [&] {
            const auto* parameter_manager =
                viewer_.getParameterManager();
            return parameter_manager &&
                   parameter_manager->isDirty();
        }();
        const auto dirty_chapters =
            blank_untitled
                ? std::vector<std::string>{}
                : document_->dirty_chapters();
        const bool hard_dirty =
            training_forces_dirty ||
            isScratchBoundSession() ||
            canFlushFinishedTrainerSnapshot() ||
            (!blank_untitled &&
             (scene_dirty_.load(
                  std::memory_order_acquire) ||
              payload_dirty_.load(
                  std::memory_order_acquire) ||
              parameter_dirty ||
              hasHardDirtyChapters(*document_)));
        const bool session_dirty =
            !blank_untitled &&
            hasSessionSoftDirtyChapters(*document_);
        auto license = document_->project().license();
        if (!license) {
            return std::move(license).error();
        }
        ProjectInfo result{
            .path =
                isScratchBoundSession()
                    ? std::nullopt
                    : (recovered_master_path_
                           ? recovered_master_path_
                           : document_->source_path()),
            .project_uuid =
                document_->project_uuid().to_string(),
            .license_identifier =
                license->has_value()
                    ? (*license)->identifier
                    : std::string{},
            .generation = document_->generation(),
            .dirty = hard_dirty,
            .session_dirty = session_dirty,
            .dirty_chapters = dirty_chapters,
            .hydration_state =
                pending_collision_open_ ? "preparing" : hydrationName(hydration_.load(std::memory_order_acquire)),
            .payloads = {},
            .contains_embedded_secrets =
                containsEmbeddedSecrets(),
            .reopen_last_project =
                settings_.reopen_last_project,
            .auto_save_on_close =
                settings_.auto_save_on_close,
            .embed_dataset_by_default =
                settings_.embed_dataset_by_default,
            .dataset_external_available =
                resolveExternalDatasetRoot(*document_).has_value() ||
                live_dataset_available,
            .dataset_embedding_supported = document_->supports_dataset_embedding(isTemporalTraining(viewer_)),
            .embedded_dataset_complete = [&] {
                auto embedded = document_->parameters().embedded_dataset();
                return embedded && *embedded && (*embedded)->complete; }(),
            .embedded_dataset_entries = [&] {
                auto embedded = document_->parameters().embedded_dataset();
                return embedded && *embedded
                           ? static_cast<std::uint64_t>((*embedded)->entries.size())
                           : 0; }(),
            .autosave_interval_seconds =
                settings_
                    .autosave_interval_seconds,
            .autosave_dirty_epoch_threshold =
                settings_
                    .autosave_dirty_epoch_threshold,
            .project_write_running = false,
            .project_write_stage = {},
            .project_write_progress = 0.0F,
            .project_write_error =
                last_project_write_error_,
            .project_write_error_code =
                last_project_write_error_code_,
            .autosave_sequence =
                autosave_sequence_,
            .recovery_session =
                recovered_master_path_
                    .has_value(),
            .compaction_suggested =
                compaction_suggested_,
            .physical_bytes =
                storage_stats_.physical_bytes,
            .estimated_live_bytes =
                storage_stats_
                    .estimated_live_bytes,
            .dead_bytes =
                storage_stats_.dead_bytes,
            .dead_ratio =
                storage_stats_.dead_ratio,
            .hydration_error = hydration_error_,
            .recent_projects = {},
        };
        for (const auto& entry : settings_.mru) {
            result.recent_projects.push_back({
                .project_uuid =
                    entry.project_uuid.to_string(),
                .last_known_path =
                    entry.last_known_path,
            });
        }
        for (const auto& state :
             document_->payload_states()) {
            std::string payload_hydration =
                state.loaded
                    ? "loaded"
                    : "unloaded";
            if (manager) {
                if (const auto* node =
                        manager->getScene()
                            .getNodeByUuid(
                                state.instance_uuid)) {
                    switch (
                        node->payload_hydration) {
                    case lfs::core::
                        PayloadHydrationState::
                            NotApplicable:
                        payload_hydration =
                            "not_applicable";
                        break;
                    case lfs::core::
                        PayloadHydrationState::
                            Unloaded:
                        payload_hydration =
                            "unloaded";
                        break;
                    case lfs::core::
                        PayloadHydrationState::
                            Hydrating:
                        payload_hydration =
                            "hydrating";
                        break;
                    case lfs::core::
                        PayloadHydrationState::
                            Loaded:
                        payload_hydration =
                            "loaded";
                        break;
                    case lfs::core::
                        PayloadHydrationState::
                            Failed:
                        payload_hydration =
                            "failed";
                        break;
                    }
                } else {
                    payload_hydration =
                        "invalidated";
                }
            }
            result.payloads.push_back({
                .chapter =
                    state.fourcc.to_string(),
                .node_uuid =
                    state.instance_uuid.to_string(),
                .hydration_state =
                    std::move(
                        payload_hydration),
            });
        }
        cached_project_info_ = result;
        return result;
    }

    ProjectDisplayInfo ProjectLifecycle::displayInfo() {
        ProjectDisplayInfo result;
        if (!document_) {
            cached_project_display_info_.reset();
            cached_project_display_document_ = nullptr;
            return result;
        }

        // This read surface must never adopt a completed training snapshot or
        // otherwise mutate lifecycle state merely because the chrome redraws.
        result.dirty = hasDirtyProjectForDisplay();
        std::unique_lock document_lock(document_access_mutex_, std::try_to_lock);
        if (!document_lock.owns_lock()) {
            if (cached_project_display_info_ &&
                cached_project_display_document_ == document_.get()) {
                auto cached = *cached_project_display_info_;
                cached.dirty = result.dirty;
                return cached;
            }
            return result;
        }
        if (!isScratchBoundSession()) {
            result.path = recovered_master_path_
                              ? recovered_master_path_
                              : document_->source_path();
        }
        const auto title = document_->project().dom().get_json("title");
        if (title && title->is_string()) {
            auto value = title->get<std::string>();
            if (!value.empty()) {
                result.title = std::move(value);
            }
        }
        cached_project_display_info_ = result;
        cached_project_display_document_ = document_.get();
        return result;
    }

    void ProjectLifecycle::openStartupProject(
        const std::optional<
            std::filesystem::path>& explicit_path,
        const bool defer_recovery_scan) {
        if (!explicit_path && defer_recovery_scan) {
            startup_recovery_scan_pending_ = true;
            return;
        }
        std::vector<std::filesystem::path> known;
        {
            const std::lock_guard lock(
                settings_mutex_);
            known.reserve(settings_.mru.size());
            for (const auto& entry : settings_.mru) {
                known.push_back(
                    resolveProjectMruPath(
                        entry.last_known_path));
            }
        }
        if (explicit_path) {
            // Explicit startup projects must not pay the directory-sweep cost
            // before the first frame. Reuse the same worker used by the
            // deferred no-path recovery scan; opening the requested project
            // remains synchronous below so its ordering is unchanged.
            startup_recovery_scan_pending_ = true;
            runStartupRecoveryScan();
        } else {
            lfs::io::project::sweep_stale_licht_artifacts_for_known_masters(known);
            for (const auto& directory : scratchDirectories()) {
                lfs::io::project::sweep_stale_scratch_autosaves(
                    directory, {.verify_payloads = false});
            }
        }

        // Never auto-restore from MRU. Startup without an
        // explicit CLI project path leaves a blank session
        // after a clean previous session; the
        // recent-projects chooser (Python panel) offers
        // optional open when the MRU is non-empty. The
        // only exception is a detected unclean close with
        // a recoverable autosave, which routes into the
        // standard recovery prompt.
        if (!explicit_path) {
            offerStartupCrashRecovery();
            return;
        }
        pruneUnlockedScratchFilesExcept(
            isScratchPath(*explicit_path)
                ? std::optional{*explicit_path}
                : std::nullopt);
        if (auto opened = open(*explicit_path);
            !opened) {
            LOG_ERROR(
                "Failed to open startup project {}: {}",
                lfs::core::path_to_utf8(
                    *explicit_path),
                developerError(
                    opened.error()));
        } else if (auto* gui = viewer_.getGuiManager()) {
            gui->dismissStartupOverlay();
        }
    }

    void ProjectLifecycle::runStartupRecoveryScan() {
        if (!startup_recovery_scan_pending_) {
            return;
        }
        startup_recovery_scan_pending_ = false;

        std::vector<std::filesystem::path> known;
        {
            const std::lock_guard lock(settings_mutex_);
            known.reserve(settings_.mru.size());
            for (const auto& entry : settings_.mru) {
                known.push_back(resolveProjectMruPath(entry.last_known_path));
            }
        }
        startup_recovery_scan_ready_.store(false, std::memory_order_release);
        {
            const std::lock_guard lock(startup_recovery_scan_mutex_);
            startup_recovery_scan_candidates_.reset();
        }
        startup_recovery_scan_thread_ = std::jthread(
            [this, known = std::move(known),
             scratch_directories = scratchDirectories()](
                const std::stop_token stop_token) {
                LOG_TIMER("startup.recovery.scan");
                try {
                    if (stop_token.stop_requested()) {
                        return;
                    }
                    lfs::io::project::sweep_stale_licht_artifacts_for_known_masters(known);
                    if (stop_token.stop_requested()) {
                        return;
                    }
                    const lfs::io::project::RecoveryInspectionOptions detection_options{
                        .verify_payloads = false};
                    for (const auto& directory : scratch_directories) {
                        lfs::io::project::sweep_stale_scratch_autosaves(
                            directory, detection_options);
                        if (stop_token.stop_requested()) {
                            return;
                        }
                    }
                    auto candidates = inspectStartupRecoveryCandidates();
                    if (stop_token.stop_requested()) {
                        return;
                    }
                    {
                        const std::lock_guard lock(startup_recovery_scan_mutex_);
                        if (stop_token.stop_requested()) {
                            return;
                        }
                        startup_recovery_scan_candidates_ = std::move(candidates);
                    }
                } catch (const std::exception& error) {
                    LOG_WARN("Startup recovery scan failed: {}", error.what());
                    const std::lock_guard lock(startup_recovery_scan_mutex_);
                    startup_recovery_scan_candidates_.reset();
                } catch (...) {
                    LOG_WARN("Startup recovery scan failed with an unknown exception");
                    const std::lock_guard lock(startup_recovery_scan_mutex_);
                    startup_recovery_scan_candidates_.reset();
                }
                startup_recovery_scan_ready_.store(true, std::memory_order_release);
                viewer_.wakeMainLoop();
            });
    }

    void ProjectLifecycle::applyStartupRecoveryScan() {
        if (!startup_recovery_scan_ready_.exchange(
                false, std::memory_order_acquire)) {
            return;
        }
        if (startup_recovery_scan_thread_.joinable()) {
            startup_recovery_scan_thread_.join();
        }
        LOG_TIMER("startup.recovery.apply");
        offerStartupCrashRecovery();
    }

    void ProjectLifecycle::offerStartupCrashRecovery() {
        // Intentional closes remove crash files (#1652),
        // so an Offer here implies the previous session
        // ended uncleanly.
        auto candidate = selectStartupRecoveryCandidate();
        std::optional<std::filesystem::path> keep;
        if (candidate) {
            keep = candidate->master_path.empty()
                       ? candidate->selected_path
                       : candidate->master_path;
        }
        pruneUnlockedScratchFilesExcept(keep);
        if (!candidate) {
            return;
        }
        LOG_INFO(
            "Unclean shutdown left a recoverable autosave for {}; offering recovery",
            lfs::core::path_to_utf8(
                candidate->untitled_scratch
                    ? candidate->selected_path
                    : candidate->master_path));
        auto* gui = viewer_.getGuiManager();
        if (!gui) {
            return;
        }
        const auto previous_autosave_sequence =
            autosave_sequence_;
        autosave_sequence_ = std::max(
            autosave_sequence_,
            candidate->autosave_sequence);
        enqueueRecoveryPrompt(
            std::move(*candidate),
            ProjectSwitchDisposition::RequireClean,
            previous_autosave_sequence);
        gui->dismissStartupOverlay();
    }

    std::vector<ProjectLifecycle::RecoveryCandidate>
    ProjectLifecycle::inspectStartupRecoveryCandidates() {
        const lfs::io::project::RecoveryInspectionOptions detection_options{
            .verify_payloads = false};
        std::vector<RecoveryCandidate> offers;
        std::filesystem::path mru_path;
        {
            const std::lock_guard lock(
                settings_mutex_);
            if (!settings_.mru.empty()) {
                mru_path = resolveProjectMruPath(
                    settings_.mru.front()
                        .last_known_path);
            }
        }
        std::error_code ec;
        if (!mru_path.empty() &&
            lfs::core::native_fs::is_regular_file(
                mru_path, ec) &&
            !ec &&
            !isScratchPath(mru_path)) {
            auto inspection =
                lfs::io::project::
                    inspect_autosave_recovery(
                        mru_path, {}, detection_options);
            if (!inspection) {
                LOG_WARN(
                    "Startup recovery scan skipped for {}: {}",
                    lfs::core::path_to_utf8(mru_path),
                    developerError(
                        inspection.error()));
            } else if (
                inspection->disposition ==
                    lfs::io::project::
                        RecoveryDisposition::Offer &&
                inspection->selected_path) {
                offers.push_back(RecoveryCandidate{
                    .master_path = mru_path,
                    .selected_path =
                        inspection->selected_path
                            ->lexically_normal(),
                    .autosave_sequence =
                        inspection->autosave_sequence,
                    .commit_uuid =
                        inspection->commit_uuid,
                    .snapshot_uuid =
                        inspection->snapshot_uuid,
                    .wallclock_unix_ns =
                        inspection->wallclock_unix_ns,
                    .untitled_scratch = false,
                });
            }
        }
        for (const auto& scratch_dir : scratchDirectories()) {
            for (auto& inspection :
                 lfs::io::project::scan_scratch_autosaves(
                     scratch_dir, detection_options)) {
                if (inspection.disposition !=
                        lfs::io::project::
                            RecoveryDisposition::Offer ||
                    !inspection.selected_path) {
                    continue;
                }
                auto master =
                    inspection.selected_path
                        ->lexically_normal();
                auto selected = master;
                auto sequence = inspection.autosave_sequence;
                auto commit = inspection.commit_uuid;
                auto snapshot = inspection.snapshot_uuid;
                auto wallclock = inspection.wallclock_unix_ns;
                auto overlay =
                    lfs::io::project::inspect_autosave_recovery(
                        master, {}, detection_options);
                if (overlay &&
                    overlay->disposition ==
                        lfs::io::project::
                            RecoveryDisposition::Offer &&
                    overlay->selected_path) {
                    selected = overlay->selected_path
                                   ->lexically_normal();
                    sequence = overlay->autosave_sequence;
                    commit = overlay->commit_uuid;
                    snapshot = overlay->snapshot_uuid;
                    wallclock = overlay->wallclock_unix_ns;
                } else if (!overlay) {
                    LOG_WARN(
                        "Startup sidecar inspect skipped for {}: {}",
                        lfs::core::path_to_utf8(master),
                        developerError(overlay.error()));
                }
                offers.push_back(RecoveryCandidate{
                    .master_path = master,
                    .selected_path = selected,
                    .autosave_sequence = sequence,
                    .commit_uuid = commit,
                    .snapshot_uuid = snapshot,
                    .wallclock_unix_ns = wallclock,
                    .untitled_scratch = true,
                });
            }
        }
        return offers;
    }

    std::optional<ProjectLifecycle::RecoveryCandidate>
    ProjectLifecycle::selectStartupRecoveryCandidate() {
        std::optional<std::vector<RecoveryCandidate>> inspected;
        {
            const std::lock_guard lock(startup_recovery_scan_mutex_);
            if (startup_recovery_scan_candidates_) {
                inspected = std::move(startup_recovery_scan_candidates_);
                startup_recovery_scan_candidates_.reset();
            }
        }
        auto offers = inspected
                          ? std::move(*inspected)
                          : inspectStartupRecoveryCandidates();
        offers.erase(
            std::remove_if(
                offers.begin(), offers.end(),
                [this](const RecoveryCandidate& candidate) {
                    return isRecoveryDismissed(
                        DeclinedRecoveryIdentity{
                            .sidecar_path =
                                candidate.selected_path,
                            .autosave_sequence =
                                candidate.autosave_sequence,
                            .commit_uuid =
                                candidate.commit_uuid,
                        });
                }),
            offers.end());
        if (offers.empty()) {
            return std::nullopt;
        }
        return *std::ranges::max_element(
            offers,
            [](const RecoveryCandidate& lhs,
               const RecoveryCandidate& rhs) {
                if (lhs.wallclock_unix_ns !=
                    rhs.wallclock_unix_ns) {
                    return lhs.wallclock_unix_ns <
                           rhs.wallclock_unix_ns;
                }
                return lfs::core::path_to_generic_utf8(lhs.selected_path) <
                       lfs::core::path_to_generic_utf8(rhs.selected_path);
            });
    }

    void ProjectLifecycle::enqueueRecoveryPrompt(
        RecoveryCandidate candidate,
        const ProjectSwitchDisposition disposition,
        const std::uint64_t previous_autosave_sequence) {
        auto* gui = viewer_.getGuiManager();
        if (!gui) {
            return;
        }
        recovery_prompt_pending_ = true;
        pending_recovery_candidate_ = candidate;
        const auto prompt_epoch =
            epoch_.load(std::memory_order_acquire);
        const auto prompt_generation =
            ++recovery_prompt_generation_;
        namespace Keys = lichtfeld::Strings::Recovery;
        const auto display_name =
            candidate.untitled_scratch
                ? std::string(LOC(Keys::UNSAVED_SESSION))
                : lfs::core::path_to_utf8(candidate.master_path.stem());
        const auto saved_at = formatRecoverySavedTime(
            candidate.wallclock_unix_ns,
            candidate.selected_path);
        const auto body = LOCF(
            Keys::BODY, display_name, saved_at);
        lfs::core::ModalRequest request;
        request.title = LOC(Keys::CRASH_TITLE);
        request.body_rml = std::format(
            "<p>{}</p>",
            lfs::vis::gui::escapeRmlText(body));
        request.style = lfs::core::ModalStyle::Warning;
        request.width_dp = 500;
        request.buttons = {
            {LOC(Keys::RECOVER), "primary"},
        };
        if (!candidate.untitled_scratch) {
            request.buttons.push_back(
                {LOC(Keys::OPEN_SAVED), "secondary"});
        }
        request.buttons.push_back(
            {LOC(Keys::SKIP), "secondary"});
        request.on_result =
            [this, candidate, disposition,
             previous_autosave_sequence, prompt_epoch,
             prompt_generation](
                const lfs::core::ModalResult& result) {
                if (epoch_.load(
                        std::memory_order_acquire) !=
                        prompt_epoch ||
                    recovery_prompt_generation_ !=
                        prompt_generation) {
                    return;
                }
                recovery_prompt_pending_ = false;
                pending_recovery_candidate_.reset();
                namespace ResultKeys =
                    lichtfeld::Strings::Recovery;
                lfs::Result<void> opened;
                if (result.button_label ==
                    LOC(ResultKeys::RECOVER)) {
                    if (candidate.untitled_scratch) {
                        const auto master =
                            candidate.master_path.empty()
                                ? candidate.selected_path
                                : candidate.master_path;
                        const bool overlay =
                            !candidate.master_path.empty() &&
                            candidate.selected_path !=
                                candidate.master_path;
                        opened =
                            overlay
                                ? openRecovered(
                                      candidate.master_path,
                                      candidate.selected_path,
                                      disposition)
                                : openScratchRecovered(
                                      master, disposition);
                    } else {
                        opened = openRecovered(
                            candidate.master_path,
                            candidate.selected_path,
                            disposition);
                    }
                } else if (
                    !candidate.untitled_scratch &&
                    result.button_label ==
                        LOC(ResultKeys::OPEN_SAVED)) {
                    persistRecoveryDismissal(
                        DeclinedRecoveryIdentity{
                            .sidecar_path =
                                candidate.selected_path,
                            .autosave_sequence =
                                candidate.autosave_sequence,
                            .commit_uuid =
                                candidate.commit_uuid,
                        });
                    opened = openMaster(
                        candidate.master_path,
                        disposition);
                } else {
                    viewer_.keep_asset_manager_open_after_restore_ = false;
                    handleRecoverySkip(candidate);
                    autosave_sequence_ =
                        previous_autosave_sequence;
                    return;
                }
                if (!opened) {
                    LOG_ERROR(
                        "Recovery decision failed: {}",
                        developerError(
                            opened.error()));
                    publishProjectToast(
                        opened.error(),
                        gui::error_op::kOpenProject);
                }
            };
        request.on_cancel =
            [this, candidate,
             previous_autosave_sequence, prompt_epoch,
             prompt_generation] {
                if (epoch_.load(
                        std::memory_order_acquire) !=
                        prompt_epoch ||
                    recovery_prompt_generation_ !=
                        prompt_generation) {
                    return;
                }
                recovery_prompt_pending_ = false;
                pending_recovery_candidate_.reset();
                viewer_.keep_asset_manager_open_after_restore_ = false;
                handleRecoverySkip(candidate);
                autosave_sequence_ =
                    previous_autosave_sequence;
            };
        gui->enqueueModal(std::move(request));
    }

    void ProjectLifecycle::handleRecoverySkip(
        const RecoveryCandidate& candidate) {
        persistRecoveryDismissal(
            DeclinedRecoveryIdentity{
                .sidecar_path = candidate.selected_path,
                .autosave_sequence =
                    candidate.autosave_sequence,
                .commit_uuid = candidate.commit_uuid,
            });
        if (candidate.untitled_scratch) {
            const auto master =
                candidate.master_path.empty()
                    ? candidate.selected_path
                    : candidate.master_path;
            if (!master.empty()) {
                if (auto removed =
                        lfs::io::project::
                            remove_autosave_artifacts(master);
                    !removed &&
                    removed.error().code() !=
                        lfs::ErrorCode::Unavailable) {
                    LOG_WARN(
                        "Could not remove skipped scratch sidecar {}: {}",
                        lfs::core::path_to_utf8(master),
                        developerError(removed.error()));
                }
                if (auto removed =
                        lfs::io::project::
                            remove_scratch_autosave(master);
                    !removed) {
                    LOG_WARN(
                        "Could not remove skipped scratch autosave {}: {}",
                        lfs::core::path_to_utf8(master),
                        developerError(removed.error()));
                }
            }
        }
        pending_recovery_candidate_.reset();
    }

    bool ProjectLifecycle::isRecoveryDismissed(
        const DeclinedRecoveryIdentity& identity) const {
        const auto matches =
            [&identity](
                const DismissedRecoveryEntry& stored) {
                if (stored.sidecar_path.lexically_normal() !=
                    identity.sidecar_path
                        .lexically_normal()) {
                    return false;
                }
                if (stored.autosave_sequence !=
                    identity.autosave_sequence) {
                    return false;
                }
                if (!stored.commit_uuid.is_nil() &&
                    !identity.commit_uuid.is_nil()) {
                    return stored.commit_uuid ==
                           identity.commit_uuid;
                }
                return true;
            };
        if (declined_recovery_ &&
            matches(*declined_recovery_)) {
            return true;
        }
        const std::lock_guard lock(settings_mutex_);
        return std::ranges::any_of(
            settings_.dismissed_recovery, matches);
    }

    void ProjectLifecycle::persistRecoveryDismissal(
        const DeclinedRecoveryIdentity& identity) {
        declined_recovery_ = identity;
        {
            const std::lock_guard lock(settings_mutex_);
            auto& entries = settings_.dismissed_recovery;
            std::erase_if(
                entries,
                [&identity](
                    const DismissedRecoveryEntry& stored) {
                    return stored.sidecar_path
                                   .lexically_normal() ==
                               identity.sidecar_path
                                   .lexically_normal() &&
                           stored.autosave_sequence ==
                               identity.autosave_sequence &&
                           (stored.commit_uuid.is_nil() ||
                            identity.commit_uuid.is_nil() ||
                            stored.commit_uuid ==
                                identity.commit_uuid);
                });
            entries.push_back(identity);
            constexpr std::size_t kMaxDismissed = 64;
            if (entries.size() > kMaxDismissed) {
                entries.erase(
                    entries.begin(),
                    entries.begin() +
                        static_cast<std::ptrdiff_t>(
                            entries.size() -
                            kMaxDismissed));
            }
        }
        if (auto persisted = persistSettings();
            !persisted) {
            LOG_WARN(
                "Could not persist recovery dismissal: {}",
                developerError(persisted.error()));
        }
    }

    lfs::Result<void>
    ProjectLifecycle::openScratchRecovered(
        const std::filesystem::path& scratch_path,
        const ProjectSwitchDisposition disposition) {
        return openMaster(scratch_path, disposition, [this] { return finishScratchRecovery(); });
    }

    lfs::Result<void> ProjectLifecycle::finishScratchRecovery() {
        scene_dirty_.store(
            true, std::memory_order_release);
        if (document_ && document_->source_path() &&
            isScratchPath(*document_->source_path())) {
            scratch_lock_.reset();
            scratch_autosave_path_ = *document_->source_path();
        }
        if (auto locked = lockScratchAutosave();
            !locked) {
            LOG_WARN(
                "Recovered untitled session could not rebind scratch autosave: {}",
                developerError(locked.error()));
        }
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::adoptRecoveredScratchAsTempSession() {
        if (!recovered_master_path_ ||
            !isScratchPath(*recovered_master_path_)) {
            return {};
        }
        if (!document_) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The recovered untitled session has no document.",
                "scratch recovery publish requires a live project document",
                "project.recovery");
        }
        const auto master = *recovered_master_path_;
        lfs::io::project::ProjectDocumentSaveOptions options;
        options.commit.kind =
            lfs::io::project::CommitKind::Recovered;
        options.commit.commit_uuid =
            lfs::core::generate_uuid_v4();
        options.commit.wallclock_unix_ns = unixTimeNs();
        options.file_uuid = lfs::core::generate_uuid_v4();
        options.index_compression =
            lfs::io::project::IndexCompression::Zstd;
        options.disk_reserve_bytes = 64ull * 1024 * 1024;
        options.allow_existing_destination_replacement = true;
        options.writer_lock_lease =
            recovery_session_
                ? std::optional{recovery_session_->writer_lock()}
                : std::nullopt;
        {
            const std::lock_guard document_lock(
                document_access_mutex_);
            auto saved = document_->save_as(master, options);
            if (!saved) {
                return lfs::Status::failure(
                    std::move(saved).error());
            }
        }
        if (!document_->source_path() ||
            !isScratchPath(*document_->source_path())) {
            return fail<void>(
                lfs::ErrorCode::Unavailable,
                "The recovered untitled session could not be published onto its temp project.",
                "recovered scratch publish did not rebind the scratch master",
                "project.recovery");
        }
        scratch_autosave_path_ = *document_->source_path();
        cleanupRecoverySession();
        if (auto removed =
                lfs::io::project::remove_autosave_artifacts(
                    *scratch_autosave_path_);
            !removed &&
            removed.error().code() !=
                lfs::ErrorCode::Unavailable) {
            LOG_WARN(
                "Recovered untitled session published, but sidecar cleanup failed: {}",
                developerError(removed.error()));
        }
        return lockScratchAutosave();
    }

    std::filesystem::path
    ProjectLifecycle::scratchAutosaveDirectory() const {
        return temp_project_directory_;
    }

    bool ProjectLifecycle::isScratchPath(
        const std::filesystem::path& path) const {
        return lfs::io::project::is_scratch_autosave_path(
                   path, temp_project_directory_) ||
               lfs::io::project::is_scratch_autosave_path(
                   path, root_temp_project_directory_) ||
               lfs::io::project::is_scratch_autosave_path(
                   path, location_temp_project_directory_) ||
               lfs::io::project::is_scratch_autosave_path(
                   path, legacy_recovery_directory_) ||
               lfs::io::project::is_scratch_autosave_path(
                   path, legacy_working_tmp_directory_);
    }

    bool ProjectLifecycle::isScratchBoundSession() const {
        if (recovered_master_path_ &&
            isScratchPath(*recovered_master_path_)) {
            return true;
        }
        return document_ && document_->source_path() &&
               isScratchPath(*document_->source_path());
    }

    // Every directory that may hold untitled crash files, in scan order: the frozen
    // scratch directory, <root>/tmp, the project location's folder (both, whichever the
    // session uses, so a preference change between sessions loses nothing), and the
    // legacy directories of older builds. The paths are already normalized, so this
    // never touches the disk.
    std::vector<std::filesystem::path>
    ProjectLifecycle::scratchDirectories() const {
        std::vector<std::filesystem::path> directories;
        for (const auto* directory :
             {&temp_project_directory_, &root_temp_project_directory_,
              &location_temp_project_directory_, &legacy_recovery_directory_,
              &legacy_working_tmp_directory_}) {
            if (!directory->empty() &&
                std::ranges::find(directories, *directory) == directories.end()) {
                directories.push_back(*directory);
            }
        }
        return directories;
    }

    void ProjectLifecycle::freezeTempProjectDirectory() {
        scratch_location_check_.reset();
        location_temp_project_directory_.clear();
        if (isolated_scratch_storage_) {
            temp_project_directory_ = freezeNormalizedPath(
                settings_path_.parent_path() / "tmp");
            root_temp_project_directory_ = temp_project_directory_;
            legacy_recovery_directory_ = freezeNormalizedPath(
                settings_path_.parent_path() / "recovery");
            return;
        }
        const auto paths = lfs::core::UserPaths::resolve();
        root_temp_project_directory_ =
            paths ? freezeNormalizedPath(paths->rootDir() / "tmp")
                  : std::filesystem::path{};
        temp_project_directory_ = root_temp_project_directory_;
        // The project location may be a slow or disconnected share, so the UI thread
        // never touches it here: the session starts on <root>/tmp and moves to the
        // location's folder once a worker's write probe succeeds.
        if (const auto location = resolvedProjectLocationPreference();
            !location.empty()) {
            location_temp_project_directory_ =
                location / PROJECT_LOCATION_SCRATCH_DIRECTORY;
            auto check = std::make_shared<ScratchLocationCheck>();
            try {
                std::thread([check, probe = scratch_location_probe_, location] {
                    try {
                        check->status = probe(location);
                    } catch (...) {
                        // LFS-CENSUS-OK(empty-catch): a detached worker must not throw; the typed
                        // failure is logged by settleScratchLocationCheck.
                        check->status = lfs::Status::failure(lifecycleError(
                            lfs::ErrorCode::Unavailable,
                            "The project location could not be checked.",
                            "the project location write probe threw",
                            "project.project_location"));
                    }
                    check->done.store(true, std::memory_order_release);
                }).detach();
                scratch_location_check_ = std::move(check);
            } catch (const std::system_error& error) {
                LOG_WARN(
                    "The project location cannot hold untitled scratch files; using {}: {}",
                    lfs::core::path_to_utf8(root_temp_project_directory_),
                    error.what());
            }
        }
        legacy_recovery_directory_ =
            paths ? freezeNormalizedPath(paths->recoveryDir())
                  : std::filesystem::path{};
        const auto raw_working = workingDirectoryPreferenceRaw();
        legacy_working_tmp_directory_ =
            raw_working.empty()
                ? std::filesystem::path{}
                : lexicalAbsolutePath(raw_working / "tmp");
        if (legacy_working_tmp_directory_ == temp_project_directory_) {
            legacy_working_tmp_directory_.clear();
        }
    }

    void ProjectLifecycle::settleScratchLocationCheck() {
        if (!scratch_location_check_ ||
            !scratch_location_check_->done.load(std::memory_order_acquire)) {
            return;
        }
        const auto check = std::exchange(scratch_location_check_, nullptr);
        if (check->status) {
            temp_project_directory_ = location_temp_project_directory_;
            return;
        }
        LOG_WARN(
            "The project location cannot hold untitled scratch files; using {}: {}",
            lfs::core::path_to_utf8(root_temp_project_directory_),
            developerError(check->status.error()));
    }

    void ProjectLifecycle::joinScratchPrune() {
        if (scratch_prune_thread_.joinable()) {
            scratch_prune_thread_.join();
        }
    }

    std::optional<lfs::io::project::WriterLockLease>
    ProjectLifecycle::snapshotWriterLease(
        const std::filesystem::path& destination) const {
        if (recovery_session_) {
            return recovery_session_->writer_lock();
        }
        if (scratch_lock_ && scratch_lock_->owns(destination)) {
            return scratch_lock_;
        }
        return std::nullopt;
    }

    void ProjectLifecycle::pruneUnlockedScratchFilesExcept(
        const std::optional<std::filesystem::path>& keep) {
        // Scratch folders may sit on a slow or disconnected share; prune off the UI thread.
        if (scratch_prune_running_.load(std::memory_order_acquire)) {
            LOG_DEBUG("Scratch prune skipped: the previous prune is still running");
            return;
        }
        joinScratchPrune();
        scratch_prune_running_.store(true, std::memory_order_release);
        try {
            scratch_prune_thread_ = std::jthread(
                [directories = scratchDirectories(),
                 project_location = loadProjectLocationPreference(), keep,
                 running = &scratch_prune_running_] {
                    try {
                        pruneUnlockedScratchFiles(directories, project_location, keep);
                    } catch (const std::exception& error) {
                        LOG_WARN("Scratch prune failed: {}", error.what());
                    }
                    running->store(false, std::memory_order_release);
                });
        } catch (const std::system_error& error) {
            scratch_prune_running_.store(false, std::memory_order_release);
            LOG_WARN("Scratch prune could not start: {}", error.what());
        }
    }

    void ProjectLifecycle::removeScratchAutosave() {
        const auto path = scratch_autosave_path_;
        scratch_lock_.reset();
        scratch_autosave_path_.reset();
        if (!path || path->empty()) {
            return;
        }
        if (auto removed =
                lfs::io::project::remove_autosave_artifacts(
                    *path);
            !removed &&
            removed.error().code() !=
                lfs::ErrorCode::Unavailable) {
            LOG_WARN(
                "Could not remove scratch autosave sidecar {}: {}",
                lfs::core::path_to_utf8(*path),
                developerError(removed.error()));
        }
        if (auto removed =
                lfs::io::project::remove_scratch_autosave(
                    *path);
            !removed) {
            LOG_WARN(
                "Could not remove scratch autosave {}: {}",
                lfs::core::path_to_utf8(*path),
                developerError(removed.error()));
        }
    }

    bool ProjectLifecycle::isBlankUntitledSession()
        const {
        if (const auto* service = viewer_.getShaderService(); service && (service->dirty() || !service->assets().empty()))
            return false;
        if (const auto* console = gui::panels::PythonConsoleState::tryGetInstance(); console && console->getEditor())
            if (std::ranges::any_of(console->getEditor()->documents(), [](const auto& doc) { return doc.kind == editor::DocumentKind::Shader; }))
                return false;
        if (!document_ || document_->source_path()) {
            return false;
        }
        if (hydration_.load(
                std::memory_order_acquire) !=
            Hydration::Empty) {
            return false;
        }
        const auto* manager =
            viewer_.getSceneManager();
        if (!manager ||
            hasPersistentSceneNodes(manager->getScene())) {
            return false;
        }
        return !scene_dirty_.load(
                   std::memory_order_acquire) &&
               !payload_dirty_.load(
                   std::memory_order_acquire);
    }

    bool ProjectLifecycle::isBlankProject() const {
        if (!document_ || !document_->source_path() ||
            isScratchBoundSession()) {
            return false;
        }
        const auto hydration =
            hydration_.load(std::memory_order_acquire);
        if (hydration != Hydration::Empty &&
            hydration != Hydration::Complete) {
            return false;
        }
        const auto* manager = viewer_.getSceneManager();
        if (!manager ||
            hasPersistentSceneNodes(manager->getScene())) {
            return false;
        }
        return !scene_dirty_.load(
                   std::memory_order_acquire) &&
               !payload_dirty_.load(
                   std::memory_order_acquire) &&
               !hasHardDirtyChapters(*document_);
    }

    lfs::Result<void>
    ProjectLifecycle::ensureScratchAutosaveBinding() {
        if (!document_) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "Untitled autosave has no document.",
                "scratch binding requires a live project document",
                "project.document");
        }
        if (scratch_autosave_path_ &&
            isScratchPath(*scratch_autosave_path_)) {
            return {};
        }
        settleScratchLocationCheck();
        if (scratch_location_check_) {
            scratch_location_check_.reset();
            LOG_WARN(
                "The project location has not answered yet; this session keeps its untitled scratch files in {}",
                lfs::core::path_to_utf8(temp_project_directory_));
        }
        if (temp_project_directory_.empty()) {
            return fail<void>(
                lfs::ErrorCode::Unavailable,
                "Internal project scratch storage could not be resolved.",
                "the temp project directory could not be resolved",
                "project.scratch_directory");
        }
        const auto destination =
            lfs::io::project::scratch_autosave_path(
                temp_project_directory_,
                document_->project_uuid());
        scratch_lock_.reset();
        scratch_autosave_path_ = destination;
        return {};
    }

    lfs::Result<void>
    ProjectLifecycle::lockScratchAutosave() {
        if (auto bound = ensureScratchAutosaveBinding();
            !bound) {
            return bound;
        }
        const auto scratch_directory = scratch_autosave_path_->parent_path();
        std::error_code create_error;
        const bool created = lfs::core::native_fs::create_directories(
            scratch_directory, create_error);
        if (create_error) {
            return fail<void>(
                lfs::ErrorCode::PermissionDenied,
                "The temp project directory could not be created.",
                create_error.message(),
                "project.temp_project_directory");
        }
        if (created && scratch_directory == location_temp_project_directory_) {
            hideDirectory(scratch_directory);
        }
        if (scratch_lock_ &&
            scratch_lock_->owns(*scratch_autosave_path_)) {
            return {};
        }
        scratch_lock_.reset();
        auto lease =
            lfs::io::project::WriterLockLease::acquire(
                *scratch_autosave_path_);
        if (!lease) {
            return lfs::Result<void>::failure(
                std::move(lease).error());
        }
        scratch_lock_ = std::move(*lease);
        return {};
    }

} // namespace lfs::vis::project
