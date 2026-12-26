/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/async_task_manager.hpp"
#include "core/camera_lens_geometry.hpp"
#include "core/collision.hpp"
#include "core/data_loading_service.hpp"
#include "core/error_bus.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/mesh_data.hpp"
#include "core/native_fs.hpp"
#include "core/number_format.hpp"
#include "core/parameter_manager.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/provenance.hpp"
#include "core/scene.hpp"
#include "core/scene_export_path.hpp"
#include "core/services.hpp"
#include "core/splat_data_transform.hpp"
#include "core/training_manager.hpp"
#include "gui/assisted_masking.hpp"
#include "gui/camera_selection_algorithms.hpp"
#include "gui/error_event_bridge.hpp"
#include "gui/gallery_scene_publication.hpp"
#include "gui/gui_manager.hpp"
#include "gui/html_viewer_export.hpp"
#include "gui/import_error.hpp"
#include "gui/panel_registry.hpp"
#include "gui/string_keys.hpp"
#include "gui/utils/native_file_dialog.hpp"
#include "gui/video_export_utils.hpp"
#include "internal/resource_paths.hpp"
#include "io/apple_reframe.hpp"
#include "io/apple_reframe_conversion.hpp"
#include "io/atomic_output.hpp"
#include "io/collision_export.hpp"
#include "io/dataset_scene_import.hpp"
#include "io/exporter.hpp"
#include "io/filesystem_utils.hpp"
#include "io/formats/colmap.hpp"
#include "io/image_sequence.hpp"
#include "io/schematic.hpp"
#include "io/temporal_export.hpp"
#include "io/video/video_export_schedule.hpp"
#include "media/media_options.hpp"
#include "media/video_frame_extractor.hpp"
#include "nanoflann.hpp"
#include "operation/undo_entry.hpp"
#include "operation/undo_history.hpp"
#include "project/session_state.hpp"
#include "python/python_runtime.hpp"
#include "python/runner.hpp"
#include "rendering/environment_image.hpp"
#include "rendering/graphics_external_tensor.hpp"
#include "rendering/mesh2splat.hpp"
#include "rendering/mesh_offscreen_renderer.hpp"
#include "rendering/rendering.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/viewport_draw_types.hpp"
#include "scene/scene_manager.hpp"
#include "scene/scene_render_state.hpp"
#include "sequencer/keyframe.hpp"
#include "sequencer/reveal_render_state.hpp"
#include "sequencer/sequencer_controller.hpp"
#include "shaders/shader_service.hpp"
#if LFS_BUILD_TRAINER
#include "training/training_setup.hpp"
#endif
#include "visualizer/app_store.hpp"
#include "visualizer/gui/video_widget_interface.hpp"
#include "visualizer/scene_coordinate_utils.hpp"
#include "visualizer_impl.hpp"
#include "window/graphics_context.hpp"
#include "window/window_manager.hpp"
#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <random>
#include <shared_mutex>
#include <string_view>
#include <tbb/info.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#include <type_traits>
#include <typeinfo>
#include <unordered_map>

namespace lfs::vis::gui {

    using ExportFormat = lfs::core::ExportFormat;

    namespace {

        template <typename Fn>
        class ScopeExit final {
        public:
            explicit ScopeExit(Fn fn) : fn_(std::move(fn)) {}
            ScopeExit(const ScopeExit&) = delete;
            ScopeExit& operator=(const ScopeExit&) = delete;
            ~ScopeExit() noexcept { fn_(); }

        private:
            Fn fn_;
        };

        // Fills project/commit/node/dataset once the .licht project session (#1525) is merged.
        void populate_project_identity([[maybe_unused]] core::ProvenanceStamp& stamp) {}

        [[nodiscard]] core::ProvenanceStamp make_gui_export_stamp(const lfs::vis::SceneManager& scene_manager) {
            auto stamp = core::make_provenance_stamp();
            populate_project_identity(stamp);

            const auto* const trainer_manager = scene_manager.getTrainerManager();
            if (trainer_manager) {
                const int iteration = trainer_manager->getCurrentIteration();
                // iteration 0 means an untrained scene, deliberately not stamped.
                if (iteration > 0)
                    stamp.iteration = iteration;
            }

            const auto* const trainer = trainer_manager ? trainer_manager->getTrainer() : nullptr;
#if LFS_BUILD_TRAINER
            if (trainer) {
                const auto strategy = lfs::core::param::canonical_strategy_name(
                    trainer->getParams().optimization.strategy);
                if (!strategy.empty())
                    stamp.strategy = std::string(strategy);
            }
#endif
            return stamp;
        }

    } // namespace

    [[nodiscard]] const char* getDatasetTypeName(const std::filesystem::path& path) {
        switch (lfs::io::Loader::getDatasetType(path)) {
        case lfs::io::DatasetType::COLMAP: return "COLMAP";
        case lfs::io::DatasetType::Transforms: return "NeRF/Blender";
        case lfs::io::DatasetType::OPF: return "OPF";
        default: return "Dataset";
        }
    }

    [[nodiscard]] const char* exportProgressFormatName(const ExportFormat format) noexcept {
        switch (format) {
        case ExportFormat::PLY: return "PLY";
        case ExportFormat::SOG: return "SOG";
        case ExportFormat::SSOG: return "SSOG";
        case ExportFormat::SPZ: return "SPZ";
        case ExportFormat::TRIGSBIN: return "TRiGS";
        case ExportFormat::ASOG: return "ASOG";
        case ExportFormat::SCHEMATIC: return "Voxel Schematic";
        case ExportFormat::GLB: return "GLB";
        case ExportFormat::HTML_VIEWER: return "HTML";
        case ExportFormat::USD: return "USD";
        case ExportFormat::NUREC_USDZ: return "USDZ";
        case ExportFormat::RAD: return "RAD";
        case ExportFormat::COLMAP: return "COLMAP";
        case ExportFormat::GALLERY_SCENE:
        case ExportFormat::GALLERY_SOG:
        case ExportFormat::GALLERY_SSOG:
        case ExportFormat::GALLERY_SPZ: return ".licht";
        default: return "file";
        }
    }

    void wakeMainThreadForAsyncWork() {
        if (auto* const window_manager = services().windowOrNull())
            window_manager->wakeEventLoop();
    }

    struct BorrowExportPlan {
        core::Scene::MergeStorageMode storage_mode = core::Scene::MergeStorageMode::Clone;
        std::shared_mutex* model_mutex = nullptr;
    };

    [[nodiscard]] BorrowExportPlan makeBorrowSingleIdentityExportPlan(const lfs::vis::SceneManager& scene_manager,
                                                                      const std::vector<std::string>& node_names,
                                                                      const ExportFormat format) {
        BorrowExportPlan plan;
        if (node_names.size() != 1)
            return plan;

        const auto& scene = scene_manager.getScene();
        const auto* const node = scene.getNode(node_names.front());
        if (!node || node->type != core::NodeType::SPLAT || !node->model)
            return plan;

        if (node->model->has_deleted_mask())
            return plan;

        // Only RAD stores an LOD tree; other formats need the merge to flatten it to its leaves.
        if (format != ExportFormat::RAD && node->model->lod_tree && node->model->lod_tree->has_tree())
            return plan;

#if LFS_BUILD_TRAINER
        if (node->uuid == scene.getTrainingModelNodeUuid()) {
            const auto* const trainer_manager = scene_manager.getTrainerManager();
            const auto* const trainer = trainer_manager ? trainer_manager->getTrainer() : nullptr;
            if (trainer && trainer->is_running() && !trainer->is_paused())
                return plan;
            if (trainer)
                plan.model_mutex = &trainer->getRenderMutex();
        }
#endif

        plan.storage_mode = core::Scene::MergeStorageMode::BorrowSingleIdentity;
        return plan;
    }

    struct ColmapExportRequest {
        SceneManager::ColmapExportSnapshot snapshot;
        std::filesystem::path source_path;
        bool from_scene;
    };

    std::expected<ColmapExportRequest, std::string> makeColmapExportSnapshot(const SceneManager& scene_manager) {
        if (!scene_manager.hasDataset())
            return std::unexpected(LOC(lichtfeld::Strings::Runtime::COLMAP_REQUIRES_DATASET));
        const auto source = scene_manager.getColmapExportSource();
        if (!source)
            return std::unexpected(LOC(lichtfeld::Strings::Runtime::COLMAP_REQUIRES_SOURCE_PATH));
        auto snapshot = scene_manager.captureColmapExportSnapshot(source->original_points);
        if (snapshot.cameras.empty())
            return std::unexpected(LOC(lichtfeld::Strings::Runtime::COLMAP_REQUIRES_CAMERAS));
        return ColmapExportRequest{std::move(snapshot), scene_manager.getDatasetPath(), source->from_scene};
    }

    template <typename F>
    auto postToViewerAndWait(VisualizerImpl* viewer, F&& fn) -> std::invoke_result_t<F> {
        using ResultT = std::invoke_result_t<F>;
        const std::string shutdown_error = LOC(lichtfeld::Strings::Runtime::VIEWER_SHUTTING_DOWN);
        const std::string task_error = LOC(lichtfeld::Strings::Runtime::VIEWER_WORK_FAILED);

        if (viewer->isOnViewerThread()) {
            if (!viewer->acceptsPostedWork()) {
                return std::unexpected(std::string(shutdown_error));
            }
            try {
                return std::invoke(std::forward<F>(fn));
            } catch (const std::exception& e) {
                return std::unexpected(std::format("{}: {}", task_error, e.what()));
            } catch (...) {
                return std::unexpected(std::string(task_error));
            }
        }

        auto task = std::make_shared<std::decay_t<F>>(std::forward<F>(fn));
        auto promise = std::make_shared<std::promise<ResultT>>();
        auto completed = std::make_shared<std::atomic_bool>(false);
        auto future = promise->get_future();

        auto finish_with_value = [promise, completed](ResultT value) mutable {
            if (!completed->exchange(true)) {
                promise->set_value(std::move(value));
            }
        };
        auto finish_with_exception = [promise, completed](std::exception_ptr error) {
            if (!completed->exchange(true)) {
                promise->set_exception(std::move(error));
            }
        };

        const bool posted = viewer->postWork(VisualizerImpl::WorkItem{
            .run =
                [task, finish_with_value, finish_with_exception]() mutable {
                    try {
                        finish_with_value(std::invoke(*task));
                    } catch (...) {
                        finish_with_exception(std::current_exception());
                    }
                },
            .cancel =
                [finish_with_value, shutdown_error]() mutable {
                    finish_with_value(std::unexpected(std::string(shutdown_error)));
                }});

        if (!posted) {
            return std::unexpected(std::string(shutdown_error));
        }

        try {
            return future.get();
        } catch (const std::exception& e) {
            return std::unexpected(std::format("{}: {}", task_error, e.what()));
        } catch (...) {
            return std::unexpected(std::string(task_error));
        }
    }

    rendering::ViewportData makeVideoExportViewport(const lfs::sequencer::CameraState& cam_state,
                                                    const RenderSettings& render_settings,
                                                    const int width,
                                                    const int height) {
        rendering::ViewportData viewport;
        viewport.rotation = glm::mat3_cast(cam_state.rotation);
        viewport.translation = cam_state.position;
        viewport.size = {width, height};
        viewport.focal_length_mm = cam_state.focal_length_mm;
        viewport.orthographic = render_settings.orthographic;
        viewport.ortho_scale = render_settings.ortho_scale;
        return viewport;
    }

    rendering::FrameView makeVideoExportFrameView(const lfs::sequencer::CameraState& cam_state,
                                                  const RenderSettings& render_settings,
                                                  const int width,
                                                  const int height) {
        return rendering::FrameView{
            .rotation = glm::mat3_cast(cam_state.rotation),
            .translation = cam_state.position,
            .size = {width, height},
            .focal_length_mm = cam_state.focal_length_mm,
            .intrinsics_override = std::nullopt,
            .far_plane = render_settings.depth_clip_enabled ? render_settings.depth_clip_far
                                                            : rendering::DEFAULT_FAR_PLANE,
            .orthographic = render_settings.orthographic,
            .ortho_scale = render_settings.ortho_scale,
            .background_color = render_settings.background_color};
    }

    struct VideoExportEnvironmentState {
        std::string cached_environment_path_value;
        std::filesystem::path cached_environment_resolved_path;
    };

    struct VideoExportMeshRendererState {
        std::unique_ptr<MeshOffscreenRenderer> renderer;

        void shutdown() {
            if (renderer) {
                renderer->shutdown();
                renderer.reset();
            }
        }
    };

    [[nodiscard]] bool isValidVideoExportMeshLayer(
        const MeshLayer& layer,
        const int width,
        const int height) {
        return layer.rgba.is_valid() && layer.rgba.dtype() == lfs::core::DataType::Float32 &&
               layer.rgba.ndim() == 3 && layer.rgba.size(0) == 4u &&
               layer.rgba.size(1) == static_cast<std::size_t>(height) &&
               layer.rgba.size(2) == static_cast<std::size_t>(width) &&
               layer.view_depth.is_valid() &&
               layer.view_depth.dtype() == lfs::core::DataType::Float32 &&
               layer.view_depth.ndim() == 2 &&
               layer.view_depth.size(0) == static_cast<std::size_t>(height) &&
               layer.view_depth.size(1) == static_cast<std::size_t>(width);
    }

    [[nodiscard]] std::filesystem::path resolveVideoExportEnvironmentPath(
        VideoExportEnvironmentState& state,
        const std::string& path_value) {
        if (path_value == state.cached_environment_path_value) {
            return state.cached_environment_resolved_path;
        }

        state.cached_environment_path_value = path_value;
        const std::filesystem::path requested(path_value);
        if (requested.empty() || requested.is_absolute()) {
            state.cached_environment_resolved_path = requested;
            return state.cached_environment_resolved_path;
        }

        try {
            state.cached_environment_resolved_path = getAssetPath(path_value);
        } catch (const std::exception&) {
            state.cached_environment_resolved_path = lfs::core::getAssetsDir() / requested;
        }
        return state.cached_environment_resolved_path;
    }

    [[nodiscard]] const VideoExportCropBoxSnapshot* activeVideoExportPointCloudCropBox(
        const VideoExportSceneSnapshot& snapshot) {
        const VideoExportCropBoxSnapshot* selected = nullptr;
        if (snapshot.selected_cropbox_index >= 0) {
            const size_t idx = static_cast<size_t>(snapshot.selected_cropbox_index);
            if (idx < snapshot.cropboxes.size() && snapshot.cropboxes[idx].has_data &&
                snapshot.cropboxes[idx].data.enabled) {
                selected = &snapshot.cropboxes[idx];
            }
        }
        if (selected) {
            return selected;
        }

        const VideoExportCropBoxSnapshot* single = nullptr;
        for (const auto& cb : snapshot.cropboxes) {
            if (!cb.has_data || !cb.data.enabled) {
                continue;
            }
            if (single) {
                return nullptr;
            }
            single = &cb;
        }
        return single;
    }

    [[nodiscard]] const VideoExportEllipsoidSnapshot* activeVideoExportPointCloudEllipsoid(
        const VideoExportSceneSnapshot& snapshot) {
        if (!snapshot.active_ellipsoid || !snapshot.active_ellipsoid->data.enabled) {
            return nullptr;
        }
        return &*snapshot.active_ellipsoid;
    }

    [[nodiscard]] const VideoExportCropPolygonSnapshot* activeVideoExportPointCloudCropPolygon(
        const VideoExportSceneSnapshot& snapshot) {
        if (snapshot.selected_crop_polygon_index >= 0) {
            const auto& selected = snapshot.crop_polygons[static_cast<size_t>(snapshot.selected_crop_polygon_index)];
            if (selected.data.enabled)
                return &selected;
        }

        const VideoExportCropPolygonSnapshot* single = nullptr;
        for (const auto& polygon : snapshot.crop_polygons) {
            if (!polygon.data.enabled)
                continue;
            if (single)
                return nullptr;
            single = &polygon;
        }
        return single;
    }

    void applyVideoExportPointCloudFilters(rendering::PointCloudFilterState& filters,
                                           const VideoExportSceneSnapshot& snapshot,
                                           const RenderSettings& render_settings) {
        if (const auto* const cb = activeVideoExportPointCloudCropBox(snapshot)) {
            filters.crop_box = rendering::BoundingBox{
                .min = cb->data.min,
                .max = cb->data.max,
                .transform = glm::inverse(cb->world_transform)};
            filters.crop_ellipsoid.reset();
            filters.crop_inverse = cb->data.inverse;
            filters.crop_desaturate = render_settings.desaturate_cropping;
            return;
        }

        if (const auto* const el = activeVideoExportPointCloudEllipsoid(snapshot)) {
            filters.crop_ellipsoid = rendering::Ellipsoid{
                .radii = el->data.radii,
                .transform = glm::inverse(el->world_transform)};
            filters.crop_box.reset();
            filters.crop_inverse = el->data.inverse;
            filters.crop_desaturate = render_settings.desaturate_cropping;
            return;
        }

        if (const auto* const polygon = activeVideoExportPointCloudCropPolygon(snapshot)) {
            filters.crop_polygon = rendering::CropPolygon{
                .vertices = polygon->data.vertices,
                .half_depth = polygon->data.half_depth,
                .transform = glm::inverse(polygon->world_transform)};
            filters.crop_box.reset();
            filters.crop_ellipsoid.reset();
            filters.crop_inverse = polygon->data.inverse;
            filters.crop_desaturate = render_settings.desaturate_cropping;
        }
    }

    rendering::MeshRenderOptions makeVideoExportMeshOptions(const RenderSettings& render_settings,
                                                            const bool any_selected,
                                                            const bool is_selected,
                                                            const bool has_learned_skybox) {
        return rendering::MeshRenderOptions{
            .wireframe_overlay = render_settings.mesh_wireframe,
            .wireframe_color = render_settings.mesh_wireframe_color,
            .wireframe_width = render_settings.mesh_wireframe_width,
            .light_dir = render_settings.mesh_light_dir,
            .light_intensity = render_settings.mesh_light_intensity,
            .ambient = render_settings.mesh_ambient,
            .backface_culling = render_settings.mesh_backface_culling,
            .shadow_enabled = render_settings.mesh_shadow_enabled,
            .shadow_map_resolution = render_settings.mesh_shadow_resolution,
            .is_emphasized = is_selected,
            .dim_non_emphasized = render_settings.desaturate_unselected && any_selected,
            .background_color = render_settings.background_color,
            .transparent_background = environmentBackgroundEnabled(render_settings, has_learned_skybox)};
    }

    SceneRenderState makeVideoExportGaussianSceneState(const VideoExportSceneSnapshot& snapshot,
                                                       const std::optional<lfs::sequencer::RevealClip>& reveal_clip,
                                                       const shaders::ShaderFrameSnapshot* const shader_snapshot,
                                                       const float time) {
        SceneRenderState state;
        state.combined_model = snapshot.gaussianModel();
        state.model_transforms = snapshot.model_transforms;
        state.node_active_sh_degrees = snapshot.node_active_sh_degrees;
        state.transform_indices = snapshot.transform_indices;
        state.selection_mask = snapshot.selection_mask;
        state.selected_node_mask = snapshot.selected_node_mask;
        state.node_visibility_mask = snapshot.node_visibility_mask;
        state.selected_cropbox_index = snapshot.selected_cropbox_index;
        state.has_selection = state.selection_mask && state.selection_mask->is_valid();
        state.visible_splat_count = snapshot.model_transforms.size();

        state.cropboxes.reserve(snapshot.cropboxes.size());
        for (const auto& cb : snapshot.cropboxes) {
            state.cropboxes.push_back(lfs::core::Scene::RenderableCropBox{
                .node_id = cb.node_id,
                .parent_splat_id = cb.parent_splat_id,
                .parent_node_index = cb.parent_node_index,
                .data = cb.has_data ? &cb.data : nullptr,
                .world_transform = cb.world_transform,
                .local_transform = glm::mat4(1.0f),
                .effectively_visible = true,
            });
        }

        if (snapshot.active_ellipsoid) {
            const auto& el = *snapshot.active_ellipsoid;
            state.ellipsoids.push_back(lfs::core::Scene::RenderableEllipsoid{
                .node_id = el.node_id,
                .parent_splat_id = el.parent_splat_id,
                .parent_node_index = el.parent_node_index,
                .data = &el.data,
                .world_transform = el.world_transform,
                .local_transform = glm::mat4(1.0f),
                .effectively_visible = true,
            });
        }

        state.crop_polygons.reserve(snapshot.crop_polygons.size());
        for (const auto& polygon : snapshot.crop_polygons) {
            state.crop_polygons.push_back(lfs::core::Scene::RenderableCropPolygon{
                .node_id = polygon.node_id,
                .parent_splat_id = polygon.parent_splat_id,
                .parent_node_index = polygon.parent_node_index,
                .data = &polygon.data,
                .world_transform = polygon.world_transform,
                .local_transform = glm::mat4(1.0f),
                .effectively_visible = true,
                .parent_effectively_visible = true,
            });
        }

        const auto& scene = snapshot.effect_scene;
        if (reveal_clip && scene.bounded)
            state.reveal = makeRevealRenderState(scene.bounds_min, scene.bounds_max, *reveal_clip, time);
        if (shader_snapshot)
            state.custom_effect = shaders::makeCustomEffectState(*shader_snapshot, scene, time,
                                                                 makeCustomRevealContext(reveal_clip, time));
        return state;
    }

    std::expected<lfs::core::Tensor, std::string> makeGaussianPreviewVideoFrame(
        const std::shared_ptr<lfs::core::Tensor>& image) {
        if (!image || !image->is_valid() || image->ndim() != 3) {
            return std::unexpected(LOC(lichtfeld::Strings::Runtime::RENDERED_GAUSSIAN_INVALID));
        }
        if (image->size(0) <= 0 || image->size(1) <= 0 ||
            (image->size(2) != 3 && image->size(2) != 4)) {
            return std::unexpected(LOC(lichtfeld::Strings::Runtime::RENDERED_GAUSSIAN_SHAPE_INVALID));
        }

        auto frame = *image;
        // Preview readbacks currently arrive as uint8 HWC and need normalization;
        // float preview tensors are expected to already be in normalized color space.
        const bool normalize_uint8 = frame.dtype() == lfs::core::DataType::UInt8;
        if (frame.dtype() != lfs::core::DataType::Float32) {
            frame = frame.to(lfs::core::DataType::Float32);
        }
        if (normalize_uint8) {
            frame = frame / 255.0f;
        }
        if (frame.device() != lfs::core::Device::GPU) {
            frame = frame.gpu();
        }
        // Keep the HWC storage for direct encoding; the composite boundary below
        // still materializes the CHW tensor expected by the rendering engine.
        return frame.permute({2, 0, 1});
    }

    rendering::FrameMetadata makeVideoExportFrameMetadata(const rendering::FrameView& frame_view) {
        return rendering::FrameMetadata{
            .valid = true,
            .far_plane = frame_view.far_plane,
            .orthographic = frame_view.orthographic};
    }

    std::expected<lfs::core::Tensor, std::string> renderVideoExportFrame(
        RenderingManager& rendering_manager,
        rendering::RenderingEngine& engine,
        VideoExportEnvironmentState& environment_state,
        VideoExportMeshRendererState* mesh_renderer_state,
        GraphicsContext* graphics_context,
        const VideoExportSceneSnapshot& snapshot,
        const RenderSettings& render_settings,
        const std::shared_ptr<const lfs::core::SkyboxSHSnapshot>& learned_skybox,
        const std::optional<lfs::sequencer::RevealClip>& reveal_clip,
        const shaders::ShaderFrameSnapshot* const shader_snapshot,
        const float time,
        const lfs::sequencer::CameraState& cam_state,
        const int width,
        const int height) {
        const auto viewport = makeVideoExportViewport(cam_state, render_settings, width, height);
        const auto frame_view = makeVideoExportFrameView(cam_state, render_settings, width, height);
        const bool has_skybox = learned_skybox != nullptr;
        const bool render_environment = environmentBackgroundEnabled(render_settings, has_skybox);
        const bool use_skybox =
            render_environment && render_settings.environment_mode == EnvironmentBackgroundMode::Skysphere;
        const bool requires_composite_pass = render_environment || !snapshot.meshes.empty();

        std::optional<rendering::GpuFrame> primary_frame;

        if (snapshot.gaussianModel() && snapshot.gaussianModel()->size() > 0) {
            if (render_settings.point_cloud_mode) {
                rendering::PointCloudRenderRequest request{
                    .frame_view = frame_view,
                    .render =
                        {.scaling_modifier = render_settings.scaling_modifier,
                         .voxel_size = render_settings.voxel_size,
                         .equirectangular = render_settings.equirectangular},
                    .scene =
                        {.model_transforms = &snapshot.model_transforms,
                         .transform_indices = snapshot.transform_indices,
                         .node_visibility_mask = snapshot.node_visibility_mask},
                    .filters = {},
                    .overlay = {},
                    .transparent_background = render_environment};
                applyVideoExportPointCloudFilters(request.filters, snapshot, render_settings);

                if (!requires_composite_pass) {
                    auto render_result = engine.renderPointCloudImage(*snapshot.gaussianModel(), request);
                    if (!render_result || !render_result->image) {
                        return std::unexpected(render_result ? LOC(lichtfeld::Strings::Runtime::RENDERED_POINT_CLOUD_INVALID)
                                                             : render_result.error());
                    }
                    return *render_result->image;
                }

                auto render_result = engine.renderPointCloudGpuFrame(*snapshot.gaussianModel(), request);
                if (!render_result || !render_result->valid()) {
                    return std::unexpected(render_result ? LOC(lichtfeld::Strings::Runtime::RENDERED_POINT_CLOUD_INVALID)
                                                         : render_result.error());
                }
                primary_frame = std::move(*render_result);
            } else {
                auto scene_state = makeVideoExportGaussianSceneState(snapshot, reveal_clip, shader_snapshot, time);
                const auto camera_rotation = glm::mat3_cast(cam_state.rotation);
                auto preview_image = render_environment
                                         ? rendering_manager.renderPreviewImageRgba8(
                                               *snapshot.gaussianModel(),
                                               std::move(scene_state),
                                               camera_rotation,
                                               cam_state.position,
                                               cam_state.focal_length_mm,
                                               width,
                                               height,
                                               render_settings.orthographic,
                                               render_settings.ortho_scale,
                                               render_settings.equirectangular)
                                     : snapshot.borrowed_model
                                         // Sequence switches must not inherit interactive depth-tie order.
                                         ? rendering_manager.renderPreviewImageRgb8(
                                               *snapshot.gaussianModel(),
                                               std::move(scene_state),
                                               camera_rotation,
                                               cam_state.position,
                                               cam_state.focal_length_mm,
                                               width,
                                               height,
                                               std::nullopt,
                                               render_settings.orthographic,
                                               render_settings.ortho_scale,
                                               render_settings.equirectangular)
                                         : rendering_manager.renderPreviewImage(
                                               *snapshot.gaussianModel(),
                                               std::move(scene_state),
                                               camera_rotation,
                                               cam_state.position,
                                               cam_state.focal_length_mm,
                                               width,
                                               height,
                                               std::nullopt,
                                               render_settings.orthographic,
                                               render_settings.ortho_scale,
                                               render_settings.equirectangular);
                auto video_frame = makeGaussianPreviewVideoFrame(preview_image);
                if (!video_frame) {
                    return std::unexpected(video_frame.error());
                }

                if (!requires_composite_pass) {
                    return std::move(*video_frame);
                }

                auto frame_image = std::make_shared<lfs::core::Tensor>(video_frame->contiguous());
                auto materialized = engine.materializeGpuFrame(
                    frame_image,
                    makeVideoExportFrameMetadata(frame_view),
                    {width, height});
                if (!materialized || !materialized->valid()) {
                    return std::unexpected(materialized ? LOC(lichtfeld::Strings::Runtime::RENDERED_GAUSSIAN_INVALID)
                                                        : materialized.error());
                }
                primary_frame = std::move(*materialized);
            }
        } else if (snapshot.pointCloud() && snapshot.pointCloud()->size() > 0) {
            const bool use_multi_pc = !snapshot.point_cloud_model_transforms.empty() &&
                                      snapshot.point_cloud_transform_indices != nullptr;
            const std::vector<glm::mat4> single_pc_transforms = {snapshot.point_cloud_transform};
            const auto& point_cloud_transforms = use_multi_pc
                                                     ? snapshot.point_cloud_model_transforms
                                                     : single_pc_transforms;
            rendering::PointCloudRenderRequest request{
                .frame_view = frame_view,
                .render =
                    {.scaling_modifier = render_settings.scaling_modifier,
                     .voxel_size = render_settings.voxel_size,
                     .equirectangular = render_settings.equirectangular},
                .scene =
                    {.model_transforms = &point_cloud_transforms,
                     .transform_indices = use_multi_pc ? snapshot.point_cloud_transform_indices : nullptr,
                     .node_visibility_mask = use_multi_pc ? snapshot.point_cloud_visibility_mask : std::vector<bool>{}},
                .filters = {},
                .overlay = {},
                .transparent_background = render_environment};
            applyVideoExportPointCloudFilters(request.filters, snapshot, render_settings);

            auto render_result = engine.renderPointCloudGpuFrame(*snapshot.pointCloud(), request);
            if (!render_result || !render_result->valid()) {
                return std::unexpected(render_result ? LOC(lichtfeld::Strings::Runtime::RENDERED_POINT_CLOUD_INVALID)
                                                     : render_result.error());
            }

            if (!requires_composite_pass) {
                auto readback_result = engine.readbackGpuFrameColor(*render_result);
                if (!readback_result || !*readback_result) {
                    return std::unexpected(readback_result ? LOC(lichtfeld::Strings::Runtime::RENDERED_POINT_CLOUD_INVALID)
                                                           : readback_result.error());
                }
                return *(*readback_result);
            }

            primary_frame = std::move(*render_result);
        }

        if (!requires_composite_pass) {
            return std::unexpected(LOC(lichtfeld::Strings::Runtime::VIDEO_FRAME_MISSING));
        }

        const bool any_selected = std::any_of(snapshot.meshes.begin(), snapshot.meshes.end(),
                                              [](const auto& mesh) { return mesh.is_selected; }) ||
                                  std::any_of(snapshot.selected_node_mask.begin(),
                                              snapshot.selected_node_mask.end(),
                                              [](const bool selected) { return selected; });

        std::optional<MeshLayer> prerendered_meshes;
        if (!snapshot.meshes.empty()) {
            if (mesh_renderer_state == nullptr) {
                return std::unexpected(
                    "Failed to render GPU mesh layer: renderer state is unavailable");
            }
            if (graphics_context == nullptr) {
                return std::unexpected(
                    "Failed to render GPU mesh layer: no graphics context is available");
            }

            try {
                if (!mesh_renderer_state->renderer) {
                    mesh_renderer_state->renderer = std::make_unique<MeshOffscreenRenderer>();
                }

                const glm::mat4 projection = viewport.getProjectionMatrix();
                ViewportMeshPassDesc mesh_params{
                    .view_projection = projection * viewport.getViewMatrix(),
                    .camera_position = viewport.translation,
                    .camera_backward = viewport.rotation[2],
                    .orthographic = viewport.orthographic,
                    .items = {},
                    .panels = {},
                    .frame_slot = 0,
                    .draw_group = 0,
                    .draw_group_count = 1,
                };
                mesh_params.items.reserve(snapshot.meshes.size());
                for (const auto& mesh_snapshot : snapshot.meshes) {
                    if (!mesh_snapshot.meshData()) {
                        return std::unexpected(
                            "Failed to render GPU mesh layer: mesh snapshot is invalid");
                    }

                    const auto options = makeVideoExportMeshOptions(
                        render_settings, any_selected, mesh_snapshot.is_selected, has_skybox);
                    mesh_params.items.push_back(ViewportMeshDrawItem{
                        .mesh = mesh_snapshot.meshData(),
                        .model = mesh_snapshot.transform,
                        .light_dir = options.light_dir,
                        .light_intensity = options.light_intensity,
                        .ambient = options.ambient,
                        .backface_culling = options.backface_culling,
                        .is_emphasized = options.is_emphasized,
                        .dim_non_emphasized = options.dim_non_emphasized,
                        .wireframe_overlay = options.wireframe_overlay,
                        .wireframe_color = options.wireframe_color,
                        .wireframe_width = options.wireframe_width,
                        .shadow_enabled = options.shadow_enabled,
                        .shadow_map_resolution = options.shadow_map_resolution,
                    });
                }

                auto mesh_layer = mesh_renderer_state->renderer->render(
                    *graphics_context, mesh_params, projection, width, height);
                if (!mesh_layer) {
                    return std::unexpected(std::format(
                        "Failed to render GPU mesh layer: {}", mesh_layer.error().detail()));
                }
                if (!isValidVideoExportMeshLayer(*mesh_layer, width, height)) {
                    return std::unexpected(
                        "Failed to render GPU mesh layer: renderer returned an invalid mesh layer");
                }
                prerendered_meshes = std::move(*mesh_layer);
            } catch (const std::exception& error) {
                return std::unexpected(std::format(
                    "Failed to render GPU mesh layer: {}", error.what()));
            } catch (...) {
                return std::unexpected(
                    "Failed to render GPU mesh layer: an unknown exception occurred");
            }
        }

        rendering::VideoCompositeFrameRequest composite_request{
            .viewport = viewport,
            .frame_view = frame_view,
            .background_color = render_settings.background_color,
            .environment =
                {.enabled = render_environment,
                 .map_path = (render_environment && !use_skybox)
                                 ? resolveVideoExportEnvironmentPath(
                                       environment_state, render_settings.environment_map_path)
                                 : std::filesystem::path{},
                 .skybox_sh = use_skybox ? learned_skybox : nullptr,
                 .skybox_world_to_data = snapshot.skybox_world_to_data,
                 .exposure = render_settings.environment_exposure,
                 .rotation_degrees = render_settings.environment_rotation_degrees,
                 .equirectangular = render_settings.equirectangular},
            .prerendered_meshes = prerendered_meshes ? &*prerendered_meshes : nullptr,
        };
        return engine.renderVideoCompositeFrame(primary_frame, composite_request);
    }

    AsyncTaskManager::AsyncTaskManager(VisualizerImpl* viewer)
        : viewer_(viewer),
          jobs_(viewer->jobs()),
          assisted_masking_(std::make_unique<AssistedMasking>(jobs_, [this] {
              const auto* trainer = viewer_->getTrainerManager();
              return !viewer_->isTrainingStartPending() && !viewer_->projectTrainingSessionState().restoring && (!trainer || trainer->isDatasetEditable()) &&
                     !jobs_.anyRunning(JobType::Import) && !jobs_.anyRunning(JobType::VideoExport); }, [this]() -> std::optional<std::array<uint64_t, 2>> {
              if (const auto& project = viewer_->project_lifecycle_)
                  return project->documentSceneRevision();
              return std::nullopt; })) {}

    AsyncTaskManager::~AsyncTaskManager() {
        shutdown();
    }

    bool AsyncTaskManager::uploadExternalPreview(std::shared_ptr<ExternalPreviewUpdate> update) {
        return update && startExternalPreviewWorker(std::move(update));
    }

    bool AsyncTaskManager::startExternalPreviewWorker(std::shared_ptr<ExternalPreviewUpdate> update) {
        if ((update && update->submitted) || external_preview_uploading_.load(std::memory_order_acquire))
            return false;
        // Upload and retirement work is done; join also waits for the worker's
        // native capture destructors, which must not acquire the GIL.
        external_preview_thread_.reset();
        auto allocator = makeViewerSplatTensorAllocator(true);
        int first_uid = 0;
        if (update && update->replace_cameras) {
            for (const auto& camera : *viewer_->getSceneManager()->getScene().getAllCamerasCached()) {
                if (camera->uid() >= std::numeric_limits<int>::max() - 10000)
                    return false;
                first_uid = std::max(first_uid, camera->uid() + 1);
            }
        }
        if (update)
            update->submitted = true;
        external_preview_uploading_.store(true, std::memory_order_release);
        // A retirement-only pass must not invalidate another connection's upload.
        auto retired = update ? std::exchange(external_preview_update_, update) : nullptr;
        const bool was_invalidated = retired && retired->invalidated.exchange(true, std::memory_order_acq_rel);
        try {
            external_preview_thread_.emplace([this, update, retired,
                                              allocator = std::move(allocator), first_uid](const std::stop_token stop) {
                // Large retired buffers are reclaimed here, never in the panel tick.
                if (retired) {
                    retired->model.reset();
                    retired->cameras.clear();
                }
                try {
                    if (update && update->model && !stop.stop_requested()) {
                        if (auto migrated = io::migrateSplatTensorsToAllocator(*update->model, allocator); !migrated)
                            throw std::runtime_error(migrated.error().format());
                    }
                    if (update && update->replace_cameras && !stop.stop_requested()) {
                        auto rows = update->camera_rows.accessor<float, 2>();
                        for (size_t i = 0; i < update->camera_rows.size(0) && !stop.stop_requested(); ++i) {
                            glm::mat4 pose(1.0f);
                            for (int row = 0; row < 4; ++row)
                                for (int col = 0; col < 4; ++col)
                                    pose[col][row] = rows(i, row * 4 + col);
                            const auto name = std::to_string(i + 1);
                            auto camera = std::make_shared<core::Camera>(
                                core::Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, core::Device::GPU),
                                core::Tensor::zeros({3}, core::Device::GPU),
                                rows(i, 16), rows(i, 17), rows(i, 18), rows(i, 19),
                                core::Tensor{}, core::Tensor{}, core::CameraModelType::PINHOLE,
                                name, std::filesystem::path{}, std::filesystem::path{},
                                static_cast<int>(rows(i, 20)), static_cast<int>(rows(i, 21)), first_uid + static_cast<int>(i));
                            update->cameras.push_back({std::move(camera), pose});
                        }
                    }
                    if (update && stop.stop_requested()) {
                        update->model.reset();
                        update->cameras.clear();
                        update->error = "Preview upload cancelled";
                    }
                } catch (const std::exception& error) {
                    LOG_WARN("External preview upload failed: {}", error.what());
                    if (update)
                        update->error = error.what();
                }
                if (update)
                    update->ready.store(true, std::memory_order_release);
                for (;;) {
                    std::vector<std::shared_ptr<ExternalPreviewUpdate>> releases;
                    {
                        std::lock_guard lock(external_preview_retirement_mutex_);
                        releases.swap(external_preview_retired_);
                        if (releases.empty()) {
                            external_preview_uploading_.store(false, std::memory_order_release);
                            break;
                        }
                    }
                    // Deletion and upload share the same worker and resource owner.
                    for (const auto& resources : releases) {
                        resources->model.reset();
                        resources->cameras.clear();
                    }
                }
            });
        } catch (const std::exception& error) {
            LOG_WARN("Could not start external preview upload: {}", error.what());
            if (update)
                external_preview_update_ = std::move(retired);
            if (update && external_preview_update_)
                external_preview_update_->invalidated.store(was_invalidated, std::memory_order_release);
            if (update)
                update->submitted = false;
            external_preview_uploading_.store(false, std::memory_order_release);
            throw;
        }
        return true;
    }

    void AsyncTaskManager::removeExternalPreview(const core::Uuid& uuid) {
        auto resources = std::make_shared<ExternalPreviewUpdate>();
        auto [model, cameras] = viewer_->getSceneManager()->getScene().removeExternalPreview(uuid);
        resources->model = std::move(model);
        resources->cameras = std::move(cameras);
        if (!resources->model && resources->cameras.empty())
            return;
        {
            std::lock_guard lock(external_preview_retirement_mutex_);
            external_preview_retired_.push_back(std::move(resources));
        }
        if (!external_preview_uploading_.load(std::memory_order_acquire))
            (void)startExternalPreviewWorker(nullptr);
    }

    void AsyncTaskManager::cancelExternalPreviewUpload() {
        if (external_preview_update_)
            external_preview_update_->invalidated.store(true, std::memory_order_release);
        if (external_preview_thread_)
            external_preview_thread_->request_stop();
        if (!external_preview_uploading_.load(std::memory_order_acquire))
            (void)uploadExternalPreview(std::make_shared<ExternalPreviewUpdate>());
    }

    float AsyncTaskManager::jobProgress(
        const JobHandle handle) const {
        const auto snapshot = jobs_.peek(handle);
        return snapshot ? snapshot->progress : 0.0F;
    }

    std::string AsyncTaskManager::jobStage(
        const JobHandle handle) const {
        const auto snapshot = jobs_.peek(handle);
        return snapshot ? snapshot->stage : std::string{};
    }

    std::string AsyncTaskManager::jobError(
        const JobHandle handle) const {
        const auto snapshot = jobs_.peek(handle);
        return snapshot ? snapshot->error : std::string{};
    }

    std::string AsyncTaskManager::jobOutcome(
        const JobHandle handle) const {
        const auto snapshot = jobs_.peek(handle);
        if (!snapshot) {
            return "idle";
        }
        switch (snapshot->status) {
        case JobStatus::Initialized:
        case JobStatus::Running:
        case JobStatus::CompletionPending:
            return snapshot->cancel_requested
                       ? "cancelling"
                       : "running";
        case JobStatus::Completed:
            return "completed";
        case JobStatus::Failed:
            return "failed";
        case JobStatus::Canceled:
            return "cancelled";
        }
        return "idle";
    }

    bool AsyncTaskManager::beginJob(
        JobHandle& handle, const JobType type,
        std::string stage) {
        if (handle) {
            const auto prior = jobs_.update(handle);
            if (prior && prior->running()) {
                return false;
            }
            jobs_.free(handle);
            handle = {};
        }
        const auto created =
            jobs_.init(type, std::move(stage));
        if (!created) {
            return false;
        }
        handle = *created;
        return true;
    }

    std::string_view AsyncTaskManager::modelCacheActionName() const {
        switch (model_cache_action_) {
        case ModelCacheAction::Download: return "download";
        case ModelCacheAction::Verify: return "verify";
        case ModelCacheAction::Remove: return "remove";
        }
        return {};
    }

    std::vector<AsyncTaskManager::ModelCacheEntry> AsyncTaskManager::modelCacheEntries() const {
        const auto job = modelCacheJob();
        const bool running = job && job->running();
        std::vector<ModelCacheEntry> entries;
        for (const auto& descriptor : preprocessing::model_catalog()) {
            ModelCacheEntry entry{.descriptor = descriptor};
            const auto cache = preprocessing::inspect_cached_model(descriptor.id);
            if (cache) {
                entry.cache = *cache;
                entry.status = cache->busy ? "in_use" : cache->present ? "installed"
                                                                       : "missing";
            } else {
                entry.status = "failed";
                entry.error = cache.error().detail();
                entry.error_code = lfs::to_string(cache.error().code());
            }
            entry.message = entry.status;
            const bool owns_job = job && model_cache_model_ == descriptor.id;
            if (owns_job) {
                entry.running = running;
                entry.canceling = running && job->cancel_requested;
                if (running) {
                    entry.status = "working";
                    entry.message = entry.canceling ? "canceling" : model_cache_action_ == ModelCacheAction::Verify ? "verifying"
                                                                : model_cache_action_ == ModelCacheAction::Remove   ? "removing"
                                                                                                                    : "working";
                    if (!entry.canceling) {
                        if (job->stage.starts_with("downloading"))
                            entry.message = "downloading";
                        else if (job->stage.starts_with("verifying"))
                            entry.message = "verifying";
                        entry.show_progress = job->stage.ends_with("_progress");
                        entry.progress = job->progress;
                    }
                } else if (job->status == JobStatus::Canceled) {
                    entry.message = "canceled";
                } else if (cache && !job->error.empty() && (entry.cache.present || model_cache_action_ != ModelCacheAction::Verify)) {
                    entry.status = entry.message = "failed";
                    entry.error = job->error;
                    entry.error_code = job->error_code ? lfs::to_string(*job->error_code) : "";
                } else if (job->status == JobStatus::Completed && entry.error.empty()) {
                    if (entry.cache.present && model_cache_action_ != ModelCacheAction::Remove)
                        entry.message = model_cache_action_ == ModelCacheAction::Verify ? "verified" : "ready";
                    else if (!entry.cache.present && model_cache_action_ == ModelCacheAction::Remove)
                        entry.message = "removed";
                }
            }
            const bool available = !running && !entry.cache.busy && cache.has_value();
            entry.can_download = available;
            entry.can_verify = entry.can_remove = available && entry.cache.present;
            entries.push_back(std::move(entry));
        }
        return entries;
    }

    bool AsyncTaskManager::startModelCache(const preprocessing::CachedModel model, const ModelCacheAction action) {
        if (!beginJob(model_cache_job_, JobType::ModelCache, "working"))
            return false;
        model_cache_thread_.reset();
        model_cache_model_ = model;
        model_cache_action_ = action;
        const auto job = model_cache_job_;
        try {
            model_cache_thread_.emplace([this, job, model, action](const std::stop_token stop) {
                jobs_.work(job);
                try {
                    const auto canceled = [this, job, stop] { return stop.stop_requested() || jobs_.cancelRequested(job); };
                    if (canceled()) {
                        jobs_.finishWork(job, true);
                        return;
                    }
                    if (action == ModelCacheAction::Remove) {
                        const auto result = preprocessing::remove_cached_model(model);
                        if (!result) {
                            jobs_.finishWork(job, false, std::string(result.error().detail()), result.error().code(), result.error());
                            return;
                        }
                        jobs_.finishPublishedWork(job, *result);
                    } else {
                        const auto progress = [this, job](preprocessing::ModelPreparationPhase phase, std::uintmax_t done, std::uintmax_t total) {
                            using Phase = preprocessing::ModelPreparationPhase;
                            std::string stage = phase == Phase::Downloading ? "downloading" : phase == Phase::Verifying ? "verifying"
                                                                                                                        : "waiting";
                            if (total)
                                stage += "_progress";
                            jobs_.report(job, total ? static_cast<float>(static_cast<double>(done) / static_cast<double>(total)) : 0.0f, std::move(stage));
                        };
                        const auto mode = action == ModelCacheAction::Verify ? preprocessing::ModelPreparationMode::Verify : preprocessing::ModelPreparationMode::Acquire;
                        if (const auto result = preprocessing::prepare_cached_model(model, action == ModelCacheAction::Download, canceled, progress, mode); !result) {
                            jobs_.finishWork(job, result.error().code() == lfs::ErrorCode::Cancelled,
                                             std::string(result.error().detail()), result.error().code(), result.error());
                            return;
                        }
                        jobs_.finishPublishedWork(job, action == ModelCacheAction::Download);
                    }
                } catch (const std::exception& error) {
                    // LFS-CENSUS-OK(empty-catch): publish the failure to the existing job lifecycle; never escape a worker thread.
                    jobs_.finishWork(job, false, error.what(), lfs::ErrorCode::Internal);
                }
            });
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): thread creation failed; release the active job slot through its Failed transition.
            jobs_.failed(job, error.what());
            return false;
        }
        return true;
    }

    void AsyncTaskManager::cancelModelCache(const uint64_t expected_job) {
        if (expected_job && model_cache_job_.id != expected_job)
            return;
        if (const auto state = modelCacheJob(); state && state->running()) {
            jobs_.requestCancel(model_cache_job_);
            if (model_cache_thread_)
                model_cache_thread_->request_stop();
        }
    }

    bool AsyncTaskManager::settlePendingJob(const JobHandle handle) {
        const auto snapshot = jobs_.update(handle);
        if (!snapshot || snapshot->status != JobStatus::CompletionPending)
            return false;
        if (snapshot->worker_canceled) {
            jobs_.canceled(handle);
        } else if (!snapshot->error.empty()) {
            jobs_.failed(handle, snapshot->error,
                         handle.type == JobType::Collision ? "Failed" : snapshot->stage);
        } else {
            jobs_.completed(handle);
        }
        return true;
    }

    void AsyncTaskManager::settlePendingJobs() {
        settlePendingJob(model_cache_job_);
        if (settlePendingJob(export_state_.job))
            publishExportState();
        if (settlePendingJob(video_export_state_.job))
            publishVideoExportOverlayState();
        if (!collision_worker_.valid())
            settlePendingJob(collision_job_);
    }

    void AsyncTaskManager::resetVideoExportEnvironmentState() {
        video_export_environment_state_.reset();
    }

    void AsyncTaskManager::resetVideoExportMeshRendererState() {
        if (video_export_mesh_renderer_state_) {
            video_export_mesh_renderer_state_->shutdown();
            video_export_mesh_renderer_state_.reset();
        }
    }

    void AsyncTaskManager::shutdown() {
        cancelModelCache();
        model_cache_thread_.reset();
        if (external_preview_update_)
            external_preview_update_->invalidated.store(true, std::memory_order_release);
        if (external_preview_thread_)
            external_preview_thread_->request_stop();
        assisted_masking_->shutdown();
        external_preview_thread_.reset();
        if (external_preview_update_) {
            external_preview_update_->model.reset();
            external_preview_update_->cameras.clear();
            external_preview_update_.reset();
        }
        shutdownAprilTagScan();

        cancelCollision();
        collision_replacement_ = {};
        if (collision_worker_.valid())
            collision_worker_.wait();
        pollCollision();
        if (auto* loader = viewer_->getDataLoader())
            loader->cancelPendingImports();
        if (isExporting())
            cancelExport();
        if (export_state_.thread && export_state_.thread->joinable())
            export_state_.thread->join();
        export_state_.thread.reset();

        if (isExportingVideo())
            cancelVideoExport();
        if (video_export_state_.thread && video_export_state_.thread->joinable())
            video_export_state_.thread->join();
        video_export_state_.thread.reset();
        if (viewer_ && viewer_->isOnViewerThread()) {
            resetVideoExportEnvironmentState();
            resetVideoExportMeshRendererState();
        }

        if (import_state_.thread) {
            import_state_.thread->request_stop();
            if (import_state_.thread->joinable())
                import_state_.thread->join();
            import_state_.thread.reset();
        }

        if (splat_load_state_.thread) {
            if (const auto state = jobs_.update(splat_load_state_.job); state && state->running())
                jobs_.requestCancel(splat_load_state_.job);
            splat_load_state_.thread->request_stop();
            if (splat_load_state_.thread->joinable())
                splat_load_state_.thread->join();
            splat_load_state_.thread.reset();
            if (const auto state = jobs_.update(splat_load_state_.job); state && state->running())
                jobs_.canceled(splat_load_state_.job);
        }
        cancelImportCompletionDismiss();

        mesh2splat_state_.pending.store(false);
        if (isMesh2SplatActive()) {
            jobs_.canceled(mesh2splat_state_.job);
        }

        if (isSplatSimplifyActive())
            cancelSplatSimplify();
        if (splat_simplify_state_.thread && splat_simplify_state_.thread->joinable())
            splat_simplify_state_.thread->join();
        splat_simplify_state_.thread.reset();
        cancelCameraSelection();
        if (camera_selection_state_.thread && camera_selection_state_.thread->joinable())
            camera_selection_state_.thread->join();
        camera_selection_state_.thread.reset();
        settlePendingJobs();
    }

    std::expected<AsyncTaskManager::AprilTagScanRequest, std::string> AsyncTaskManager::startAprilTagScan(
        AprilTagSceneScaleOptions options,
        std::vector<geometry::apriltag::TagDistanceConstraint> constraints,
        std::vector<std::string> targets,
        const bool solve_scale, const bool apply_to_scene) {
        auto* sm = viewer_->getSceneManager();
        if (!sm)
            return std::unexpected(LOC(lichtfeld::Strings::Runtime::SCENE_MANAGER_NOT_INITIALIZED));
        if (const auto state = aprilTagScanStatus(); state && state->running())
            return std::unexpected(LOC("runtime.apriltag_busy"));
        std::promise<AprilTagSceneApplyResult> completion;
        auto future = completion.get_future().share();
        auto snapshot = snapshotAprilTagScene(sm->getScene(), options.active_cameras_only);
        if (!beginJob(apriltag_state_.job, JobType::AprilTagScan, LOC("runtime.apriltag_scanning"))) {
            return std::unexpected(LOC("runtime.apriltag_busy"));
        }
        apriltag_state_.thread.reset();
        apriltag_state_.snapshot = std::move(snapshot);
        apriltag_state_.targets = std::move(targets);
        apriltag_state_.apply_to_scene = apply_to_scene;
        apriltag_state_.report = {};
        apriltag_state_.result = {};
        apriltag_state_.completion = std::move(completion);
        const auto job = apriltag_state_.job;
        try {
            apriltag_state_.thread.emplace([this, job, options = std::move(options),
                                            constraints = std::move(constraints), solve_scale](std::stop_token stop) {
                jobs_.work(job);
                std::string error;
                try {
                    const auto progress = [this, job, stop](const std::size_t done, const std::size_t total, const std::string&) {
                        jobs_.report(job, total ? 0.9f * static_cast<float>(done) / total : 0.0f,
                                     done == total ? LOC("runtime.apriltag_solving") : LOC("runtime.apriltag_scanning"));
                        return !stop.stop_requested() && !jobs_.cancelRequested(job);
                    };
                    apriltag_state_.report = computeAprilTagSceneScale(
                        apriltag_state_.snapshot, constraints, options, solve_scale, progress);
                    error = apriltag_state_.report.error_message;
                } catch (const std::exception& e) {
                    error = e.what();
                } catch (...) {
                    error = LOC(lichtfeld::Strings::Runtime::TASK_FAILED);
                }
                jobs_.finishWork(job, stop.stop_requested() || jobs_.cancelRequested(job), std::move(error));
                wakeMainThreadForAsyncWork();
            });
        } catch (const std::exception& e) {
            jobs_.failed(job, e.what(), LOC(lichtfeld::Strings::Runtime::TASK_FAILED));
            settleAprilTagScan();
            return std::unexpected(e.what());
        }
        return AprilTagScanRequest{job, std::move(future)};
    }

    void AsyncTaskManager::shutdownAprilTagScan() {
        cancelAprilTagScan();
        apriltag_state_.thread.reset();
        if (const auto state = aprilTagScanStatus(); state && state->running()) {
            jobs_.canceled(apriltag_state_.job);
        }
        settleAprilTagScan();
    }

    void AsyncTaskManager::cancelAprilTagScan() {
        if (const auto state = aprilTagScanStatus(); state && state->running()) {
            jobs_.requestCancel(apriltag_state_.job, LOC(lichtfeld::Strings::Runtime::TASK_CANCELLING));
            if (apriltag_state_.thread)
                apriltag_state_.thread->request_stop();
        }
    }

    void AsyncTaskManager::settleAprilTagScan() noexcept {
        if (!apriltag_state_.completion)
            return;
        try {
            auto result = apriltag_state_.result;
            const auto state = aprilTagScanStatus();
            if (!state || state->status != JobStatus::Completed) {
                result.scale_report.success = false;
                result.error_message = state && state->status == JobStatus::Canceled
                                           ? LOC(lichtfeld::Strings::Runtime::TASK_CANCELLED)
                                       : state ? state->error
                                               : LOC(lichtfeld::Strings::Runtime::TASK_FAILED);
            }
            apriltag_state_.completion->set_value(std::move(result));
        } catch (...) {
            apriltag_state_.completion->set_exception(std::current_exception());
        }
        apriltag_state_.completion.reset();
    }

    void AsyncTaskManager::pollAprilTagScanCompletion() {
        const auto state = aprilTagScanStatus();
        if (!state || state->status != JobStatus::CompletionPending)
            return;
        const ScopeExit settle([this] { settleAprilTagScan(); });
        // Completion publication synchronizes the report; workers never access the live scene.
        if (apriltag_state_.thread && apriltag_state_.thread->joinable())
            apriltag_state_.thread->join();
        apriltag_state_.thread.reset();
        if (state->cancel_requested || state->worker_canceled) {
            jobs_.report(state->handle, std::nullopt, LOC(lichtfeld::Strings::Runtime::TASK_CANCELLED));
            jobs_.canceled(state->handle);
            return;
        }
        if (!state->error.empty()) {
            apriltag_state_.result.scale_report = std::move(apriltag_state_.report);
            apriltag_state_.result.error_message = state->error;
            jobs_.failed(state->handle, state->error, LOC(lichtfeld::Strings::Runtime::TASK_FAILED));
            return;
        }
        auto* sm = viewer_->getSceneManager();
        if (!sm) {
            apriltag_state_.result.scale_report = std::move(apriltag_state_.report);
            apriltag_state_.result.error_message = LOC("runtime.apriltag_scene_changed");
            jobs_.failed(state->handle, apriltag_state_.result.error_message, LOC(lichtfeld::Strings::Runtime::TASK_FAILED));
            return;
        }
        try {
            apriltag_state_.result = applyAprilTagScaleReport(*sm, apriltag_state_.snapshot,
                                                              std::move(apriltag_state_.report), apriltag_state_.targets, apriltag_state_.apply_to_scene);
            if (!apriltag_state_.result.scale_report.success ||
                (apriltag_state_.apply_to_scene && !apriltag_state_.result.applied)) {
                jobs_.failed(state->handle, apriltag_state_.result.error_message, LOC(lichtfeld::Strings::Runtime::TASK_FAILED));
                return;
            }
            if (apriltag_state_.result.applied) {
                if (auto* rm = viewer_->getRenderingManager())
                    rm->markDirty(DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY, FrameReason::SceneChange);
            }
            jobs_.report(state->handle, 1.0f, LOC(lichtfeld::Strings::Runtime::TASK_COMPLETE));
            jobs_.completed(state->handle);
        } catch (const std::exception& e) {
            jobs_.failed(state->handle, e.what(), LOC(lichtfeld::Strings::Runtime::TASK_FAILED));
        } catch (...) {
            jobs_.failed(state->handle, LOC(lichtfeld::Strings::Runtime::TASK_FAILED));
        }
    }

    bool AsyncTaskManager::startSplatLoad(std::vector<std::filesystem::path> paths,
                                          const bool replace_first,
                                          std::vector<std::string> name_hints,
                                          std::vector<bool> visibility,
                                          std::optional<core::events::cmd::LoadGalleryScene> gallery, const bool import_batch, const bool reframe_photo) {
        if (paths.empty()) {
            LOG_WARN("Splat load requested without paths");
            return false;
        }
        if (replace_first && (!viewer_->getSceneManager() ||
                              !viewer_->getSceneManager()->canClearScene())) {
            LOG_WARN("Splat load would replace a scene that cannot be cleared");
            return false;
        }
        if (jobs_.anyRunning(JobType::Import)) {
            LOG_WARN("Import already in progress; rejecting splat load");
            return false;
        }
        if (gallery) {
            auto* manager = viewer_->getSceneManager();
            if (!manager || !manager->canClearScene() || gallery->group_name.empty() ||
                manager->getScene().getNode(gallery->group_name) || gallery->transforms.size() != paths.size() ||
                gallery->sh_degrees.size() != paths.size() || paths.size() > 4096)
                throw std::invalid_argument("The scene changed or the gallery import is invalid.");
        }
        if (splat_load_state_.job) {
            jobs_.free(splat_load_state_.job);
            splat_load_state_.job = {};
        }

        const auto created = jobs_.init(JobType::Import,
                                        LOC(lichtfeld::Strings::Runtime::TASK_INITIALIZING));
        if (!created)
            return false;

        splat_load_state_.job = *created;
        splat_load_state_.replace_first = replace_first;
        splat_load_state_.reframe_photo = reframe_photo;
        splat_load_state_.reframe_error.clear();
        splat_load_state_.validate_batch = import_batch && !gallery;
        viewer_->getSceneManager()->getScene().setImportValidation(splat_load_state_.validate_batch);
        splat_load_state_.gallery = std::move(gallery);
        splat_load_state_.gallery_group_uuid.reset();
        splat_load_state_.scene_generation = gallery_scene_epoch_;
        splat_load_state_.worker_complete.store(false, std::memory_order_release);
        {
            const std::lock_guard lock(splat_load_state_.mutex);
            splat_load_state_.completions.clear();
            splat_load_state_.requests.clear();
            splat_load_state_.loaded_count = 0;
            splat_load_state_.failed_count = 0;
            splat_load_state_.imported_nodes.clear();
            splat_load_state_.failures.clear();
            splat_load_state_.attachment_pending = false;
            splat_load_state_.consolidation_pending = false;
            splat_load_state_.pending_render_request.reset();
            splat_load_state_.pending_environment.reset();
            splat_load_state_.batch_stopped.store(false);
            splat_load_state_.batch_stop_reason.clear();
            for (size_t index = 0; index < paths.size(); ++index) {
                splat_load_state_.requests.push_back(SplatLoadRequest{
                    .path = std::move(paths[index]),
                    .name_hint = index < name_hints.size() ? std::move(name_hints[index]) : std::string{},
                    .is_visible = index >= visibility.size() || visibility[index],
                    .replace_scene = replace_first && index == 0,
                    .transform = splat_load_state_.gallery ? splat_load_state_.gallery->transforms[index] : glm::mat4{1.0f},
                    .active_sh_degree = splat_load_state_.gallery ? splat_load_state_.gallery->sh_degrees[index] : -1,
                    .reframe_photo = reframe_photo});
            }
        }

        {
            const std::lock_guard lock(import_state_.mutex);
            import_state_.path = splat_load_state_.requests.front().path;
            import_state_.dataset_type = reframe_photo ? "Apple Reframe" : "Splat";
            import_state_.num_images = 0;
            import_state_.num_points = 0;
            import_state_.success = false;
            import_state_.is_mesh = false;
            import_state_.load_result.reset();
        }
        import_state_.job = splat_load_state_.job;
        import_state_.show_completion.store(false, std::memory_order_release);
        PanelRegistry::instance().invalidate_poll_cache();
        publishImportOverlayState();

        const auto job = splat_load_state_.job;
        splat_load_state_.thread.emplace(
            [this, job](const std::stop_token stop_token) noexcept {
                jobs_.work(job);
                std::vector<SplatLoadRequest> requests;
                {
                    const std::lock_guard lock(splat_load_state_.mutex);
                    requests = splat_load_state_.requests;
                }

                bool canceled = false;
                for (size_t index = 0; index < requests.size(); ++index) {
                    const auto& request = requests[index];
                    if (stop_token.stop_requested() || jobs_.cancelRequested(job)) {
                        canceled = true;
                        break;
                    }
                    const auto stage_started_at = std::chrono::steady_clock::now();
                    std::string user_error;
                    auto result = [&]() -> lfs::Result<lfs::io::LoadResult> {
                        if (splat_load_state_.batch_stopped.load()) {
                            return lfs::make_error(lfs::ErrorInit{
                                .code = lfs::ErrorCode::ResourceExhausted,
                                .domain = lfs::ErrorDomain::IO,
                                .detail = splat_load_state_.batch_stop_reason,
                                .detection = LFS_SOURCE_SITE_CURRENT(),
                            });
                        }
                        const auto progress = [this, job, index, total = requests.size(),
                                               last_publish = std::chrono::steady_clock::time_point{},
                                               last_stage = std::string{}](const float pct,
                                                                           const std::string& stage) mutable {
                            jobs_.report(job, (static_cast<float>(index) + pct / 100.0F) / static_cast<float>(total), stage);
                            const auto now = std::chrono::steady_clock::now();
                            constexpr auto kMinProgressPublishInterval = std::chrono::milliseconds(33);
                            if (stage != last_stage || pct <= 0.0F || pct >= 100.0F ||
                                last_publish == std::chrono::steady_clock::time_point{} ||
                                now - last_publish >= kMinProgressPublishInterval) {
                                last_publish = now;
                                last_stage = stage;
                                publishImportOverlayState();
                                wakeMainThreadForAsyncWork();
                            }
                        };
                        const auto cancel = [this, job, &stop_token]() {
                            return stop_token.stop_requested() || jobs_.cancelRequested(job);
                        };
                        const lfs::LegacyErrorContext stage_error_context{
                            .code = lfs::ErrorCode::Internal,
                            .domain = lfs::ErrorDomain::IO,
                            .operation = "stageSplatFile",
                            .source = LFS_SOURCE_SITE_CURRENT(),
                        };
                        std::expected<lfs::io::LoadResult, lfs::Error> staged;
                        if (request.reframe_photo) {
                            auto generated = lfs::io::createAppleReframeSplat(request.path, {.progress = progress, .cancel_requested = cancel});
                            if (!generated) {
                                user_error = generated.error().message;
                                staged = std::unexpected(lfs::make_legacy_error(
                                    generated.error().format(), stage_error_context));
                            } else {
                                staged = std::move(*generated);
                            }
                        } else {
                            auto legacy_staged = viewer_->getSceneManager()->stageSplatFile(
                                request.path, progress, cancel,
                                request.active_sh_degree >= 0, &user_error);
                            if (!legacy_staged) {
                                staged = std::unexpected(lfs::make_legacy_error(
                                    std::move(legacy_staged.error()), stage_error_context));
                            } else {
                                staged = std::move(*legacy_staged);
                            }
                        }
                        return lfs::Result<lfs::io::LoadResult>::from_expected(std::move(staged));
                    }();

                    const std::string error_message = result ? std::string{} : std::string(result.error().detail());

                    if (!result && splat_load_state_.validate_batch) {
                        // Legacy loader errors flatten the native allocation
                        // cause into text. Stop this batch after device OOM:
                        // trying later files can consume the space the renderer
                        // needs to keep the already accepted nodes interactive.
                        if (isImportOutOfMemory(error_message)) {
                            splat_load_state_.batch_stop_reason = error_message;
                            splat_load_state_.batch_stopped.store(true);
                        }
                    }

                    SplatLoadCompletion completion{
                        .request = request,
                        .result = result ? std::optional<lfs::io::LoadResult>(std::move(*result)) : std::nullopt,
                        .error = result ? std::string{} : ((splat_load_state_.validate_batch || request.reframe_photo) && !user_error.empty() && !isImportOutOfMemory(error_message) ? user_error : error_message),
                        .stage_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - stage_started_at)};
                    {
                        const std::lock_guard lock(splat_load_state_.mutex);
                        splat_load_state_.completions.push_back(std::move(completion));
                        splat_load_state_.attachment_pending = true;
                    }
                    wakeMainThreadForAsyncWork();
                    if (splat_load_state_.validate_batch) {
                        // Do not retain staged files or allocate the next model
                        // until the viewer has consumed this completion.
                        std::unique_lock lock(splat_load_state_.mutex);
                        splat_load_state_.completion_consumed.wait(lock, stop_token, [this] {
                            return !splat_load_state_.attachment_pending;
                        });
                    }
                    if (!result && (stop_token.stop_requested() || jobs_.cancelRequested(job))) {
                        canceled = true;
                        break;
                    }
                }

                jobs_.finishWork(job, canceled || stop_token.stop_requested());
                splat_load_state_.worker_complete.store(true, std::memory_order_release);
                wakeMainThreadForAsyncWork();
            });
        return true;
    }

    bool AsyncTaskManager::discardPendingImport(const core::Uuid& uuid) {
        auto* manager = viewer_->getSceneManager();
        const bool restore_selection = manager->selectionState().generation() ==
                                       splat_load_state_.attachment_selection_generation;
        try {
            if (const auto* node = manager->getScene().getNodeByUuid(uuid); node && node->mesh)
                viewer_->getGuiManager()->discardImportMesh(node->mesh->id());
        } catch (const std::exception& error) {
            LOG_ERROR("Could not release failed mesh import: {}", error.what());
            return false;
        }
        if (!manager->discardFailedImport(uuid))
            return false;
        if (restore_selection) {
            std::vector<core::NodeId> ids;
            for (const auto& selected : splat_load_state_.previous_selection) {
                if (const auto* node = manager->getScene().getNodeByUuid(selected))
                    ids.push_back(node->id);
            }
            manager->selectNodesById(ids);
        }
        return true;
    }

    void AsyncTaskManager::checkAsyncSplatLoadCompletion() {
        // Check the epoch captured before staging, not one captured after attachment.
        if ((splat_load_state_.thread || splat_load_state_.pending_render_request ||
             splat_load_state_.worker_complete.load(std::memory_order_acquire)) &&
            splat_load_state_.scene_generation != gallery_scene_epoch_) {
            cancelImport(false);
            return;
        }
        auto* const manager = viewer_->getSceneManager();
        if (splat_load_state_.pending_render_request && manager) {
            auto& scene = manager->getScene();
            auto* rendering = viewer_->getRenderingManager();
            const bool uses_combined = !rendering || rendering->importUsesCombinedModel();
            auto error = uses_combined ? scene.combinedModelBuildError() : std::string{};
            if (uses_combined && scene.combinedModelBuildPending())
                return;
            if (uses_combined && error.empty()) {
                try {
                    // Small aggregates use the same synchronous path as the viewport.
                    static_cast<void>(scene.getCombinedModel());
                    if (scene.combinedModelBuildPending())
                        return;
                } catch (const std::exception& failure) {
                    error = failure.what();
                }
            }
            if (error.empty() && viewer_->getWindow()) {
                if (viewer_->getRenderingManager()) {
                    const auto rendered = viewer_->getGuiManager()->pollImportRenderCheck(splat_load_state_.pending_render_node);
                    if (!rendered)
                        return;
                    error = *rendered;
                }
            }
            if (auto* rendering = viewer_->getRenderingManager())
                rendering->cancelImportRenderCheck();
            viewer_->getGuiManager()->endImportRenderCheck();
            if (!error.empty()) {
                // Attachment is provisional until the new node can be rendered.
                // Previously accepted nodes remain owned by the scene.
                if (!discardPendingImport(splat_load_state_.pending_render_node)) {
                    cancelImport();
                    return;
                }
                LOG_ERROR("Import rendering failed for '{}': {}", core::path_to_utf8(splat_load_state_.pending_render_request->path), error);
                const std::string reason = isImportOutOfMemory(error) ? error : LOC("runtime.import_render_failed");
                --splat_load_state_.loaded_count;
                ++splat_load_state_.failed_count;
                splat_load_state_.failures.emplace_back(
                    splat_load_state_.pending_render_request->path, reason);
                splat_load_state_.batch_stop_reason = reason;
                splat_load_state_.batch_stopped.store(true);
            } else {
                manager->addEnvironmentNode(splat_load_state_.pending_render_node,
                                            std::move(splat_load_state_.pending_environment));
                if (!splat_load_state_.gallery) {
                    if (auto* rendering = viewer_->getRenderingManager()) {
                        const auto* accepted = scene.getNodeByUuid(splat_load_state_.pending_render_node);
                        if (accepted && accepted->model &&
                            scene.isNodeEffectivelyVisible(accepted->id)) {
                            const bool loaded_antialiased = accepted->model->is_antialiased();
                            const bool replace_scene =
                                splat_load_state_.pending_render_request &&
                                splat_load_state_.pending_render_request->replace_scene;
                            auto settings = rendering->getSettings();
                            if ((replace_scene && settings.mip_filter != loaded_antialiased) ||
                                (!replace_scene && loaded_antialiased && !settings.mip_filter)) {
                                settings.mip_filter = loaded_antialiased;
                                rendering->updateSettings(settings);
                                LOG_INFO("Synced viewer mip filter with imported splat: {}",
                                         loaded_antialiased ? "enabled" : "disabled");
                            }
                        }
                    }
                }
            }
            splat_load_state_.pending_environment.reset();
            splat_load_state_.pending_render_request.reset();
            {
                const std::lock_guard lock(splat_load_state_.mutex);
                splat_load_state_.attachment_pending = false;
            }
            splat_load_state_.completion_consumed.notify_all();
        }
        if (splat_load_state_.gallery && jobs_.cancelRequested(splat_load_state_.job) &&
            splat_load_state_.worker_complete.load(std::memory_order_acquire)) {
            cancelImport(); // The worker has finished; joining cannot wait on IO.
            return;
        }
        if (splat_load_state_.gallery && !splat_load_state_.worker_complete.load(std::memory_order_acquire)) {
            publishImportOverlayState();
            return; // Verified gallery batches never expose a partially loaded scene.
        }
        std::deque<SplatLoadCompletion> completions;
        {
            const std::lock_guard lock(splat_load_state_.mutex);
            completions.swap(splat_load_state_.completions);
        }

        auto* const scene_manager = viewer_->getSceneManager();
        core::NodeId gallery_group = core::NULL_NODE;
        std::unique_ptr<core::Scene::Transaction> gallery_transaction;
        if (splat_load_state_.gallery && !completions.empty()) {
            const auto job_state = jobs_.update(splat_load_state_.job);
            const auto& gallery = *splat_load_state_.gallery;
            bool valid = scene_manager && gallery_scene_epoch_ == splat_load_state_.scene_generation &&
                         scene_manager->canClearScene() && !scene_manager->getScene().getNode(gallery.group_name) &&
                         job_state && !job_state->worker_canceled && !jobs_.cancelRequested(splat_load_state_.job) &&
                         completions.size() == splat_load_state_.requests.size();
            for (const auto& completion : completions) {
                const auto* data = completion.result ? std::get_if<std::shared_ptr<core::SplatData>>(&completion.result->data) : nullptr;
                valid = valid && completion.error.empty() && data && *data &&
                        completion.request.active_sh_degree >= 0 && completion.request.active_sh_degree <= 3 &&
                        completion.request.active_sh_degree <= (data && *data ? (*data)->get_max_sh_degree() : -1);
            }
            if (!valid) {
                ++splat_load_state_.failed_count;
                completions.clear();
            } else {
                gallery_transaction = std::make_unique<core::Scene::Transaction>(scene_manager->getScene());
                gallery_group = scene_manager->getScene().addGroup(gallery.group_name);
                if (gallery_group == core::NULL_NODE) {
                    ++splat_load_state_.failed_count;
                    completions.clear();
                } else {
                    scene_manager->getScene().setNodeVisibility(gallery_group, false);
                    splat_load_state_.gallery_group_uuid = scene_manager->getScene().getNodeById(gallery_group)->uuid;
                }
            }
        }
        for (auto& completion : completions) {
            if (!completion.error.empty()) {
                if (completion.request.reframe_photo)
                    splat_load_state_.reframe_error = completion.error;
                ++splat_load_state_.failed_count;
                if (splat_load_state_.validate_batch)
                    splat_load_state_.failures.emplace_back(completion.request.path, completion.error);
                else
                    core::events::state::SplatFileLoadFailed{.path = completion.request.path, .error = completion.error}.emit();
                continue;
            }
            if (!completion.result || !scene_manager)
                continue;

            splat_load_state_.previous_selection.clear();
            for (const auto id : scene_manager->getSelectedNodeIds()) {
                if (const auto* node = scene_manager->getScene().getNodeById(id))
                    splat_load_state_.previous_selection.push_back(node->uuid);
            }
            splat_load_state_.attachment_selection_generation = scene_manager->selectionState().generation();
            core::Uuid imported_uuid;
            bool counted_as_loaded = false;
            try {
                if (splat_load_state_.validate_batch) {
                    viewer_->getGuiManager()->beginImportRenderCheck();
                    // Release the old render copy before attachment can grow
                    // selection masks or allocate the replacement aggregate.
                    scene_manager->drainGpuForTensorRelease();
                    if (auto* rendering = viewer_->getRenderingManager())
                        rendering->releaseSceneModelResources();
                    scene_manager->getScene().discardUnconsolidatedModelCache();
                }
                jobs_.report(splat_load_state_.job, std::nullopt,
                             LOC(lichtfeld::Strings::Runtime::TASK_APPLYING));
                const auto attach_started_at = std::chrono::steady_clock::now();
                auto environment = std::move(completion.result->environment);
                std::string node_name;
                if (splat_load_state_.replace_first && splat_load_state_.loaded_count == 0) {
                    // A replace-first batch replaces the scene with its first
                    // file that succeeds, including a later request when
                    // earlier requests failed.
                    completion.request.replace_scene = true;
                }
                if (completion.request.reframe_photo) {
                    if (jobs_.cancelRequested(splat_load_state_.job) || !scene_manager->canClearScene())
                        throw std::runtime_error("Photo reconstruction cancelled because the scene is no longer editable");
                    auto model = std::get<std::shared_ptr<core::SplatData>>(completion.result->data);
                    const auto photo_view = completion.result->photo_view;
                    const float aspect = photo_view ? photo_view->source_aspect : 1.0f;
                    // The predictor works in a square canonical image. Preserve
                    // its Gaussian covariance and restore source proportions
                    // through the node transform (also captured by undo/redo).
                    const auto placement = io::reframe::groundedPlacement(
                        aspect, photo_view ? photo_view->bounds_min : std::array<float, 3>{-1.0f, -1.0f, 0.0f},
                        photo_view ? photo_view->bounds_max : std::array<float, 3>{1.0f, 1.0f, 2.0f});
                    const glm::vec3 translation{placement.translation[0], placement.translation[1], placement.translation[2]};
                    // Face the standard scene camera by rotating the grounded
                    // reconstruction 180 degrees around world Y, at the origin.
                    // diag(-1, 1, -1) is an exact half-turn, not a reflection.
                    const auto facing = glm::scale(glm::mat4{1.0f}, glm::vec3{-1.0f, 1.0f, -1.0f});
                    const auto transform = facing * glm::translate(glm::mat4{1.0f}, translation) *
                                           glm::scale(glm::mat4{1.0f}, glm::vec3{aspect, 1.0f, 1.0f} * placement.scale);
                    node_name = scene_manager->addGeneratedSplatNode(
                        std::make_unique<core::SplatData>(std::move(*model)), "",
                        completion.request.name_hint, true, "Create Splat from Photo", transform);
                    if (node_name.empty())
                        throw std::runtime_error("Could not attach reconstructed splats");
                    if (auto* rendering_manager = viewer_->getRenderingManager())
                        rendering_manager->markDirty(DirtyFlag::ALL, FrameReason::SceneChange);
                } else if (completion.request.replace_scene && splat_load_state_.loaded_count == 0) {
                    node_name = scene_manager->attachLoadedSplatFile(
                        completion.request.path,
                        completion.request.name_hint,
                        completion.request.is_visible,
                        std::move(*completion.result), true, false, &imported_uuid, &splat_load_state_.attachment_selection_generation, true,
                        splat_load_state_.validate_batch);
                } else {
                    if (splat_load_state_.gallery)
                        std::get<std::shared_ptr<core::SplatData>>(completion.result->data)->set_active_sh_degree(completion.request.active_sh_degree);
                    node_name = scene_manager->attachLoadedSplatNode(
                        completion.request.path,
                        completion.request.name_hint,
                        splat_load_state_.gallery ? false : completion.request.is_visible,
                        std::move(*completion.result), splat_load_state_.gallery.has_value(), gallery_group,
                        splat_load_state_.gallery.has_value(), &imported_uuid, &splat_load_state_.attachment_selection_generation,
                        splat_load_state_.validate_batch);
                    if (splat_load_state_.gallery) {
                        scene_manager->getScene().setNodeTransform(node_name, completion.request.transform);
                        scene_manager->getScene().setNodeVisibility(node_name, true);
                    }
                }
                const auto attach_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - attach_started_at);
                LOG_INFO("Loaded splat '{}' from '{}' (stage={}ms, attach={}ms, total={}ms)",
                         node_name,
                         lfs::core::path_to_utf8(completion.request.path),
                         completion.stage_elapsed.count(),
                         attach_elapsed.count(),
                         completion.stage_elapsed.count() + attach_elapsed.count());
                ++splat_load_state_.loaded_count;
                counted_as_loaded = true;
                splat_load_state_.imported_nodes.push_back(imported_uuid);
                if (splat_load_state_.validate_batch) {
                    splat_load_state_.pending_render_request = completion.request;
                    splat_load_state_.pending_render_node = imported_uuid;
                    splat_load_state_.pending_environment = std::move(environment);
                    auto* rendering = viewer_->getRenderingManager();
                    if (!rendering || rendering->importUsesCombinedModel()) {
                        // One aggregate per attachment is needed to validate real
                        // allocations before staging the next file. Comparison
                        // uses the owned node models and needs no aggregate.
                        scene_manager->getScene().requestCombinedModelBuild(false);
                        static_cast<void>(scene_manager->getScene().getCombinedModel());
                    }
                } else {
                    scene_manager->addEnvironmentNode(imported_uuid, std::move(environment));
                }
            } catch (const std::exception& error) {
                if (completion.request.reframe_photo)
                    splat_load_state_.reframe_error = error.what();
                viewer_->getGuiManager()->endImportRenderCheck();
                LOG_ERROR("Import attachment failed for '{}': {}", core::path_to_utf8(completion.request.path), error.what());
                if (splat_load_state_.validate_batch) {
                    if (!imported_uuid.is_nil() && !discardPendingImport(imported_uuid)) {
                        cancelImport();
                        return;
                    }
                    if (counted_as_loaded)
                        --splat_load_state_.loaded_count;
                    splat_load_state_.pending_render_request.reset();
                    splat_load_state_.pending_environment.reset();
                    splat_load_state_.batch_stop_reason = error.what();
                    splat_load_state_.batch_stopped.store(true);
                }
                ++splat_load_state_.failed_count;
                if (splat_load_state_.validate_batch)
                    splat_load_state_.failures.emplace_back(completion.request.path, error.what());
                else
                    core::events::state::SplatFileLoadFailed{.path = completion.request.path, .error = error.what()}.emit();
            }
        }

        if (gallery_group != core::NULL_NODE) {
            if (splat_load_state_.failed_count) {
                scene_manager->getScene().removeNodeById(gallery_group);
                splat_load_state_.gallery_group_uuid.reset();
                splat_load_state_.loaded_count = 0;
            } else {
                scene_manager->getScene().preserveSourceModels();
                if (scene_manager->getContentType() == SceneManager::ContentType::Empty)
                    scene_manager->changeContentType(SceneManager::ContentType::SplatFiles);
                scene_manager->getScene().setNodeVisibility(gallery_group, !splat_load_state_.gallery->hidden);
            }
        }
        gallery_transaction.reset();
        if (!completions.empty()) {
            completions.clear();
            {
                const std::lock_guard lock(splat_load_state_.mutex);
                if (!splat_load_state_.pending_render_request)
                    splat_load_state_.attachment_pending = false;
            }
            splat_load_state_.completion_consumed.notify_all();
        }

        if (!splat_load_state_.worker_complete.load(std::memory_order_acquire)) {
            publishImportOverlayState();
            return;
        }

        if (splat_load_state_.thread && splat_load_state_.thread->joinable()) {
            splat_load_state_.thread->join();
            splat_load_state_.thread.reset();
        }
        const auto state = jobs_.update(splat_load_state_.job);
        if (!state || state->status == JobStatus::Canceled) {
            splat_load_state_.gallery.reset();
            splat_load_state_.gallery_group_uuid.reset();
            splat_load_state_.worker_complete.store(false, std::memory_order_release);
            std::lock_guard lock(splat_load_state_.mutex);
            splat_load_state_.completions.clear();
            return;
        }
        if (state->worker_canceled) {
            splat_load_state_.gallery.reset();
            splat_load_state_.gallery_group_uuid.reset();
            jobs_.canceled(splat_load_state_.job);
            std::lock_guard lock(splat_load_state_.mutex);
            splat_load_state_.completions.clear();
            splat_load_state_.worker_complete.store(false, std::memory_order_release);
            return;
        }

        if (scene_manager && !splat_load_state_.validate_batch && splat_load_state_.loaded_count > 1 &&
            !splat_load_state_.consolidation_pending) {
            jobs_.report(splat_load_state_.job, 0.98F,
                         LOC(lichtfeld::Strings::Runtime::TASK_APPLYING));
            scene_manager->getScene().requestCombinedModelBuild(true);
            splat_load_state_.consolidation_pending = true;
        }
        if (scene_manager && splat_load_state_.consolidation_pending) {
            // Polling getCombinedModel only swaps a completed worker cache;
            // it never performs the large build on this thread.
            static_cast<void>(scene_manager->getScene().getCombinedModel());
            if (scene_manager->getScene().combinedModelBuildPending()) {
                publishImportOverlayState();
                return;
            }
            splat_load_state_.consolidation_pending = false;
        }
        if (!splat_load_state_.failures.empty()) {
            if (splat_load_state_.validate_batch) {
                lfs::core::events::state::SplatBatchLoadFailed{
                    .failures = std::move(splat_load_state_.failures),
                    .loaded_count = splat_load_state_.loaded_count}
                    .emit();
            } else {
                for (const auto& [path, error] : splat_load_state_.failures)
                    lfs::core::events::state::SplatFileLoadFailed{.path = path, .error = error}.emit();
            }
            splat_load_state_.failures.clear();
        }
        if (scene_manager)
            scene_manager->getScene().setImportValidation(false);
        const bool success = splat_load_state_.loaded_count > 0;
        // Count only the imported nodes: other nodes and their soft-deleted rows are not part of it.
        size_t imported_points = 0;
        if (scene_manager) {
            for (const auto& uuid : splat_load_state_.imported_nodes) {
                if (const auto* node = scene_manager->getScene().getNodeByUuid(uuid))
                    imported_points += node->gaussian_count.load(std::memory_order_acquire);
            }
        }
        {
            const std::lock_guard lock(import_state_.mutex);
            import_state_.success = success;
            import_state_.num_points = imported_points;
            import_state_.completion_time = std::chrono::steady_clock::now();
        }
        if (success) {
            jobs_.report(splat_load_state_.job, 1.0F,
                         LOC(lichtfeld::Strings::Runtime::TASK_COMPLETE));
            jobs_.completed(splat_load_state_.job);
        } else {
            jobs_.failed(splat_load_state_.job, splat_load_state_.reframe_photo
                                                    ? (splat_load_state_.reframe_error.empty() ? "Photo reconstruction failed" : splat_load_state_.reframe_error)
                                                    : "No splat files could be loaded");
        }
        // Gallery ownership ends with this job, before a dataset can commit its clear.
        splat_load_state_.gallery.reset();
        splat_load_state_.gallery_group_uuid.reset();
        // Batch failures already have a localized file-error modal. Keeping the
        // dataset failure overlay open as well obscures it and blocks input
        // even after the file-error modal is dismissed.
        import_state_.show_completion.store(success || !splat_load_state_.validate_batch, std::memory_order_release);
        if (success)
            scheduleImportCompletionDismiss();
        publishImportOverlayState();
        splat_load_state_.worker_complete.store(false, std::memory_order_release);
        viewer_->schedulePendingTrainingAction();
    }

    void AsyncTaskManager::setupEvents() {
        using namespace lfs::core::events;

        state::SceneReplacing::when([this](const auto& event) {
            if (!viewer_->getSceneManager() || event.scene != &viewer_->getSceneManager()->getScene())
                return;
            ++splat_simplify_scene_epoch_;
            ++gallery_scene_epoch_;
            cancelCollision();
            if (auto* loader = viewer_->getDataLoader())
                loader->cancelPendingImports();
            // Dataset application also clears the scene. Cancel splat staging,
            // without canceling the dataset job currently committing that clear.
            if (splat_load_state_.thread || splat_load_state_.pending_render_request)
                cancelImport(false);
        });
        state::SceneCleared::when([this](const auto& event) {
            // Normal import replacement emits SceneCleared too; only history
            // restoration is a new explicit boundary here. Gallery retains
            // master's epoch invalidation on all scene clears.
            const bool reframe_running = splat_load_state_.reframe_photo && jobs_.anyRunning(JobType::Import);
            if (!event.from_history && !canCancelGalleryImport() && !reframe_running)
                return;
            ++gallery_scene_epoch_;
            if (event.from_history) {
                if (auto* loader = viewer_->getDataLoader())
                    loader->cancelPendingImports();
            }
            cancelImport(false);
        });

        cmd::PrepareGalleryProject::when([this](const auto& command) {
            startGalleryProjectExport({command.source_path, command.destination,
                                       command.payload_format, command.expected_commit_uuid,
                                       command.sog_version});
        });

#if defined(LFS_HAS_APPLE_REFRAME)
        cmd::CreateSplatFromPhoto::when([this](const auto& command) {
            auto* manager = viewer_->getSceneManager();
            if (!manager || !manager->canClearScene())
                throw std::runtime_error("The scene is not editable while training or another scene operation is active");
            if (!startSplatLoad({command.path}, false,
                                {core::path_to_utf8(command.path.stem()) + " (Reframe)"}, {}, std::nullopt, false, true))
                throw std::runtime_error("Another import is active. Try again when it finishes.");
        });
#endif

        cmd::LoadGalleryScene::when([this](const auto& command) {
            std::vector<std::string> names;
            for (size_t i = 0; i < command.paths.size(); ++i)
                names.push_back(i < command.names.size() && !command.names[i].empty()
                                    ? command.names[i]
                                    : std::format("Object {}", i + 1));
            if (!startSplatLoad(command.paths, false, std::move(names), {}, command))
                throw std::runtime_error("Another import is active. Try the gallery import again when it finishes.");
        });

        cmd::LoadFile::when([this](const auto& cmd) {
            if (!cmd.is_dataset)
                return;
            if (viewer_->preflightLoadFileWipe(cmd))
                return;
            if (viewer_->deferLoadFileForTraining(cmd))
                return;
            auto output_path = cmd.output_path;
            if (output_path.empty()) {
                if (auto info = viewer_->projectGetInfo(); info && info->path) {
                    output_path = info->path->parent_path();
                } else {
                    output_path = lfs::core::param::default_dataset_output_path(cmd.path);
                }
            }
            auto* const data_loader = viewer_->getDataLoader();
            // Only the loader still knows which options the command line set, until the next reset.
            const auto command_line = data_loader ? data_loader->getParameters().overrides
                                                  : lfs::core::param::ExplicitTrainingOverrides{};
            if (!viewer_->resetUntitledSessionForReplaceLoad())
                return;
            if (!data_loader) {
                LOG_ERROR("LoadFile: no data loader");
                return;
            }
            auto is_same_dataset_identity = [](const std::filesystem::path& prev_path,
                                               const std::filesystem::path& next_path) {
                if (prev_path.empty())
                    return false;
                if (lfs::io::paths_equivalent_or_lexically_equal(prev_path, next_path))
                    return true;
                auto is_explicit_file_path = [](const std::filesystem::path& p) {
                    if (lfs::io::safe_is_regular_file(p))
                        return true;
                    if (lfs::io::safe_is_directory(p))
                        return false;
                    return lfs::core::has_extension(p, ".json") || lfs::core::has_extension(p, ".opf");
                };
                if (is_explicit_file_path(prev_path) && is_explicit_file_path(next_path))
                    return false;
                return lfs::io::paths_equivalent_or_lexically_equal(
                    lfs::io::resolve_dataset_root(prev_path),
                    lfs::io::resolve_dataset_root(next_path));
            };
            lfs::core::param::TrainingParameters params;
            if (auto* const param_mgr = viewer_->getParameterManager();
                param_mgr && param_mgr->ensureLoaded()) {
                const auto prev_path = param_mgr->copyDatasetConfig().data_path;
                const bool replacing_different_dataset =
                    !prev_path.empty() && !is_same_dataset_identity(prev_path, cmd.path);
                if (replacing_different_dataset)
                    param_mgr->clearCameraMasksAndReconcile();
                params = param_mgr->createForDataset(cmd.path, output_path);
            } else {
                params = data_loader->getParameters();
                const bool replacing_different_dataset =
                    !params.dataset.data_path.empty() &&
                    !is_same_dataset_identity(params.dataset.data_path, cmd.path);
                params.dataset.data_path = cmd.path;
                params.dataset.output_path = output_path;
                if (replacing_different_dataset)
                    params.dataset.camera_masks.clear();
            }
            params.init_path = std::nullopt;
            params.resume_checkpoint = std::nullopt;
            params.dataset.output_path = output_path;
            params.temporal_training = cmd.temporal_capture;
            if (!cmd.images_folder.empty())
                params.dataset.images = cmd.images_folder;
            if (!cmd.init_path.empty())
                params.init_path = lfs::core::path_to_utf8(cmd.init_path);
            params.add_splat_paths = cmd.add_splat_paths;
            params.add_splat_freeze = cmd.add_splat_freeze;
            params.freeze_lr_scale = cmd.freeze_lr_scale;
            params.exclude_frozen_add_splats_from_export = cmd.exclude_frozen_add_splats_from_export;
            if (!cmd.centralize_dataset.empty())
                params.dataset.centralize_dataset = cmd.centralize_dataset;
            if (cmd.max_width.has_value() && *cmd.max_width >= 0)
                params.dataset.max_width = *cmd.max_width;
            if (cmd.min_track_length.has_value() && *cmd.min_track_length >= 0)
                params.dataset.min_track_length = *cmd.min_track_length;
            if (auto* const param_mgr = viewer_->getParameterManager()) {
                param_mgr->setDatasetConfig(params.dataset);
            }
            data_loader->setParameters(params);
            import_state_.apply_auto_crop.store(cmd.apply_auto_crop);
            startAsyncImport(cmd.path, params, false, cmd.preserve_view, command_line);
        });

        state::DatasetLoadStarted::when([this](const auto& e) {
            if (isImporting())
                return;
            cancelImportCompletionDismiss();
            if (!beginJob(
                    import_state_.job, JobType::Import,
                    LOC(lichtfeld::Strings::Runtime::TASK_INITIALIZING))) {
                return;
            }
            import_state_.show_completion.store(
                false, std::memory_order_release);
            {
                const std::lock_guard lock(import_state_.mutex);
                import_state_.path = e.path;
                import_state_.num_images = 0;
                import_state_.num_points = 0;
                import_state_.success = false;
                import_state_.dataset_type = getDatasetTypeName(e.path);
            }
            publishImportOverlayState();
        });

        state::DatasetLoadProgress::when([this](const auto& e) {
            jobs_.report(
                import_state_.job,
                e.progress / 100.0F, e.step);
            publishImportOverlayState();
        });

        state::DatasetLoadCompleted::when([this](const auto& e) {
            // Consume the flag exchange-style so the auto-crop fires at most
            // once per load — DatasetLoadCompleted is also emitted from the
            // scene_manager path, which bypasses the import_state_ updates
            // below.
            if (e.success && import_state_.apply_auto_crop.exchange(false))
                applyAutoCropToLoadedScene();

            if (import_state_.show_completion.load())
                return;
            const auto job =
                jobs_.update(import_state_.job);
            if (!job || !job->running()) {
                return;
            }
            {
                const std::lock_guard lock(import_state_.mutex);
                import_state_.success = e.success;
                import_state_.num_images = e.num_images;
                import_state_.num_points = e.num_points;
                import_state_.completion_time = std::chrono::steady_clock::now();
            }
            if (e.success) {
                jobs_.report(
                    import_state_.job, 1.0F,
                    LOC(lichtfeld::Strings::Runtime::TASK_COMPLETE));
                jobs_.completed(import_state_.job);
            } else {
                jobs_.failed(
                    import_state_.job,
                    e.error.value_or("Dataset load failed"));
            }
            import_state_.show_completion.store(true);
            if (e.success)
                scheduleImportCompletionDismiss();
            publishImportOverlayState();
            viewer_->schedulePendingTrainingAction();
        });

        cmd::SequencerExportVideo::when([this](const auto& evt) {
            const auto path = evt.path.empty() && evt.image_sequence_format.empty()
                                  ? SaveMp4FileDialog("camera_path")
                                  : lfs::core::utf8_to_path(evt.path);
            if (path.empty() && evt.image_sequence_format.empty())
                return;

            io::video::VideoExportOptions options;
            options.width = evt.width;
            options.height = evt.height;
            options.framerate = evt.framerate;
            options.framerate_denominator = evt.framerate_denominator;
            options.camera_width = evt.camera_width;
            options.camera_height = evt.camera_height;
            options.framing = static_cast<lfs::io::video::VideoFrameFit>(evt.framing);
            if (const auto* rendering = viewer_->getRenderingManager())
                options.spherical_video = rendering->getSettings().equirectangular;
            options.crf = evt.crf;
            options.codec = media::videoEncodeCodecFromId(evt.codec).value_or(static_cast<media::VideoEncodeCodec>(-1));
            if (!evt.image_sequence_format.empty()) {
                auto format = media::parseOutputOption<media::FrameFileFormat>(evt.image_sequence_format);
                // Invalid requests still use the shared job failure path.
                options.image_sequence.emplace();
                auto& sequence = *options.image_sequence;
                sequence.output.files.format = format ? *format : static_cast<media::FrameFileFormat>(-1);
                sequence.output.files.filename_pattern = evt.filename_pattern;
                sequence.output.files.first_source_frame_number = evt.first_frame_number;
                sequence.output.files.image_output.overwrite = evt.overwrite_images;
                sequence.output.files.exr.overwrite = evt.overwrite_images;
                sequence.output.files.tiff16.overwrite = evt.overwrite_images;
                sequence.output.files.jxl.overwrite = evt.overwrite_images;
                sequence.output.files.avif.overwrite = evt.overwrite_images;
                sequence.output.write_metadata_sidecars = evt.image_sequence_metadata_sidecars;
                const bool bytes = format && (*format == media::FrameFileFormat::PNG || *format == media::FrameFileFormat::JPEG);
                const bool alpha = evt.transparent_images;
                sequence.input_color = {bytes ? media::ColorTransfer::Srgb : media::ColorTransfer::Linear, media::ColorPrimaries::Bt709, alpha ? media::AlphaMode::Independent : media::AlphaMode::None};
                sequence.output.layout = {evt.width, evt.height,
                                          static_cast<size_t>(std::max(evt.width, 0)) * (bytes ? 3 : (alpha ? 4 : 3) * sizeof(float)),
                                          bytes ? media::FramePixelFormat::RGB8 : alpha ? media::FramePixelFormat::RGBAFloat32
                                                                                        : media::FramePixelFormat::RGBFloat32,
                                          sequence.input_color};
            }
            const auto reconstruction_fallback =
                io::video::videoReconstructionFallbackFromId(evt.reconstruction_fallback);
            options.reconstruction = {
                .backend_id = evt.reconstruction_backend_id,
                .preset_id = evt.reconstruction_preset_id,
                .fallback = reconstruction_fallback.value_or(
                    static_cast<io::video::VideoReconstructionFallback>(
                        std::numeric_limits<std::uint8_t>::max())),
            };
            if (evt.include_provenance) {
                if (const auto* const scene_manager = viewer_->getSceneManager()) {
                    options.provenance = make_gui_export_stamp(*scene_manager);
                } else {
                    auto stamp = core::make_provenance_stamp();
                    populate_project_identity(stamp);
                    options.provenance = std::move(stamp);
                }
            } else {
                options.provenance = core::make_minimal_provenance_stamp();
            }
            startVideoExport(path, options);
        });
    }

    bool AsyncTaskManager::importWorkersFinished() const {
        if (splat_load_state_.thread && !splat_load_state_.worker_complete.load(std::memory_order_acquire))
            return false;
        if (import_state_.thread) {
            const auto state = jobs_.peek(import_state_.job);
            if (state && (state->status == JobStatus::Initialized || state->status == JobStatus::Running))
                return false;
        }
        return true;
    }

    void AsyncTaskManager::pollImportCompletion() {
        if (jobs_.anyRunning(JobType::AssistedMask))
            (void)assisted_masking_->poll();
        pollCollision();
        pollAprilTagScanCompletion();
        if (import_cancel_pending_) {
            cancelImport(false);
            if (import_cancel_pending_)
                return;
        }
        checkAsyncSplatLoadCompletion();
        checkAsyncImportCompletion();
        settlePendingJobs();
        if (auto* loader = viewer_->getDataLoader())
            loader->processPendingImports();
    }

    bool AsyncTaskManager::hasPendingMainThreadCompletions() const {
        if (const auto job = modelCacheJob(); job && job->status == JobStatus::CompletionPending)
            return true;
        if (const auto job = jobs_.active(JobType::AssistedMask); job && job->status == JobStatus::CompletionPending)
            return true;
        if (const auto job = collisionJob(); job && job->status == JobStatus::CompletionPending)
            return true;
        if (import_cancel_pending_)
            return importWorkersFinished();
        return (aprilTagScanStatus() && aprilTagScanStatus()->status == JobStatus::CompletionPending) ||
               splat_load_state_.pending_render_request.has_value() ||
               (viewer_->getDataLoader() && viewer_->getDataLoader()->hasPendingImports()) ||
               import_state_.load_complete.load(std::memory_order_acquire) ||
               splat_load_state_.worker_complete.load(std::memory_order_acquire) ||
               [&] {
                   const std::lock_guard lock(splat_load_state_.mutex);
                   return !splat_load_state_.completions.empty();
               }() ||
               mesh2splat_state_.pending.load(std::memory_order_acquire) ||
               splat_simplify_state_.apply_pending.load(std::memory_order_acquire) ||
               splat_simplify_state_.completed.load(std::memory_order_acquire) ||
               camera_selection_state_.completion.load(std::memory_order_acquire) !=
                   CameraSelectionState::Completion::Idle ||
               (jobs_.peek(export_state_.job) &&
                jobs_.peek(export_state_.job)->status ==
                    JobStatus::CompletionPending) ||
               (jobs_.peek(video_export_state_.job) &&
                jobs_.peek(video_export_state_.job)->status ==
                    JobStatus::CompletionPending);
    }

    static lfs::io::SsogSaveOptions ssog_export_options(const std::filesystem::path& path,
                                                        const SceneExportOptions& options) {
        return {.output_path = path,
                .version = options.sog_version,
                .lod_levels = options.lod_levels,
                .lod_ratio = options.lod_ratio,
                .chunk_count_k = options.chunk_count_k,
                .chunk_extent = options.chunk_extent,
                .chunk_min_k = options.chunk_min_k,
                .kmeans_iterations = options.kmeans_iterations};
    }

    static bool is_managed_scene_export(const ExportFormat format) {
        switch (format) {
        case ExportFormat::SOG:
        case ExportFormat::SSOG:
        case ExportFormat::SPZ:
        case ExportFormat::HTML_VIEWER:
        case ExportFormat::USD:
        case ExportFormat::RAD:
        case ExportFormat::SCHEMATIC:
            return true;
        default:
            return false;
        }
    }

    static lfs::Status reject_scene_export(std::string message, const lfs::ErrorCode code = lfs::ErrorCode::Unavailable) {
        return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
            .code = code,
            .domain = lfs::ErrorDomain::App,
            .user_message = std::move(message),
            .detection = LFS_SOURCE_SITE_CURRENT(),
        }));
    }

    lfs::Status AsyncTaskManager::performMcpExport(const ExportFormat format, const std::filesystem::path& path,
                                                   const std::vector<std::string>& node_names, const int sh_degree,
                                                   const SceneExportOptions& options, ExportCompletion completion) {
        if (!completion)
            return reject_scene_export("Scene export requires a completion callback", lfs::ErrorCode::InvalidArgument);
        auto mcp_options = options;
        mcp_options.export_stored_sh = true;
        return performExport(format, path, node_names, sh_degree, mcp_options, std::move(completion));
    }

    lfs::Status AsyncTaskManager::performExport(ExportFormat format, const std::filesystem::path& path,
                                                const std::vector<std::string>& node_names, int sh_degree,
                                                const SceneExportOptions& options, ExportCompletion completion) {
        if (completion && !is_managed_scene_export(format))
            return reject_scene_export("Scene export format does not support a completion callback", lfs::ErrorCode::InvalidArgument);
        const auto fail = [&](std::string message, const lfs::ErrorCode code = lfs::ErrorCode::FailedPrecondition) {
            publishExportFailureState(format, path, message);
            return reject_scene_export(std::move(message), code);
        };
        // A caller can submit its next export as soon as the worker reports completion.
        if (settlePendingJob(export_state_.job))
            publishExportState();
        if (isExporting()) {
            if (lfs::vis::gui::isGalleryPublicationFormat(format))
                throw std::runtime_error("Wait for the current export to finish before uploading.");
            return reject_scene_export("Wait for the current export to finish");
        }

        if (lfs::vis::gui::isGalleryPublicationFormat(format)) {
            startGallerySceneExport(path, format, options.sog_version);
            return {};
        }

        if (viewer_) {
            if (viewer_->projectContainsEmbeddedSecrets()) {
                lfs::ErrorBus::instance().publish(
                    lfs::ErrorNotification{
                        .error = lfs::make_error(
                                     lfs::ErrorInit{
                                         .code =
                                             lfs::ErrorCode::
                                                 FailedPrecondition,
                                         .domain =
                                             lfs::ErrorDomain::App,
                                         .severity =
                                             lfs::Severity::Warning,
                                         .retryability =
                                             lfs::Retryability::
                                                 NotRetryable,
                                         .operation_id = {},
                                         .user_message =
                                             "This project contains unsaved editor buffers marked as potentially secret.",
                                         .detail =
                                             "Review the embedded EDTR content before sharing the project or derived exports.",
                                         .detection =
                                             LFS_SOURCE_SITE_CURRENT(),
                                         .fields = {},
                                         .native = std::nullopt,
                                     })
                                     .with_context(
                                         error_op::kExport,
                                         LFS_SOURCE_SITE_CURRENT()),
                        .surface =
                            lfs::ErrorSurface::Toast,
                        .actions = {},
                        .operation_id =
                            lfs::OperationId::
                                generate(),
                    });
            }
        }

        if (format == ExportFormat::COLMAP) {
            startColmapExport(path);
            return {};
        }

        auto* const scene_manager = viewer_->getSceneManager();
        if (!scene_manager) {
            return fail(LOC(lichtfeld::Strings::Runtime::SCENE_MANAGER_UNAVAILABLE));
        }
        if (node_names.empty()) {
            return fail(LOC(lichtfeld::Strings::Runtime::NO_MODEL_SELECTED));
        }

        if (format == ExportFormat::SSOG && !ssog_export_options(path, options).validate())
            return fail("Invalid SSOG export options", lfs::ErrorCode::InvalidArgument);

        const auto& scene = scene_manager->getScene();
        if (const auto reason = scene_manager->temporalSplatExportError(format, node_names, options.temporal); !reason.empty()) {
            return fail(reason);
        }
        const auto* const trainer_manager = scene_manager->getTrainerManager();
        const auto export_crop = trainer_manager ? trainer_manager->exportCropBox() : std::nullopt;
        std::vector<ExportSplatSource> splats;
        splats.reserve(node_names.size());
        for (const auto& name : node_names) {
            const auto* node = scene.getNode(name);
            if (node && node->isExternalPreview()) {
                return fail(LOC("external_training.export_unavailable"));
            }
            if (node && scene_manager->isTileStreamNode(node->uuid)) {
                // A streamed node holds only the tiles drawn for the current view. The export
                // dialog closes on its own, so report the reason to the user as well.
                const std::string error = LOC("runtime.tiles3d_export_streamed");
                lfs::core::events::state::ExportFailed{.error = error}.emit();
                return fail(error);
            }
            if (node && node->type == core::NodeType::SPLAT && node->model) {
                if (const auto& tree = node->model->lod_tree;
                    tree && tree->has_tree() && node->model->size() < tree->total_nodes()) {
                    return fail(LOCF(lichtfeld::Strings::Runtime::EXPORT_STREAMED_LOD, name));
                }
                const auto evaluated = options.apply_modifiers ? node->evaluated_model : nullptr;
                const bool training_model = node->uuid == scene.getTrainingModelNodeUuid();
                splats.push_back(ExportSplatSource{
                    .data = evaluated ? evaluated.get() : node->model.get(),
                    .owner = evaluated,
                    .transform = scene_coords::nodeDataWorldTransform(scene, node->id),
                    .crop = training_model ? export_crop : std::nullopt});
            }
        }
        if (splats.empty()) {
            return fail(LOC(lichtfeld::Strings::Runtime::NO_SPLAT_DATA));
        }

        auto borrow_plan = makeBorrowSingleIdentityExportPlan(*scene_manager, node_names, format);
        if (std::ranges::any_of(splats, [](const auto& source) { return source.owner != nullptr; })) {
            borrow_plan.storage_mode = core::Scene::MergeStorageMode::Clone;
            borrow_plan.model_mutex = nullptr;
        }
#if LFS_BUILD_TRAINER
        if (is_managed_scene_export(format) && trainer_manager && trainer_manager->getTrainer())
            borrow_plan.model_mutex = &trainer_manager->getTrainer()->getRenderMutex();
#endif

        auto provenance = options.include_provenance ? make_gui_export_stamp(*scene_manager)
                                                     : core::make_minimal_provenance_stamp();

        const auto background_color = resolve_html_export_background_color();

        return startAsyncExport(format,
                                path,
                                std::move(splats),
                                sh_degree,
                                borrow_plan.storage_mode == core::Scene::MergeStorageMode::BorrowSingleIdentity,
                                borrow_plan.model_mutex,
                                std::move(provenance), background_color, options, std::move(completion));
    }

    void AsyncTaskManager::startColmapExport(const std::filesystem::path& path) {
        if (isExporting())
            return;

        auto* const scene_manager = viewer_->getSceneManager();
        if (!scene_manager) {
            std::string error = LOC(lichtfeld::Strings::Runtime::SCENE_MANAGER_NOT_INITIALIZED);
            LOG_ERROR("COLMAP export failed: {}", error);
            publishExportFailureState(ExportFormat::COLMAP, path, std::move(error));
            return;
        }

        auto snapshot_result = makeColmapExportSnapshot(*scene_manager);
        if (!snapshot_result) {
            LOG_ERROR("COLMAP export failed: {}", snapshot_result.error());
            publishExportFailureState(ExportFormat::COLMAP, path, snapshot_result.error());
            lfs::core::events::state::ExportFailed{.error = snapshot_result.error()}.emit();
            return;
        }

        if (!beginJob(
                export_state_.job, JobType::Export,
                LOC(lichtfeld::Strings::Runtime::TASK_STARTING))) {
            return;
        }
        {
            const std::lock_guard lock(export_state_.mutex);
            export_state_.commit_uuid.clear();
            export_state_.format = ExportFormat::COLMAP;
            export_state_.path = path;
        }
        publishExportState();

        LOG_INFO("COLMAP export started: {}", lfs::core::path_to_utf8(path));

        const auto job = export_state_.job;
        export_state_.thread.emplace(
            [this, job, path, snapshot = std::move(*snapshot_result)](std::stop_token stop_token) mutable {
                jobs_.work(job);
                bool success = false;
                bool cancelled = false;
                std::string error_msg;

                auto update_stage = [this, job](float progress, const std::string& stage) {
                    jobs_.report(job, progress, stage);
                    publishExportState();
                    if (auto* window_manager = services().windowOrNull()) {
                        window_manager->wakeEventLoop();
                    }
                };

                try {
                    if (stop_token.stop_requested() || jobs_.cancelRequested(job)) {
                        cancelled = true;
                        error_msg = LOC(lichtfeld::Strings::Runtime::EXPORT_CANCELLED);
                    } else {
                        update_stage(0.1f, LOC(lichtfeld::Strings::Runtime::EXPORT_WRITING_COLMAP));
                        auto result = io::write_colmap_reconstruction(
                            snapshot.source_path,
                            path,
                            snapshot.snapshot.cameras,
                            snapshot.snapshot.point_cloud.get(),
                            snapshot.snapshot.point_cloud_transform,
                            io::ColmapWriteOptions{.from_scene = snapshot.from_scene});
                        if (result) {
                            success = true;
                            update_stage(1.0f, LOC(lichtfeld::Strings::Runtime::TASK_COMPLETE));
                        } else {
                            error_msg = snapshot.from_scene && result.error().code == io::ErrorCode::PATH_NOT_WRITABLE
                                            ? LOC("runtime.colmap_separate_export_folder")
                                            : result.error().message;
                        }
                    }
                } catch (const std::exception& e) {
                    error_msg = LOCF(lichtfeld::Strings::Runtime::TASK_FAILED_DETAIL, e.what());
                } catch (...) {
                    error_msg = LOC(lichtfeld::Strings::Runtime::COLMAP_UNKNOWN_EXCEPTION);
                }

                if (success && (stop_token.stop_requested() || jobs_.cancelRequested(job))) {
                    success = false;
                    cancelled = true;
                    error_msg = LOC(lichtfeld::Strings::Runtime::EXPORT_CANCELLED);
                }

                if (success) {
                    LOG_INFO("COLMAP export completed: {}", lfs::core::path_to_utf8(path));
                    lfs::core::events::state::ExportCompleted{
                        .path = path,
                        .format = ExportFormat::COLMAP}
                        .emit();
                } else if (cancelled) {
                    LOG_INFO("COLMAP export cancelled: {}", lfs::core::path_to_utf8(path));
                    jobs_.report(
                        job, std::nullopt, LOC(lichtfeld::Strings::Runtime::TASK_CANCELLED),
                        error_msg);
                    publishExportState();
                    lfs::core::events::state::ExportFailed{.error = error_msg, .cancelled = true}.emit();
                } else {
                    LOG_ERROR("COLMAP export failed: {}", error_msg);
                    jobs_.report(
                        job, std::nullopt, LOC(lichtfeld::Strings::Runtime::TASK_FAILED),
                        error_msg);
                    publishExportState();
                    lfs::core::events::state::ExportFailed{.error = error_msg}.emit();
                }

                lfs::core::Tensor::trim_memory_pool();
                jobs_.finishWork(
                    job, cancelled, error_msg);
                publishExportState();
                if (auto* window_manager = services().windowOrNull()) {
                    window_manager->wakeEventLoop();
                }
            });
    }

    void AsyncTaskManager::startGallerySceneExport(const std::filesystem::path& path,
                                                   const ExportFormat format,
                                                   const int sog_version) {
        auto* manager = viewer_ ? viewer_->getSceneManager() : nullptr;
        if (!manager) {
            publishExportFailureState(format, path, "No scene is available to upload.");
            return;
        }
        if (manager->isTemporalSplatExportBlocked(format, {})) {
            publishExportFailureState(format, path, LOC("scene.temporal_operation_unavailable"));
            return;
        }
        GalleryScenePublishRequest publication;
        publication.path = path;
        publication.format = format;
        publication.sog_version = (sog_version == 2 || sog_version == 3) ? sog_version : 3;
        publication.shaders_omitted = viewer_->getShaderService() && !viewer_->getShaderService()->assets().empty();
        try {
            if (lfs::core::native_fs::exists(path) || lfs::core::native_fs::is_symlink(path))
                throw std::runtime_error("The gallery preparation directory already exists.");
            auto snapshots = manager->getScene().snapshotVisibleSplats();
            const auto visible = manager->getScene().getVisibleSplatNodeSlots();
            if (snapshots.size() != visible.size())
                throw std::runtime_error("The scene changed while it was being prepared.");
            const auto document =
                viewer_->project_lifecycle_ ? viewer_->project_lifecycle_->boundDocument() : nullptr;
            auto current_license = viewer_->projectGetLicense();
            if (!current_license)
                throw std::runtime_error(std::string(current_license.error().user_message()));
            publication.published_license = *current_license;
            publication.nodes.reserve(snapshots.size());
            for (size_t i = 0; i < snapshots.size(); ++i) {
                publication.nodes.push_back(GalleryScenePublishNode{
                    .snapshot = std::move(snapshots[i]),
                    .name = visible[i].node->name,
                    .encoded = snapshotGalleryEncodedAsset(document.get(), *visible[i].node, format),
                });
            }
            if (auto* gui = viewer_->getGuiManager()) {
                publication.published_timeline = gui->sequencer().saveToJson();
                const auto mode = gui->sequencer().loopMode();
                publication.published_loop_mode = mode == LoopMode::LOOP ? "loop" : mode == LoopMode::PING_PONG ? "ping_pong"
                                                                                                                : "once";
                publication.published_playback_speed = gui->sequencer().playbackSpeed();
            }
            if (publication.nodes.empty())
                throw std::runtime_error("There are no visible splats to upload.");
            std::optional<float> fallback_ortho_scale;
            if (auto* rendering = viewer_->getRenderingManager()) {
                const auto settings = rendering->getSettings();
                const auto learned_skybox = rendering->learnedSkyboxSnapshot();
                publication.published_render = project::renderSettingsToProjectJson(settings);
                fallback_ortho_scale = settings.ortho_scale;
                if (settings.environment_mode == EnvironmentBackgroundMode::Skysphere) {
                    if (learned_skybox) {
                        publication.skybox_sh = learned_skybox;
                        publication.skybox_world_to_data =
                            manager->buildRenderState({.metadata_only = true}).skybox_world_to_data;
                        publication.skybox_exposure = settings.environment_exposure;
                        publication.skybox_rotation_degrees = settings.environment_rotation_degrees;
                    } else {
                        publication.published_render["environment_mode"] =
                            static_cast<int>(EnvironmentBackgroundMode::SolidColor);
                        publication.published_render["environment_mode_skysphere"] = false;
                    }
                } else if (environmentBackgroundEnabled(settings)) {
                    publication.environment_source = core::utf8_to_path(settings.environment_map_path);
                }
            }
            publication.published_camera = project::panelCameraProjectStateToJson(
                "primary", project::capturePanelCameraProjectState(viewer_->getViewport(), fallback_ortho_scale));
        } catch (const std::exception& e) {
            // LFS-CENSUS-OK(empty-catch): publish the preparation failure to the export UI.
            publishExportFailureState(format, path, e.what());
            return;
        }
        startGalleryPublicationExport(std::move(publication));
    }

    void AsyncTaskManager::startGalleryProjectExport(const GalleryProjectExportRequest& request) {
        GalleryScenePublishRequest publication;
        publication.path = request.destination;
        publication.format = request.payload_format;
        publication.sog_version = (request.sog_version == 2 || request.sog_version == 3) ? request.sog_version : 3;
        startGalleryPublicationExport(std::move(publication), request);
    }

    void AsyncTaskManager::startGalleryPublicationExport(GalleryScenePublishRequest publication,
                                                         std::optional<GalleryProjectExportRequest> source) {
        const auto path = publication.path;
        const auto format = publication.format;
        if (!beginJob(export_state_.job, JobType::Export, "Preparing scene for upload"))
            return;
        {
            const std::lock_guard lock(export_state_.mutex);
            export_state_.format = format;
            export_state_.path = path;
            export_state_.commit_uuid.clear();
        }
        publishExportState();
        const auto job = export_state_.job;
        try {
            export_state_.thread.emplace([this, job, path, source = std::move(source), publication = std::move(publication)](std::stop_token stop) mutable {
                jobs_.work(job);
                const auto canceled = [&] { return stop.stop_requested() || jobs_.cancelRequested(job); };
                bool owns_directory = false;
                bool cancelled = false;
                std::string error;
                auto report = [&](float progress, const std::string& stage) {
                    if (canceled())
                        return false;
                    jobs_.report(job, progress, stage);
                    publishExportState();
                    wakeMainThreadForAsyncWork();
                    return true;
                };
                std::string commit_uuid;
                try {
                    if (source) {
                        report(0.0f, "Reading saved project");
                        prepareGalleryProjectPublication(*source, publication, commit_uuid, canceled);
                    }
                    writeGalleryScenePublication(publication, report, canceled);
                    owns_directory = publication.created_directory;
                } catch (const std::exception& e) {
                    // LFS-CENSUS-OK(empty-catch): report the captured error through the job after cleanup.
                    owns_directory = publication.created_directory;
                    error = e.what();
                    LOG_ERROR("gallery failure stage=preparation exception_class={} message={}",
                              typeid(e).name(), e.what());
                    if (source && error == "There are no visible splats to upload.")
                        error = "gallery_project_no_splats: " + error;
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): report an unknown failure through the job after cleanup.
                    owns_directory = publication.created_directory;
                    error = "Scene preparation failed.";
                    LOG_ERROR("gallery failure stage=preparation exception_class=<unknown> message={}", error);
                }
                publication.nodes.clear();
                cancelled = canceled();
                if (source && !cancelled && error.empty()) {
                    try {
                        verifyGalleryProjectCommit(source->source_path, commit_uuid);
                        const std::lock_guard lock(export_state_.mutex);
                        export_state_.commit_uuid = commit_uuid;
                    } catch (const std::exception& e) {
                        // LFS-CENSUS-OK(empty-catch): refuse a changed saved source and remove its staging directory.
                        error = e.what();
                    }
                }
                if (cancelled || !error.empty()) {
                    if (owns_directory) {
                        std::error_code ignored;
                        lfs::core::native_fs::remove_all(path, ignored);
                    }
                    jobs_.report(job, std::nullopt, cancelled ? "Scene preparation canceled" : "Scene preparation failed", error);
                } else {
                    jobs_.report(job, 1.0F, "Scene ready for upload");
                    if (!source && publication.shaders_omitted && viewer_ && viewer_->getGuiManager())
                        viewer_->getGuiManager()->enqueueToast({.title = LOC("editor.shader"),
                                                                .message = LOC("shader.publication_omitted"),
                                                                .level = ErrorNoticeLevel::Warning});
                }
                jobs_.finishWork(job, cancelled, error);
                publishExportState();
                wakeMainThreadForAsyncWork();
            });
        } catch (const std::exception& e) {
            // LFS-CENSUS-OK(empty-catch): mark the job failed and publish its error to the export UI.
            jobs_.failed(job, e.what(), "Scene preparation failed");
            publishExportState();
        }
    }

    lfs::Status AsyncTaskManager::startAsyncExport(ExportFormat format,
                                                   const std::filesystem::path& path,
                                                   std::vector<ExportSplatSource> splats,
                                                   int sh_degree,
                                                   bool borrow_single_identity,
                                                   std::shared_mutex* model_mutex,
                                                   core::ProvenanceStamp provenance, std::optional<glm::vec3> background_color,
                                                   const SceneExportOptions& export_options, ExportCompletion completion) {
        if (core::scene_export_path_status(format, path) == core::SceneExportPathStatus::Conflict) {
            auto message = LOCF(lichtfeld::Strings::Runtime::EXPORT_EXTENSION_REQUIRED,
                                core::required_scene_export_extension(format));
            publishExportFailureState(format, path, message);
            return reject_scene_export(std::move(message), lfs::ErrorCode::InvalidArgument);
        }

        if (!beginJob(
                export_state_.job, JobType::Export,
                LOC(lichtfeld::Strings::Runtime::TASK_STARTING))) {
            // The slot belongs to an active export. Preserve its status and report
            // this rejected request to its caller.
            return reject_scene_export("Wait for the current export to finish");
        }
        {
            const std::lock_guard lock(export_state_.mutex);
            export_state_.format = format;
            export_state_.path = path;
            export_state_.commit_uuid.clear();
        }
        publishExportState();

        if (is_managed_scene_export(format)) {
            // MCP can mutate the scene during a GUI export too.
            try {
                std::optional<std::shared_lock<std::shared_mutex>> snapshot_lock;
                if (model_mutex)
                    snapshot_lock.emplace(*model_mutex);
                for (auto& source : splats) {
                    source.snapshot = std::make_unique<core::SplatData>(source.data->to(core::Device::CPU));
                    if (source.data->lod_tree)
                        source.snapshot->lod_tree = std::make_unique<core::SplatLodTree>(*source.data->lod_tree);
                    source.data = source.snapshot.get();
                }
            } catch (const std::exception& e) {
                LOG_WARN("Could not snapshot the scene for export: {}", e.what());
                jobs_.failed(export_state_.job, e.what());
                publishExportState();
                return reject_scene_export(e.what());
            }
            model_mutex = nullptr;
        }

        LOG_INFO("Export started: {} (format: {})", lfs::core::path_to_utf8(path), static_cast<int>(format));

        const auto job = export_state_.job;
        auto worker =
            [this,
             job,
             format,
             path,
             splats = std::move(splats),
             sh_degree,
             borrow_single_identity,
             model_mutex,
             provenance, background_color, export_options, completion = std::move(completion)](
                std::stop_token stop_token) mutable {
                bool cancellation_logged = false;
                jobs_.work(job);
                auto update_progress = [this, job, &stop_token, &cancellation_logged](float progress, const std::string& stage) -> bool {
                    if (stop_token.stop_requested() || jobs_.cancelRequested(job)) {
                        if (!cancellation_logged) {
                            LOG_INFO("Export cancelled");
                            cancellation_logged = true;
                        }
                        jobs_.report(
                            job, std::nullopt,
                            LOC(lichtfeld::Strings::Runtime::TASK_CANCELLED));
                        publishExportState();
                        if (auto* window_manager = services().windowOrNull()) {
                            window_manager->wakeEventLoop();
                        }
                        return false;
                    }
                    jobs_.report(job, progress, stage);
                    publishExportState();
                    if (auto* window_manager = services().windowOrNull()) {
                        window_manager->wakeEventLoop();
                    }
                    return true;
                };

                bool success = false;
                bool cancelled = false;
                std::string error_msg;
                std::unique_ptr<lfs::core::SplatData> splat_data;
                std::optional<std::shared_lock<std::shared_mutex>> model_lock;

                try {
                    if (!update_progress(0.0f, LOC(lichtfeld::Strings::Runtime::EXPORT_PREPARING_DATA))) {
                        cancelled = true;
                        error_msg = LOC(lichtfeld::Strings::Runtime::EXPORT_CANCELLED);
                    }

                    if (!cancelled && model_mutex) {
                        model_lock.emplace(*model_mutex);
                    }

                    if (!cancelled &&
                        !update_progress(0.0f, LOC(lichtfeld::Strings::Runtime::EXPORT_PREPARING_DATA))) {
                        cancelled = true;
                        error_msg = LOC(lichtfeld::Strings::Runtime::EXPORT_CANCELLED);
                    }

                    if (!cancelled) {
                        std::vector<std::pair<const lfs::core::SplatData*, glm::mat4>> merge_inputs;
                        merge_inputs.reserve(splats.size());
                        // Copies without the noise infill and cropped; the scene model stays whole so a stopped run can resume.
                        std::deque<lfs::core::SplatData> cropped;
                        for (const auto& source : splats) {
                            if (!source.data)
                                continue;
                            const lfs::core::SplatData* data = source.data;
                            const int target_degree = export_options.export_stored_sh && sh_degree >= 0
                                                          ? std::min(sh_degree, data->get_max_sh_degree())
                                                          : data->sh_degree_for_export(sh_degree);
                            // Scene merge and transform kernels expect device-resident swizzled SH.
                            // Keep the single-node writer fast path on the host.
                            if (source.snapshot && data->means_raw().device() == core::Device::CPU &&
                                (!borrow_single_identity || source.transform != glm::mat4(1.0f) ||
                                 data->has_deleted_mask() || source.crop ||
                                 !data->frozen_ranges().empty() ||
                                 target_degree < data->get_max_sh_degree())) {
                                auto& staged = cropped.emplace_back(data->to(core::Device::GPU));
                                if (data->lod_tree)
                                    staged.lod_tree = std::make_unique<core::SplatLodTree>(*data->lod_tree);
                                data = &staged;
                            }
                            if (auto without_noise = lfs::core::without_noise_infill(*data))
                                data = &cropped.emplace_back(std::move(*without_noise));
#if LFS_BUILD_TRAINER
                            if (source.crop) {
                                if (auto kept = lfs::training::crop_copy_to_training_cropbox(*data, *source.crop)) {
                                    if (kept->size() == 0)
                                        continue;
                                    data = &cropped.emplace_back(std::move(*kept));
                                }
                            }
#endif
                            merge_inputs.emplace_back(data, source.transform);
                        }

                        const auto storage_mode = borrow_single_identity
                                                      ? core::Scene::MergeStorageMode::BorrowSingleIdentity
                                                      : core::Scene::MergeStorageMode::Clone;
                        const int merge_degree = export_options.export_stored_sh ? -1 : sh_degree;
                        splat_data = core::Scene::mergeSplatsWithTransforms(merge_inputs, storage_mode, merge_degree);
                        if (splat_data && export_options.export_stored_sh && sh_degree >= 0)
                            splat_data->set_sh_degree(sh_degree);
                        if (!splat_data) {
                            error_msg = LOC(lichtfeld::Strings::Runtime::NO_SPLAT_DATA);
                        }
                        model_lock.reset();
                    }

                    if (!cancelled && splat_data &&
                        !update_progress(0.0f, LOC(lichtfeld::Strings::Runtime::EXPORT_DATA_PREPARED))) {
                        cancelled = true;
                        error_msg = LOC(lichtfeld::Strings::Runtime::EXPORT_CANCELLED);
                    }

                    if (!cancelled && splat_data && format != ExportFormat::ASOG) {
                        const auto precision = lfs::io::prepare_temporal_export(*splat_data, format, export_options.temporal, [&] {
                            return stop_token.stop_requested();
                        });
                        if (!precision) {
                            error_msg = precision.error().message;
                            cancelled = precision.error().code == lfs::io::ErrorCode::CANCELLED;
                            splat_data.reset();
                        } else {
                            if (precision->motion_rows)
                                splat_data->temporal_rows = precision->motion_rows;
                            if (precision->omit_timeline)
                                splat_data->playback_timeline.reset();
                            if (precision->motion_error)
                                LOG_INFO("Maximum sampled position error during temporal export: {}", *precision->motion_error);
                            if (precision->opacity_error)
                                LOG_INFO("Per-splat alpha approximation bound during temporal export: {}", *precision->opacity_error);
                        }
                    }

                    if (!cancelled && splat_data) {
                        switch (format) {
                        case ExportFormat::ASOG:
                        case ExportFormat::TRIGSBIN: {
                            const auto result = format == ExportFormat::ASOG
                                                    ? lfs::io::save_asog(*splat_data, path, export_options.temporal.fps, update_progress, export_options.temporal,
                                                                         [&] { return stop_token.stop_requested(); })
                                                    : lfs::io::save_trigsbin(*splat_data, path, export_options.temporal.fps, update_progress);
                            success = result.has_value();
                            if (!result) {
                                error_msg = result.error().message;
                                cancelled = result.error().code == lfs::io::ErrorCode::CANCELLED;
                            }
                            break;
                        }
                        case ExportFormat::PLY: {
                            const lfs::io::PlySaveOptions options{
                                .output_path = path,
                                .binary = true,
                                .async = false,
                                .progress_callback = update_progress,
                                .extra_attributes = {},
                                .provenance = provenance};
                            if (auto result = lfs::io::save_ply(*splat_data, options); result) {
                                success = true;
                            } else {
                                error_msg = result.error().message;
                                cancelled = result.error().code == lfs::io::ErrorCode::CANCELLED;
                                if (result.error().code == lfs::io::ErrorCode::INSUFFICIENT_DISK_SPACE) {
                                    lfs::core::events::state::DiskSpaceSaveFailed{
                                        .iteration = 0,
                                        .path = path,
                                        .error = result.error().message,
                                        .required_bytes = result.error().required_bytes,
                                        .available_bytes = result.error().available_bytes,
                                        .is_disk_space_error = true}
                                        .emit();
                                }
                            }
                            break;
                        }
                        case ExportFormat::SOG: {
                            const lfs::io::SogSaveOptions options{
                                .output_path = path,
                                .version = export_options.sog_version,
                                .kmeans_iterations = export_options.kmeans_iterations,
                                .progress_callback = update_progress,
                                .provenance = provenance};
                            if (auto result = lfs::io::save_sog(*splat_data, options); result) {
                                success = true;
                            } else {
                                error_msg = result.error().message;
                                cancelled = result.error().code == lfs::io::ErrorCode::CANCELLED;
                            }
                            break;
                        }
                        case ExportFormat::SSOG: {
                            auto options = ssog_export_options(path, export_options);
                            options.progress_callback = update_progress;
                            options.provenance = provenance;
                            if (auto result = lfs::io::save_ssog(*splat_data, options); result) {
                                success = true;
                            } else {
                                error_msg = result.error().message;
                                cancelled = result.error().code == lfs::io::ErrorCode::CANCELLED;
                            }
                            break;
                        }
                        case ExportFormat::GLB:
                        case ExportFormat::SPZ: {
                            const lfs::io::SpzSaveOptions options{
                                .output_path = path,
                                .version = export_options.spz_version,
                                .progress_callback = update_progress,
                                .provenance = provenance,
                                .glb = format == ExportFormat::GLB};
                            if (auto result = lfs::io::save_spz(*splat_data, options); result) {
                                success = true;
                            } else {
                                error_msg = result.error().message;
                                cancelled = result.error().code == lfs::io::ErrorCode::CANCELLED;
                            }
                            break;
                        }
                        case ExportFormat::HTML_VIEWER: {
                            const lfs::io::HtmlExportOptions options{
                                .output_path = path,
                                .kmeans_iterations = 10,
                                .progress_callback = update_progress,
                                .provenance = provenance,
                                .background_color = background_color};
                            if (auto result = lfs::io::export_html(*splat_data, options); result) {
                                success = true;
                            } else {
                                error_msg = completion ? result.error().format() : result.error().message;
                                cancelled = result.error().code == lfs::io::ErrorCode::CANCELLED;
                            }
                            break;
                        }
                        case ExportFormat::USD: {
                            const lfs::io::UsdSaveOptions options{
                                .output_path = path,
                                .progress_callback = update_progress,
                                .provenance = provenance};
                            if (auto result = lfs::io::save_usd(*splat_data, options); result) {
                                success = true;
                            } else {
                                error_msg = result.error().message;
                                cancelled = result.error().code == lfs::io::ErrorCode::CANCELLED;
                            }
                            break;
                        }
                        case ExportFormat::NUREC_USDZ: {
                            const lfs::io::NurecUsdzSaveOptions options{
                                .output_path = path,
                                .progress_callback = update_progress,
                                .provenance = provenance};
                            if (auto result = lfs::io::save_nurec_usdz(*splat_data, options); result) {
                                success = true;
                            } else {
                                error_msg = result.error().message;
                                cancelled = result.error().code == lfs::io::ErrorCode::CANCELLED;
                            }
                            break;
                        }
                        case ExportFormat::SCHEMATIC: {
                            const core::CollisionSettings settings{.opacity = .25f, .auto_resolution = true};
                            const core::SurfaceOptions options{.reject_white = true};
                            try {
                                const auto volume = core::voxelizeColors(*splat_data, settings, glm::mat4(1), stop_token,
                                                                         io::scale_export_progress(update_progress, 0, .65f), options);
                                io::writeSchematic(volume, path, settings, stop_token, io::scale_export_progress(update_progress, .65f, 1), options);
                                success = true;
                            } catch (const core::OperationCancelled&) {
                                cancelled = true;
                                error_msg = LOC(lichtfeld::Strings::Runtime::EXPORT_CANCELLED);
                            }
                            break;
                        }
                        case ExportFormat::RAD: {
                            const lfs::io::RadSaveOptions options{
                                .output_path = path,
                                .compression_level = 6,
                                .flip_y = export_options.rad_flip_y,
                                .chunk_size = export_options.rad_streamable
                                                  ? lfs::io::kRadStreamableChunkSplats
                                                  : lfs::io::kRadNativeChunkSplats,
                                .progress_callback = update_progress,
                                .provenance = provenance};
                            if (auto result = lfs::io::save_rad(*splat_data, options); result) {
                                success = true;
                            } else {
                                error_msg = result.error().message;
                                cancelled = result.error().code == lfs::io::ErrorCode::CANCELLED;
                            }
                            break;
                        }
                        case ExportFormat::COLMAP:
                            error_msg = LOC(lichtfeld::Strings::Runtime::COLMAP_WRITE_BACK_PATH);
                            break;
                        case ExportFormat::GALLERY_SCENE:
                        case ExportFormat::GALLERY_SOG:
                        case ExportFormat::GALLERY_SSOG:
                        case ExportFormat::GALLERY_SPZ:
                            error_msg = "Gallery preparation requires an owned scene snapshot.";
                            break;
                        case ExportFormat::COUNT:
                            error_msg = "Unsupported export format.";
                            break;
                        }
                    }

                } catch (const std::exception& e) {
                    error_msg = LOCF(lichtfeld::Strings::Runtime::TASK_FAILED_DETAIL, e.what());
                    LOG_ERROR("{}", error_msg);
                } catch (...) {
                    error_msg = LOC(lichtfeld::Strings::Runtime::EXPORT_UNKNOWN_EXCEPTION);
                    LOG_ERROR("{}", error_msg);
                }

                // A successful managed writer has already installed its output.
                const bool published = success && is_managed_scene_export(format);
                if (success && !published && (stop_token.stop_requested() || jobs_.cancelRequested(job))) {
                    success = false;
                    cancelled = true;
                    error_msg = LOC(lichtfeld::Strings::Runtime::EXPORT_CANCELLED);
                }

                if (success) {
                    LOG_INFO("Export completed: {}", lfs::core::path_to_utf8(path));
                    jobs_.report(
                        job, 1.0F, LOC(lichtfeld::Strings::Runtime::TASK_COMPLETE));
                    publishExportState();
                    lfs::core::events::state::ExportCompleted{
                        .path = path,
                        .format = format}
                        .emit();
                } else if (cancelled) {
                    LOG_INFO("Export cancelled: {}", lfs::core::path_to_utf8(path));
                    jobs_.report(
                        job, std::nullopt, LOC(lichtfeld::Strings::Runtime::TASK_CANCELLED),
                        error_msg);
                    publishExportState();
                    lfs::core::events::state::ExportFailed{
                        .error = error_msg,
                        .cancelled = true}
                        .emit();
                } else {
                    LOG_ERROR("Export failed: {}", error_msg);
                    jobs_.report(
                        job, std::nullopt, LOC(lichtfeld::Strings::Runtime::TASK_FAILED),
                        error_msg);
                    publishExportState();
                    lfs::core::events::state::ExportFailed{
                        .error = error_msg}
                        .emit();
                }

                splat_data.reset();
                lfs::core::Tensor::trim_memory_pool();
                jobs_.finishWork(
                    job, cancelled, error_msg, std::nullopt, std::nullopt, published);
                publishExportState();
                wakeMainThreadForAsyncWork();
                if (completion) {
                    if (cancelled && error_msg.empty())
                        error_msg = LOC(lichtfeld::Strings::Runtime::EXPORT_CANCELLED);
                    try {
                        completion(std::move(error_msg));
                    } catch (const std::exception& e) {
                        LOG_ERROR("Export completion failed: {}", e.what());
                    } catch (...) {
                        LOG_ERROR("Export completion failed with an unknown exception");
                    }
                }
            };
        try {
            export_state_.thread.emplace(std::move(worker));
        } catch (const std::exception& e) {
            LOG_ERROR("Could not start export worker: {}", e.what());
            jobs_.failed(job, LOCF(lichtfeld::Strings::Runtime::TASK_FAILED_DETAIL, e.what()));
            publishExportState();
            return reject_scene_export(e.what());
        }
        return {};
    }

    void AsyncTaskManager::shutdownExport() {
        if (export_state_.thread && export_state_.thread->joinable()) {
            export_state_.thread->request_stop();
            export_state_.thread.reset();
        }
    }

    void AsyncTaskManager::cancelExport() {
        if (!isExporting())
            return;
        LOG_INFO("Cancelling export");
        jobs_.requestCancel(
            export_state_.job, LOC(lichtfeld::Strings::Runtime::TASK_CANCELLING));
        publishExportState();
        if (drag_export_cancel_)
            drag_export_cancel_();
        if (export_state_.thread && export_state_.thread->joinable()) {
            export_state_.thread->request_stop();
        }
    }

    bool AsyncTaskManager::beginDragExport(ExportFormat format, std::function<void()> cancel) {
        if (isExporting() || !beginJob(export_state_.job, JobType::Export, LOC("export.exporting")))
            return false;
        {
            const std::lock_guard lock(export_state_.mutex);
            export_state_.format = format;
            export_state_.path.clear();
            export_state_.commit_uuid.clear();
        }
        drag_export_cancel_ = std::move(cancel);
        publishExportState();
        return true;
    }

    std::function<void()> AsyncTaskManager::dragExportWorkerStart() const {
        return [registry = &jobs_, job = export_state_.job, started = std::make_shared<std::atomic<bool>>(false)] {
            if (!started->exchange(true))
                registry->work(job);
        };
    }

    void AsyncTaskManager::reportDragExport(float progress, std::string stage) {
        if (!drag_export_cancel_)
            return;
        jobs_.report(export_state_.job, progress, std::move(stage));
        publishExportState();
    }

    void AsyncTaskManager::finishDragExport(bool cancelled, std::string error) {
        if (!drag_export_cancel_)
            return;
        drag_export_cancel_ = {};
        if (cancelled)
            jobs_.canceled(export_state_.job);
        else if (!error.empty())
            jobs_.failed(export_state_.job, std::move(error));
        else
            jobs_.completed(export_state_.job);
        publishExportState();
    }

    void AsyncTaskManager::publishExportFailureState(const ExportFormat format,
                                                     const std::filesystem::path& path,
                                                     std::string error) {
        if (!beginJob(
                export_state_.job, JobType::Export,
                LOC(lichtfeld::Strings::Runtime::TASK_STARTING))) {
            return;
        }
        {
            const std::lock_guard lock(export_state_.mutex);
            export_state_.format = format;
            export_state_.path = path;
            export_state_.commit_uuid.clear();
        }
        jobs_.failed(
            export_state_.job, std::move(error));
        publishExportState();
    }

    void AsyncTaskManager::publishExportState() {
        lfs::vis::AppStore::ExportProgressState state;
        const auto job =
            jobs_.peek(export_state_.job);
        state.active = job && job->running();
        state.progress =
            job ? job->progress : 0.0F;
        state.stage =
            job ? job->stage : std::string{};
        state.error =
            job ? job->error : std::string{};
        state.outcome = jobOutcome(export_state_.job);
        bool warn_for_extension = false;
        std::string_view format_name;
        {
            const std::lock_guard lock(export_state_.mutex);
            state.format = exportProgressFormatName(export_state_.format);
            state.path = lfs::core::path_to_utf8(export_state_.path);
            if (state.outcome == "completed" && state.error.empty() && !export_state_.path.empty()) {
                warn_for_extension = core::scene_export_path_status(export_state_.format, export_state_.path) == core::SceneExportPathStatus::Warn;
                format_name = core::scene_export_format_name(export_state_.format);
            }
        }
        if (state.outcome == "completed" && state.error.empty() && warn_for_extension) {
            state.warning = LOCF(lichtfeld::Strings::Runtime::EXPORT_EXTENSION_WARNING,
                                 format_name);
        }
        lfs::vis::app_store().export_progress_state.set(std::move(state));
    }

    void AsyncTaskManager::publishImportOverlayState() {
        lfs::vis::AppStore::ImportOverlayState state;
        const auto job =
            jobs_.peek(import_state_.job);
        state.active = job && job->running();
        state.cancellable = canCancelImport();
        state.show_completion = import_state_.show_completion.load();
        state.progress =
            job ? job->progress : 0.0F;
        state.stage =
            job ? job->stage : std::string{};
        state.error =
            job ? job->error : std::string{};
        {
            const std::lock_guard lock(import_state_.mutex);
            state.dataset_type = import_state_.dataset_type;
            state.path = lfs::core::path_to_utf8(import_state_.path.filename());
            state.success = import_state_.success;
            state.num_images = static_cast<std::uint64_t>(import_state_.num_images);
            state.num_points = static_cast<std::uint64_t>(import_state_.num_points);
            if (state.show_completion &&
                import_state_.completion_time != std::chrono::steady_clock::time_point{}) {
                const auto elapsed = std::chrono::steady_clock::now() - import_state_.completion_time;
                state.seconds_since_completion = std::chrono::duration<float>(elapsed).count();
            }
        }
        lfs::vis::app_store().import_overlay_state.set(std::move(state));
        // Store notifications wake the event loop, but do not necessarily mark
        // the cached viewport frame dirty.  This is especially important for
        // the delayed completion dismissal, which runs after the import loop
        // has gone idle.
        lfs::python::request_redraw();
    }

    void AsyncTaskManager::setImportNumImages(const size_t num_images) {
        {
            const std::lock_guard lock(import_state_.mutex);
            import_state_.num_images = num_images;
        }
        publishImportOverlayState();
    }

    void AsyncTaskManager::publishVideoExportOverlayState() {
        lfs::vis::AppStore::VideoExportOverlayState state;
        const auto job =
            jobs_.peek(video_export_state_.job);
        state.active = job && job->running();
        state.progress =
            job ? job->progress : 0.0F;
        state.current_frame = video_export_state_.current_frame.load();
        state.total_frames = video_export_state_.total_frames.load();
        state.stage =
            job ? job->stage : std::string{};
        lfs::vis::app_store().video_export_overlay_state.set(std::move(state));
    }

    void AsyncTaskManager::publishMesh2SplatState() {
        lfs::vis::AppStore::TaskProgressState state;
        const auto job =
            jobs_.peek(mesh2splat_state_.job);
        state.active = job && job->running();
        state.progress =
            job ? job->progress : 0.0F;
        state.stage =
            job ? job->stage : std::string{};
        state.error =
            job ? job->error : std::string{};
        {
            const std::lock_guard lock(mesh2splat_state_.mutex);
            state.source_name = mesh2splat_state_.source_name;
        }
        lfs::vis::app_store().mesh2splat_state.set(std::move(state));
    }

    void AsyncTaskManager::publishSplatSimplifyState() {
        lfs::vis::AppStore::TaskProgressState state;
        const auto job =
            jobs_.peek(splat_simplify_state_.job);
        state.active = job && job->running();
        state.progress =
            job ? job->progress : 0.0F;
        state.stage =
            job ? job->stage : std::string{};
        state.error =
            job ? job->error : std::string{};
        {
            const std::lock_guard lock(splat_simplify_state_.mutex);
            state.source_name = splat_simplify_state_.source_name;
            state.output_name = splat_simplify_state_.output_name;
        }
        lfs::vis::app_store().splat_simplify_state.set(std::move(state));
    }

    void AsyncTaskManager::publishCameraSelectionState() {
        lfs::vis::AppStore::TaskProgressState state;
        const auto job = jobs_.peek(camera_selection_state_.job);
        state.handle = job ? job->handle.id : 0;
        state.active = job && job->running();
        state.progress = job ? job->progress : 0.0F;
        state.stage = job && (state.active || job->status == JobStatus::Completed) ? job->stage : std::string{};
        state.error = job ? job->error : std::string{};
        lfs::vis::app_store().camera_selection_state.set(std::move(state));
    }

    void AsyncTaskManager::cancelImportCompletionDismiss() {
        import_state_.completion_generation.fetch_add(1, std::memory_order_acq_rel);
        if (import_state_.completion_dismiss_thread) {
            import_state_.completion_dismiss_thread->request_stop();
            if (import_state_.completion_dismiss_thread->joinable())
                import_state_.completion_dismiss_thread->join();
            import_state_.completion_dismiss_thread.reset();
        }
    }

    void AsyncTaskManager::scheduleImportCompletionDismiss() {
        cancelImportCompletionDismiss();

        const auto generation =
            import_state_.completion_generation.fetch_add(1, std::memory_order_acq_rel) + 1;
        import_state_.completion_dismiss_thread.emplace(
            [this, generation](std::stop_token stop_token) {
                std::mutex mutex;
                std::condition_variable_any cv;
                std::unique_lock lock(mutex);
                cv.wait_for(lock, stop_token, std::chrono::milliseconds(3000), [] { return false; });
                if (stop_token.stop_requested())
                    return;
                if (import_state_.completion_generation.load(std::memory_order_acquire) != generation)
                    return;
                if (isImporting() || !import_state_.show_completion.load())
                    return;

                bool success = false;
                {
                    const std::lock_guard state_lock(import_state_.mutex);
                    success = import_state_.success;
                }
                if (!success)
                    return;

                import_state_.show_completion.store(false);
                publishImportOverlayState();
            });
    }

    void AsyncTaskManager::dismissImport() {
        cancelImportCompletionDismiss();
        import_state_.show_completion.store(false);
        publishImportOverlayState();
    }

    bool AsyncTaskManager::canCancelGalleryImport() const {
        const auto active = jobs_.active(JobType::Import);
        return splat_load_state_.gallery.has_value() && active &&
               active->handle == splat_load_state_.job;
    }

    bool AsyncTaskManager::requestGalleryImportCancel() {
        if (!canCancelGalleryImport())
            return false;
        return requestImportCancel();
    }

    bool AsyncTaskManager::canCancelImport() const {
        const auto active = jobs_.active(JobType::Import);
        return (splat_load_state_.gallery.has_value() || splat_load_state_.reframe_photo) &&
               active && active->handle == splat_load_state_.job;
    }

    bool AsyncTaskManager::requestImportCancel() {
        if (!canCancelImport())
            return false;
        jobs_.requestCancel(splat_load_state_.job, LOC(lichtfeld::Strings::Runtime::TASK_CANCELLING));
        if (splat_load_state_.thread)
            splat_load_state_.thread->request_stop();
        wakeMainThreadForAsyncWork();
        return true;
    }

    bool AsyncTaskManager::canCancelDatasetImport() const {
        const auto active = jobs_.active(JobType::Import);
        return import_state_.replace_on_commit && import_state_.thread && active &&
               active->handle == import_state_.job;
    }

    bool AsyncTaskManager::requestDatasetImportCancel() {
        if (!canCancelDatasetImport())
            return false;
        jobs_.requestCancel(import_state_.job, LOC(lichtfeld::Strings::Runtime::TASK_CANCELLING));
        import_state_.thread->request_stop();
        wakeMainThreadForAsyncWork();
        return true;
    }

    bool AsyncTaskManager::queueSynchronizedColmapImport(
        const std::filesystem::path& path, lfs::core::param::TrainingParameters params) {
        params.dataset.data_path = path;
        params.temporal_training = true;
        return startAsyncImport(path, params, true);
    }

    void AsyncTaskManager::cancelImport(const bool wait_for_worker) {
        if (auto* gui = viewer_->getGuiManager())
            gui->endImportRenderCheck();
        if (auto* rendering = viewer_->getRenderingManager())
            rendering->cancelImportRenderCheck();
        if (!wait_for_worker && !importWorkersFinished()) {
            import_cancel_pending_ = true;
            if (const auto active = jobs_.active(JobType::Import);
                active && (active->handle == splat_load_state_.job || active->handle == import_state_.job))
                jobs_.requestCancel(active->handle, LOC(lichtfeld::Strings::Runtime::TASK_CANCELLING));
            if (splat_load_state_.thread)
                splat_load_state_.thread->request_stop();
            if (import_state_.thread)
                import_state_.thread->request_stop();
            if (splat_load_state_.scene_generation == gallery_scene_epoch_)
                ++gallery_scene_epoch_;
            if (auto* manager = viewer_->getSceneManager())
                manager->getScene().setImportValidation(false);
            publishImportOverlayState();
            return; // Join only after completion; project switches never wait on IO.
        }
        import_cancel_pending_ = false;
        if (auto* manager = viewer_->getSceneManager())
            manager->getScene().setImportValidation(false);
        const auto splat_job = splat_load_state_.job;
        const auto import_job = import_state_.job;
        const bool cancel_gallery = canCancelGalleryImport() && splat_load_state_.gallery_group_uuid.has_value();
        const bool had_activity = isImporting() ||
                                  import_state_.show_completion.load() ||
                                  import_state_.thread.has_value() ||
                                  splat_load_state_.thread.has_value();
        if (!had_activity) {
            splat_load_state_.gallery.reset();
            splat_load_state_.gallery_group_uuid.reset();
            return;
        }

        LOG_INFO("Cancelling import");
        cancelImportCompletionDismiss();
        if (const auto active = jobs_.active(JobType::Import);
            active && (active->handle == splat_job || active->handle == import_job)) {
            jobs_.requestCancel(active->handle, LOC(lichtfeld::Strings::Runtime::TASK_CANCELLING));
        }
        if (import_state_.thread) {
            import_state_.thread->request_stop();
            if (import_state_.thread->joinable()) {
                import_state_.thread->join();
            }
            import_state_.thread.reset();
        }
        if (splat_load_state_.thread) {
            splat_load_state_.thread->request_stop();
            if (splat_load_state_.thread->joinable())
                splat_load_state_.thread->join();
            splat_load_state_.thread.reset();
        }
        if (cancel_gallery && gallery_scene_epoch_ == splat_load_state_.scene_generation) {
            if (auto* manager = viewer_->getSceneManager()) {
                if (const auto* node = manager->getScene().getNodeByUuid(*splat_load_state_.gallery_group_uuid))
                    manager->getScene().removeNodeById(node->id);
            }
            splat_load_state_.gallery_group_uuid.reset();
        }

        splat_load_state_.gallery.reset();
        splat_load_state_.gallery_group_uuid.reset();
        const auto cancel_if_running = [this](const JobHandle handle) {
            if (const auto state = jobs_.update(handle); state && state->running())
                jobs_.canceled(handle);
        };
        cancel_if_running(import_job);
        if (splat_job && splat_job != import_job)
            cancel_if_running(splat_job);
        if (splat_job)
            jobs_.free(splat_job);
        if (import_job && import_job != splat_job)
            jobs_.free(import_job);
        import_state_.load_complete.store(false);
        import_state_.show_completion.store(false);
        splat_load_state_.worker_complete.store(false, std::memory_order_release);
        splat_load_state_.pending_render_request.reset();
        splat_load_state_.pending_environment.reset();
        if (auto* rendering = viewer_->getRenderingManager())
            rendering->cancelImportRenderCheck();
        {
            const std::lock_guard lock(import_state_.mutex);
            import_state_.path.clear();
            import_state_.dataset_type.clear();
            import_state_.num_images = 0;
            import_state_.num_points = 0;
            import_state_.success = false;
            import_state_.is_mesh = false;
            import_state_.load_result.reset();
            import_state_.params = {};
        }
        {
            const std::lock_guard lock(splat_load_state_.mutex);
            splat_load_state_.completions.clear();
            splat_load_state_.requests.clear();
        }
        splat_load_state_.replace_first = false;
        splat_load_state_.job = {};
        import_state_.job = {};
        PanelRegistry::instance().invalidate_poll_cache();
        publishImportOverlayState();
    }

    bool AsyncTaskManager::startAsyncImport(const std::filesystem::path& path,
                                            const lfs::core::param::TrainingParameters& params,
                                            const bool replace_on_commit, const bool preserve_view,
                                            const lfs::core::param::ExplicitTrainingOverrides& command_line) {
        if (isImporting()) {
            LOG_WARN("Import already in progress");
            return false;
        }

        cancelImportCompletionDismiss();
        if (!beginJob(
                import_state_.job, JobType::Import,
                LOC(lichtfeld::Strings::Runtime::TASK_INITIALIZING))) {
            return false;
        }
        import_state_.load_complete.store(false);
        import_state_.show_completion.store(false);
        PanelRegistry::instance().invalidate_poll_cache();
        {
            const std::lock_guard lock(import_state_.mutex);
            import_state_.path = path;
            import_state_.num_images = 0;
            import_state_.num_points = 0;
            import_state_.success = false;
            import_state_.is_mesh = false;
            import_state_.replace_on_commit = replace_on_commit;
            if (replace_on_commit)
                import_state_.apply_auto_crop.store(false);
            import_state_.load_result.reset();
            import_state_.params = params;
            import_state_.preserve_view = preserve_view;
            import_state_.dataset_type = replace_on_commit ? "COLMAP" : getDatasetTypeName(path);
        }
        publishImportOverlayState();

        LOG_INFO("Async import: {}", lfs::core::path_to_utf8(path));

        const auto job = import_state_.job;
        import_state_.thread.emplace(
            [this, job, path, replace_on_commit, command_line](const std::stop_token stop_token) noexcept {
                jobs_.work(job);
                const auto record_failure = [this, job](const char* detail) noexcept {
                    try {
                        const std::lock_guard lock(import_state_.mutex);
                        import_state_.success = false;
                        import_state_.load_result.reset();
                    } catch (...) {
                    }

                    try {
                        const std::string message = detail && *detail
                                                        ? LOCF(lichtfeld::Strings::Runtime::IMPORT_FAILED_DETAIL, detail)
                                                        : LOC(lichtfeld::Strings::Runtime::IMPORT_UNKNOWN_EXCEPTION);
                        jobs_.report(
                            job, std::nullopt,
                            LOC(lichtfeld::Strings::Runtime::TASK_FAILED),
                            message);
                        LOG_ERROR("{}", message);
                    } catch (...) {
                        // The worker boundary must remain no-throw even when
                        // reporting an allocation failure. success was reset
                        // before launch, so completion still follows the
                        // failure path if diagnostic allocation also fails.
                    }
                };

                const ScopeExit publish_terminal([this, job, &stop_token, replace_on_commit]() noexcept {
                    if (!stop_token.stop_requested()) {
                        jobs_.report(
                            job, 1.0F, std::nullopt);
                        if (!replace_on_commit)
                            import_state_.load_complete.store(true, std::memory_order_release);
                    }
                    jobs_.finishWork(
                        job, stop_token.stop_requested());
                    if (replace_on_commit)
                        import_state_.load_complete.store(true, std::memory_order_release);

                    try {
                        publishImportOverlayState();
                    } catch (...) {
                        // Publishing is best-effort during teardown/error
                        // handling; the atomic terminal state remains visible.
                    }
                    try {
                        wakeMainThreadForAsyncWork();
                    } catch (...) {
                    }
                });

                try {
                    lfs::core::param::TrainingParameters local_params;
                    {
                        const std::lock_guard lock(import_state_.mutex);
                        local_params = import_state_.params;
                    }
#if LFS_BUILD_TRAINER
                    if (auto masks = lfs::training::discoverCameraMasks(local_params, command_line, stop_token);
                        !masks.empty()) {
                        local_params.dataset.camera_masks = masks;
                        const std::lock_guard lock(import_state_.mutex);
                        import_state_.params.dataset.camera_masks = std::move(masks);
                    }
#else
                    if (local_params.temporal_training)
                        throw std::runtime_error("Synchronized captures need a build with training");
#endif

                    int effective_min_track_length = local_params.dataset.min_track_length;
                    if (effective_min_track_length > 0 &&
                        local_params.init_path.has_value() &&
                        !local_params.init_path->empty()) {
                        LOG_WARN("{}", LOCF(lichtfeld::Strings::Runtime::COLMAP_MIN_TRACK_LENGTH,
                                            *local_params.init_path));
                        effective_min_track_length = 0;
                    }
                    const lfs::io::LoadOptions load_options{
                        .resize_factor = local_params.dataset.resize_factor,
                        .max_width = local_params.dataset.max_width,
                        .images_folder = local_params.dataset.images,
                        .min_track_length = effective_min_track_length,
                        .validate_only = false,
                        .centralize = lfs::training::parse_centralize(local_params.dataset.centralize_dataset),
                        .progress = [this, job, &stop_token,
                                     last_publish = std::chrono::steady_clock::time_point{},
                                     last_msg = std::string{}](const float pct, const std::string& msg) mutable {
                        if (stop_token.stop_requested())
                            return;
                        jobs_.report(
                            job, pct / 100.0F, msg);
                        const auto now = std::chrono::steady_clock::now();
                        constexpr auto kMinProgressPublishInterval = std::chrono::milliseconds(33);
                        if (msg != last_msg || pct <= 0.0F || pct >= 100.0F ||
                            last_publish == std::chrono::steady_clock::time_point{} ||
                            now - last_publish >= kMinProgressPublishInterval) {
                            last_publish = now;
                            last_msg = msg;
                            publishImportOverlayState();
                        } },
                        .cancel_requested = [&stop_token]() { return stop_token.stop_requested(); },
                        .camera_masks = local_params.dataset.camera_masks};

                    auto loader = lfs::io::Loader::create();
#if LFS_BUILD_TRAINER
                    auto result = local_params.temporal_training
                                      ? lfs::training::loadTemporalDatasetPreview(local_params, stop_token)
                                      : loader->load(path, load_options);
                    if (result && std::holds_alternative<lfs::io::LoadedScene>(result->data) &&
                        !stop_token.stop_requested()) {
                        lfs::training::preloadInitMesh(local_params);
                    }
#else
                    auto result = loader->load(path, load_options);
#endif

                    if (stop_token.stop_requested()) {
                        return;
                    }

                    {
                        const std::lock_guard lock(import_state_.mutex);
                        if (result) {
                            import_state_.load_result = std::move(*result);
                            import_state_.success = true;
                            jobs_.report(
                                job, std::nullopt,
                                LOC(lichtfeld::Strings::Runtime::TASK_APPLYING));
                            std::visit([this](const auto& data) {
                                using T = std::decay_t<decltype(data)>;
                                if constexpr (std::is_same_v<T, std::shared_ptr<lfs::core::SplatData>>) {
                                    import_state_.num_points = data->size();
                                    import_state_.num_images = 0;
                                } else if constexpr (std::is_same_v<T, lfs::io::LoadedScene>) {
                                    import_state_.num_images = data.cameras.size();
                                    import_state_.num_points = data.point_cloud ? data.point_cloud->size() : 0;
                                } else if constexpr (std::is_same_v<T, std::shared_ptr<lfs::core::MeshData>>) {
                                    import_state_.num_points = data ? data->vertex_count() : 0;
                                    import_state_.num_images = 0;
                                    import_state_.is_mesh = true;
                                }
                            },
                                       import_state_.load_result->data);
                        } else {
                            import_state_.success = false;
                            const auto message =
                                result.error().format();
                            jobs_.report(
                                job, std::nullopt,
                                LOC(lichtfeld::Strings::Runtime::TASK_FAILED), message);
                            LOG_ERROR(
                                "Import failed: {}",
                                message);
                        }
                    }
                } catch (const std::exception& e) {
                    record_failure(e.what());
                } catch (...) {
                    record_failure(nullptr);
                }
            });
        return true;
    }

    void AsyncTaskManager::checkAsyncImportCompletion() {
        if (!import_state_.load_complete.exchange(false, std::memory_order_acq_rel))
            return;

        bool success;
        {
            const std::lock_guard lock(import_state_.mutex);
            success = import_state_.success;
        }

        const auto job = jobs_.peek(import_state_.job);
        if (import_state_.replace_on_commit && job && job->cancel_requested) {
            {
                const std::lock_guard lock(import_state_.mutex);
                import_state_.success = false;
                import_state_.load_result.reset();
            }
            jobs_.canceled(import_state_.job);
            publishImportOverlayState();
        } else if (success) {
            applyLoadedDataToScene();
        } else {
            auto error =
                jobError(import_state_.job);
            if (error.empty()) {
                error = "Dataset import failed";
            }
            jobs_.failed(
                import_state_.job,
                std::move(error));
            import_state_.show_completion.store(true);
            {
                const std::lock_guard lock(import_state_.mutex);
                import_state_.completion_time = std::chrono::steady_clock::now();
            }
            publishImportOverlayState();
        }
        PanelRegistry::instance().invalidate_poll_cache();

        if (import_state_.thread && import_state_.thread->joinable()) {
            import_state_.thread->join();
            import_state_.thread.reset();
        }
        viewer_->schedulePendingTrainingAction();
    }

    void AsyncTaskManager::applyLoadedDataToScene() {
        auto* const scene_manager = viewer_->getSceneManager();
        if (!scene_manager) {
            LOG_ERROR("No scene manager");
            jobs_.failed(
                import_state_.job,
                "No scene manager");
            publishImportOverlayState();
            return;
        }

        std::optional<lfs::io::LoadResult> load_result;
        lfs::core::param::TrainingParameters params;
        std::filesystem::path path;
        bool preserve_view;
        {
            const std::lock_guard lock(import_state_.mutex);
            preserve_view = import_state_.preserve_view;
            load_result = std::move(import_state_.load_result);
            params = import_state_.params;
            path = import_state_.path;
            import_state_.load_result.reset();
        }

        if (!load_result) {
            LOG_ERROR("No load result");
            jobs_.failed(
                import_state_.job,
                "No load result");
            publishImportOverlayState();
            return;
        }

        const auto committing_job = import_state_.job;
        auto replacement_error = [&]() -> std::optional<std::string> {
            if (import_state_.replace_on_commit) {
                if (sceneReplacementRequired())
                    return LOC("runtime.import_scene_busy");
                if (const auto* trainer = viewer_->getTrainerManager();
                    trainer && (trainer->isTrainingActive() || trainer->isCompletionPending())) {
                    return LOC("file_drop.blocked_during_training");
                }
                if (!viewer_->resetUntitledSessionForReplaceLoad(/*cancel_pending_import=*/false))
                    return LOC("runtime.import_project_reset_failed");
                if (auto* manager = viewer_->getParameterManager())
                    manager->setSessionDefaults(params);
            }
            return std::nullopt;
        }();
        const auto result = replacement_error
                                ? std::unexpected(std::move(*replacement_error))
                                : scene_manager->applyLoadedDataset(path, params, std::move(*load_result));
        // Scene callbacks may explicitly replace or cancel the committing job.
        const auto active = jobs_.active(JobType::Import);
        if (!committing_job || import_state_.job != committing_job || !active || active->handle != committing_job)
            return;

        if (result) {
            if (auto* data_loader = viewer_->getDataLoader())
                data_loader->setParameters(params);
            if (params.temporal_training && !import_state_.replace_on_commit) {
                if (auto* gui = viewer_->getGuiManager())
                    gui->setSequencerVisible(true);
            }
        }

        bool success_val;
        std::string error_val;
        size_t num_images_val, num_points_val;
        {
            const std::lock_guard lock(import_state_.mutex);
            import_state_.completion_time = std::chrono::steady_clock::now();
            import_state_.success = result.has_value();
            success_val = import_state_.success;
            error_val =
                result ? std::string{} : result.error();
            num_images_val = import_state_.num_images;
            num_points_val = import_state_.num_points;
        }

        if (success_val) {
            jobs_.report(
                import_state_.job, 1.0F, LOC(lichtfeld::Strings::Runtime::TASK_COMPLETE));
            jobs_.completed(import_state_.job);
        } else {
            jobs_.failed(
                import_state_.job, error_val);
        }
        bool is_mesh_load;
        {
            const std::lock_guard lock(import_state_.mutex);
            is_mesh_load = import_state_.is_mesh;
        }
        import_state_.show_completion.store(!(success_val && is_mesh_load));
        if (success_val && !is_mesh_load)
            scheduleImportCompletionDismiss();
        publishImportOverlayState();

        lfs::core::events::state::DatasetLoadCompleted{
            .path = path,
            .success = success_val,
            .error = success_val ? std::nullopt : std::optional<std::string>(error_val),
            .num_images = num_images_val,
            .num_points = num_points_val,
            .preserve_view = preserve_view}
            .emit();
    }

    void AsyncTaskManager::applyAutoCropToLoadedScene() {
        auto* const scene_manager = viewer_->getSceneManager();
        if (!scene_manager)
            return;

        // Highest-id pointcloud/splat root = the one the import just produced.
        const core::SceneNode* target = nullptr;
        for (const auto* node : scene_manager->getScene().getNodes()) {
            if (node->type != core::NodeType::POINTCLOUD && node->type != core::NodeType::SPLAT)
                continue;
            if (!target || node->id > target->id)
                target = node;
        }
        if (!target) {
            LOG_WARN("Auto-crop requested but no pointcloud/splat node was found after load");
            return;
        }

        // AddCropBox selects the new node; FitCropBoxToScene then operates
        // on that selection. Both handlers run synchronously inside emit().
        lfs::core::events::cmd::AddCropBox{.node_name = target->name}.emit();
        lfs::core::events::cmd::FitCropBoxToScene{.use_percentile = true}.emit();
    }

    void AsyncTaskManager::cancelVideoExport() {
        if (!isExportingVideo())
            return;
        LOG_INFO("Cancelling video export");
        jobs_.requestCancel(
            video_export_state_.job, LOC(lichtfeld::Strings::Runtime::TASK_CANCELLING));
        publishVideoExportOverlayState();
        if (video_export_state_.thread) {
            video_export_state_.thread->request_stop();
        }
    }

    void AsyncTaskManager::startVideoExport(const std::filesystem::path& path,
                                            const io::video::VideoExportOptions& options) {
        auto fail_start = [this, &path](std::string error) {
            LOG_ERROR("Cannot export video: {}", error);
            if (!beginJob(
                    video_export_state_.job,
                    JobType::VideoExport,
                    LOC(lichtfeld::Strings::Runtime::TASK_INITIALIZING))) {
                return;
            }
            video_export_state_.total_frames.store(0);
            video_export_state_.current_frame.store(0);
            {
                std::lock_guard lock(video_export_state_.mutex);
                video_export_state_.path = path;
            }
            jobs_.failed(
                video_export_state_.job, error);
            publishVideoExportOverlayState();
            lfs::core::events::state::VideoExportFailed{.error = std::move(error)}.emit();
        };

        if (isExportingVideo()) {
            LOG_WARN("Video export already in progress");
            return;
        }
        if (video_export_state_.thread && video_export_state_.thread->joinable()) {
            video_export_state_.thread->join();
            video_export_state_.thread.reset();
        }
        if (options.image_sequence && path.empty()) {
            fail_start(LOC(lichtfeld::Strings::Runtime::IMAGE_SEQUENCE_DIRECTORY_REQUIRED));
            return;
        }

        auto* const scene_manager = viewer_->getSceneManager();
        auto* const rendering_manager = viewer_->getRenderingManager();
        if (!scene_manager || !rendering_manager) {
            fail_start(LOC(lichtfeld::Strings::Runtime::VIDEO_MISSING_SCENE_OR_RENDERING));
            return;
        }

        auto* gui_manager = viewer_->getGuiManager();
        if (!gui_manager) {
            fail_start(LOC(lichtfeld::Strings::Runtime::VIDEO_GUI_MANAGER_UNAVAILABLE));
            return;
        }
        const auto& timeline = gui_manager->sequencer().timeline();
        const auto reveal_clip = timeline.revealClip();
        const auto* sequence = gui_manager->sequencer().plySequence();
        const auto& scene = scene_manager->getScene();
        const auto numbered_clips = gui_manager->sequencerUI().numberedPlyClips();
        if (std::ranges::any_of(numbered_clips, [&](const auto* clip) {
                if (clip == sequence)
                    return false;
                const auto* node = scene.getNodeByUuid(clip->node_uuid);
                return node && scene.isNodeEffectivelyVisible(node->id);
            })) {
            fail_start(LOC("sequencer.video_hide_added_ply_sequences"));
            return;
        }
        const auto sequence_uuid = sequence ? std::optional(sequence->node_uuid) : std::nullopt;
        std::vector<size_t> sequence_frames;
        if (timeline.empty() && !reveal_clip) {
            fail_start(LOC(lichtfeld::Strings::Runtime::VIDEO_NO_KEYFRAMES));
            return;
        }

        const auto validated_options = validateVideoExportOptions(options);
        if (!validated_options) {
            fail_start(validated_options.error());
            return;
        }

        std::unique_ptr<io::TensorImageSequence> images;
        try {
            if (validated_options->image_sequence)
                images = std::make_unique<io::TensorImageSequence>();
        } catch (const std::bad_alloc&) {
            fail_start(LOC(lichtfeld::Strings::Runtime::IMAGE_SEQUENCE_ALLOCATION_FAILED));
            return;
        }
        auto encoder = validated_options->image_sequence ? nullptr : lfs::gui::createVideoEncoder();
        if (!encoder && !validated_options->image_sequence) {
            fail_start(LOC(lichtfeld::Strings::Runtime::VIDEO_ENCODER_UNAVAILABLE));
            return;
        }

        auto render_settings = rendering_manager->getSettings();
        const auto reconstruction_plan = io::video::resolveVideoReconstructionPlan({
            .selection = validated_options->reconstruction,
            .output_width = validated_options->width,
            .output_height = validated_options->height,
            .projection = render_settings.equirectangular
                              ? io::video::VideoReconstructionProjection::Equirectangular
                              : io::video::VideoReconstructionProjection::Perspective,
            .require_even_extent = !validated_options->image_sequence,
        });
        if (!reconstruction_plan) {
            LOG_ERROR(
                "Video reconstruction plan resolution failed: issue={}, detail={}",
                io::video::videoReconstructionResolutionIssueId(
                    reconstruction_plan.error().issue),
                reconstruction_plan.error().message);
            fail_start(LOCF(
                lichtfeld::Strings::Runtime::VIDEO_RECONSTRUCTION_SELECTION_UNAVAILABLE,
                validated_options->reconstruction.backend_id,
                validated_options->reconstruction.preset_id));
            return;
        }

        const auto snapshot_result = captureVideoExportSceneSnapshot(
            *scene_manager, sequence || validated_options->image_sequence ? VideoExportCapture::ImmediateRender : VideoExportCapture::Owned);
        if (!snapshot_result) {
            fail_start(snapshot_result.error());
            return;
        }

        const bool linear_images = validated_options->image_sequence &&
                                   validated_options->image_sequence->output.layout.format != media::FramePixelFormat::RGB8;
        if (linear_images && (!snapshot_result->gaussianModel() || render_settings.point_cloud_mode ||
                              !snapshot_result->meshes.empty() || environmentBackgroundEnabled(render_settings) ||
                              reconstruction_plan->provenance().effective_backend_id != "native")) {
            fail_start(LOC(lichtfeld::Strings::Runtime::IMAGE_SEQUENCE_LINEAR_RENDER_REQUIRED));
            return;
        }

        auto* const engine = rendering_manager->getRenderingEngine();
        if (!engine) {
            fail_start(LOC(lichtfeld::Strings::Runtime::VIDEO_RENDERING_ENGINE_UNAVAILABLE));
            return;
        }
        // The export draws the shaders, bindings and parameters of its start.

        auto export_options = *validated_options;
        const auto learned_skybox = rendering_manager->learnedSkyboxSnapshot();
        const float duration = timeline.clipDuration();
        if (!std::isfinite(duration) || duration < 0 ||
            static_cast<double>(duration) * export_options.framerate > static_cast<double>(std::numeric_limits<int>::max()) - .5) {
            fail_start(LOC(lichtfeld::Strings::Runtime::EXPORT_FRAME_COUNT_EXCEEDED));
            return;
        }
        const int total_frames = lfs::io::video::videoExportFrameCount(duration, export_options.framerate, export_options.framerate_denominator);
        if (export_options.image_sequence) {
            export_options.image_sequence->output.files.output_directory = path;
            export_options.image_sequence->output.framerate = export_options.framerate;
            export_options.image_sequence->output.framerate_denominator = export_options.framerate_denominator;
            export_options.image_sequence->output.frame_count = total_frames;
            export_options.image_sequence->output.files.exr.provenance = core::provenance_to_json(
                export_options.provenance ? *export_options.provenance : core::make_minimal_provenance_stamp());
            export_options.image_sequence->output.files.tiff16.provenance = export_options.image_sequence->output.files.exr.provenance;
            if (export_options.image_sequence->output.write_metadata_sidecars)
                export_options.image_sequence->output.provenance = export_options.image_sequence->output.files.exr.provenance;
        }
        const int width = export_options.width;
        const int height = export_options.height;
        const auto render_size = render_settings.equirectangular ? lfs::io::video::VideoFrameGeometry{width, height} : lfs::io::video::videoCameraRenderSize(width, height, export_options.camera_width, export_options.camera_height, export_options.framing);
        auto shader_lease = rendering_manager->prepareShaderExport(
            {.width = render_size.width, .height = render_size.height},
            sequence_uuid || lfs::python::has_scene_time_callback() ? nullptr : snapshot_result->gaussianModel(), &render_settings, sequence_uuid.has_value() || lfs::python::has_scene_time_callback());

        // Every output size shows the world extent of the viewport panel.
        if (render_settings.orthographic && !render_settings.equirectangular)
            render_settings.ortho_scale = rendering_manager->liveOrthoScaleForHeight(render_size.height);

        std::vector<lfs::sequencer::CameraState> frame_states;
        frame_states.reserve(total_frames);
        const auto& viewport = viewer_->getViewport();
        const lfs::sequencer::CameraState current_view{
            viewport.getTranslation(), glm::quat_cast(viewport.getRotationMatrix()), rendering_manager->getFocalLengthMm()};
        for (int i = 0; i < total_frames; ++i) {
            const float time = lfs::io::video::videoExportSampleTime(i, export_options.framerate, export_options.framerate_denominator);
            frame_states.push_back(timeline.empty() ? current_view : timeline.evaluate(time));
            if (sequence)
                sequence_frames.push_back(*gui_manager->sequencer().plySequenceFrameIndex(time));
        }

        if (!beginJob(
                video_export_state_.job,
                JobType::VideoExport,
                LOC(lichtfeld::Strings::Runtime::TASK_INITIALIZING))) {
            return;
        }
        video_export_state_.total_frames.store(total_frames);
        video_export_state_.current_frame.store(0);
        {
            std::lock_guard lock(video_export_state_.mutex);
            video_export_state_.path = path;
        }
        publishVideoExportOverlayState();

        resetVideoExportEnvironmentState();
        video_export_environment_state_ = std::make_unique<VideoExportEnvironmentState>();
        resetVideoExportMeshRendererState();
        if (!snapshot_result->meshes.empty()) {
            video_export_mesh_renderer_state_ = std::make_unique<VideoExportMeshRendererState>();
        }

        LOG_INFO(
            "Starting video export: {} frames at {}x{}, reconstruction requested={}/{}, effective={}/{}",
            total_frames,
            width,
            height,
            reconstruction_plan->provenance().requested_backend_id,
            reconstruction_plan->provenance().requested_preset_id,
            reconstruction_plan->provenance().effective_backend_id,
            reconstruction_plan->provenance().effective_preset_id);

        const auto job = video_export_state_.job;
        if (auto notification = videoReconstructionFallbackNotification(*reconstruction_plan))
            lfs::ErrorBus::instance().publish(std::move(*notification));
        video_export_state_.thread.emplace(
            [this, job, viewer = viewer_, path = path, export_options = export_options, total_frames, width, height, render_size,
             engine, scene_manager, rendering_manager, render_settings, learned_skybox,
             sequence_uuid, sequence_frames = std::move(sequence_frames), reveal_clip,
             encoder = std::move(encoder),
             images = std::move(images),
             environment_state = video_export_environment_state_.get(),
             mesh_renderer_state = video_export_mesh_renderer_state_.get(),
             snapshot = sequence_uuid || export_options.image_sequence ? VideoExportSceneSnapshot{} : *snapshot_result,
             frame_states = std::move(frame_states),
             shader_lease = std::move(shader_lease)](std::stop_token stop_token) mutable {
                jobs_.work(job);
                bool cancelled = false;
                std::string error_msg;
                auto cleanup_video_export_state = [this, viewer, sequence_uuid]() {
                    if (!video_export_environment_state_ && !video_export_mesh_renderer_state_) {
                        return;
                    }
                    auto cleanup_result = postToViewerAndWait(
                        viewer,
                        [this, viewer, sequence_uuid]() -> std::expected<void, std::string> {
                            if (sequence_uuid)
                                viewer->getGuiManager()->sequencerUI().finishPlySequenceExport();
                            resetVideoExportMeshRendererState();
                            resetVideoExportEnvironmentState();
                            return {};
                        });
                    if (!cleanup_result) {
                        LOG_DEBUG("Skipping video export state cleanup: {}", cleanup_result.error());
                    }
                };

                auto fail_encoder = [this, job, width, height, &error_msg, &cleanup_video_export_state](std::string message) {
                    error_msg = LOCF(
                        lichtfeld::Strings::Runtime::VIDEO_ENCODER_PROBE_FAILED,
                        width,
                        height,
                        message);
                    jobs_.report(
                        job, std::nullopt,
                        LOCF(lichtfeld::Strings::Runtime::TASK_FAILED_DETAIL, error_msg),
                        error_msg);
                    LOG_ERROR("Failed to initialize encoder: {}", error_msg);
                    lfs::core::events::state::VideoExportFailed{.error = error_msg}.emit();
                    publishVideoExportOverlayState();
                    cleanup_video_export_state();
                    jobs_.finishWork(job, false, error_msg);
                    wakeMainThreadForAsyncWork();
                };

                jobs_.report(
                    job, std::nullopt,
                    LOC(lichtfeld::Strings::Runtime::TASK_OPENING_ENCODER));
                publishVideoExportOverlayState();

                const auto legacy_output = [](auto&& operation) -> Status {
                    auto value = operation();
                    if (value)
                        return {};
                    return Status::failure(make_error({.code = ErrorCode::Unavailable, .domain = ErrorDomain::IO, .detail = value.error(), .detection = LFS_SOURCE_SITE_CURRENT()}));
                };
                const auto result = [&]() -> Status {
                    try {
                        if (images) {
                            export_options.image_sequence->output.cancelled = [this, job, stop_token] {
                                return stop_token.stop_requested() || jobs_.cancelRequested(job);
                            };
                            return images->open(*export_options.image_sequence);
                        }
                        return legacy_output([&] { return encoder->open(path, export_options); });
                    } catch (const std::bad_alloc&) {
                        return Status::failure(make_error({.code = ErrorCode::ResourceExhausted, .domain = ErrorDomain::IO, .detail = "Export output setup allocation failed", .detection = LFS_SOURCE_SITE_CURRENT()}));
                    } catch (const std::exception& error) {
                        // LFS-CENSUS-OK(empty-catch): Output setup exceptions fail the owning job below, preserving their detail.
                        return Status::failure(make_error({.code = ErrorCode::Internal, .domain = ErrorDomain::IO, .detail = error.what(), .detection = LFS_SOURCE_SITE_CURRENT()}));
                    }
                }();
                if (!result) {
                    if (images && result.error().code() == ErrorCode::Cancelled) {
                        jobs_.report(job, std::nullopt, LOC(lichtfeld::Strings::Runtime::TASK_CANCELLED));
                        cleanup_video_export_state();
                        jobs_.finishWork(job, true, {});
                        publishVideoExportOverlayState();
                        wakeMainThreadForAsyncWork();
                        return;
                    }
                    fail_encoder(std::string(result.error().detail()));
                    return;
                }

                for (int frame = 0; frame < total_frames; ++frame) {
                    if (stop_token.stop_requested() || jobs_.cancelRequested(job)) {
                        LOG_INFO("Video export cancelled at frame {}", frame);
                        cancelled = true;
                        break;
                    }

                    const auto render_frame = [&]() -> std::expected<lfs::core::Tensor, std::string> {
                        const float clip_time = lfs::io::video::videoExportSampleTime(frame, export_options.framerate, export_options.framerate_denominator);
                        const auto sequence_frame = sequence_uuid ? sequence_frames[frame] : 0;
                        const auto prepared = postToViewerAndWait(viewer, [&]() -> std::expected<bool, std::string> {
                            if (sequence_uuid) {
                                auto& sequencer_ui = viewer->getGuiManager()->sequencerUI();
                                const auto* current = sequencer_ui.controller().plySequence();
                                if (!current || current->node_uuid != *sequence_uuid)
                                    return std::unexpected(std::string(LOC(lichtfeld::Strings::Runtime::VIDEO_EXPORT_SEQUENCE_CHANGED)));
                                auto ready = sequencer_ui.preparePlySequenceExportFrame(sequence_frame);
                                if (!ready)
                                    return std::unexpected(std::string(ready.error().user_message()));
                                if (!*ready)
                                    return false;
                            }
                            const bool animated_scene = lfs::python::has_scene_time_callback();
                            shader_lease.per_frame |= sequence_uuid.has_value() || animated_scene;
                            if (animated_scene)
                                lfs::python::tick_scene_time_callback(clip_time);
                            return true;
                        });
                        if (!prepared)
                            return std::unexpected(prepared.error());
                        if (!*prepared)
                            return lfs::core::Tensor{};
                        std::optional<VideoExportSceneSnapshot> current_snapshot;
                        const VideoExportSceneSnapshot* snapshot_ptr = &snapshot;
                        return rendering_manager->drawWithShaders(
                            &shader_lease,
                            [viewer](auto draw) { return postToViewerAndWait(viewer, std::move(draw)); },
                            [viewer, engine, rendering_manager, environment_state,
                             mesh_renderer_state, &snapshot_ptr, render_settings, learned_skybox, render_size,
                             image_format = export_options.image_sequence ? std::optional(export_options.image_sequence->output.layout.format) : std::nullopt,
                             cam_state = frame_states[frame], reveal_clip, &shader_lease,
                             clip_time]()
                                -> std::expected<lfs::core::Tensor, std::string> {
                                auto* const window_manager = viewer->getWindowManager();
                                auto* const graphics_context =
                                    window_manager != nullptr ? window_manager->getGraphicsContext() : nullptr;
                                if (image_format && *image_format != media::FramePixelFormat::RGB8) {
                                    if (!snapshot_ptr->gaussianModel() || !snapshot_ptr->meshes.empty())
                                        return std::unexpected(LOC(lichtfeld::Strings::Runtime::IMAGE_SEQUENCE_RENDER_PATH_CHANGED));
                                    const RenderingManager::ExportImageRequest request{
                                        .rotation = glm::mat3_cast(cam_state.rotation),
                                        .translation = cam_state.position,
                                        .focal_length_mm = cam_state.focal_length_mm,
                                        .width = render_size.width,
                                        .height = render_size.height,
                                        .orthographic_override = render_settings.orthographic,
                                        .ortho_scale_override = render_settings.ortho_scale,
                                        .mode = *image_format == media::FramePixelFormat::RGBAFloat32
                                                    ? ExportPostProcessMode::Transparent
                                                    : ExportPostProcessMode::Opaque,
                                        .equirectangular = render_settings.equirectangular};
                                    // Linear frames draw the reveal and the leased user shaders as RGB8 frames do.
                                    auto image = rendering_manager->renderLinearImage(
                                        *snapshot_ptr->gaussianModel(),
                                        makeVideoExportGaussianSceneState(*snapshot_ptr, reveal_clip, shader_lease.snapshot.get(), clip_time),
                                        request);
                                    if (!image)
                                        return std::unexpected(std::string(image.error().detail()));
                                    auto rgb = *image_format == media::FramePixelFormat::RGBAFloat32
                                                   ? *image
                                                   : image->slice(2, 0, 3);
                                    return rgb.permute({2, 0, 1});
                                }
                                return renderVideoExportFrame(
                                    *rendering_manager,
                                    *engine,
                                    *environment_state,
                                    mesh_renderer_state,
                                    graphics_context,
                                    *snapshot_ptr,
                                    render_settings,
                                    learned_skybox,
                                    reveal_clip,
                                    shader_lease.snapshot.get(),
                                    clip_time,
                                    cam_state,
                                    render_size.width,
                                    render_size.height);
                            },
                            stop_token, [&]() -> Result<bool> {
                                // Runs in the draw's viewer-thread task, after each shader wait: evaluate the
                                // frame and capture effective payloads; sequence frames borrow only for this render.
                                const auto failed = [](std::string message) {
                                    return make_error(ErrorInit{.code = ErrorCode::Unavailable, .domain = ErrorDomain::Rendering, .user_message = std::move(message), .detection = LFS_SOURCE_SITE_CURRENT()});
                                };
                                const auto evaluated = viewer->getGuiManager()->sequencer().prepareExportFrame(
                                    scene_manager->modifierManager(), clip_time, static_cast<float>(export_options.framerate) / static_cast<float>(std::max(1, export_options.framerate_denominator)));
                                if (!evaluated)
                                    return failed(evaluated.error().message);
                                auto current = captureVideoExportSceneSnapshot(
                                    *scene_manager, sequence_uuid || export_options.image_sequence ? VideoExportCapture::ImmediateRender : VideoExportCapture::Owned);
                                if (!current)
                                    return failed(current.error());
                                current_snapshot = std::move(*current);
                                snapshot_ptr = &*current_snapshot;
                                return shader_lease.per_frame
                                           ? rendering_manager->prepareShaderExport(shader_lease, snapshot_ptr->gaussianModel(), &render_settings)
                                           : rendering_manager->prepareShaderExport(shader_lease); });
                    };
                    auto frame_tensor = render_frame();
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(2);
                    // No viewer-thread wait: let the player drain asynchronous frame loads.
                    while (frame_tensor && !frame_tensor->is_valid()) {
                        if (stop_token.stop_requested() || jobs_.cancelRequested(job)) {
                            cancelled = true;
                            break;
                        }
                        if (std::chrono::steady_clock::now() >= deadline) {
                            frame_tensor = std::unexpected(std::string(LOC(lichtfeld::Strings::Runtime::VIDEO_EXPORT_SEQUENCE_FRAME_TIMEOUT)));
                            break;
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        frame_tensor = render_frame();
                    }
                    // A wait for the shaders ends on the stop request, a project switch and shutdown too.
                    cancelled |= !frame_tensor && (stop_token.stop_requested() || shader_lease.ended());
                    if (cancelled)
                        break;

                    if (!frame_tensor) {
                        LOG_ERROR("Failed to render frame {}: {}", frame, frame_tensor.error());
                        error_msg = LOCF(lichtfeld::Strings::Runtime::TASK_FAILED_DETAIL, frame_tensor.error());
                        jobs_.report(
                            job, std::nullopt,
                            LOC(lichtfeld::Strings::Runtime::TASK_RENDER_ERROR),
                            error_msg);
                        publishVideoExportOverlayState();
                        break;
                    }

                    const auto& export_frame = *frame_tensor;
                    auto image_hwc = export_frame.permute({1, 2, 0}).contiguous();

                    if (frame == 0) {
                        LOG_INFO("Video export: CHW shape=[{},{},{}] -> HWC shape=[{},{},{}]",
                                 export_frame.shape()[0], export_frame.shape()[1], export_frame.shape()[2],
                                 image_hwc.shape()[0], image_hwc.shape()[1], image_hwc.shape()[2]);
                    }

                    auto write_result = images ? images->write(image_hwc)
                                               : legacy_output([&] { return encoder->writeFrame(image_hwc); });
                    if (!write_result) {
                        if (images && write_result.error().code() == ErrorCode::Cancelled) {
                            cancelled = true;
                            break;
                        }
                        error_msg =
                            std::string(write_result.error().detail());
                        jobs_.report(
                            job, std::nullopt,
                            LOC(lichtfeld::Strings::Runtime::TASK_ENCODE_ERROR),
                            error_msg);
                        publishVideoExportOverlayState();
                        LOG_ERROR("Failed to encode frame {}: {}", frame, write_result.error().detail());
                        break;
                    }

                    video_export_state_.current_frame.store(frame + 1);
                    jobs_.report(
                        job,
                        static_cast<float>(frame + 1) /
                            static_cast<float>(
                                total_frames),
                        LOCF(lichtfeld::Strings::Runtime::VIDEO_ENCODING_FRAME, lfs::core::format_count(frame + 1), lfs::core::format_count(total_frames)));
                    publishVideoExportOverlayState();
                }

                cancelled = cancelled || stop_token.stop_requested() || jobs_.cancelRequested(job);
                if (cancelled) {
                    jobs_.report(
                        job, std::nullopt,
                        LOC(lichtfeld::Strings::Runtime::TASK_CANCELLED));
                } else if (error_msg.empty()) {
                    jobs_.report(
                        job, std::nullopt,
                        LOC(lichtfeld::Strings::Runtime::TASK_FINALIZING));
                }
                publishVideoExportOverlayState();

                const bool abort_images = images && (cancelled || !error_msg.empty());
                if (abort_images)
                    images->abort();
                const auto close_result = images ? abort_images ? Status{} : images->close()
                                                 : legacy_output([&] { return encoder->close(); });
                cancelled = cancelled || stop_token.stop_requested() || jobs_.cancelRequested(job) ||
                            (!close_result && close_result.error().code() == ErrorCode::Cancelled);
                if (!close_result && !cancelled) {
                    error_msg = std::string(close_result.error().detail());
                    jobs_.report(
                        job, std::nullopt, LOC(lichtfeld::Strings::Runtime::TASK_FAILED),
                        error_msg);
                    publishVideoExportOverlayState();
                    LOG_ERROR("Failed to close encoder: {}", close_result.error().detail());
                } else {
                    bool emit_completed = false;
                    if (cancelled) {
                        jobs_.report(
                            job, std::nullopt,
                            LOC(lichtfeld::Strings::Runtime::TASK_CANCELLED));
                    } else if (
                        error_msg.empty() &&
                        !jobs_.cancelRequested(job)) {
                        jobs_.report(
                            job, 1.0F, LOC(lichtfeld::Strings::Runtime::TASK_COMPLETE));
                        LOG_INFO("Video export completed: {}", lfs::core::path_to_utf8(path));
                        emit_completed = true;
                    }
                    publishVideoExportOverlayState();
                    if (emit_completed) {
                        lfs::core::events::state::VideoExportCompleted{
                            .path = path,
                            .total_frames = total_frames}
                            .emit();
                    }
                }

                if (!error_msg.empty()) {
                    lfs::core::events::state::VideoExportFailed{
                        .error = error_msg}
                        .emit();
                }
                cleanup_video_export_state();
                jobs_.finishWork(
                    job, cancelled, error_msg);
                publishVideoExportOverlayState();
                wakeMainThreadForAsyncWork();
            });
    }

    void AsyncTaskManager::startMesh2Splat(std::shared_ptr<lfs::core::MeshData> mesh,
                                           const std::string& source_name,
                                           const lfs::core::Mesh2SplatOptions& options) {
        if (isMesh2SplatActive()) {
            LOG_WARN("Mesh2Splat conversion already in progress");
            return;
        }

        if (!mesh) {
            LOG_ERROR("Mesh2Splat: null mesh pointer");
            return;
        }

        if (!beginJob(
                mesh2splat_state_.job,
                JobType::Mesh2Splat,
                LOC(lichtfeld::Strings::Runtime::TASK_STARTING_ELLIPSIS))) {
            return;
        }
        {
            const std::lock_guard lock(mesh2splat_state_.mutex);
            mesh2splat_state_.source_name = source_name;
            mesh2splat_state_.pending_mesh = std::move(mesh);
            mesh2splat_state_.pending_options = options;
            mesh2splat_state_.result.reset();
        }

        LOG_INFO("Mesh2Splat conversion started: {} (resolution={}, sigma={})",
                 source_name, options.resolution_target, options.sigma);

        publishMesh2SplatState();
        mesh2splat_state_.pending.store(true);
        wakeMainThreadForAsyncWork();
    }

    void AsyncTaskManager::pollMesh2SplatCompletion() {
        if (!mesh2splat_state_.pending.exchange(false, std::memory_order_acq_rel))
            return;

        executeMesh2SplatOnGraphicsThread();

        bool has_result;
        {
            const std::lock_guard lock(mesh2splat_state_.mutex);
            has_result = mesh2splat_state_.result != nullptr;
        }

        if (has_result) {
            applyMesh2SplatResult();
            const auto apply_error =
                jobError(mesh2splat_state_.job);
            if (apply_error.empty()) {
                jobs_.report(
                    mesh2splat_state_.job, 1.0F,
                    LOC(lichtfeld::Strings::Runtime::TASK_COMPLETE));
                jobs_.completed(mesh2splat_state_.job);
            } else {
                jobs_.failed(
                    mesh2splat_state_.job, apply_error,
                    LOC(lichtfeld::Strings::Runtime::TASK_FAILED));
            }
        } else {
            const auto err =
                jobError(mesh2splat_state_.job);
            if (!err.empty()) {
                lfs::core::events::state::Mesh2SplatFailed{
                    .error = err}
                    .emit();
            }
            jobs_.failed(
                mesh2splat_state_.job, err,
                LOC(lichtfeld::Strings::Runtime::TASK_FAILED));
        }
        publishMesh2SplatState();
    }

    void AsyncTaskManager::executeMesh2SplatOnGraphicsThread() {
        std::shared_ptr<lfs::core::MeshData> mesh;
        lfs::core::Mesh2SplatOptions options;
        {
            const std::lock_guard lock(mesh2splat_state_.mutex);
            mesh = std::move(mesh2splat_state_.pending_mesh);
            options = mesh2splat_state_.pending_options;
        }

        if (!mesh) {
            jobs_.report(
                mesh2splat_state_.job, std::nullopt,
                std::nullopt,
                LOC(lichtfeld::Strings::Runtime::TASK_FAILED));
            return;
        }

        auto result = lfs::rendering::mesh_to_splat(
            *mesh,
            options,
            [this](const float progress, const std::string& stage) {
                jobs_.report(
                    mesh2splat_state_.job,
                    progress, stage);
                publishMesh2SplatState();
                return isMesh2SplatActive();
            });

        {
            const std::lock_guard lock(mesh2splat_state_.mutex);
            if (result) {
                mesh2splat_state_.result = std::move(*result);
                jobs_.report(
                    mesh2splat_state_.job, 1.0F,
                    LOC(lichtfeld::Strings::Runtime::TASK_COMPLETE));
            } else {
                mesh2splat_state_.result.reset();
                jobs_.report(
                    mesh2splat_state_.job,
                    std::nullopt, LOC(lichtfeld::Strings::Runtime::TASK_FAILED),
                    result.error());
                LOG_ERROR(
                    "Mesh2Splat conversion failed: {}",
                    result.error());
            }
        }
        publishMesh2SplatState();
    }

    void AsyncTaskManager::applyMesh2SplatResult() {
        auto* const scene_manager = viewer_->getSceneManager();
        if (!scene_manager) {
            LOG_ERROR("Mesh2Splat: no scene manager");
            jobs_.report(
                mesh2splat_state_.job, std::nullopt,
                std::nullopt,
                LOC(lichtfeld::Strings::Runtime::TASK_FAILED));
            return;
        }

        std::unique_ptr<lfs::core::SplatData> splat_data;
        std::string source_name;
        {
            const std::lock_guard lock(mesh2splat_state_.mutex);
            splat_data = std::move(mesh2splat_state_.result);
            source_name = mesh2splat_state_.source_name;
        }

        if (!splat_data) {
            LOG_ERROR("Mesh2Splat: no result data");
            jobs_.report(
                mesh2splat_state_.job, std::nullopt,
                std::nullopt,
                LOC(lichtfeld::Strings::Runtime::TASK_FAILED));
            return;
        }

        const std::string node_name = source_name + " (splat)";
        auto& scene = scene_manager->getScene();

        const core::NodeId existing_id = scene.getNodeIdByName(node_name);
        if (existing_id != core::NULL_NODE) {
            scene_manager->clearPlyPath(existing_id);
            scene.removeNode(node_name);
        }

        const std::string added_name =
            scene_manager->addGeneratedSplatNode(std::move(splat_data), source_name, node_name, true);
        if (added_name.empty()) {
            LOG_ERROR("Mesh2Splat: failed to add splat node '{}'", node_name);
            jobs_.report(
                mesh2splat_state_.job, std::nullopt,
                std::nullopt,
                LOC(lichtfeld::Strings::Runtime::TASK_FAILED));
            return;
        }

        jobs_.report(
            mesh2splat_state_.job, 1.0F,
            LOC(lichtfeld::Strings::Runtime::TASK_COMPLETE));
        publishMesh2SplatState();

        const auto* const added_node = scene.getNode(added_name);
        const size_t num_gaussians =
            added_node && added_node->model ? added_node->model->size() : 0;

        lfs::core::events::state::Mesh2SplatCompleted{
            .source_name = source_name,
            .node_name = added_name,
            .num_gaussians = num_gaussians}
            .emit();

        LOG_INFO("Mesh2Splat: added splat node '{}'", added_name);
    }

    bool AsyncTaskManager::collisionWorkerActive() const {
        return collision_worker_.valid() &&
               collision_worker_.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
    }

    void AsyncTaskManager::dropSceneReplacement() {
        if (collision_replacement_ && viewer_->projectCreatePending()) {
            viewer_->pending_training_action_ = VisualizerImpl::PendingTrainingAction::None;
            viewer_->pending_create_project_path_.clear();
            viewer_->pending_load_files_.clear();
        }
        collision_replacement_ = {};
    }

    bool AsyncTaskManager::deferSceneReplacement(lfs::core::MoveOnlyFunction<void()> replacement) {
        if (!sceneReplacementRequired())
            return false;
        cancelCollision();
        dropSceneReplacement();
        collision_replacement_ = [this, epoch = viewer_->project_lifecycle_->documentEpoch(),
                                  scene_epoch = splat_simplify_scene_epoch_, replacement = std::move(replacement)]() mutable {
            if (viewer_->project_lifecycle_->isApplicationClosePending())
                return false;
            if (viewer_->project_lifecycle_->documentEpoch() != epoch || splat_simplify_scene_epoch_ != scene_epoch) {
                LOG_WARN("Discarding stale collision scene replacement");
                return false;
            }
            replacement();
            return true;
        };
        return true;
    }

    bool AsyncTaskManager::deferUntilSceneReplacement(lfs::core::MoveOnlyFunction<void()> action) {
        if (!collision_replacement_)
            return false;
        collision_replacement_ = [replacement = std::move(collision_replacement_), action = std::move(action)]() mutable {
            if (!replacement())
                return false;
            action();
            return true;
        };
        return true;
    }

    void AsyncTaskManager::cancelCollision() {
        // Shutdown cancels after the strings are released; look one up only for a live job.
        if (const auto state = collisionJob(); state && state->running())
            jobs_.requestCancel(collision_job_, LOC(lichtfeld::Strings::Runtime::TASK_CANCELLING));
        collision_stop_.request_stop();
        publish_viewport_toolbar_generation();
    }

    float AsyncTaskManager::collisionResolvedSize() const {
        const auto* manager = viewer_->getSceneManager();
        if (!manager || !collision_source_ || manager->getSelectedNodeIds().size() != 1 ||
            !viewer_->project_lifecycle_ || collision_epoch_ != viewer_->project_lifecycle_->documentEpoch())
            return 0;
        const auto& scene = manager->getScene();
        const auto source = scene.collisionSourceIdentity(manager->getSelectedNodeIds().front());
        return source == collision_source_ ? collision_resolved_size_.load() : 0;
    }

    void AsyncTaskManager::startCollision(core::CollisionSettings settings) {
        if (!viewer_->isOnViewerThread())
            throw core::collisionError("selection.operation_failed_generic", "Collision capture requires the viewer thread");
        pollCollision();
        settings.validate();
        if (const auto state = collisionJob(); state && state->running())
            throw core::collisionError("projects.gallery.eligibility.busy", "A collision job is already running");
        auto* manager = viewer_->getSceneManager();
        if (!manager)
            throw core::collisionError("runtime.no_scene_manager", "No scene manager");
        const auto selected = manager->getSelectedNodeIds();
        if (selected.size() != 1)
            throw core::collisionError("collision.source_unavailable", "Select exactly one splat node to voxelize");
        core::Scene::CollisionSourceIdentity identity;
        auto source = manager->getScene().captureCollisionSource(selected.front(), &identity);
        collision_source_ = identity;
        collision_settings_ = settings;
        collision_resolved_size_ = 0;
        launchCollision([this, settings, source = std::move(source)](std::stop_token stop, const core::ProgressCallback& progress) {
            collision_result_ = std::make_shared<const core::CollisionVolume>(core::generateCollision(
                source, settings, stop, progress, [this](float size) {
                    collision_resolved_size_ = size;
                    publish_viewport_toolbar_generation();
                }));
            return false;
        });
    }

    void AsyncTaskManager::startCollisionExport(core::Uuid uuid, const std::filesystem::path& path) {
        if (!viewer_->isOnViewerThread())
            throw core::collisionError("selection.operation_failed_generic", "Collision export capture requires the viewer thread");
        pollCollision();
        if (const auto state = collisionJob(); state && state->running())
            throw core::collisionError("projects.gallery.eligibility.busy", "A collision job is already running");
        auto* manager = viewer_->getSceneManager();
        const auto* node = manager ? manager->getScene().getNodeByUuid(uuid) : nullptr;
        if (!node || node->type != core::NodeType::COLLISION || !node->collision)
            throw core::collisionError("collision.select_export", "The export target is not a collision node");
        const auto transform = manager->getScene().getWorldTransform(node->id);
        launchCollision([volume = node->collision, transform, path](std::stop_token stop, const core::ProgressCallback& progress) {
            io::exportCollision(*volume, path, transform, stop, progress);
            return true; // Publication wins a cancellation arriving after installation.
        });
    }

    void AsyncTaskManager::launchCollision(std::function<bool(std::stop_token, const core::ProgressCallback&)> work) {
        if (collisionWorkerActive() || collision_replacement_)
            throw core::collisionError("projects.gallery.eligibility.busy", "A collision worker or scene replacement is still pending");
        pollCollision();
        if (!beginJob(collision_job_, JobType::Collision, LOC("gallery.transfer.phase.preparing")))
            throw core::collisionError("projects.gallery.eligibility.busy", "Cannot start collision job");
        collision_result_.reset();
        collision_epoch_ = viewer_->project_lifecycle_->documentEpoch();
        publish_viewport_toolbar_generation();
        const auto job = collision_job_;
        collision_stop_ = {};
        try {
            collision_worker_ = std::async(std::launch::async, [this, job, work = std::move(work), stop = collision_stop_.get_token()]() mutable {
                jobs_.work(job);
                std::string error;
                bool published = false, canceled = false;
                try {
                    AppStore::TaskProgressState shown;
                    published = work(stop, [this, job, &shown](float value, const std::string& stage) {
                        jobs_.report(job, value, stage);
                        AppStore::TaskProgressState next{.active = true, .progress = value, .stage = stage};
                        if (next != shown) {
                            shown = std::move(next);
                            publish_viewport_toolbar_generation();
                        }
                        return !jobs_.cancelRequested(job);
                    });
                } catch (const core::OperationCancelled&) {
                    canceled = true;
                } catch (const std::exception& e) {
                    error = core::localizedCollisionError(e);
                    LOG_ERROR("Collision operation failed: {}", e.what());
                }
                work = {};
                jobs_.finishWork(job, canceled, std::move(error), std::nullopt, std::nullopt, published);
                publish_viewport_toolbar_generation();
            });
        } catch (const std::exception& e) {
            LOG_ERROR("Cannot launch collision worker: {}", e.what());
            jobs_.failed(job, core::localizedCollisionError(e));
            publish_viewport_toolbar_generation();
            throw core::collisionError("selection.operation_failed_generic", e.what(), lfs::ErrorCode::Internal);
        }
    }

    void AsyncTaskManager::pollCollision() {
        const auto state = collisionJob();
        if (!state || state->status != JobStatus::CompletionPending)
            return;
        if (collisionWorkerActive()) {
            wakeMainThreadForAsyncWork();
            return;
        }
        auto result = std::move(collision_result_);
        if (result && (state->cancel_requested ||
                       !viewer_->project_lifecycle_ ||
                       collision_epoch_ != viewer_->project_lifecycle_->documentEpoch())) {
            jobs_.canceled(collision_job_);
        } else if (result && !state->worker_canceled && state->error.empty()) {
            try {
                auto* scene_manager = viewer_->getSceneManager();
                if (!scene_manager || !collision_source_)
                    throw core::collisionError("collision.source_unavailable", "Collision source is no longer available");
                auto& manager = *scene_manager;
                auto& scene = manager.getScene();
                std::optional<std::shared_lock<std::shared_mutex>> lock;
                if (auto* mutex = scene.liveModelMutex(); mutex && core::Scene::live_model_lock_depth() == 0)
                    lock.emplace(*mutex);
                scene.noteLiveModelLockAcquired();
                const ScopeExit release_depth([&scene] { scene.noteLiveModelLockReleased(); });
                if (scene.collisionSourceIdentity(collision_source_->id) != collision_source_)
                    throw core::collisionError("collision.source_unavailable", "Collision source changed during generation; generate it again");
                const op::SceneGraphCaptureOptions options{.include_selected_nodes = false, .include_scene_context = false, .scoped_topology = true};
                auto before = op::SceneGraphPatchEntry::captureStateByIds(manager, {}, options);
                const auto id = scene.addCollision("Collision", std::move(result), collision_source_->id);
                if (id == core::NULL_NODE)
                    throw core::collisionError("selection.operation_failed_generic", "Cannot add collision node");
                bool installed = false;
                const ScopeExit rollback([&] {
                    if (!installed)
                        scene.removeNodeById(id);
                });
                // The owned grid is world-space; keep its initial world frame
                // while inheriting subsequent source/ancestor edits.
                scene.getNodeById(id)->local_transform.set(glm::inverse(collision_source_->world_transform), false);
                op::undoHistory().push(std::make_unique<op::SceneGraphPatchEntry>(
                    manager, LOC("collision.title"), std::move(before),
                    op::SceneGraphPatchEntry::captureStateByIds(manager, {id}, options)));
                installed = true;
            } catch (const std::exception& e) {
                LOG_ERROR("Collision completion failed: {}", e.what());
                jobs_.failed(collision_job_, core::localizedCollisionError(e));
            }
        }
        collision_worker_.get();
        settlePendingJobs();
        publish_viewport_toolbar_generation();
        if (auto replacement = std::exchange(collision_replacement_, {}))
            replacement();
    }

    void AsyncTaskManager::startSplatSimplify(const std::string& source_name,
                                              const lfs::core::SplatSimplifyOptions& options) {
        if (isSplatSimplifyActive()) {
            LOG_WARN("Splat simplification already in progress");
            return;
        }

        struct SimplifyCapture {
            std::unique_ptr<lfs::core::SplatData> model;
            std::string source_name;
            core::Uuid source_uuid;
            uint64_t scene_epoch;
            std::string output_name;
        };

        auto capture = postToViewerAndWait(
            viewer_,
            [this, source_name, options]() -> std::expected<SimplifyCapture, std::string> {
                auto* const scene_manager = viewer_->getSceneManager();
                if (!scene_manager) {
                    return std::unexpected(LOC(lichtfeld::Strings::Runtime::NO_SCENE_MANAGER));
                }

                const auto& scene = scene_manager->getScene();
                const auto* node = scene.getNode(source_name);
                if (node && node->type == core::NodeType::PLY_SEQUENCE) {
                    const auto sequence_id = node->id;
                    const auto visible = scene.getVisibleNodes();
                    const auto frame = std::ranges::find_if(visible, [sequence_id](const core::SceneNode* candidate) {
                        return candidate->type == core::NodeType::SPLAT && candidate->parent_id == sequence_id;
                    });
                    if (frame == visible.end())
                        return std::unexpected(LOC("scene.simplify_sequence_frame_unavailable"));
                    node = *frame;
                }
                if (!node || node->type != core::NodeType::SPLAT || !node->model)
                    return std::unexpected(LOCF(lichtfeld::Strings::Runtime::NO_SPLAT_NODE_NAMED, source_name));

                const auto* parent = scene.getNodeById(node->parent_id);
                if (parent && parent->type == core::NodeType::PLY_SEQUENCE && !scene.isNodeEffectivelyVisible(node->id))
                    return std::unexpected(LOC("scene.simplify_sequence_frame_unavailable"));
                if (node->model->temporal_time_range && !node->model->has_temporal_motion())
                    return std::unexpected(LOC("scene.simplify_temporal_motion_unavailable"));

                const auto input_count = static_cast<int64_t>(node->model->visible_count());
                const auto target_count = std::clamp<int64_t>(
                    static_cast<int64_t>(std::ceil(std::clamp(options.ratio, 0.0, 1.0) * static_cast<double>(input_count))),
                    int64_t{1},
                    std::max<int64_t>(int64_t{1}, input_count));
                return SimplifyCapture{
                    .model = std::make_unique<lfs::core::SplatData>(node->model->clone()),
                    .source_name = node->name,
                    .source_uuid = node->uuid,
                    .scene_epoch = splat_simplify_scene_epoch_,
                    .output_name = std::format("{}_{}", node->name, target_count),
                };
            });

        if (!capture) {
            LOG_ERROR("Splat simplify capture failed: {}", capture.error());
            const auto stage = LOC(lichtfeld::Strings::Runtime::TASK_FAILED);
            if (beginJob(splat_simplify_state_.job, JobType::SplatSimplify, stage)) {
                {
                    const std::lock_guard lock(splat_simplify_state_.mutex);
                    splat_simplify_state_.source_name = source_name;
                    splat_simplify_state_.output_name.clear();
                }
                jobs_.failed(splat_simplify_state_.job, capture.error(), stage);
                publishSplatSimplifyState();
            }
            return;
        }

        if (splat_simplify_state_.thread && splat_simplify_state_.thread->joinable()) {
            splat_simplify_state_.thread->join();
            splat_simplify_state_.thread.reset();
        }

        if (!beginJob(
                splat_simplify_state_.job,
                JobType::SplatSimplify,
                LOC(lichtfeld::Strings::Runtime::TASK_STARTING_ELLIPSIS))) {
            return;
        }
        splat_simplify_state_.completed.store(false);
        splat_simplify_state_.apply_pending.store(false);
        {
            const std::lock_guard lock(splat_simplify_state_.mutex);
            splat_simplify_state_.source_name = capture->source_name;
            splat_simplify_state_.source_uuid = capture->source_uuid;
            splat_simplify_state_.scene_epoch = capture->scene_epoch;
            splat_simplify_state_.output_name = capture->output_name;
            splat_simplify_state_.result.reset();
        }

        auto input = std::move(capture->model);
        auto opts = options;
        publishSplatSimplifyState();
        const auto job = splat_simplify_state_.job;
        splat_simplify_state_.thread.emplace([this, job, opts, input = std::move(input)](std::stop_token stop_token) mutable {
            jobs_.work(job);
            bool worker_cancelled = false;
            std::string worker_error;
            auto progress_cb = [this, job, &stop_token](const float progress, const std::string& stage) -> bool {
                if (stop_token.stop_requested() || jobs_.cancelRequested(job))
                    return false;
                jobs_.report(job, progress, stage);
                publishSplatSimplifyState();
                return true;
            };

            auto result = lfs::core::simplify_splats(*input, opts, progress_cb);
            if (result) {
                {
                    const std::lock_guard lock(splat_simplify_state_.mutex);
                    splat_simplify_state_.result = std::move(*result);
                }
                jobs_.report(
                    job, 1.0F, LOC(lichtfeld::Strings::Runtime::TASK_APPLYING));
                splat_simplify_state_.apply_pending.store(true, std::memory_order_release);
                publishSplatSimplifyState();
            } else {
                worker_cancelled =
                    jobs_.cancelRequested(job) ||
                    stop_token.stop_requested() ||
                    result.error() == "Cancelled";
                worker_error = worker_cancelled
                                   ? std::string{}
                                   : result.error();
                jobs_.report(
                    job, std::nullopt,
                    worker_cancelled ? LOC(lichtfeld::Strings::Runtime::TASK_CANCELLED)
                                     : LOC(lichtfeld::Strings::Runtime::TASK_FAILED),
                    worker_error);
                publishSplatSimplifyState();
            }
            jobs_.finishWork(
                job, worker_cancelled,
                worker_error);
            splat_simplify_state_.completed.store(true, std::memory_order_release);
            wakeMainThreadForAsyncWork();
        });
    }

    void AsyncTaskManager::pollSplatSimplifyCompletion() {
        if (splat_simplify_state_.apply_pending.exchange(false, std::memory_order_acq_rel)) {
            if (splat_simplify_state_.thread && splat_simplify_state_.thread->joinable()) {
                splat_simplify_state_.thread->join();
                splat_simplify_state_.thread.reset();
            }

            auto* const scene_manager = viewer_->getSceneManager();
            if (!scene_manager) {
                LOG_ERROR("Splat simplify: no scene manager");
                jobs_.failed(
                    splat_simplify_state_.job,
                    "No scene manager");
                splat_simplify_state_.completed.store(false);
                publishSplatSimplifyState();
                return;
            }

            std::unique_ptr<lfs::core::SplatData> result;
            core::Uuid source_uuid;
            uint64_t scene_epoch;
            std::string output_name;
            {
                const std::lock_guard lock(splat_simplify_state_.mutex);
                result = std::move(splat_simplify_state_.result);
                source_uuid = splat_simplify_state_.source_uuid;
                scene_epoch = splat_simplify_state_.scene_epoch;
                output_name = splat_simplify_state_.output_name;
            }

            // Validate at publication, including cancellation after the worker finished.
            // Names can change or be reused while the cloned input is being processed.
            const auto* source = scene_manager->getScene().getNodeByUuid(source_uuid);
            if (scene_epoch != splat_simplify_scene_epoch_ || !source ||
                source->type != core::NodeType::SPLAT ||
                jobs_.cancelRequested(splat_simplify_state_.job)) {
                jobs_.report(splat_simplify_state_.job, std::nullopt,
                             LOC(lichtfeld::Strings::Runtime::TASK_CANCELLED));
                jobs_.canceled(splat_simplify_state_.job);
                splat_simplify_state_.completed.store(false);
                publishSplatSimplifyState();
                return;
            }

            if (!result) {
                LOG_ERROR("Splat simplify: missing result payload");
                jobs_.failed(
                    splat_simplify_state_.job,
                    "Missing result payload");
                splat_simplify_state_.completed.store(false);
                publishSplatSimplifyState();
                return;
            }

            const auto added_name = scene_manager->addGeneratedSplatNode(std::move(result), source->name, output_name, true);
            if (added_name.empty()) {
                jobs_.failed(
                    splat_simplify_state_.job,
                    LOC(lichtfeld::Strings::Runtime::SIMPLIFIED_SPLAT_ADD_FAILED),
                    LOC(lichtfeld::Strings::Runtime::TASK_FAILED));
            } else {
                jobs_.report(
                    splat_simplify_state_.job,
                    1.0F, LOC(lichtfeld::Strings::Runtime::TASK_COMPLETE));
                jobs_.completed(
                    splat_simplify_state_.job);
            }
            splat_simplify_state_.completed.store(false);
            publishSplatSimplifyState();
            return;
        }

        if (!splat_simplify_state_.completed.load())
            return;

        if (splat_simplify_state_.thread && splat_simplify_state_.thread->joinable()) {
            splat_simplify_state_.thread->join();
            splat_simplify_state_.thread.reset();
        }
        splat_simplify_state_.completed.store(false);
        if (const auto state =
                jobs_.update(
                    splat_simplify_state_.job);
            state &&
            state->status ==
                JobStatus::CompletionPending) {
            if (state->worker_canceled) {
                jobs_.canceled(
                    splat_simplify_state_.job);
            } else if (!state->error.empty()) {
                jobs_.failed(
                    splat_simplify_state_.job,
                    state->error, state->stage);
            } else {
                jobs_.completed(
                    splat_simplify_state_.job);
            }
        }
        publishSplatSimplifyState();
    }

    void AsyncTaskManager::cancelSplatSimplify() {
        jobs_.requestCancel(
            splat_simplify_state_.job,
            LOC(lichtfeld::Strings::Runtime::TASK_CANCELLING));
        publishSplatSimplifyState();
        if (splat_simplify_state_.thread) {
            splat_simplify_state_.thread->request_stop();
        }
    }

    namespace {
        bool same_cropbox_points(const std::vector<glm::vec3>& first,
                                 const std::vector<glm::vec3>& second) {
            if (first.size() != second.size())
                return false;
            for (size_t index = 0; index < first.size(); ++index) {
                if (glm::length(first[index] - second[index]) > 1.e-5F)
                    return false;
            }
            return true;
        }

        std::vector<glm::vec3> cropbox_world_points(const core::Scene& scene,
                                                    const core::SceneNode& cropbox) {
            std::vector<glm::vec3> points;
            if (!cropbox.cropbox)
                return points;
            const auto& data = *cropbox.cropbox;
            const glm::mat4 transform = scene.getWorldTransform(cropbox.id);
            points.reserve(9);
            for (const float x : {data.min.x, data.max.x})
                for (const float y : {data.min.y, data.max.y})
                    for (const float z : {data.min.z, data.max.z})
                        points.push_back(glm::vec3(transform * glm::vec4{x, y, z, 1.0F}));
            points.push_back(glm::vec3(transform * glm::vec4{(data.min + data.max) * 0.5F, 1.0F}));
            return points;
        }
    } // namespace

    AsyncTaskManager::CameraSelectionState::CameraGeometry
    AsyncTaskManager::snapshotCameraSelectionGeometry(
        const core::Scene& scene, const core::SceneNode& node) {
        CameraSelectionState::CameraGeometry geometry{};
        if (!node.camera || !node.camera->has_image())
            return geometry;

        const auto rotation = node.camera->R().cpu().contiguous().to_vector();
        const auto translation = node.camera->T().cpu().contiguous().to_vector();
        geometry.focal_x = node.camera->focal_x();
        geometry.focal_y = node.camera->focal_y();
        geometry.center_x = node.camera->center_x();
        geometry.center_y = node.camera->center_y();
        geometry.width = static_cast<float>(node.camera->camera_width());
        geometry.height = static_cast<float>(node.camera->camera_height());
        // An undistorted camera's intrinsics are a pinhole's, whatever lens took its image.
        geometry.model = core::calibratedCameraModel(
            node.camera->camera_model_type(), node.camera->is_undistort_prepared());
        if (rotation.size() < 9 || translation.size() < 3 ||
            !std::isfinite(geometry.focal_x) || !std::isfinite(geometry.focal_y) ||
            geometry.focal_x <= 0.0F || geometry.focal_y <= 0.0F ||
            geometry.width <= 0.0F || geometry.height <= 0.0F) {
            return geometry;
        }

        glm::mat4 local_world_to_camera(1.0F);
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column)
                local_world_to_camera[column][row] = rotation[row * 3 + column];
            local_world_to_camera[3][row] = translation[row];
        }
        const glm::mat4 camera_to_world =
            scene.getWorldTransform(node.id) * glm::inverse(local_world_to_camera);
        geometry.world_to_camera = glm::inverse(camera_to_world);
        geometry.center = glm::vec3(camera_to_world[3]);
        geometry.forward = glm::normalize(
            glm::vec3(camera_to_world * glm::vec4{0.0F, 0.0F, 1.0F, 0.0F}));
        geometry.fov = core::computeCameraHalfFov(*node.camera);
        geometry.pose_valid =
            std::isfinite(geometry.center.x) && std::isfinite(geometry.center.y) &&
            std::isfinite(geometry.center.z) && std::isfinite(geometry.forward.x) &&
            std::isfinite(geometry.forward.y) && std::isfinite(geometry.forward.z);
        return geometry;
    }

    bool AsyncTaskManager::sameCameraSelectionGeometry(
        const CameraSelectionState::CameraGeometry& first,
        const CameraSelectionState::CameraGeometry& second) {
        // No operation reads an unusable camera, and its NaN values would never compare equal.
        if (!first.pose_valid && !second.pose_valid)
            return first.model == second.model;
        if (first.focal_x != second.focal_x || first.focal_y != second.focal_y ||
            first.center_x != second.center_x || first.center_y != second.center_y ||
            first.width != second.width || first.height != second.height ||
            first.model != second.model || first.pose_valid != second.pose_valid ||
            first.fov != second.fov) {
            return false;
        }
        for (glm::length_t column = 0; column < 4; ++column) {
            for (glm::length_t row = 0; row < 4; ++row) {
                if (first.world_to_camera[column][row] != second.world_to_camera[column][row])
                    return false;
            }
        }
        return true;
    }

    std::expected<JobHandle, lfs::Error> AsyncTaskManager::startCameraSelection(const CameraSelectionOptions options) {
        const auto selection_error = [](const std::string& message,
                                        const lfs::ErrorCode code = lfs::ErrorCode::FailedPrecondition) {
            return std::unexpected(lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::App,
                .user_message = message,
                .detection = LFS_SOURCE_SITE_CURRENT()}));
        };
        if (camera_selection_state_.thread && camera_selection_state_.thread->joinable()) {
            if (const auto prior = cameraSelectionStatus(); prior && prior->running())
                return selection_error(LOC("scene.camera_selection_already_running"));
            camera_selection_state_.thread->join();
            camera_selection_state_.thread.reset();
        }
        if (options.operation == CameraSelectionOperation::Blurry &&
            (!std::isfinite(options.sharpness_threshold) || options.sharpness_threshold < 0.0 || options.sharpness_threshold > 100.0))
            return selection_error(LOC("scene.camera_sharpness_threshold_invalid"));
        if (options.operation == CameraSelectionOperation::EveryN &&
            (options.every_n < 1 || options.every_n > 1'000'000)) {
            return selection_error(
                LOC("scene.camera_every_n_invalid"), lfs::ErrorCode::InvalidArgument);
        }
        if (!cameraSelectionSelectsNodes(options.operation)) {
            if (const auto* const trainer = viewer_->getTrainerManager();
                trainer && trainer->getState() == TrainingState::Starting) {
                return selection_error(LOC("scene.camera_training_starting_blocked"));
            }
        }
        auto* const manager = viewer_->getSceneManager();
        if (!manager || !viewer_->project_lifecycle_)
            return selection_error(LOC(lichtfeld::Strings::Runtime::SCENE_MANAGER_NOT_INITIALIZED));
        auto& scene = manager->getScene();
        const auto* group = scene.getNodeById(options.camera_group_id);
        if (!group || group->type != core::NodeType::CAMERA_GROUP)
            return selection_error(LOC("scene.camera_selection_group_required"));

        auto built = std::make_shared<CameraSelectionState::SelectionSnapshot>();
        built->document_epoch = viewer_->project_lifecycle_->documentEpoch();
        built->operation = options.operation;
        built->camera_group_uuid = group->uuid;
        const bool needs_geometry =
            options.operation == CameraSelectionOperation::Distinct ||
            options.operation == CameraSelectionOperation::CropBoxVisibility;
        const bool needs_image_path = options.operation == CameraSelectionOperation::Blurry;
        std::vector<std::shared_ptr<core::Camera>> cameras;
        built->records.reserve(group->children.size());
        if (needs_image_path)
            built->image_paths.reserve(group->children.size());
        if (needs_geometry)
            built->geometries.reserve(group->children.size());
        for (const core::NodeId child_id : group->children) {
            if (const auto* node = scene.getNodeById(child_id); node && node->type == core::NodeType::CAMERA && node->camera) {
                built->records.push_back({
                    .uuid = node->uuid,
                    .has_image = node->camera->has_image(),
                    .training_enabled = node->training_enabled,
                });
                if (needs_image_path)
                    built->image_paths.push_back(node->camera->image_path());
                if (needs_geometry)
                    built->geometries.push_back(snapshotCameraSelectionGeometry(scene, *node));
                if (options.operation == CameraSelectionOperation::EveryN)
                    cameras.push_back(node->camera);
            }
        }
        if (options.operation == CameraSelectionOperation::EveryN)
            built->camera_keys = manager->cameraGroupKeys(cameras);
        const auto* cropbox = scene.getNodeById(options.cropbox_id);
        if (options.operation == CameraSelectionOperation::CropBoxVisibility) {
            if (!cropbox || !cropbox->cropbox)
                return selection_error(LOC("scene.camera_selection_cropbox_required"));
            bool non_pinhole = false;
            for (size_t index = 0; index < built->records.size(); ++index) {
                if (built->records[index].has_image &&
                    built->geometries[index].model != core::CameraModelType::PINHOLE) {
                    non_pinhole = true;
                    break;
                }
            }
            if (non_pinhole) {
                if (!beginJob(camera_selection_state_.job, JobType::CameraSelection,
                              LOC(lichtfeld::Strings::Runtime::TASK_STARTING_ELLIPSIS)))
                    return selection_error(LOC("scene.camera_selection_already_running"));
                jobs_.failed(camera_selection_state_.job,
                             LOC("scene.camera_selection_pinhole_required"),
                             LOC(lichtfeld::Strings::Runtime::TASK_STARTING_ELLIPSIS));
                publishCameraSelectionState();
                return camera_selection_state_.job;
            }
            built->cropbox_points = cropbox_world_points(scene, *cropbox);
            built->cropbox_uuid = cropbox->uuid;
            built->cropbox_world_to_local = glm::inverse(scene.getWorldTransform(cropbox->id));
            built->cropbox_min = cropbox->cropbox->min;
            built->cropbox_max = cropbox->cropbox->max;
            built->has_cropbox = true;
        }
        if (!beginJob(camera_selection_state_.job, JobType::CameraSelection,
                      LOC(lichtfeld::Strings::Runtime::TASK_STARTING_ELLIPSIS)))
            return selection_error(LOC("scene.camera_selection_already_running"));
        const std::shared_ptr<const CameraSelectionState::SelectionSnapshot> snapshot = std::move(built);
        camera_selection_state_.completion.store(CameraSelectionState::Completion::Idle, std::memory_order_release);
        {
            const std::lock_guard lock(camera_selection_state_.mutex);
            if (camera_selection_state_.sharpness_epoch != snapshot->document_epoch) {
                camera_selection_state_.sharpness_scores.clear();
                camera_selection_state_.sharpness_epoch = snapshot->document_epoch;
            }
            camera_selection_state_.snapshot = snapshot;
            camera_selection_state_.selected_indices.clear();
        }
        publishCameraSelectionState();
        const auto job = camera_selection_state_.job;
        camera_selection_state_.thread.emplace([this, job, options, snapshot](std::stop_token stop) mutable {
            jobs_.work(job);
            std::vector<size_t> selected;
            std::string error;
            const auto count = snapshot->records.size();
            size_t scored = 0;
            size_t skipped = 0;
            const bool filters_missing_images =
                options.operation == CameraSelectionOperation::Random ||
                options.operation == CameraSelectionOperation::EveryN ||
                options.operation == CameraSelectionOperation::Distinct ||
                options.operation == CameraSelectionOperation::CropBoxVisibility;
            std::vector<size_t> candidate_indices;
            if (filters_missing_images) {
                candidate_indices.reserve(count);
                for (size_t index = 0; index < count; ++index) {
                    if (snapshot->records[index].has_image)
                        candidate_indices.push_back(index);
                    else
                        ++skipped;
                }
            }
            const auto append_candidates = [&](const std::vector<size_t>& candidate_selection) {
                for (const auto candidate_index : candidate_selection) {
                    if (candidate_index < candidate_indices.size())
                        selected.push_back(candidate_indices[candidate_index]);
                }
            };
            const auto score_image = [](const std::filesystem::path& path) -> std::optional<double> {
                try {
                    const auto [data, width, height, channels] = core::load_image(path);
                    const std::unique_ptr<unsigned char, decltype(&core::free_image)> pixels(data, &core::free_image);
                    return io::computeSharpnessScore(pixels.get(), width, height, io::SharpnessAlgorithm::COMBINED);
                } catch (const std::runtime_error&) {
                    std::error_code ec;
                    if (!core::native_fs::exists(path, ec) && (!ec || ec == std::errc::no_such_file_or_directory))
                        return std::nullopt;
                    throw;
                }
            };
            const auto cancelled = [&] { return stop.stop_requested() || jobs_.cancelRequested(job); };
            try {
                if (options.operation == CameraSelectionOperation::EnableAll) {
                    selected.resize(count);
                    std::iota(selected.begin(), selected.end(), size_t{0});
                } else if (options.operation == CameraSelectionOperation::Invert) {
                    for (size_t index = 0; index < count; ++index) {
                        if (cancelled())
                            break;
                        if (!snapshot->records[index].training_enabled)
                            selected.push_back(index);
                    }
                } else if (options.operation == CameraSelectionOperation::Blurry) {
                    std::vector<size_t> eligible;
                    for (size_t index = 0; index < count; ++index)
                        if (snapshot->records[index].training_enabled) {
                            if (snapshot->records[index].has_image)
                                eligible.push_back(index);
                            else
                                ++skipped;
                        }
                    std::vector<unsigned char> matches(eligible.size(), 0);
                    std::vector<std::optional<CameraSelectionState::SharpnessEntry>> fresh(eligible.size());
                    auto& scores = camera_selection_state_.sharpness_scores;
                    const auto read_stamp = [](const std::filesystem::path& path) -> std::optional<CameraSelectionState::SharpnessStamp> {
                        std::error_code ec;
                        const auto size = core::native_fs::file_size(path, ec);
                        if (ec)
                            return std::nullopt;
                        const auto modified = core::native_fs::last_write_time(path, ec);
                        if (ec)
                            return std::nullopt;
                        return CameraSelectionState::SharpnessStamp{size, modified};
                    };
                    std::mutex progress_mutex;
                    size_t completed = count - eligible.size();
                    const auto analyze = [&](const size_t item) {
                        if (cancelled())
                            return;
                        const size_t camera_index = eligible[item];
                        const auto& uuid = snapshot->records[camera_index].uuid;
                        const auto& image_path = snapshot->image_paths[camera_index];
                        const auto stamp = read_stamp(image_path);
                        const auto cached = std::as_const(scores).find(uuid);
                        std::optional<double> score;
                        if (stamp && cached != scores.cend() &&
                            cached->second.image_path == image_path && cached->second.stamp == *stamp) {
                            score = cached->second.score;
                        } else {
                            score = score_image(image_path);
                            if (score && stamp) {
                                if (read_stamp(image_path) != stamp)
                                    throw std::runtime_error(LOC("scene.camera_selection_stale"));
                                fresh[item].emplace(image_path, *stamp, *score);
                            }
                        }
                        matches[item] = score && *score < options.sharpness_threshold;
                        const std::lock_guard lock(progress_mutex);
                        if (score)
                            ++scored;
                        else
                            ++skipped;
                        jobs_.report(job, static_cast<float>(++completed) / static_cast<float>(count), LOC("scene.camera_selection_progress"));
                        publishCameraSelectionState();
                    };
                    if (eligible.size() > 1) {
                        // Bound simultaneous full-resolution decodes and reuse TBB's existing pool.
                        constexpr size_t MAX_CONCURRENT_BLURRY_IMAGES = 8;
                        const auto concurrency = static_cast<int>(std::min(MAX_CONCURRENT_BLURRY_IMAGES, eligible.size()));
                        tbb::task_arena arena(std::min(concurrency, tbb::info::default_concurrency()));
                        arena.execute([&] {
                            tbb::parallel_for(size_t{0}, eligible.size(), [&](const size_t item) {
                                // Nested image/scoring tasks must not admit another full decode on this thread.
                                tbb::this_task_arena::isolate([&] { analyze(item); });
                            });
                        });
                    } else if (!eligible.empty()) {
                        analyze(0);
                    }
                    for (size_t item = 0; item < eligible.size(); ++item) {
                        if (fresh[item])
                            scores.insert_or_assign(snapshot->records[eligible[item]].uuid, std::move(*fresh[item]));
                        if (matches[item])
                            selected.push_back(eligible[item]);
                    }
                } else if (options.operation == CameraSelectionOperation::Random) {
                    std::mt19937 generator{std::random_device{}()};
                    append_candidates(camera_selection::random(
                        candidate_indices.size(), options.percentage, generator));
                } else if (options.operation == CameraSelectionOperation::EveryN) {
                    std::vector<std::string> camera_keys;
                    camera_keys.reserve(candidate_indices.size());
                    for (const size_t index : candidate_indices)
                        camera_keys.push_back(snapshot->camera_keys[index]);
                    append_candidates(camera_selection::every_n_grouped(camera_keys, options.every_n, cancelled));
                } else if (options.operation == CameraSelectionOperation::Distinct) {
                    selected = camera_selection::distinct_ordered(
                        snapshot->geometries, candidate_indices, options.overlap, cancelled,
                        [&](const float progress) {
                            jobs_.report(job, progress, LOC(lichtfeld::Strings::Runtime::TASK_STARTING));
                        });
                } else if (options.operation == CameraSelectionOperation::CropBoxVisibility) {
                    if (snapshot->cropbox_points.empty())
                        error = LOC("scene.camera_selection_cropbox_required");
                    else
                        for (size_t candidate_index = 0;
                             candidate_index < candidate_indices.size(); ++candidate_index) {
                            if (cancelled())
                                break;
                            const auto index = candidate_indices[candidate_index];
                            if (camera_selection::crop_coverage(
                                    snapshot->geometries[index], snapshot->cropbox_points,
                                    snapshot->cropbox_world_to_local, snapshot->cropbox_min,
                                    snapshot->cropbox_max) >= std::clamp(options.coverage, 0.0F, 100.0F))
                                selected.push_back(index);
                            if ((candidate_index & 63U) == 0U)
                                jobs_.report(job, 0.9F * static_cast<float>(candidate_index) / std::max<size_t>(candidate_indices.size(), 1), LOC(lichtfeld::Strings::Runtime::TASK_STARTING));
                        }
                }
            } catch (const std::exception& exception) {
                const auto failure = lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::Internal,
                    .domain = lfs::ErrorDomain::App,
                    .user_message = LOC("selection.operation_failed_generic"),
                    .detail = exception.what(),
                    .detection = LFS_SOURCE_SITE_CURRENT()});
                error = std::string(failure.user_message());
                LOG_ERROR("{}", lfs::format_for_developer(failure));
            }
            const bool was_cancelled = cancelled();
            const bool has_results = options.operation != CameraSelectionOperation::Blurry || scored != 0;
            const bool ready = has_results && camera_selection::apply_if_ready(was_cancelled, !error.empty(), [&] {
                                   const std::lock_guard lock(camera_selection_state_.mutex);
                                   camera_selection_state_.selected_indices = std::move(selected);
                               });
            if (!was_cancelled && error.empty()) {
                jobs_.report(job, 1.0F, skipped ? LOCF("scene.camera_selection_images_skipped", skipped) : std::string{});
            }
            jobs_.finishWork(job, was_cancelled, error);
            camera_selection_state_.completion.store(
                ready ? CameraSelectionState::Completion::Apply : CameraSelectionState::Completion::Settle,
                std::memory_order_release);
            publishCameraSelectionState();
            wakeMainThreadForAsyncWork();
        });
        return job;
    }

    void AsyncTaskManager::pollCameraSelectionCompletion() {
        const auto completion = camera_selection_state_.completion.exchange(
            CameraSelectionState::Completion::Idle, std::memory_order_acq_rel);
        if (completion == CameraSelectionState::Completion::Idle)
            return;
        if (camera_selection_state_.thread && camera_selection_state_.thread->joinable()) {
            camera_selection_state_.thread->join();
            camera_selection_state_.thread.reset();
        }
        const auto worker_state = jobs_.update(camera_selection_state_.job);
        const std::string worker_stage = worker_state ? worker_state->stage : std::string{};
        if (completion == CameraSelectionState::Completion::Apply) {
            std::shared_ptr<const CameraSelectionState::SelectionSnapshot> snapshot;
            std::vector<size_t> selected_indices;
            {
                const std::lock_guard lock(camera_selection_state_.mutex);
                snapshot = camera_selection_state_.snapshot;
                selected_indices = camera_selection_state_.selected_indices;
            }
            auto* const manager = viewer_->getSceneManager();
            const bool cancel_requested = jobs_.cancelRequested(camera_selection_state_.job);
            bool valid = snapshot && manager && viewer_->project_lifecycle_ &&
                         viewer_->project_lifecycle_->documentEpoch() == snapshot->document_epoch &&
                         !cancel_requested;
            std::unordered_set<core::NodeId> selected;
            const bool select_nodes = snapshot && cameraSelectionSelectsNodes(snapshot->operation);
            if (valid) {
                const auto& scene = manager->getScene();
                const auto* group = scene.getNodeByUuid(snapshot->camera_group_uuid);
                std::vector<core::Uuid> current;
                if (!group || group->type != core::NodeType::CAMERA_GROUP)
                    valid = false;
                else {
                    current.reserve(group->children.size());
                    for (const core::NodeId child_id : group->children)
                        if (const auto* node = scene.getNodeById(child_id);
                            node && node->type == core::NodeType::CAMERA && node->camera) {
                            current.push_back(node->uuid);
                        }
                }
                if (snapshot->operation == CameraSelectionOperation::Blurry) {
                    const std::unordered_set<core::Uuid> current_set(
                        current.begin(), current.end());
                    valid = valid && current.size() == snapshot->records.size() &&
                            std::ranges::all_of(snapshot->records, [&](const auto& record) {
                                return current_set.contains(record.uuid);
                            });
                } else {
                    valid = valid && current.size() == snapshot->records.size();
                    for (size_t index = 0; valid && index < current.size(); ++index) {
                        if (current[index] != snapshot->records[index].uuid)
                            valid = false;
                    }
                }

                const bool compare_geometry =
                    snapshot->operation == CameraSelectionOperation::Distinct ||
                    snapshot->operation == CameraSelectionOperation::CropBoxVisibility;
                if (valid) {
                    for (size_t index = 0; index < snapshot->records.size(); ++index) {
                        const auto& record = snapshot->records[index];
                        const auto* const node = scene.getNodeByUuid(record.uuid);
                        if (!node || !node->camera) {
                            valid = false;
                            break;
                        }
                        if (node->training_enabled != record.training_enabled ||
                            node->camera->has_image() != record.has_image) {
                            valid = false;
                            break;
                        }
                        if (snapshot->operation == CameraSelectionOperation::Blurry &&
                            node->camera->image_path() != snapshot->image_paths[index]) {
                            valid = false;
                            break;
                        }
                        if (compare_geometry && record.has_image) {
                            const auto current_geometry = snapshotCameraSelectionGeometry(scene, *node);
                            if (!sameCameraSelectionGeometry(snapshot->geometries[index], current_geometry)) {
                                valid = false;
                                break;
                            }
                        }
                    }
                }
            }
            if (valid && snapshot->has_cropbox) {
                const auto* cropbox = manager->getScene().getNodeByUuid(snapshot->cropbox_uuid);
                valid = cropbox && cropbox->cropbox &&
                        same_cropbox_points(snapshot->cropbox_points, cropbox_world_points(manager->getScene(), *cropbox));
            }
            if (valid) {
                for (const size_t index : selected_indices) {
                    if (index >= snapshot->records.size()) {
                        valid = false;
                        break;
                    }
                    const auto* node = manager->getScene().getNodeByUuid(snapshot->records[index].uuid);
                    if (!node || node->type != core::NodeType::CAMERA) {
                        valid = false;
                        break;
                    }
                    selected.insert(node->id);
                }
            }
            if (cancel_requested) {
                jobs_.canceled(camera_selection_state_.job);
            } else if (!valid) {
                jobs_.failed(camera_selection_state_.job, LOC("scene.camera_selection_stale"),
                             std::string{});
            } else {
                const auto* group = manager->getScene().getNodeByUuid(snapshot->camera_group_uuid);
                if (select_nodes) {
                    manager->selectNodesById(std::vector<core::NodeId>(selected.begin(), selected.end()));
                    jobs_.completed(camera_selection_state_.job);
                } else {
                    const auto result = manager->setCameraGroupTrainingSelectionWithHistory(
                        group->id, selected);
                    if (!result) {
                        jobs_.failed(
                            camera_selection_state_.job,
                            std::string(result.error().user_message()), std::string{});
                    } else {
                        if (*result == SceneManager::CameraTrainingCommitOutcome::NoChange) {
                            const auto no_change = LOC("scene.camera_selection_no_change");
                            jobs_.report(
                                camera_selection_state_.job, 1.0F,
                                worker_stage.empty()
                                    ? no_change
                                    : std::format("{} {}", worker_stage, no_change));
                        }
                        jobs_.completed(camera_selection_state_.job);
                    }
                }
            }
            publishCameraSelectionState();
            return;
        }
        if (const auto state = jobs_.update(camera_selection_state_.job); state && state->status == JobStatus::CompletionPending) {
            if (state->worker_canceled)
                jobs_.canceled(camera_selection_state_.job);
            else if (!state->error.empty())
                jobs_.failed(camera_selection_state_.job, state->error, state->stage);
            else
                jobs_.completed(camera_selection_state_.job);
        }
        publishCameraSelectionState();
    }

    bool AsyncTaskManager::activeCameraSelectionMutatesTrainingMask() const {
        const auto state = jobs_.peek(camera_selection_state_.job);
        if (!state || !state->running())
            return false;
        const std::lock_guard lock(camera_selection_state_.mutex);
        return camera_selection_state_.snapshot &&
               !cameraSelectionSelectsNodes(camera_selection_state_.snapshot->operation);
    }

    void AsyncTaskManager::cancelCameraSelection() {
        if (const auto state = cameraSelectionStatus(); state && state->running())
            jobs_.requestCancel(camera_selection_state_.job, LOC(lichtfeld::Strings::Runtime::TASK_CANCELLING));
        publishCameraSelectionState();
        if (camera_selection_state_.thread)
            camera_selection_state_.thread->request_stop();
    }

} // namespace lfs::vis::gui
