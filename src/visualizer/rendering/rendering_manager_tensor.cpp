/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "metal_scene_upscaler.hpp"
#include "rendering_manager.hpp"
#include "rendering_manager_split_view.hpp"
#include "scene_temporal_frame_setup.hpp"
#include "tensor_scene_temporal_pipeline.hpp"

#include "core/camera.hpp"
#include "core/gpu_backend_fwd.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/training_manager.hpp"
#include "display_tensors.hpp"
#include "rendering/image_layout.hpp"
#include "rendering/model_renderability.hpp"
#include "scene/scene_manager.hpp"
#include "scene_renderer_factory.hpp"
#include "viewport_appearance_correction.hpp"
#include "viewport_request_builder.hpp"
#include "visualizer/scene_coordinate_utils.hpp"
#include "vksplat_shared_scratch_install.hpp"
#include "window/graphics_context.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <utility>

namespace lfs::vis {
    namespace {
        constexpr auto kTemporalCameraSettle = std::chrono::milliseconds(150);

        glm::ivec2 tensorImageSize(const lfs::core::Tensor& image) {
            const auto layout = lfs::rendering::detectImageLayout(image);
            return layout == lfs::rendering::ImageLayout::Unknown
                       ? glm::ivec2{0, 0}
                       : glm::ivec2{lfs::rendering::imageWidth(image, layout),
                                    lfs::rendering::imageHeight(image, layout)};
        }

        std::shared_ptr<lfs::core::Tensor> ensureGpuDisplayTensor(
            std::shared_ptr<lfs::core::Tensor> image) {
            if (!image || !image->is_valid())
                return {};
            if (image->device() == lfs::core::Device::GPU)
                return image;
            auto gpu = image->to(lfs::core::Device::GPU);
            return gpu.is_valid() ? std::make_shared<lfs::core::Tensor>(std::move(gpu)) : nullptr;
        }

        ViewportSplitPanel makeTensorSplitPanel(
            std::shared_ptr<lfs::core::Tensor> image,
            std::shared_ptr<lfs::core::Tensor> depth,
            const RenderTargetId target,
            const float start,
            const float end,
            const bool flip_y = false) {
            const glm::ivec2 size = image ? tensorImageSize(*image) : glm::ivec2{0, 0};
            const glm::vec2 clamp{
                size.x > 0 ? (static_cast<float>(size.x) - 0.5f) / static_cast<float>(size.x) : 1.0f,
                size.y > 0 ? (static_cast<float>(size.y) - 0.5f) / static_cast<float>(size.y) : 1.0f};
            return {.target = target,
                    .image = std::move(image),
                    .depth = std::move(depth),
                    .start_position = start,
                    .end_position = end,
                    .flip_y = flip_y,
                    .image_size = size,
                    .allocation_size = size,
                    .uv_scale = {1.0f, 1.0f},
                    .uv_clamp_max = clamp};
        }

        // Linear view depth drawn through `view`; parallel depth is signed.
        lfs::rendering::FrameMetadata tensorDepthMetadata(std::shared_ptr<lfs::core::Tensor> depth,
                                                          const lfs::rendering::FrameView& view,
                                                          const bool equirectangular = false) {
            const bool orthographic = view.orthographic && !equirectangular;
            const float near_plane = lfs::rendering::effectiveNearPlane(orthographic, view.near_plane);
            const float far_plane = lfs::rendering::effectiveFarPlane(view.far_plane);
            const std::size_t panels = depth ? 1 : 0;
            return {.viewer_backend = lfs::rendering::ViewerBackend::Metal,
                    .depth_panels = {lfs::rendering::FramePanelMetadata{.depth = std::move(depth),
                                                                        .near_plane = near_plane,
                                                                        .far_plane = far_plane,
                                                                        .orthographic = orthographic}},
                    .depth_panel_count = panels,
                    .valid = true,
                    .near_plane = near_plane,
                    .far_plane = far_plane,
                    .orthographic = orthographic};
        }

        ViewportDepthProjection depthProjection(const lfs::rendering::FramePanelMetadata& depth) {
            return {.near_plane = depth.near_plane, .far_plane = depth.far_plane, .orthographic = depth.orthographic};
        }

        SplitViewCpuPanelDesc cpuPanelDesc(const ViewportSplitPanel& panel) {
            return {.image = panel.image,
                    .start_position = panel.start_position,
                    .end_position = panel.end_position,
                    .normalize_x_to_panel = panel.normalize_x_to_panel,
                    .flip_y = panel.flip_y,
                    .uv_scale = panel.uv_scale,
                    .uv_clamp_max = panel.uv_clamp_max,
                    .texcoord_scale = panel.texcoord_scale,
                    .texcoord_offset = panel.texcoord_offset,
                    .spatial_filter = panel.spatial_filter,
                    .environment = panel.environment};
        }

        SplitViewCpuDesc cpuSplitViewDesc(const ViewportSplitView& split) {
            return {.loss_visualization = split.loss_visualization,
                    .exact_texel_sampling = split.exact_texel_sampling,
                    .left = cpuPanelDesc(split.left),
                    .right = cpuPanelDesc(split.right),
                    .split_position = split.split_position,
                    .content_rect = split.content_rect,
                    .coordinate_extent = split.coordinate_extent,
                    .background = split.background};
        }
    } // namespace

    std::shared_ptr<lfs::core::Tensor> RenderingManager::composeSplitViewCpu(
        const SplitViewCpuDesc& params, const glm::ivec2& output_size) {
        return composeSplitViewCpuImage(params, output_size);
    }

    float RenderingManager::trainingRefreshIntervalSec(const ViewRenderState& view) const {
        const double viewer_turn_ms =
            view.training_preview_turn_ms_.load(std::memory_order_relaxed);
        return static_cast<float>(std::max<double>(
            view.framerate_controller_.getSettings().training_frame_refresh_time_sec,
            idlePreviewIntervalSec(viewer_turn_ms) + viewer_turn_ms * 1e-3));
    }

    void RenderingManager::pollTrainingRefresh(const bool is_training,
                                               const int current_iteration) {
        std::lock_guard lock(views_mutex_);
        for (auto& [id, view] : view_states_) {
            if (!is_training)
                view->training_preview_turn_ms_.store(0.0, std::memory_order_relaxed);
            const auto dirty = view->frame_lifecycle_service_.handleTrainingRefresh(
                is_training, trainingRefreshIntervalSec(*view));
            if (!dirty)
                continue;
            view->last_training_preview_iteration_ = current_iteration;
            view->has_training_preview_iteration_ = is_training;
            view->training_refresh_dirty_.fetch_or(dirty, std::memory_order_relaxed);
            view->dirty_mask_.fetch_or(dirty, std::memory_order_relaxed);
        }
    }

    double RenderingManager::secondsUntilCameraSettle() const {
        std::lock_guard lock(views_mutex_);
        const auto now = std::chrono::steady_clock::now();
        double remaining = std::numeric_limits<double>::infinity();
        for (const auto& [id, view] : view_states_) {
            if (view->temporal_settle_pending_)
                remaining = std::min(remaining, std::max(0.0, std::chrono::duration<double>(
                                                                  view->temporal_settle_deadline_ - now)
                                                                  .count()));
        }
        return remaining;
    }

    bool RenderingManager::hasVulkanMeshItems() const {
        return !viewState(activeViewId()).viewport_meshes_.items.empty();
    }

    // The tensor compositor draws no camera effects.
    bool RenderingManager::hasViewportDepthOfFieldSource() const { return false; }

    void RenderingManager::pollParkedArenaRetry() {
        if (scene_renderer_ && scene_renderer_->takeRefinementRequest())
            markDirty(DirtyFlag::CAMERA, FrameReason::AsyncCompletion,
                      "tensor_renderer_refinement_ready");
        if (point_scene_renderer_ && point_scene_renderer_->takeRefinementRequest())
            markDirty(DirtyFlag::CAMERA, FrameReason::AsyncCompletion,
                      "tensor_renderer_refinement_ready");

        const auto now = std::chrono::steady_clock::now();
        std::vector<ViewId> settled_views;
        {
            std::lock_guard lock(views_mutex_);
            for (auto& [id, view] : view_states_) {
                if (!view->temporal_settle_pending_ || now < view->temporal_settle_deadline_)
                    continue;
                view->temporal_settle_pending_ = false;
                settled_views.push_back(id);
            }
        }
        for (const auto id : settled_views)
            markViewDirty(id, DirtyFlag::TEMPORAL, FrameReason::AsyncCompletion,
                          "temporal_convergence_idle");
    }

    bool RenderingManager::importUsesCombinedModel() const {
        return !splitViewUsesNodeComparison(getSettings().split_view_mode);
    }

    std::optional<std::string> RenderingManager::prepareImportRenderCheck(
        const RenderContext& context, const std::function<void()>& prepare_viewport) {
        beginImportRenderCheck(context.scene_manager->getScene().renderGeneration());
        import_render_preparing_ = true;
        auto result = renderFrame(RenderContext{
            .view = context.view,
            .viewport = context.viewport,
            .settings = context.settings,
            .screen_size_px = context.screen_size_px,
            .viewport_region = context.viewport_region,
            .scene_manager = context.scene_manager,
            .graphics_context = context.graphics_context,
            .preparing_import = true,
            .provisional_import_node = context.provisional_import_node,
        });
        import_render_preparing_ = false;
        import_render_result_ = result.rendered ? std::optional<std::string>{std::string{}}
                                                : std::optional<std::string>{"Metal tensor import validation did not render"};
        if (import_render_result_->empty() && prepare_viewport)
            prepare_viewport();
        return import_render_result_;
    }

    std::optional<std::string> RenderingManager::pollImportRenderCheck(
        const RenderContext& context, const std::function<void()>& prepare_viewport) {
        return prepareImportRenderCheck(context, prepare_viewport);
    }

    void RenderingManager::cancelImportRenderCheck() {
        import_render_check_ = false;
        import_render_preparing_ = false;
        import_render_result_.reset();
    }

    ViewportFrameResult RenderingManager::renderFrame(const RenderContext& context) {
        // Camera effects and off-axis captures compose in the Vulkan viewport only.
        if (context.offscreenCapture())
            return {.offscreen_unsupported = true};
        auto& view = viewState(context.view);
        if (context.graphics_context)
            last_graphics_context_ = context.graphics_context;

        glm::ivec2 size = context.viewport.frameBufferSize;
        glm::ivec2 top_left{0, 0};
        if (context.viewport_region) {
            size = {static_cast<int>(context.viewport_region->width),
                    static_cast<int>(context.viewport_region->height)};
            top_left = {static_cast<int>(context.viewport_region->x),
                        static_cast<int>(context.viewport_region->y)};
        }
        if (size.x <= 0 || size.y <= 0)
            return {.image = view.vulkan_viewport_image_,
                    .image_generation = view.vulkan_viewport_image_generation_,
                    .size = view.vulkan_viewport_image_size_};

        view.last_nonzero_viewport_size_ = size;
        view.framebuffer_viewport_rect_ = {.top_left = top_left, .size = size};
        // Same settings bookkeeping as the Vulkan manager: a settings change
        // re-renders the view, and the stale-view check compares against it.
        syncGTComparisonViewSettings(view, context.settings);
        if (!view.rendered_settings || view.rendered_settings->view() != context.settings.view() ||
            view.rendered_settings->scene() != context.settings.scene()) {
            view.dirty_mask_.fetch_or(DirtyFlag::ALL);
            view.rendered_settings = context.settings;
        }
        // Render-target identities are backend-neutral ownership tokens. Keep
        // their lazy/per-view lifetime contract even when an empty Metal frame
        // has no scene tensor to allocate yet.
        if (!view.main_render_target_.valid())
            view.main_render_target_ = render_targets_.allocate();
        if (!splitViewEnabled(context.settings.split_view_mode)) {
            if (view.tensor_temporal_pipeline_) {
                view.tensor_temporal_pipeline_->reset(TemporalViewId::SplitLeft);
                view.tensor_temporal_pipeline_->reset(TemporalViewId::SplitRight);
            }
            if (view.metal_scene_upscaler_) {
                view.metal_scene_upscaler_->reset(TemporalViewId::SplitLeft);
                view.metal_scene_upscaler_->reset(TemporalViewId::SplitRight);
            }
            view.split_view_ = {};
        }
        if (!context.scene_manager) {
            view.dirty_mask_.exchange(0, std::memory_order_acq_rel);
            clearViewportImageState(view, size);
            view.viewport_artifact_service_.clearViewportOutput();
            return {.size = size, .matches_viewport_extent = true, .rendered = true};
        }

        auto frame_settings = context.settings;
        const bool skybox_mode_changed = syncLearnedSkybox(context.scene_manager);
        const bool skybox_visible = context.scene_manager->learnedSkyboxVisible();
        std::shared_ptr<const std::filesystem::path> environment_map_path;
        std::shared_ptr<const lfs::core::SkyboxSHSnapshot> learned_skybox;
        {
            std::lock_guard lock(settings_mutex_);
            learned_skybox_visible_ = skybox_visible;
            environment_map_path = environment_map_path_;
            learned_skybox = skybox_visible ? learned_skybox_ : nullptr;
            if (skybox_mode_changed)
                frame_settings.environment_mode = settings_.environment_mode;
        }
        const bool has_learned_skybox = learned_skybox != nullptr;
        enforceProjectionBackend(frame_settings);
        const bool split_wipe_active = view.independent_panel_overrides_ && view.independent_panel_overrides_->wipe;
        const auto comparison_pair =
            splitViewUsesNodeComparison(frame_settings.split_view_mode)
                ? resolveNodeComparisonPair(context.scene_manager->getScene(), frame_settings.split_view_offset,
                                            frame_settings.split_view_left_node_id,
                                            frame_settings.split_view_right_node_id)
                : std::nullopt;
        const bool node_split_pairs_models = comparison_pair.has_value();
        // Comparison draws the owned node models, as the Vulkan viewer does. A
        // full snapshot would also concatenate them into a hidden combined copy.
        SceneRenderState scene_state =
            context.scene_manager->buildRenderState({.metadata_only = node_split_pairs_models});
        const bool is_training = context.scene_manager->hasDataset() && context.scene_manager->getTrainerManager() &&
                                 context.scene_manager->getTrainerManager()->isRunning();
        if (!is_training)
            applyTemporalPoseToSceneState(context.scene_manager, scene_state);
        // Explicit panel models are rendered without scene-wide meshes or selection isolation.
        if (view.independent_panel_overrides_) {
            scene_state.meshes.clear();
        } else {
            (void)applySelectionIsolation(*context.scene_manager, scene_state,
                                          frame_settings.isolate_selected_gaussians,
                                          frame_settings.split_view_mode);
        }
        const auto* model = scene_state.combined_model;
        const bool has_model = hasRenderableGaussians(model);
        const auto node_has_gaussians = [](const NodeComparisonNode& entry) {
            return entry.node && hasRenderableGaussians(entry.node->model.get());
        };
        const bool has_gaussians =
            has_model || (comparison_pair && (node_has_gaussians(comparison_pair->left) ||
                                              node_has_gaussians(comparison_pair->right)));
        const bool has_points = scene_state.point_cloud && scene_state.point_cloud->size() > 0;
        if (!has_model && !has_points && !node_split_pairs_models && scene_state.meshes.empty()) {
            if (view.tensor_temporal_pipeline_)
                view.tensor_temporal_pipeline_->resetAll();
            if (view.metal_scene_upscaler_)
                view.metal_scene_upscaler_->resetAll();
            view.temporal_convergence_.prepare(false, false);
            // An empty scene is still a completed render. Leaving its invalidation
            // pending makes the frame-demand ledger repaint forever at display rate.
            view.dirty_mask_.exchange(0, std::memory_order_acq_rel);
            clearViewportImageState(view, size);
            view.viewport_artifact_service_.clearViewportOutput();
            return {.size = size, .matches_viewport_extent = true, .rendered = true};
        }

        const auto requested_upscaler = sceneUpscalerBackendFromId(frame_settings.scene_upscaler)
                                            .value_or(SceneUpscalerBackend::Native);
        logSceneUpscalerRequest(view, frame_settings);
        const std::string runtime_config = frame_settings.scene_upscaler + ":" + frame_settings.scene_upscaler_preset;
        if (runtime_config != view.scene_upscaler_runtime_config_) {
            view.scene_upscaler_runtime_config_ = runtime_config;
            view.scene_upscaler_runtime_failed_ = false;
        }
        const auto reported_upscaler = sceneUpscalerRuntimeSelection(context.view);
        const bool reconstruction_runtime_ready =
            reported_upscaler.requested == requested_upscaler &&
            requested_upscaler != SceneUpscalerBackend::Native &&
            reported_upscaler.effective == requested_upscaler && !reported_upscaler.fellBack() &&
            !view.scene_upscaler_runtime_failed_;
        const bool split_active = splitViewEnabled(frame_settings.split_view_mode);
        const bool metalfx_requested = isMetalFxBackend(requested_upscaler);
        const bool spatial_requested = requested_upscaler == SceneUpscalerBackend::Spatial ||
                                       requested_upscaler == SceneUpscalerBackend::MetalFxSpatial;
        const bool temporal_requested = isTemporalSceneUpscaler(requested_upscaler);
        const bool temporal_split_supported = !split_active ||
                                              splitViewUsesNodeComparison(frame_settings.split_view_mode);
        const bool temporal_mode_supported = !frame_settings.equirectangular &&
                                             !frame_settings.apply_appearance_correction &&
                                             temporal_split_supported && has_gaussians &&
                                             !frame_settings.point_cloud_mode;
        const bool spatial_mode_supported = !metalfx_requested || !splitViewUsesGTComparison(frame_settings.split_view_mode);
        const bool built_in_reconstruction =
            (spatial_requested && spatial_mode_supported) ||
            (temporal_requested && temporal_mode_supported);
        const float scale = effectiveSceneRenderScale(
            frame_settings.render_scale, frame_settings.scene_upscaler_scale,
            built_in_reconstruction && reconstruction_runtime_ready);
        const glm::ivec2 render_size{
            std::max(static_cast<int>(std::lround(static_cast<float>(size.x) * scale)), 1),
            std::max(static_cast<int>(std::lround(static_cast<float>(size.y) * scale)), 1)};
        const DirtyMask frame_dirty = view.dirty_mask_.exchange(0, std::memory_order_acq_rel);
        const DirtyMask training_refresh_dirty =
            view.training_refresh_dirty_.exchange(0, std::memory_order_relaxed);
        const auto temporal_setup = prepareSceneTemporalFrame(
            view.temporal_convergence_,
            {.backend_requested = temporal_requested,
             .runtime_ready = reconstruction_runtime_ready,
             .projection_supported = true,
             .equirectangular = frame_settings.equirectangular,
             .appearance_correction = frame_settings.apply_appearance_correction,
             .split_supported = temporal_split_supported,
             .raster_supported = has_gaussians && !frame_settings.point_cloud_mode,
             .lod_results_ready = lod_controller_ && lod_controller_->hasReadyResults(),
             .lod_transition_active = lod_controller_ && lod_controller_->transitionActive(),
             .frame_dirty = frame_dirty,
             .training_refresh_dirty = training_refresh_dirty});
        if (!temporal_setup.eligible || temporal_setup.defer_convergence_until_idle)
            view.temporal_settle_pending_ = false;
        const auto complete_temporal_frame = [&] {
            if (!view.temporal_convergence_.completeSuccessfulFrame())
                return;
            if (temporal_setup.defer_convergence_until_idle) {
                view.temporal_settle_pending_ = true;
                view.temporal_settle_deadline_ =
                    std::chrono::steady_clock::now() + kTemporalCameraSettle;
                return;
            }
            view.temporal_settle_pending_ = false;
            requestViewFollowUp(view, DirtyFlag::TEMPORAL);
        };
        {
            std::lock_guard lock(settings_mutex_);
            view.scene_upscaler_mode_unsupported_ =
                temporal_setup.mode_unsupported ||
                (temporal_requested && !temporal_mode_supported) ||
                (spatial_requested && !spatial_mode_supported);
        }
        const std::uint64_t temporal_camera_cut_generation =
            view.temporal_camera_cut_generation_.load(std::memory_order_acquire);
        const bool temporal_camera_cut = temporal_camera_cut_generation !=
                                         view.consumed_temporal_camera_cut_generation_;
        if ((frame_dirty & (DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::BACKGROUND)) != 0) {
            if (++view.temporal_scene_revision_ == 0)
                ++view.temporal_scene_revision_;
        }

        // Stored orthographic scales refer to the on-screen viewport height.
        view.live_ortho_reference_height_.store(context.viewport.windowSize.y, std::memory_order_relaxed);
        const auto live_ortho_override = [](const Viewport& viewport) {
            return viewport.ortho_scale_override ? lfs::rendering::sanitizeOrthoScale(*viewport.ortho_scale_override)
                                                 : 0.0f;
        };
        view.live_ortho_scale_overrides_[0].store(live_ortho_override(context.viewport), std::memory_order_relaxed);
        view.live_ortho_scale_overrides_[1].store(live_ortho_override(view.split_view_service_.secondaryViewport()),
                                                  std::memory_order_relaxed);

        FrameContext frame_context{
            .viewport = context.viewport,
            .viewport_region = context.viewport_region,
            .scene_manager = context.scene_manager,
            .model = model,
            .scene_state = scene_state,
            .settings = frame_settings,
            .render_size = render_size,
            .viewport_pos = top_left,
            .ortho_reference_height = context.viewport.windowSize.y,
            .frame_dirty = frame_dirty,
            .training_active = is_training,
            .depth_window_drag_preview = depthWindowDragPreview(context.view),
            .has_learned_skybox = has_learned_skybox,
            .gaussian_selection_visible = gaussian_selection_visible_,
            .cursor_preview = view.viewport_overlay_service_.cursorPreview(),
            .gizmo = gizmo_state_,
            .hovered_camera_id = camera_interaction_service_.hoveredCameraId(),
            .current_camera_id = view.gt_comparison_camera_uid_ >= 0 ? view.gt_comparison_camera_uid_ : camera_interaction_service_.currentCameraId(),
            .current_camera_view_index = shownCameraViewIndex(view),
            .hovered_gaussian_id = view.viewport_overlay_service_.hoveredGaussianId(),
            .scene_jitter_pixels = temporal_setup.jitter_pixels,
        };
        configureSurfacePicking(frame_context, view.id);
        const auto render_started = std::chrono::steady_clock::now();
        if (!context.preparing_import) {
            const glm::vec2 screen_position = context.viewport_region
                                                  ? glm::vec2{context.viewport_region->x, context.viewport_region->y}
                                                  : glm::vec2{0.0f};
            const glm::vec2 screen_size = context.viewport_region
                                              ? glm::vec2{context.viewport_region->width, context.viewport_region->height}
                                              : glm::vec2{context.viewport.windowSize};
            const auto panels = buildSplitViewInteractionPanels(
                context.viewport, view.split_view_service_, frame_settings, split_wipe_active,
                screen_position, screen_size);
            view.viewport_interaction_context_.updatePickContext(panels);
        }

        if (!has_model && !has_points && !node_split_pairs_models) {
            // Meshes only: the compositor draws them over the background.
            view.dirty_mask_.exchange(0, std::memory_order_acq_rel);
            clearViewportImageState(view, size);
            view.viewport_artifact_service_.clearViewportOutput();
            view.viewport_environment_ = buildViewportEnvironment(
                frame_context, frame_settings, environmentBackgroundUsesTransparentViewerCompositing(frame_settings, has_learned_skybox), environment_map_path, learned_skybox);
            view.viewport_meshes_ = buildViewportMeshes(frame_context, frame_settings);
            return {.size = size, .matches_viewport_extent = true, .rendered = true};
        }

        std::shared_ptr<lfs::core::Tensor> image;
        std::shared_ptr<lfs::core::Tensor> depth;
        if (!context.graphics_context)
            return {.size = size};
        const auto keep_previous = [&](const std::string& error) -> ViewportFrameResult {
            LOG_ERROR("Metal scene render failed: {}", error);
            view.dirty_mask_.fetch_or(DirtyFlag::ALL, std::memory_order_relaxed);
            return {.image = view.vulkan_viewport_image_,
                    .image_generation = view.vulkan_viewport_image_generation_,
                    .size = view.vulkan_viewport_image_size_};
        };

        const SceneTemporalQuality reconstruction_quality =
            frame_settings.scene_upscaler_preset == "performance" ? SceneTemporalQuality::Performance : frame_settings.scene_upscaler_preset == "quality" ? SceneTemporalQuality::Quality
                                                                                                                                                          : SceneTemporalQuality::Balanced;
        const auto reconstruct = [&](std::shared_ptr<core::Tensor> color,
                                     std::shared_ptr<core::Tensor> depth,
                                     const core::SplatData* panel_model,
                                     const rendering::FrameView& panel_view,
                                     TemporalViewId identity, glm::ivec2 output_extent)
            -> lfs::Result<std::shared_ptr<core::Tensor>> {
            if (!reconstruction_runtime_ready || (!(spatial_requested && spatial_mode_supported) && !temporal_setup.eligible))
                return color;
            std::uint64_t generation = reinterpret_cast<std::uintptr_t>(panel_model);
            const auto mix = [&](std::uint64_t value) {
                generation ^= value + 0x9e3779b97f4a7c15ull + (generation << 6) + (generation >> 2);
            };
            if (panel_model) {
                mix(panel_model->size());
                mix(panel_model->param_layout_generation());
            }
            mix(view.temporal_scene_revision_);
            const TensorSceneTemporalRequest request{
                .view = identity,
                .color = color,
                .depth = depth,
                .frame = {.view = panel_view, .output_extent = output_extent, .jitter = panel_view.orthographic ? glm::vec2(0) : temporalJitterNdc(temporal_setup.jitter_pixels, panel_view.size), .render_scale = scale, .scene_generation = generation, .backend_key = (static_cast<std::uint64_t>(requested_upscaler) << 32) | (static_cast<std::uint64_t>(reconstruction_quality) + 1), .camera_cut = temporal_camera_cut},
                .render_extent = panel_view.size,
                .output_extent = output_extent,
                .settings = sceneTemporalQualitySettings(reconstruction_quality)};
            if (metalfx_requested) {
                if (!view.metal_scene_upscaler_)
                    view.metal_scene_upscaler_ = std::make_shared<MetalSceneUpscaler>();
                auto resolved = view.metal_scene_upscaler_->resolve(requested_upscaler, request);
                if (!resolved) {
                    view.scene_upscaler_runtime_failed_ = true;
                    return std::move(resolved).error();
                }
                return std::move(resolved->color);
            }
            if (!view.tensor_temporal_pipeline_)
                view.tensor_temporal_pipeline_ = std::make_shared<TensorSceneTemporalPipeline>(core::GpuBackend::Metal);
            if (spatial_requested) {
                view.tensor_temporal_pipeline_->reset(identity);
                return view.tensor_temporal_pipeline_->spatial(color, panel_view.size, output_extent);
            }
            auto resolved = view.tensor_temporal_pipeline_->resolve(request);
            if (!resolved) {
                view.scene_upscaler_runtime_failed_ = true;
                return std::move(resolved).error();
            }
            return std::move(resolved->color);
        };
        if (!temporal_setup.eligible) {
            if (view.tensor_temporal_pipeline_)
                view.tensor_temporal_pipeline_->resetAll();
            if (view.metal_scene_upscaler_)
                view.metal_scene_upscaler_->resetAll();
        }

        const auto render_point_source =
            [&](const lfs::rendering::PointCloudRenderRequest& pc_request, const RenderTargetId target,
                const lfs::core::Tensor& positions, const lfs::core::Tensor& colors,
                const lfs::core::PointCloud* standalone, const lfs::core::SplatData* deleted_source)
            -> std::expected<SceneRenderer::OutputTensors, std::string> {
            auto request = buildPointSceneRequest(pc_request, frame_settings);
            request.positions = &positions;
            request.colors = &colors;
            const std::uint64_t content_revision = pointCloudContentRevision(pc_request, standalone);
            request.positions_revision = content_revision;
            request.colors_revision = content_revision;
            request.dirty_ranges = pc_request.scene.dirty_ranges;
            request.force_full_upload = pc_request.scene.force_full_upload;
            if (deleted_source && deleted_source->has_deleted_mask() && deleted_source->deleted_mask_matches_size()) {
                request.deleted_mask = &deleted_source->deleted();
                request.deleted_mask_revision = deleted_source->deleted_mask_version();
            }
            request.selection_revision = point_cloud_preview_selection_revision_.load(std::memory_order_relaxed);
            request.preview_selection_revision = request.selection_revision;
            request.synchronize_output = context.preparing_import;
            if (!point_scene_renderer_)
                point_scene_renderer_ = createPointSceneRenderer(*context.graphics_context);
            auto rendered = point_scene_renderer_->render(request, target);
            if (!rendered)
                return std::unexpected(rendered.error());
            auto outputs = point_scene_renderer_->readOutputTensors(target);
            if (!outputs)
                return std::unexpected(lfs::format_for_developer(outputs.error()));
            return std::move(*outputs);
        };
        constexpr float SH_C0 = 0.28209479177387814f;
        const bool splats_as_points = frame_settings.point_cloud_mode && has_model;
        const bool several_point_clouds = !splats_as_points && scene_state.point_cloud_model_transforms.size() > 1;
        // Points draw the dataset cloud, or the splat centers in point-cloud mode.
        // The main view and the GT comparison panel render them the same way.
        const auto render_point_scene =
            [&](const lfs::rendering::PointCloudRenderRequest& pc_request, const RenderTargetId target)
            -> std::expected<SceneRenderer::OutputTensors, std::string> {
            // Edits write splat data in place behind the same tensor pointers; each one
            // advances point_cloud_data_revision_ (markDirty with SPLATS).
            const std::uint64_t data_revision = point_cloud_data_revision_.load(std::memory_order_relaxed);
            lfs::core::Tensor splat_positions;
            const lfs::core::Tensor* positions = nullptr;
            const lfs::core::Tensor* colors = nullptr;
            if (splats_as_points) {
                const auto& sh0 = model->sh0_raw();
                const void* sh0_key = sh0.is_valid() ? sh0.data_ptr() : nullptr;
                const std::size_t sh0_count = sh0.is_valid() ? static_cast<std::size_t>(sh0.size(0)) : 0;
                if (sh0_key != point_cloud_colors_cache_key_ || sh0_count != point_cloud_colors_cache_size_ ||
                    data_revision != point_cloud_colors_cache_revision_ || !point_cloud_colors_cache_.is_valid()) {
                    point_cloud_colors_cache_ = (sh0.slice(1, 0, 1).squeeze(1) * SH_C0 + 0.5f).clamp(0.0f, 1.0f);
                    point_cloud_colors_cache_key_ = sh0_key;
                    point_cloud_colors_cache_size_ = sh0_count;
                    point_cloud_colors_cache_revision_ = data_revision;
                }
                splat_positions = model->get_means();
                positions = &splat_positions;
                colors = &point_cloud_colors_cache_;
            } else {
                positions = &scene_state.point_cloud->means;
                colors = &scene_state.point_cloud->colors;
            }
            return render_point_source(pc_request, target, *positions, *colors,
                                       splats_as_points ? nullptr : scene_state.point_cloud,
                                       splats_as_points ? model : nullptr);
        };
        const auto point_cloud_transforms = [&]() {
            return splats_as_points       ? scene_state.model_transforms
                   : several_point_clouds ? scene_state.point_cloud_model_transforms
                                          : std::vector<glm::mat4>{scene_state.point_cloud_transform};
        };
        const auto build_point_scene_request = [&](const FrameContext& panel_context, const glm::ivec2 panel_size,
                                                   const std::vector<glm::mat4>& transforms) {
            auto request = buildPointCloudRenderRequest(panel_context, panel_size, transforms);
            if (several_point_clouds) {
                request.scene.transform_indices = scene_state.point_cloud_transform_indices;
                request.scene.node_visibility_mask = scene_state.point_cloud_visibility_mask;
                request.scene.dirty_ranges = &scene_state.point_cloud_dirty_ranges;
                request.scene.data_revision = scene_state.point_cloud_revision;
                request.scene.force_full_upload = scene_state.point_cloud_force_full_upload;
            }
            return request;
        };

        // A comparison without two comparable nodes shows the whole scene.
        const bool draw_split = splitViewEnabled(frame_settings.split_view_mode) &&
                                (node_split_pairs_models || !splitViewUsesNodeComparison(frame_settings.split_view_mode));
        if (draw_split) {
            if (view.tensor_temporal_pipeline_)
                view.tensor_temporal_pipeline_->reset(TemporalViewId::Main);
            if (view.metal_scene_upscaler_)
                view.metal_scene_upscaler_->reset(TemporalViewId::Main);
            if (!view.split_left_render_target_.valid())
                view.split_left_render_target_ = render_targets_.allocate();
            if (!view.split_right_render_target_.valid())
                view.split_right_render_target_ = render_targets_.allocate();

            struct PanelOutput {
                std::shared_ptr<lfs::core::Tensor> image;
                std::shared_ptr<lfs::core::Tensor> depth;
                lfs::rendering::FrameMetadata metadata;
            };
            const auto render_panel = [&](const lfs::core::SplatData& panel_model,
                                          SceneRenderState panel_state,
                                          const glm::ivec2 panel_size,
                                          const RenderTargetId target,
                                          const std::optional<GTRenderCamera>& camera = std::nullopt,
                                          const std::optional<SplitViewPanelId> panel_id = std::nullopt,
                                          const glm::ivec2 subregion_origin = {0, 0},
                                          const glm::ivec2 subregion_full_size = {0, 0},
                                          const Viewport* const panel_viewport = nullptr,
                                          const bool transparent_background = false)
                -> std::expected<PanelOutput, std::string> {
                FrameContext panel_context = frame_context;
                panel_context.model = &panel_model;
                panel_context.scene_state = std::move(panel_state);
                panel_context.render_size = panel_size;
                panel_context.scene_jitter_pixels = {};
                auto request = panel_id && subregion_full_size.x > 0 && subregion_full_size.y > 0
                                   ? buildNodeComparisonRenderRequest(
                                         panel_context, panel_size, context.viewport,
                                         *panel_id, subregion_full_size)
                                   : buildViewportRenderRequest(
                                         panel_context, panel_size, panel_viewport, panel_id,
                                         subregion_origin, subregion_full_size);
                if (camera)
                    applyGTComparisonRenderCamera(request.frame_view, request.equirectangular, *camera);
                if (transparent_background)
                    request.transparent_background = true;
                const auto temporal_panel_view = request.frame_view;
                if (panel_id && temporal_setup.eligible)
                    request.frame_view = applySceneViewJitter(temporal_panel_view, temporal_setup.jitter_pixels);
                request.raster_backend =
                    lfs::rendering::normalizeViewerRasterBackend(request.raster_backend, request.gut);
                request.gut = lfs::rendering::isGutBackend(request.raster_backend);
                std::vector<std::uint32_t> lod_touched_chunks;
                prepareLodRequest(frame_settings, &panel_model, request, lod_touched_chunks);
                if (!scene_renderer_)
                    scene_renderer_ = createSceneRenderer(*context.graphics_context);
                auto rendered = scene_renderer_->render(panel_model, request, true, target);
                if (!rendered)
                    return std::unexpected(rendered.error());
                noteLodPageGeneration(rendered->lod_page_generation);
                if (rendered->lod_streaming_active)
                    requestViewFollowUp(view, DirtyFlag::CAMERA);
                auto outputs = scene_renderer_->readOutputTensors(target);
                if (!outputs)
                    return std::unexpected(lfs::format_for_developer(outputs.error()));
                auto metadata = tensorDepthMetadata(outputs->depth, request.frame_view, request.equirectangular);
                auto color = std::move(outputs->color);
                if (panel_id && splitViewUsesNodeComparison(frame_settings.split_view_mode)) {
                    const auto native_layouts = makeNodeComparisonPanelLayouts(size.x, frame_settings.split_position);
                    const auto panel_index = *panel_id == SplitViewPanelId::Left ? 0u : 1u;
                    auto resolved = reconstruct(color, outputs->depth, &panel_model,
                                                temporal_panel_view,
                                                panel_index == 0 ? TemporalViewId::SplitLeft : TemporalViewId::SplitRight,
                                                {std::max(native_layouts[panel_index].panel.width, 1), size.y});
                    if (!resolved)
                        return std::unexpected(lfs::format_for_developer(resolved.error()));
                    color = std::move(*resolved);
                }
                return PanelOutput{std::move(color), std::move(outputs->depth), std::move(metadata)};
            };
            const auto publish_split = [&](ViewportSplitView split,
                                           lfs::rendering::FrameMetadata metadata,
                                           SplitViewInfo info,
                                           std::optional<GTPresentedView> gt_view = std::nullopt,
                                           ViewportMeshPassDesc meshes = {}) {
                if (environmentBackgroundUsesTransparentViewerCompositing(frame_settings, has_learned_skybox)) {
                    const auto environment = buildViewportEnvironment(frame_context, frame_settings, true, environment_map_path, learned_skybox);
                    split.left.environment = environment;
                    split.right.environment = environment;
                    if (splitViewUsesIndependentPanels(frame_settings.split_view_mode) && !split_wipe_active) {
                        // Each panel shows the sky through its own camera and aspect ratio.
                        aimViewportEnvironment(split.left.environment,
                                               frame_context.makeFrameView(context.viewport, split.left.image_size));
                        aimViewportEnvironment(split.right.environment,
                                               frame_context.makeFrameView(view.split_view_service_.secondaryViewport(),
                                                                           split.right.image_size));
                    }
                }
                view.split_view_ = std::move(split);
                ++view.split_view_image_generation_;
                view.vulkan_viewport_image_ = view.split_view_.left.image;
                view.viewport_depth_image_ = view.split_view_.left.depth;
                view.viewport_depth_projection_ = depthProjection(metadata.depth_panels[0]);
                view.vulkan_viewport_image_size_ = size;
                view.vulkan_viewport_image_alloc_size_ = size;
                view.vulkan_viewport_coordinate_size_ = size;
                view.vulkan_viewport_image_flip_y_ = false;
                view.vulkan_gt_comparison_content_size_ =
                    splitViewUsesGTComparison(frame_settings.split_view_mode)
                        ? glm::ivec2{view.split_view_.content_rect.z, view.split_view_.content_rect.w}
                        : glm::ivec2{0, 0};
                view.vulkan_gt_comparison_selection_view_ = std::move(gt_view);
                FrameResources resources{.split_view_executed = true, .split_info = std::move(info)};
                view.split_view_service_.updateInfo(resources);
                const auto capture = view.split_view_;
                view.viewport_artifact_service_.setLazyCapture(
                    [capture, size] { return composeSplitViewCpuImage(cpuSplitViewDesc(capture), size); },
                    metadata, size);
                view.viewport_environment_ = view.split_view_.left.environment;
                view.viewport_meshes_ = std::move(meshes);
                initialized_ = true;
                return ViewportFrameResult{
                    .image = view.split_view_.left.image,
                    .image_generation = view.split_view_image_generation_,
                    .split_left_image_generation = view.split_view_image_generation_,
                    .size = view.split_view_.left.image_size,
                    .alloc_size = view.split_view_.left.allocation_size,
                    .matches_viewport_extent = true,
                    .rendered = true,
                    .split_right_image = view.split_view_.right.image,
                    .split_right_image_generation = view.split_view_image_generation_,
                    .split_right_size = view.split_view_.right.image_size};
            };

            if (splitViewUsesNodeComparison(frame_settings.split_view_mode)) {
                const auto& scene = context.scene_manager->getScene();
                const auto& left_node = comparison_pair->left;
                const auto& right_node = comparison_pair->right;
                const auto renderable = [](const NodeComparisonNode& entry) {
                    if (!entry.node)
                        return false;
                    return entry.node->type != core::NodeType::SPLAT || hasRenderableGaussians(entry.node->model.get());
                };
                if (!renderable(left_node) || !renderable(right_node))
                    return keep_previous("Node comparison render slots are unavailable");
                const auto layouts = makeNodeComparisonPanelLayouts(render_size.x, frame_settings.split_position);
                const auto output_layouts = makeNodeComparisonPanelLayouts(size.x, frame_settings.split_position);
                // A mesh side renders no Gaussians: its panel is the background
                // and the mesh pass draws the mesh into that side only.
                const glm::vec4 background{
                    frame_settings.background_color,
                    environmentBackgroundUsesTransparentViewerCompositing(frame_settings, has_learned_skybox) ? 0.0f : 1.0f};
                if (!mesh_only_split_background_ ||
                    glm::any(glm::notEqual(mesh_only_split_background_color_, background))) {
                    mesh_only_split_background_ = ensureGpuDisplayTensor(std::make_shared<lfs::core::Tensor>(
                        lfs::core::Tensor::from_vector({background.r, background.g, background.b, background.a},
                                                       {4, 1, 1}, lfs::core::Device::CPU)));
                    mesh_only_split_background_color_ = background;
                }
                const auto render_side = [&](const NodeComparisonNode& entry, const std::size_t index,
                                             const SplitViewPanelId panel_id, const RenderTargetId target)
                    -> std::expected<PanelOutput, std::string> {
                    const auto* node = entry.node;
                    // Raw PLY clouds, and every splat side in point-cloud mode, draw as points
                    // through the full-viewport camera; the panel keeps this side's columns.
                    if (node->point_cloud ||
                        (node->model && (node->point_cloud_source || frame_settings.point_cloud_mode))) {
                        const bool reconstructed = reconstruction_runtime_ready && (spatial_requested || temporal_setup.eligible);
                        const auto& layout = reconstructed ? output_layouts[index] : layouts[index];
                        const glm::ivec2 full_size = reconstructed ? size : render_size;
                        const std::vector<glm::mat4> transforms{scene_coords::nodeVisualizerWorldTransform(scene, node->id)};
                        FrameContext panel_context = frame_context;
                        panel_context.render_size = full_size;
                        panel_context.scene_jitter_pixels = {};
                        const auto pc_request = buildPointCloudNodeRenderRequest(panel_context, scene, *node, full_size, transforms);
                        lfs::core::Tensor colors;
                        if (!node->point_cloud)
                            colors = (node->model->sh0_raw().slice(1, 0, 1).squeeze(1) * SH_C0 + 0.5f).clamp(0.0f, 1.0f);
                        const lfs::core::Tensor means = node->point_cloud ? lfs::core::Tensor{} : node->model->get_means();
                        auto outputs = node->point_cloud
                                           ? render_point_source(pc_request, target, node->point_cloud->means, node->point_cloud->colors,
                                                                 node->point_cloud.get(), nullptr)
                                           : render_point_source(pc_request, target, means, colors, nullptr, node->model.get());
                        if (!outputs)
                            return std::unexpected(outputs.error());
                        const auto columns = [&](const std::shared_ptr<lfs::core::Tensor>& full) {
                            if (!full)
                                return full;
                            const auto begin = static_cast<size_t>(std::clamp(layout.panel.x, 0, full_size.x - 1));
                            const auto end = std::min(begin + static_cast<size_t>(std::max(layout.panel.width, 1)),
                                                      static_cast<size_t>(full_size.x));
                            return std::make_shared<lfs::core::Tensor>(full->slice(1, begin, end).contiguous());
                        };
                        auto depth = columns(outputs->depth);
                        auto metadata = tensorDepthMetadata(depth, pc_request.frame_view);
                        return PanelOutput{.image = columns(outputs->color), .depth = std::move(depth), .metadata = std::move(metadata)};
                    }
                    if (node->type != core::NodeType::SPLAT)
                        return PanelOutput{.image = mesh_only_split_background_,
                                           .metadata = tensorDepthMetadata(nullptr, frame_context.makeFrameView(),
                                                                           frame_settings.equirectangular)};
                    SceneRenderState state = scene_state;
                    scopeSceneRenderStateToVisibleSplatNode(
                        state, scene, *entry.node, entry.splat_slot ? static_cast<int>(*entry.splat_slot) : -1,
                        scene_coords::nodeVisualizerWorldTransform(scene, entry.node->id));
                    return render_panel(*entry.node->model, std::move(state),
                                        {std::max(layouts[index].panel.width, 1), render_size.y},
                                        target, std::nullopt, panel_id,
                                        {layouts[index].panel.x, 0}, size);
                };
                auto left = render_side(left_node, 0, SplitViewPanelId::Left, view.split_left_render_target_);
                auto right = render_side(right_node, 1, SplitViewPanelId::Right, view.split_right_render_target_);
                if (!left || !right) {
                    return keep_previous(std::format(
                        "Node comparison panel rendering failed (left: {}; right: {})",
                        left ? "ok" : left.error(), right ? "ok" : right.error()));
                }
                ViewportSplitView split{
                    .enabled = true,
                    .left = makeTensorSplitPanel(std::move(left->image), std::move(left->depth),
                                                 view.split_left_render_target_,
                                                 layouts[0].panel.start_position,
                                                 layouts[0].panel.end_position),
                    .right = makeTensorSplitPanel(std::move(right->image), std::move(right->depth),
                                                  view.split_right_render_target_,
                                                  layouts[1].panel.start_position,
                                                  layouts[1].panel.end_position),
                    .split_position = frame_settings.split_position,
                    .content_rect = {0, 0, render_size.x, render_size.y},
                    .coordinate_extent = render_size,
                    .background = frame_settings.background_color};
                if (reconstruction_runtime_ready && (spatial_requested || temporal_setup.eligible)) {
                    split.content_rect = {0, 0, size.x, size.y};
                    split.coordinate_extent = size;
                    split.left.texcoord_scale = output_layouts[0].texcoord_scale;
                    split.left.texcoord_offset = output_layouts[0].texcoord_offset;
                    split.right.texcoord_scale = output_layouts[1].texcoord_scale;
                    split.right.texcoord_offset = output_layouts[1].texcoord_offset;
                } else {
                    split.left.texcoord_scale = layouts[0].texcoord_scale;
                    split.left.texcoord_offset = layouts[0].texcoord_offset;
                    split.right.texcoord_scale = layouts[1].texcoord_scale;
                    split.right.texcoord_offset = layouts[1].texcoord_offset;
                }
                // Each side draws only its own mesh through the full-viewport camera.
                auto meshes = buildViewportMeshes(frame_context, frame_settings);
                if (!meshes.items.empty()) {
                    const ViewportMeshPanel panel{.view_projection = meshes.view_projection,
                                                  .camera_position = meshes.camera_position,
                                                  .camera_backward = meshes.camera_backward,
                                                  .full_viewport_projection = true,
                                                  .orthographic = meshes.orthographic};
                    meshes.panels = {panel, panel};
                    meshes.panels[0].end_position = std::clamp(frame_settings.split_position, 0.0f, 1.0f);
                    meshes.panels[1].start_position = meshes.panels[0].end_position;
                    for (auto& item : meshes.items)
                        item.panel_mask = (item.mesh == left_node.mesh ? 1u : 0u) |
                                          (item.mesh == right_node.mesh ? 2u : 0u);
                }
                view.consumed_temporal_camera_cut_generation_ = temporal_camera_cut_generation;
                complete_temporal_frame();
                return publish_split(
                    std::move(split), makeSplitMetadata(left->metadata, right->metadata, frame_settings.split_position),
                    {.enabled = true,
                     .mode_label = "Split View",
                     .detail_label = std::format("{} | {}", left_node.node->name, right_node.node->name),
                     .left_name = left_node.node->name,
                     .right_name = right_node.node->name},
                    std::nullopt, std::move(meshes));
            }

            auto& scene = context.scene_manager->getScene();
            if (splitViewUsesIndependentPanels(frame_settings.split_view_mode)) {
                // Align Models shows two models, or one model from two cameras, side by side.
                const auto layouts = view.split_view_service_.panelLayouts(frame_settings, render_size.x);
                if (!layouts)
                    return keep_previous("The two-camera view has no room for its panels");
                const std::array<const Viewport*, 2> viewports{
                    &context.viewport,
                    split_wipe_active ? &context.viewport : &view.split_view_service_.secondaryViewport()};
                // The wipe clips two full projections at presentation time.
                const auto panel_extent = [&](const std::size_t index) {
                    return split_wipe_active ? render_size
                                             : glm::ivec2{std::max((*layouts)[index].width, 1), render_size.y};
                };
                const auto render_side = [&](const SplitViewPanelId panel_id, const RenderTargetId target)
                    -> std::expected<PanelOutput, std::string> {
                    const auto index = splitViewPanelIndex(panel_id);
                    const glm::ivec2 panel_size = panel_extent(index);
                    if (splats_as_points || !has_model) {
                        FrameContext panel_context = frame_context;
                        panel_context.render_size = panel_size;
                        const auto transforms = point_cloud_transforms();
                        auto pc_request = build_point_scene_request(panel_context, panel_size, transforms);
                        pc_request.frame_view = panel_context.makeFrameView(*viewports[index], panel_size);
                        auto outputs = render_point_scene(pc_request, target);
                        if (!outputs)
                            return std::unexpected(outputs.error());
                        auto metadata = tensorDepthMetadata(outputs->depth, pc_request.frame_view);
                        return PanelOutput{std::move(outputs->color), std::move(outputs->depth), std::move(metadata)};
                    }
                    SceneRenderState state = scene_state;
                    if (view.independent_panel_overrides_) {
                        const auto& overrides = view.independent_panel_overrides_->panels[index];
                        std::vector<bool> visible(state.model_transforms.size(), false);
                        for (const auto& slot : scene.getVisibleSplatNodeSlots()) {
                            if (!slot.node || slot.slot_index >= state.model_transforms.size())
                                continue;
                            visible[slot.slot_index] = std::ranges::contains(overrides.visible_nodes, slot.node->uuid);
                            for (const auto& [uuid, transform] : overrides.transforms) {
                                if (slot.node->uuid == uuid)
                                    state.model_transforms[slot.slot_index] = transform * state.model_transforms[slot.slot_index];
                            }
                        }
                        state.node_visibility_mask = std::move(visible);
                        if (!state.transform_indices)
                            state.transform_indices = scene.peekTransformIndices();
                    }
                    return render_panel(*model, std::move(state), panel_size, target, std::nullopt, panel_id,
                                        {0, 0}, {0, 0}, viewports[index]);
                };
                auto left = render_side(SplitViewPanelId::Left, view.split_left_render_target_);
                auto right = render_side(SplitViewPanelId::Right, view.split_right_render_target_);
                if (!left || !right) {
                    return keep_previous(std::format("Two-camera panel rendering failed (left: {}; right: {})",
                                                     left ? "ok" : left.error(), right ? "ok" : right.error()));
                }
                ViewportSplitView split{
                    .enabled = true,
                    .left = makeTensorSplitPanel(std::move(left->image), std::move(left->depth),
                                                 view.split_left_render_target_,
                                                 (*layouts)[0].start_position, (*layouts)[0].end_position),
                    .right = makeTensorSplitPanel(std::move(right->image), std::move(right->depth),
                                                  view.split_right_render_target_,
                                                  (*layouts)[1].start_position, (*layouts)[1].end_position),
                    .split_position = frame_settings.split_position,
                    .content_rect = {0, 0, render_size.x, render_size.y},
                    .coordinate_extent = render_size,
                    .background = frame_settings.background_color};
                split.left.normalize_x_to_panel = !split_wipe_active;
                split.right.normalize_x_to_panel = !split_wipe_active;
                auto meshes = buildViewportMeshes(frame_context, frame_settings);
                if (!meshes.items.empty() && !split_wipe_active) {
                    for (std::size_t index = 0; index < viewports.size(); ++index) {
                        const auto camera_view = frame_context.makeViewportData(*viewports[index], panel_extent(index));
                        ViewportMeshPanel panel{
                            .start_position = (*layouts)[index].start_position,
                            .end_position = (*layouts)[index].end_position,
                            .view_projection = camera_view.getProjectionMatrix() * camera_view.getViewMatrix(),
                            .camera_position = camera_view.translation,
                            .camera_backward = camera_view.rotation[2],
                            .orthographic = camera_view.orthographic};
                        if (frame_settings.equirectangular) {
                            panel.view = camera_view.getViewMatrix();
                            panel.projection = camera_view.getProjectionMatrix();
                            panel.equirectangular = true;
                        }
                        meshes.panels.push_back(panel);
                    }
                }
                complete_temporal_frame();
                return publish_split(
                    std::move(split), makeSplitMetadata(left->metadata, right->metadata, frame_settings.split_position),
                    {.enabled = true,
                     .mode_label = "Split View",
                     .detail_label = "Primary | Secondary",
                     .left_name = "Primary View",
                     .right_name = "Secondary View"},
                    std::nullopt, std::move(meshes));
            }

            std::shared_ptr<lfs::core::Camera> camera;
            if (frame_context.current_camera_id >= 0)
                camera = scene.getCameraByUid(frame_context.current_camera_id);
            if (!camera) {
                for (const auto& candidate : scene.getAllCameras()) {
                    if (candidate) {
                        camera = candidate;
                        break;
                    }
                }
            }
            if (!camera)
                return keep_previous("GT comparison requires a dataset camera");

            const GTComparisonMode gt_mode = frame_settings.gt_comparison_mode;
            const auto resolved_view = shownGTCameraView(camera, frame_context.current_camera_view_index);
            const int active_view_index = resolved_view.active_view_index;
            const std::shared_ptr<lfs::core::Camera>& active_camera = resolved_view.active_camera;
            const glm::ivec2 gt_size = detail::gtComparisonPreviewSize(*active_camera, size);
            const bool rgb_reference = gtComparisonUsesRGBReference(gt_mode);
            const ShownInputLut input_lut = rgb_reference ? shownInputLut() : ShownInputLut{};
            GTComparisonImageLookup lookup;
            GTComparisonActualFrame actual_frame;
            if (!input_lut.error.empty()) {
                lookup.status = GTComparisonImageStatus::Failed;
                lookup.error = input_lut.error;
            } else if (rgb_reference && frame_settings.gt_comparison_actual_size &&
                       detail::isGTComparisonActualSizeAvailable(*active_camera, frame_settings.view())) {
                actual_frame = prepareGTActualFrame(view, *active_camera, size, active_view_index, input_lut.lut);
                lookup.status = actual_frame.status;
                lookup.image = actual_frame.tile ? actual_frame.tile : actual_frame.fallback;
                lookup.error = actual_frame.error;
            } else if (auto request = buildGTComparisonImageRequest(view.id, camera->uid(), active_view_index, active_camera,
                                                                    gt_size, frame_settings, input_lut.lut)) {
                lookup = getOrQueueGTComparisonImage(std::move(*request));
                if (lookup.status == GTComparisonImageStatus::Loading)
                    markViewDirty(context.view, DirtyFlag::SPLIT_VIEW,
                                  rgb_reference ? FrameReason::AsyncCompletion : FrameReason::SettingsChange);
            } else {
                lookup.status = GTComparisonImageStatus::Failed;
            }
            if (lookup.status == GTComparisonImageStatus::Failed && !lookup.error.empty())
                LOG_DEBUG("GT comparison could not load the reference: {}", lookup.error);
            std::shared_ptr<lfs::core::Tensor> reference = lookup.image;
            if ((!reference || !reference->is_valid()) && lookup.stale_image && !lookup.grace_elapsed)
                reference = lookup.stale_image;
            if (!reference || !reference->is_valid()) {
                const bool loading = lookup.status == GTComparisonImageStatus::Loading;
                reference = makeGTComparePlaceholderTensor(
                    gt_size, loading ? glm::vec3(0.09f) : glm::vec3(0.16f, 0.035f, 0.050f));
            }
            const auto reference_layout = lfs::rendering::detectImageLayout(*reference);
            if (reference_layout == lfs::rendering::ImageLayout::Unknown)
                return keep_previous("GT comparison produced an unsupported ground-truth image layout");
            const glm::ivec2 reference_size{lfs::rendering::imageWidth(*reference, reference_layout),
                                            lfs::rendering::imageHeight(*reference, reference_layout)};
            const auto render_camera = detail::buildGTRenderCamera(
                *active_camera, reference_size, detail::currentSceneTransform(context.scene_manager, camera->uid()),
                actual_frame.pixel_region);
            if (!render_camera)
                return keep_previous("GT comparison could not build the dataset render camera");
            // Scene reconstruction lowers only the rendered panel's resolution, as on
            // Vulkan; the compositor resamples it and the reference keeps its sampling.
            const float base_scale = effectiveSceneRenderScale(frame_settings.render_scale, 1.0f, false);
            const float panel_scale = actual_frame.pixel_region ? 1.0f : scale / std::max(base_scale, 1.0e-6f);
            const glm::ivec2 panel_size{
                std::max(static_cast<int>(std::lround(static_cast<float>(reference_size.x) * panel_scale)), 1),
                std::max(static_cast<int>(std::lround(static_cast<float>(reference_size.y) * panel_scale)), 1)};
            const auto panel_camera =
                panel_size == reference_size
                    ? render_camera
                    : detail::buildGTRenderCamera(
                          *active_camera, panel_size, detail::currentSceneTransform(context.scene_manager, camera->uid()),
                          actual_frame.pixel_region);
            if (!panel_camera)
                return keep_previous("GT comparison could not build the reduced dataset render camera");
            // Before a dataset trains there is no Gaussian model: compare the
            // reference against the dataset points, as the Vulkan viewer does.
            // Without points either, the reference faces the background.
            const bool splat_panel = has_model && !frame_settings.point_cloud_mode;
            PanelOutput panel{
                .image = makeGTComparePlaceholderTensor(reference_size, frame_settings.background_color),
                .metadata = {.viewer_backend = lfs::rendering::ViewerBackend::Metal, .valid = true}};
            const bool composite_skysphere =
                splat_panel && rgb_reference && learned_skybox &&
                frame_settings.environment_mode == EnvironmentBackgroundMode::Skysphere &&
                !gtReferenceHasSolidBackground(*context.scene_manager, *camera);
            if (splat_panel) {
                auto rendered_panel = render_panel(*model, scene_state, panel_size,
                                                   view.split_right_render_target_, panel_camera,
                                                   std::nullopt, {0, 0}, {0, 0}, nullptr, composite_skysphere);
                if (!rendered_panel)
                    return keep_previous(std::format("GT comparison rendered panel failed: {}", rendered_panel.error()));
                panel = std::move(*rendered_panel);
            } else if (has_model || has_points) {
                FrameContext panel_context = frame_context;
                panel_context.render_size = panel_size;
                const auto transforms = point_cloud_transforms();
                auto pc_request = build_point_scene_request(panel_context, panel_size, transforms);
                bool equirectangular = false;
                applyGTComparisonRenderCamera(pc_request.frame_view, equirectangular, *panel_camera);
                auto outputs = render_point_scene(pc_request, view.split_right_render_target_);
                if (!outputs)
                    return keep_previous(std::format("GT comparison point panel failed: {}", outputs.error()));
                panel.image = std::move(outputs->color);
                panel.depth = std::move(outputs->depth);
            }
            auto* const rendered = &panel;

            std::shared_ptr<lfs::core::Tensor> compare = rendered->image;
            if (composite_skysphere) {
                if (auto composited = compositeGTComparisonSkysphere(
                        compare, *learned_skybox, *panel_camera, panel_size,
                        scene_state.skybox_world_to_data, frame_settings, false))
                    compare = std::move(composited);
            }
            if (splat_panel && gt_mode == GTComparisonMode::Depth) {
                compare = makeDepthDisplayTensor(*rendered->depth,
                                                 frame_settings.depth_visualization_mode,
                                                 frame_settings.background_color);
            } else if (splat_panel && gt_mode == GTComparisonMode::Normal) {
                if (!panel_camera->intrinsics)
                    return keep_previous("Normal GT comparison requires pinhole camera intrinsics");
                compare = makeNormalDisplayFromDepthTensor(*rendered->depth, *panel_camera->intrinsics);
            } else if (splat_panel) {
                lfs::core::PpispRegion region;
                if (actual_frame.pixel_region) {
                    const auto& pixels = *actual_frame.pixel_region;
                    region = {.x_offset = pixels.origin.x, .y_offset = pixels.origin.y, .full_width = pixels.full_extent.x, .full_height = pixels.full_extent.y};
                }
                compare = applyViewportAppearanceCorrection(
                    std::move(compare), context.scene_manager, frame_settings, camera->uid(), region);
            }
            if (!compare || !compare->is_valid())
                return keep_previous("GT comparison could not prepare the rendered display panel");

            if (reference->device() == lfs::core::Device::CPU &&
                gt_comparison_cuda_source_ == reference.get() && gt_comparison_cuda_image_) {
                reference = gt_comparison_cuda_image_;
            } else {
                gt_comparison_cuda_source_ = reference.get();
                reference = ensureGpuDisplayTensor(std::move(reference));
                gt_comparison_cuda_image_ = reference;
            }
            compare = ensureGpuDisplayTensor(std::move(compare));
            if (!reference || !compare)
                return keep_previous("GT comparison failed to upload display panels to the GPU");

            auto rect = detail::resolveSplitCompositeContentRect(size, true, reference_size);
            const bool native_ready = actual_frame.tile && actual_frame.snapshot;
            if (native_ready) {
                const auto& r = actual_frame.content_rect;
                rect = {.x = r.x, .y = r.y, .width = r.z, .height = r.w};
                publishGTComparisonActualFrame(view, *actual_frame.snapshot);
            } else {
                clearPublishedGTComparisonActualFrame(view);
            }
            ViewportSplitView split{
                .enabled = true,
                .loss_visualization = gtComparisonShowsLoss(gt_mode),
                .exact_texel_sampling = native_ready,
                .left = makeTensorSplitPanel(std::move(reference), {}, view.split_left_render_target_,
                                             0.0f, frame_settings.split_position, !native_ready),
                .right = makeTensorSplitPanel(std::move(compare), std::move(rendered->depth),
                                              view.split_right_render_target_,
                                              frame_settings.split_position, 1.0f),
                .split_position = frame_settings.split_position,
                .content_rect = {rect.x, rect.y, rect.width, rect.height},
                .coordinate_extent = size,
                .background = frame_settings.background_color};
            const auto presented = GTPresentedView{*render_camera, reference_size};
            return publish_split(std::move(split), rendered->metadata,
                                 makeGTSplitViewInfo(gt_mode, camera->image_name()), presented);
        }

        view.split_view_ = {};
        view.vulkan_gt_comparison_content_size_ = {0, 0};
        view.vulkan_gt_comparison_selection_view_.reset();
        view.split_view_service_.updateInfo({});
        const bool render_points = frame_settings.point_cloud_mode || !has_model;
        lfs::rendering::FrameMetadata metadata;
        if (!render_points) {
            if (!scene_renderer_)
                scene_renderer_ = createSceneRenderer(*context.graphics_context);
            auto request = buildViewportRenderRequest(frame_context, render_size);
            request.raster_backend =
                lfs::rendering::normalizeViewerRasterBackend(request.raster_backend, request.gut);
            request.gut = lfs::rendering::isGutBackend(request.raster_backend);
            std::vector<std::uint32_t> lod_touched_chunks;
            prepareLodRequest(frame_settings, model, request, lod_touched_chunks);
            auto rendered = scene_renderer_->render(*model, request, true,
                                                    view.main_render_target_);
            if (!rendered)
                return keep_previous(rendered.error());
            noteLodPageGeneration(rendered->lod_page_generation);
            if (rendered->lod_streaming_active)
                requestViewFollowUp(view, DirtyFlag::CAMERA);
            auto outputs = scene_renderer_->readOutputTensors(view.main_render_target_);
            if (!outputs)
                return keep_previous(lfs::format_for_developer(outputs.error()));
            image = std::move(outputs->color);
            depth = std::move(outputs->depth);
            metadata = tensorDepthMetadata(depth, request.frame_view, request.equirectangular);
        } else {
            const auto transforms = point_cloud_transforms();
            const auto pc_request = build_point_scene_request(frame_context, render_size, transforms);
            auto outputs = render_point_scene(pc_request, view.main_render_target_);
            if (!outputs)
                return keep_previous(outputs.error());
            image = std::move(outputs->color);
            depth = std::move(outputs->depth);
            metadata = tensorDepthMetadata(depth, pc_request.frame_view);
        }

        if (!image || !image->is_valid()) {
            view.dirty_mask_.fetch_or(DirtyFlag::ALL, std::memory_order_relaxed);
            return {.image = view.vulkan_viewport_image_,
                    .image_generation = view.vulkan_viewport_image_generation_,
                    .size = view.vulkan_viewport_image_size_};
        }

        glm::ivec2 published_size = render_size;
        if (reconstruction_runtime_ready && (spatial_requested || temporal_setup.eligible)) {
            auto resolved = reconstruct(image, depth, model, frame_context.makeFrameView(),
                                        TemporalViewId::Main, size);
            if (!resolved)
                return keep_previous(lfs::format_for_developer(resolved.error()));
            image = std::move(*resolved);
            published_size = size;
            view.consumed_temporal_camera_cut_generation_ = temporal_camera_cut_generation;
        }
        complete_temporal_frame();

        ++view.vulkan_viewport_image_generation_;
        view.vulkan_viewport_image_ = image;
        view.viewport_depth_image_ = depth;
        view.viewport_depth_projection_ = depthProjection(metadata.depth_panels[0]);
        view.viewport_environment_ = buildViewportEnvironment(
            frame_context, frame_settings, environmentBackgroundUsesTransparentViewerCompositing(frame_settings, has_learned_skybox), environment_map_path, learned_skybox);
        view.viewport_meshes_ = buildViewportMeshes(frame_context, frame_settings);
        view.vulkan_viewport_image_size_ = published_size;
        view.vulkan_viewport_image_alloc_size_ = published_size;
        view.vulkan_viewport_coordinate_size_ = size;
        view.vulkan_viewport_image_flip_y_ = false;
        view.viewport_artifact_service_.updateFromImageOutput(image, metadata, size, true);
        if (environmentBackgroundUsesTransparentViewerCompositing(frame_settings, has_learned_skybox)) {
            // The raster leaves the environment transparent for the compositor;
            // captures composite it like the viewport does.
            const auto frame_view = frame_context.makeFrameView();
            const bool use_skybox = learned_skybox && frame_settings.environment_mode == EnvironmentBackgroundMode::Skysphere;
            const lfs::rendering::VideoCompositeFrameRequest request{
                .viewport = {.rotation = frame_view.rotation,
                             .translation = frame_view.translation,
                             .size = frame_view.size,
                             .focal_length_mm = frame_view.focal_length_mm,
                             .orthographic = frame_view.orthographic,
                             .ortho_scale = frame_view.ortho_scale},
                .frame_view = frame_view,
                .background_color = frame_settings.background_color,
                .environment = {.enabled = true,
                                .map_path = use_skybox ? std::filesystem::path{}
                                                       : lfs::core::utf8_to_path(frame_settings.environment_map_path),
                                .skybox_sh = use_skybox ? learned_skybox : nullptr,
                                .skybox_world_to_data = scene_state.skybox_world_to_data,
                                .exposure = frame_settings.environment_exposure,
                                .rotation_degrees = frame_settings.environment_rotation_degrees,
                                .equirectangular = frame_settings.equirectangular},
            };
            view.viewport_artifact_service_.setLazyCaptureForCurrentOutput(
                [this, request, metadata, image, published_size]() -> std::shared_ptr<lfs::core::Tensor> {
                    auto* const engine = getRenderingEngine();
                    if (!engine) {
                        LOG_ERROR("Failed to composite Metal viewport capture: rendering engine unavailable");
                        return {};
                    }
                    auto frame = engine->materializeGpuFrame(image, metadata, published_size);
                    if (!frame || !frame->valid()) {
                        LOG_ERROR("Failed to materialize Metal viewport capture for environment composite: {}",
                                  frame ? "invalid frame" : frame.error());
                        return {};
                    }
                    auto composited = engine->renderVideoCompositeFrame(*frame, request);
                    if (!composited) {
                        LOG_ERROR("Failed to composite environment into Metal viewport capture: {}", composited.error());
                        // Match the viewport's black background when the environment cannot load.
                        auto fallback = request;
                        fallback.environment.enabled = false;
                        fallback.environment.skybox_sh.reset();
                        fallback.background_color = glm::vec3(0.0f);
                        composited = engine->renderVideoCompositeFrame(*frame, fallback);
                        if (!composited)
                            return {};
                    }
                    return makeViewportCaptureImageHwc(std::move(*composited));
                },
                metadata, size);
        }
        if (frame_context.training_active && training_refresh_dirty != 0) {
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - render_started)
                                          .count();
            const double previous =
                view.training_preview_turn_ms_.load(std::memory_order_relaxed);
            view.training_preview_turn_ms_.store(
                previous == 0.0 ? elapsed_ms : 0.9 * previous + 0.1 * elapsed_ms,
                std::memory_order_relaxed);
        }
        initialized_ = true;
        return {.image = std::move(image),
                .image_generation = view.vulkan_viewport_image_generation_,
                .size = published_size,
                .alloc_size = published_size,
                .matches_viewport_extent = true,
                .rendered = true};
    }

    ViewportFrameResult RenderingManager::presentVrMirror(ViewId, const vr::EyeFrame&) {
        // VR draws its eyes with the Vulkan viewport renderer, which tensor viewers do not use.
        return {};
    }

    void RenderingManager::publishFrameToInterop(ViewId, const ViewportFrameResult&) {
        // Tensor frames are already the compositor input. No native ownership
        // transfer or external semaphore publication is required.
    }

    std::expected<void, std::string> RenderingManager::ensureVksplatTrainingSharedScratchReady(
        GraphicsContext&, const lfs::core::SplatData&, glm::ivec2) {
        return {};
    }

    std::expected<RenderingManager::SelectionCandidateMask, std::string>
    RenderingManager::buildVksplatSelectionMask(
        SceneManager& scene_manager, const lfs::rendering::FrameView& frame_view,
        const bool equirectangular, const VksplatSelectionMaskShape shape,
        const std::vector<glm::vec4>& primitives,
        const std::vector<glm::vec2>& polygon_vertices,
        std::uint32_t* const picked_ring_id_out,
        const std::optional<lfs::rendering::BoundingBox>& view_volume,
        const lfs::core::Tensor* const eligibility_mask,
        const std::optional<SplitViewPanelId> panel,
        const ViewId view) {
        if (!last_graphics_context_)
            return std::unexpected("Tensor selection requires an active graphics context");
        const ViewId view_id = view == kNoView ? activeViewId() : view;
        const auto settings = settingsForView(view_id);
        const auto scene_state = buildSelectionRenderState(scene_manager, true, panel, view_id);
        if (!hasRenderableGaussians(scene_state.combined_model))
            return std::unexpected("Tensor selection found no renderable scene");
        if (!validateSelectionTransformMapping(scene_state))
            return std::unexpected("Tensor selection cannot evaluate a scene with several nodes without valid transform indices");
        if (!scene_renderer_)
            scene_renderer_ = createSceneRenderer(*last_graphics_context_);
        auto mask = scene_renderer_->buildSelectionMask(
            *scene_state.combined_model,
            {.frame_view = frame_view,
             .scene = {.model_transforms = &scene_state.model_transforms,
                       .transform_indices = scene_state.transform_indices,
                       .node_visibility_mask = scene_state.node_visibility_mask},
             .shape = static_cast<SceneRenderer::SelectionMaskShape>(shape),
             .primitives = primitives,
             .polygon_vertices = polygon_vertices,
             .gut = lfs::rendering::isGutBackend(settings.raster_backend),
             .equirectangular = equirectangular,
             .mip_filter = settings.mip_filter,
             .ring_width = settings.ring_width,
             .picked_ring_id_out = picked_ring_id_out,
             .eligibility_mask = eligibility_mask,
             .view_volume = view_volume},
            false);
        if (!mask)
            return std::unexpected(mask.error());
        return selectionCandidateMask(std::move(*mask), eligibility_mask != nullptr || view_volume.has_value(),
                                      shape == VksplatSelectionMaskShape::Ring ? picked_ring_id_out : nullptr);
    }

    lfs::io::SplatTensorAllocator RenderingManager::makeSplatTensorAllocator() const {
        return last_graphics_context_ ? last_graphics_context_->splatTensorAllocator(true)
                                      : lfs::io::SplatTensorAllocator{};
    }
} // namespace lfs::vis
