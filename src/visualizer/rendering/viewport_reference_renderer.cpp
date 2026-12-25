/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "viewport_reference_renderer.hpp"
#include "core/logger.hpp"
#include "passes/vulkan_viewport_pass.hpp"
#include "scene_upscaler_plugin.hpp"
#include "vulkan_view_render_state.hpp"
#include "window/vulkan_graphics_context.hpp"

#include <algorithm>
#include <format>
#include <set>
#include <utility>

namespace lfs::vis {
    std::optional<std::uint64_t> referenceSceneOutputGeneration(const ViewRenderState& view) {
        const auto* state = vulkanViewRenderStateOrNull(view);
        return state ? state->sceneOutputGeneration() : std::nullopt;
    }
    void clearViewportReferenceOutput(ViewRenderState& view) {
        if (view.reference_state_)
            view.reference_state_->clearSceneOutput();
    }
    struct ViewportReferenceResources::Impl {
        std::shared_ptr<SharedViewportGpuAssets> assets = std::make_shared<SharedViewportGpuAssets>();
    };
    ViewportReferenceResources::ViewportReferenceResources() : impl_(std::make_unique<Impl>()) {}
    ViewportReferenceResources::~ViewportReferenceResources() = default;
    struct ViewportReferenceRenderer::Impl {
        explicit Impl(std::shared_ptr<SharedViewportGpuAssets> assets) : pass(std::move(assets)) {}
        VulkanViewportPass pass;
        VulkanViewportPassParams params;
        GraphicsContext* graphics = nullptr;
        std::array<std::shared_ptr<void>, 2> split_output_lifetimes;
    };
    namespace {
        // Camera effects read colour and depth of one render. Interop may still show an older colour.
        void matchViewportOpticsDepth(VulkanViewportPassParams& params, const VulkanMeshFrame& mesh_frame) {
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

        // Copies pending uploads into the frame and makes it wait for the scene
        // renderer. Neither may happen inside dynamic rendering.
        bool recordInterop(VulkanContext& context, const VulkanContext::Frame& frame, ViewportInteropService& interop) {
            interop.recordFrameBarriers(frame.command_buffer, context);
            bool ready = true;
            for (const auto completion : interop.frameCompletions()) {
                if (!context.addFrameTimelineWait(completion.semaphore, completion.value,
                                                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)) {
                    LOG_ERROR("Unable to wait on scene frame completion timeline: {}", context.lastError());
                    ready = false;
                }
            }
            return ready;
        }

        lfs::Error offscreenError(const lfs::ErrorCode code, std::string detail) {
            return lfs::make_error({
                .code = code,
                .domain = lfs::ErrorDomain::Vulkan,
                .user_message = "Offscreen viewport rendering failed",
                .detail = std::move(detail),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        VulkanViewportPassParams referenceParams(const ViewportFrameDesc& desc, ViewRenderState& view_state,
                                                 std::array<std::shared_ptr<void>, 2>& lifetimes) {
            VulkanViewportPassParams params;
            params.frame_slot = desc.frame_slot;
            params.viewport_pos = desc.viewport_pos;
            params.viewport_size = desc.viewport_size;
            params.framebuffer_scale = desc.framebuffer_scale;
            params.background_color = desc.background_color;
            params.scene_image = desc.scene_image;
            params.scene_image_size = desc.scene_image_size;
            params.scene_image_alloc_size = desc.scene_image_alloc_size;
            params.scene_image_flip_y = desc.scene_image_flip_y;
            params.scene_upscaler = desc.scene_upscaler;
            params.scene_upscaler_mode_unsupported = desc.scene_upscaler_mode_unsupported;
            params.grid_enabled = desc.grid_enabled;
            params.grid_view = desc.grid_view;
            params.grid_projection = desc.grid_projection;
            params.grid_view_projection = desc.grid_view_projection;
            params.grid_view_position = desc.grid_view_position;
            params.grid_pivot = desc.grid_pivot;
            params.grid_plane = desc.grid_plane;
            params.grid_opacity = desc.grid_opacity;
            params.grid_orthographic = desc.grid_orthographic;
            params.grid_overlays = desc.grid_overlays;
            params.vignette_enabled = desc.vignette_enabled;
            params.vignette_intensity = desc.vignette_intensity;
            params.vignette_radius = desc.vignette_radius;
            params.vignette_softness = desc.vignette_softness;
            params.surface_hover = desc.surface_hover;
            params.overlay_triangles = desc.overlay_triangles;
            params.shape_overlay_triangles = desc.shape_overlay_triangles;
            params.ui_shape_overlay_triangles = desc.ui_shape_overlay_triangles;
            params.post_ui_overlay_vertex_count = desc.post_ui_overlay_vertex_count;
            params.pivot_overlays = desc.pivot_overlays;
            params.textured_overlays = desc.textured_overlays;
            params.textured_mesh_vertices = desc.textured_mesh_vertices;
            params.ui_textured_overlays = desc.ui_textured_overlays;
            params.frustum_overlay_data = desc.frustum_overlay_data;
            params.frustum_instances = desc.frustum_instances;
            params.frustum_batches = desc.frustum_batches;
            params.mesh_view_projection = desc.mesh_view_projection;
            params.mesh_camera_position = desc.mesh_camera_position;
            params.mesh_camera_backward = desc.mesh_camera_backward;
            params.mesh_orthographic = desc.mesh_orthographic;
            params.mesh_depth_view = desc.mesh_depth_view;
            params.mesh_depth_view_min = desc.mesh_depth_view_min;
            params.mesh_depth_view_max = desc.mesh_depth_view_max;
            params.mesh_depth_grayscale = desc.mesh_depth_grayscale;
            params.mesh_items = desc.mesh_items;
            params.mesh_panels = desc.mesh_panels;
            params.environment = desc.environment;
            params.camera_effects_enabled = desc.camera_effects_enabled;
            params.camera_dof = desc.camera_dof;
            const auto frame_slot = desc.frame_slot;
            const auto export_locked = desc.export_locked;
            // Pull GPU mesh / environment frame populated by renderVulkanFrame.
            // vulkan_viewport_pass rasterizes these on the GPU.
            auto mesh_frame = [&] {
                auto& native = vulkanViewRenderState(view_state);
                std::lock_guard lock(native.mesh_frame_mutex);
                return native.mesh_frame;
            }();
            lifetimes = std::move(mesh_frame.split_output_lifetimes);
            auto temporal_frame = std::move(mesh_frame.temporal);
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
            // Late bind: interop-owned scene / depth-blit / split-view fields. Must
            // run after params.split_view is populated (split stitching is gated on
            // params.split_view.enabled).
            vulkanViewRenderState(view_state).viewport_interop_.bindViewportParams(params, frame_slot, export_locked, view_state.frame_lifecycle_service_.isResizeDeferring());
            matchViewportOpticsDepth(params, mesh_frame);

            const glm::ivec2 output_extent = temporal_frame
                                                 ? temporal_frame->input.output_extent
                                                 : glm::ivec2(0);
            const bool temporal_inputs_match =
                temporal_frame.has_value() && !params.split_view.enabled &&
                params.external_scene_image_view != VK_NULL_HANDLE &&
                params.depth_blit.external_image_view != VK_NULL_HANDLE &&
                params.scene_image_size.x > 0 && params.scene_image_size.y > 0 &&
                params.depth_blit.external_image_size == params.scene_image_size &&
                output_extent.x > 0 && output_extent.y > 0 &&
                temporal_frame->input.view.size == params.scene_image_size;
            if (temporal_inputs_match) {
                const bool jitter_enabled = !temporal_frame->input.view.orthographic;
                const glm::ivec2 allocation_extent =
                    params.scene_image_alloc_size.x >= params.scene_image_size.x &&
                            params.scene_image_alloc_size.y >= params.scene_image_size.y
                        ? params.scene_image_alloc_size
                        : params.scene_image_size;
                const glm::ivec2 depth_allocation_extent =
                    params.depth_blit.external_image_allocation_size.x >=
                                params.depth_blit.external_image_size.x &&
                            params.depth_blit.external_image_allocation_size.y >=
                                params.depth_blit.external_image_size.y
                        ? params.depth_blit.external_image_allocation_size
                        : params.depth_blit.external_image_size;
                const SceneDepthContract depth = makeSceneDepthContract(
                    true,
                    SceneDepthStorage::VulkanImage,
                    params.depth_blit.depth_is_ndc ? SceneDepthEncoding::VulkanNdc
                                                   : SceneDepthEncoding::LinearView,
                    params.scene_image_size,
                    params.depth_blit.near_plane,
                    params.depth_blit.far_plane,
                    temporal_frame->input.view.orthographic,
                    params.depth_blit.flip_y);
                params.temporal = VulkanSceneTemporalPipelineRequest{
                    .temporal = {
                        .view = TemporalViewId::Main,
                        .requirements = {
                            .depth = true,
                            .motion = true,
                            .jitter = jitter_enabled,
                            .history_color = true,
                            .history_depth = true,
                        },
                        .frame = temporal_frame->input,
                        .render_extent = params.scene_image_size,
                        .output_extent = output_extent,
                    },
                    .motion = {
                        .enabled = true,
                        .depth_view = params.depth_blit.external_image_view,
                        .current_depth_layout = params.depth_blit.external_image_layout,
                        .depth_generation = params.depth_blit.external_image_generation,
                        .depth = depth,
                        .render_extent = params.scene_image_size,
                        .flip_y = params.scene_image_flip_y,
                    },
                    .resolve = {
                        .enabled = true,
                        .view = TemporalViewId::Main,
                        .current_color_view = params.external_scene_image_view,
                        .current_color_layout = params.external_scene_image_layout,
                        .render_extent = params.scene_image_size,
                        .output_extent = output_extent,
                        .current_allocation_extent = allocation_extent,
                        .history_weight = temporal_frame->resolve_settings.history_weight,
                        .motion_rejection_pixels = temporal_frame->resolve_settings.motion_rejection_pixels,
                        .motion_confidence_pixels = temporal_frame->resolve_settings.motion_confidence_pixels,
                        .current_sharpness = temporal_frame->resolve_settings.current_sharpness,
                        .current_depth = {
                            .enabled = true,
                            .view = TemporalViewId::Main,
                            .current_depth_view = params.depth_blit.external_image_view,
                            .current_depth_layout = params.depth_blit.external_image_layout,
                            .depth = depth,
                            .allocation_extent = depth_allocation_extent,
                        },
                        .depth_relative_threshold = temporal_frame->resolve_settings.depth_relative_threshold,
                        .depth_absolute_threshold = temporal_frame->resolve_settings.depth_absolute_threshold,
                    },
                    .frame_slot = frame_slot,
                };
                if (sceneUpscalerPlugin(params.scene_upscaler) != nullptr &&
                    params.external_scene_image != VK_NULL_HANDLE &&
                    params.depth_blit.external_image != VK_NULL_HANDLE) {
                    VulkanScenePluginPipelineRequest plugin_request{
                        .temporal = *params.temporal,
                        .color_image = params.external_scene_image,
                        .color_format = VK_FORMAT_R8G8B8A8_UNORM,
                        .color_generation = params.external_scene_image_generation,
                        .depth_image = params.depth_blit.external_image,
                        .depth_format = params.depth_blit.external_image_format,
                        .depth_generation = params.depth_blit.external_image_generation,
                        .quality = temporal_frame->quality,
                    };
                    if (validVulkanScenePluginPipelineRequest(plugin_request))
                        params.plugin = plugin_request;
                }
            }

            if (params.split_view.enabled) {
                const auto make_split_temporal_request =
                    [frame_slot](const VulkanSplitViewPanel& panel,
                                 const TemporalViewId view)
                    -> std::optional<VulkanSceneTemporalPipelineRequest> {
                    if (!panel.temporal_input ||
                        panel.external_image_view == VK_NULL_HANDLE ||
                        panel.depth_image_view == VK_NULL_HANDLE ||
                        panel.image_size.x <= 0 || panel.image_size.y <= 0 ||
                        panel.depth_image_size != panel.image_size ||
                        panel.temporal_input->view.size != panel.image_size) {
                        return std::nullopt;
                    }
                    const glm::ivec2 output_extent = panel.temporal_input->output_extent;
                    if (output_extent.x <= 0 || output_extent.y <= 0) {
                        return std::nullopt;
                    }
                    const glm::ivec2 allocation_extent =
                        panel.allocation_size.x >= panel.image_size.x &&
                                panel.allocation_size.y >= panel.image_size.y
                            ? panel.allocation_size
                            : panel.image_size;
                    const glm::ivec2 depth_allocation_extent =
                        panel.depth_allocation_size.x >= panel.depth_image_size.x &&
                                panel.depth_allocation_size.y >= panel.depth_image_size.y
                            ? panel.depth_allocation_size
                            : panel.depth_image_size;
                    const bool jitter_enabled = !panel.temporal_input->view.orthographic;
                    const SceneDepthContract depth = makeSceneDepthContract(
                        true,
                        SceneDepthStorage::VulkanImage,
                        SceneDepthEncoding::LinearView,
                        panel.image_size,
                        panel.temporal_input->view.near_plane,
                        panel.temporal_input->view.far_plane,
                        panel.temporal_input->view.orthographic,
                        panel.flip_y);
                    return VulkanSceneTemporalPipelineRequest{
                        .temporal = {
                            .view = view,
                            .requirements = {
                                .depth = true,
                                .motion = true,
                                .jitter = jitter_enabled,
                                .history_color = true,
                                .history_depth = true,
                            },
                            .frame = *panel.temporal_input,
                            .render_extent = panel.image_size,
                            .output_extent = output_extent,
                        },
                        .motion = {
                            .enabled = true,
                            .depth_view = panel.depth_image_view,
                            .current_depth_layout = panel.depth_image_layout,
                            .depth_generation = panel.depth_image_generation,
                            .depth = depth,
                            .render_extent = panel.image_size,
                            .flip_y = panel.flip_y,
                        },
                        .resolve = {
                            .enabled = true,
                            .view = view,
                            .current_color_view = panel.external_image_view,
                            .current_color_layout = panel.external_image_layout,
                            .render_extent = panel.image_size,
                            .output_extent = output_extent,
                            .current_allocation_extent = allocation_extent,
                            .history_weight = panel.temporal_settings.history_weight,
                            .motion_rejection_pixels = panel.temporal_settings.motion_rejection_pixels,
                            .motion_confidence_pixels = panel.temporal_settings.motion_confidence_pixels,
                            .current_sharpness = panel.temporal_settings.current_sharpness,
                            .current_depth = {
                                .enabled = true,
                                .view = view,
                                .current_depth_view = panel.depth_image_view,
                                .current_depth_layout = panel.depth_image_layout,
                                .depth = depth,
                                .allocation_extent = depth_allocation_extent,
                            },
                            .depth_relative_threshold = panel.temporal_settings.depth_relative_threshold,
                            .depth_absolute_threshold = panel.temporal_settings.depth_absolute_threshold,
                        },
                        .frame_slot = frame_slot,
                    };
                };
                params.split_temporal[0] = make_split_temporal_request(
                    params.split_view.left, TemporalViewId::SplitLeft);
                params.split_temporal[1] = make_split_temporal_request(
                    params.split_view.right, TemporalViewId::SplitRight);
                if (sceneUpscalerPlugin(params.scene_upscaler) != nullptr) {
                    const auto make_split_plugin_request =
                        [](const VulkanSplitViewPanel& panel,
                           const std::optional<VulkanSceneTemporalPipelineRequest>& temporal)
                        -> std::optional<VulkanScenePluginPipelineRequest> {
                        if (!temporal ||
                            panel.external_image == VK_NULL_HANDLE ||
                            panel.depth_image == VK_NULL_HANDLE) {
                            return std::nullopt;
                        }
                        VulkanScenePluginPipelineRequest request{
                            .temporal = *temporal,
                            .color_image = panel.external_image,
                            .color_format = VK_FORMAT_R8G8B8A8_UNORM,
                            .color_generation = panel.external_image_generation,
                            .depth_image = panel.depth_image,
                            .depth_format = panel.depth_image_format,
                            .depth_generation = panel.depth_image_generation,
                            .quality = panel.temporal_quality,
                        };
                        if (!validVulkanScenePluginPipelineRequest(request))
                            return std::nullopt;
                        return request;
                    };
                    params.split_plugin[0] = make_split_plugin_request(
                        params.split_view.left, params.split_temporal[0]);
                    params.split_plugin[1] = make_split_plugin_request(
                        params.split_view.right, params.split_temporal[1]);
                }
            }
            return params;
        }
    } // namespace
    void snapshotViewportReference(const ViewRenderState& view, ViewportFrameDesc& desc) {
        desc.scene_image = view.vulkan_viewport_image_;
        desc.scene_image_size = view.vulkan_viewport_image_size_;
        desc.scene_image_alloc_size = view.vulkan_viewport_image_alloc_size_;
        desc.scene_image_flip_y = view.vulkan_viewport_image_flip_y_;
        desc.scene_outputs = {{.target = view.main_render_target_, .color = desc.scene_image, .size = desc.scene_image_size, .allocation_size = desc.scene_image_alloc_size, .generation = view.presentedImageGeneration(), .flip_y = desc.scene_image_flip_y}};
        const auto* state = vulkanViewRenderStateOrNull(view);
        if (!state)
            return;
        std::lock_guard lock(state->mesh_frame_mutex);
        const auto& frame = state->mesh_frame;
        desc.mesh_view_projection = frame.view_projection;
        desc.mesh_camera_position = frame.camera_position;
        desc.mesh_camera_backward = frame.camera_backward;
        desc.mesh_orthographic = frame.orthographic;
        desc.mesh_depth_view = frame.depth_view;
        desc.mesh_depth_view_min = frame.depth_view_min;
        desc.mesh_depth_view_max = frame.depth_view_max;
        desc.mesh_depth_grayscale = frame.depth_grayscale;
        desc.mesh_items = frame.items;
        desc.mesh_panels = frame.panels;
        desc.environment = frame.environment;
        desc.depth_blit = {.depth = frame.depth_blit.depth, .depth_is_ndc = frame.depth_blit.depth_is_ndc, .flip_y = frame.depth_blit.flip_y, .near_plane = frame.depth_blit.near_plane, .far_plane = frame.depth_blit.far_plane, .uv_scale = frame.depth_blit.uv_scale, .uv_clamp_max = frame.depth_blit.uv_clamp_max, .orthographic = frame.depth_blit.orthographic};
        desc.scene_outputs.front().depth = frame.depth_blit.depth;
        if (frame.temporal) {
            desc.temporal = ViewportTemporalRequest{view.main_render_target_, frame.temporal->input,
                                                    frame.temporal->resolve_settings, frame.temporal->quality};
            if (sceneUpscalerPlugin(desc.scene_upscaler))
                desc.plugin = ViewportPluginRequest{*desc.temporal, desc.scene_upscaler};
        }
        const auto& split = frame.split_view;
        desc.split_view.enabled = split.enabled;
        desc.split_view.loss_visualization = split.loss_visualization;
        desc.split_view.exact_texel_sampling = split.exact_texel_sampling;
        desc.split_view.split_position = split.split_position;
        desc.split_view.content_rect = split.content_rect;
        desc.split_view.coordinate_extent = split.coordinate_extent;
        desc.split_view.background = split.background;
        const auto panel = [&](const VulkanSplitViewPanel& source, ViewportSplitPanel& dest, RenderTargetId target, size_t index) {
            dest = {.target = target, .image = source.image, .start_position = source.start_position, .end_position = source.end_position, .normalize_x_to_panel = source.normalize_x_to_panel, .flip_y = source.flip_y, .spatial_filter = source.spatial_filter, .environment = source.environment, .image_size = source.image_size, .allocation_size = source.allocation_size, .uv_scale = source.uv_scale, .uv_clamp_max = source.uv_clamp_max, .texcoord_scale = source.texcoord_scale, .texcoord_offset = source.texcoord_offset};
            desc.scene_outputs.push_back({.target = target, .color = source.image, .size = source.image_size, .allocation_size = source.allocation_size, .generation = source.external_image_generation, .flip_y = source.flip_y});
            if (source.temporal_input) {
                desc.split_temporal[index] = ViewportTemporalRequest{target, *source.temporal_input, source.temporal_settings, source.temporal_quality};
                if (sceneUpscalerPlugin(desc.scene_upscaler))
                    desc.split_plugin[index] = ViewportPluginRequest{*desc.split_temporal[index], desc.scene_upscaler};
            }
        };
        if (split.enabled) {
            panel(split.left, desc.split_view.left, view.split_left_render_target_, 0);
            panel(split.right, desc.split_view.right, view.split_right_render_target_, 1);
        }
    }
    ViewportReferenceRenderer::ViewportReferenceRenderer(std::shared_ptr<ViewportReferenceResources> shared) {
        if (!shared)
            shared = std::make_shared<ViewportReferenceResources>();
        impl_ = std::make_unique<Impl>(shared->impl_->assets);
    }
    ViewportReferenceRenderer::~ViewportReferenceRenderer() = default;
    bool ViewportReferenceRenderer::initialize(GraphicsContext& graphics) {
        impl_->graphics = &graphics;
        auto* context = vulkanContextOrNull(&graphics);
        return context && impl_->pass.init(*context);
    }
    void ViewportReferenceRenderer::prepare(GraphicsContext& graphics, const ViewportFrameDesc& desc, ViewRenderState& view) {
        impl_->params = referenceParams(desc, view, impl_->split_output_lifetimes);
        if (auto* context = vulkanContextOrNull(&graphics))
            impl_->pass.prepare(*context, impl_->params);
    }
    bool ViewportReferenceRenderer::hasPreRenderWork(const ViewportFrameDesc&) const { return impl_->pass.hasPreRenderWork(impl_->params); }
    bool ViewportReferenceRenderer::recordPreRenderWork(const GraphicsFrame& frame, const ViewportFrameDesc&) {
        const auto* native = vulkanFrameOrNull(impl_->graphics, frame);
        return native && impl_->pass.recordPreRenderWork(native->command_buffer, impl_->params);
    }
    void ViewportReferenceRenderer::record(const GraphicsFrame& frame, const ViewportFrameDesc&) {
        if (const auto* native = vulkanFrameOrNull(impl_->graphics, frame))
            impl_->pass.record(native->command_buffer, native->extent, impl_->params);
    }
    void ViewportReferenceRenderer::recordFrame(const GraphicsFrame& frame, const ViewportFrameDesc& desc, ViewRenderState& view) {
        const auto* native = vulkanFrameOrNull(impl_->graphics, frame);
        auto* context = vulkanContextOrNull(impl_->graphics);
        if (!native || !context)
            return;
        const bool temporal = hasPreRenderWork(desc);
        const bool closed = context->finishActiveRendering(native->command_buffer);
        bool ready = closed;
        if (!closed)
            LOG_ERROR("Unable to close dynamic rendering before viewport pre-render work: {}", context->lastError());
        if (ready) {
            ready = recordInterop(*context, *native, vulkanViewRenderState(view).viewport_interop_);
        }
        if (ready && temporal)
            static_cast<void>(recordPreRenderWork(frame, desc));
        if (closed) {
            const bool restarted = context->restartActiveRendering(native->command_buffer, *native);
            ready = ready && restarted;
            if (!restarted)
                LOG_ERROR("Unable to restart dynamic rendering after viewport pre-render work: {}", context->lastError());
        }
        if (!ready)
            return;
        impl_->params.camera_effects_frame = native;
        if (!desc.capture_scene || !impl_->params.needsComposedSceneCapture()) {
            record(frame, desc);
            impl_->params.camera_effects_frame = nullptr;
            return;
        }
        struct SceneCapture {
            VulkanContext* context;
            const VulkanContext::Frame* frame;
        } capture{context, native};
        context->requestSceneCapture();
        impl_->params.scene_capture_context = &capture;
        impl_->params.record_scene_capture = [](void* state, VkCommandBuffer command_buffer) {
            const auto* scene = static_cast<const SceneCapture*>(state);
            return scene->context->recordSceneCapture(command_buffer, *scene->frame);
        };
        const auto release_capture = [&] {
            context->cancelSceneCaptureRequest();
            impl_->params.scene_capture_context = nullptr;
            impl_->params.record_scene_capture = nullptr;
            impl_->params.camera_effects_frame = nullptr;
        };
        try {
            record(frame, desc);
        } catch (...) {
            release_capture();
            throw;
        }
        release_capture();
    }

    void prepareViewportReference(GraphicsContext& graphics, ViewRenderState& view, bool export_locked, bool resize_deferring) {
        if (auto* context = vulkanContextOrNull(&graphics)) {
            auto& interop = vulkanViewRenderState(view).viewport_interop_;
            if (export_locked)
                interop.syncUnsubmittedLayoutCommits(*context);
            else
                interop.prepareFrame(*context, resize_deferring);
        }
    }
    void publishViewportReference(ViewRenderState& view, const ViewportFrameResult& frame, const bool crop_to_fill) {
        auto& state = vulkanViewRenderState(view);
        auto& interop = state.viewport_interop_;
        // The mirrored eye has the headset's aspect ratio, not the viewport's.
        interop.setSceneImageCropToFill(crop_to_fill);
        const auto resources = std::exchange(state.pending_frame_resources, {});
        const VkSemaphore completion = resources ? resources->completion_semaphore : VK_NULL_HANDLE;
        const std::uint64_t completion_value = resources ? resources->completion_value : 0;
        if (resources && resources->external_image != VK_NULL_HANDLE) {
            interop.setExternalSceneImage(
                resources->external_image, resources->external_image_view,
                resources->external_image_layout, frame.size, frame.flip_y,
                resources->external_image_generation, completion, completion_value,
                frame.alloc_size);
        } else {
            interop.setSceneImage(
                frame.image, frame.size, frame.flip_y,
                frame.split_left_image_generation != 0
                    ? frame.split_left_image_generation
                    : frame.image_generation,
                completion, completion_value);
        }
        if (resources)
            interop.addFrameCompletions(resources->additional_completions);
        if (frame.split_right_image) {
            interop.setSplitRightImage(frame.split_right_image, frame.split_right_size,
                                       frame.split_right_flip_y,
                                       frame.split_right_image_generation);
        } else {
            interop.clearSplitRightImage();
        }

        std::shared_ptr<const lfs::core::Tensor> depth;
        {
            std::lock_guard lock(state.mesh_frame_mutex);
            depth = state.mesh_frame.depth_blit.depth;
        }
        if (depth && depth->is_valid() && depth->ndim() == 3 && depth->size(0) == 1) {
            const glm::ivec2 size{static_cast<int>(depth->size(2)), static_cast<int>(depth->size(1))};
            interop.setDepthBlitImage(std::move(depth), size, frame.image_generation);
        } else {
            interop.clearDepthBlitImage();
        }
    }
    size_t viewportReferenceFramesInFlight(GraphicsContext& graphics) {
        auto* context = vulkanContextOrNull(&graphics);
        return context ? context->framesInFlight() : 0;
    }
    void clearViewportReference(ViewRenderState& view) {
        vulkanViewRenderState(view).viewport_interop_.setSceneImage(nullptr, {}, false, 0);
    }
    void retireViewportReference(ViewRenderState& view) {
        auto* const state = view.reference_state_.get();
        if (!state)
            return;
        state->clearSceneOutput();
        state->pending_frame_resources.reset();
        {
            std::lock_guard lock(state->mesh_frame_mutex);
            state->mesh_frame = {};
        }
        state->viewport_interop_.dropSources();
    }
    void trimViewportReference(ViewRenderState& view, GraphicsContext& graphics) {
        auto* const context = vulkanContextOrNull(&graphics);
        if (context && view.reference_state_)
            view.reference_state_->viewport_interop_.trimIdle(*context);
    }
    void shutdownViewportReference(ViewRenderState& view, GraphicsContext* graphics) {
        vulkanViewRenderState(view).viewport_interop_.shutdown(vulkanContextOrNull(graphics));
    }
    size_t viewportReferenceMemoryBytes(GraphicsContext& graphics, size_t blocks, size_t allocations) {
        auto* context = vulkanContextOrNull(&graphics);
        return context ? context->queryVmaUsedBytes(blocks, allocations) : 0;
    }
    void ViewportReferenceRenderer::prepareImport(GraphicsContext& graphics, const ViewportFrameDesc& desc,
                                                  ViewRenderState& view, ViewportReferenceRenderer* resident) {
        impl_->params = referenceParams(desc, view, impl_->split_output_lifetimes);
        if (auto* context = vulkanContextOrNull(&graphics))
            impl_->pass.prepareImport(*context, impl_->params, resident ? &resident->impl_->pass : nullptr);
    }
    void ViewportReferenceRenderer::discardImportMesh(uint64_t mesh_id) { impl_->pass.discardImportMesh(mesh_id); }
    SceneUpscalerSelection ViewportReferenceRenderer::sceneUpscalerSelection() const { return impl_->pass.sceneUpscalerSelection(); }

    struct OffscreenViewportRenderer::Impl {
        explicit Impl(GraphicsContext& graphics) : context(vulkanContextOrNull(&graphics)) {}

        VulkanContext* context = nullptr;
        VulkanViewportPass pass;
        std::unique_ptr<ViewRenderState> view;
        std::set<std::size_t> frame_slots;

        void dropView() {
            if (!view)
                return;
            vulkanViewRenderState(*view).viewport_interop_.shutdown(context);
            view.reset();
        }
    };

    OffscreenViewportRenderer::OffscreenViewportRenderer(GraphicsContext& graphics)
        : impl_(std::make_unique<Impl>(graphics)) {}

    OffscreenViewportRenderer::~OffscreenViewportRenderer() {
        release();
        if (impl_->context)
            impl_->pass.shutdown();
    }

    bool OffscreenViewportRenderer::supported(const bool require_depth) const {
        return impl_->context && impl_->context->validateOffscreenCapture(require_depth);
    }

    lfs::Status OffscreenViewportRenderer::checkSize(const glm::ivec2 render_size, std::uint64_t effect_scratch_bytes,
                                                     const bool several_renders) const {
        auto* const context = impl_->context;
        if (!context || render_size.x <= 0 || render_size.y <= 0)
            return lfs::Status::failure(offscreenError(lfs::ErrorCode::InvalidArgument, "Offscreen viewport is unavailable or empty"));
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(context->physicalDevice(), &properties);
        const VkExtent2D extent{static_cast<std::uint32_t>(render_size.x), static_cast<std::uint32_t>(render_size.y)};
        if (std::max(extent.width, extent.height) > properties.limits.maxImageDimension2D ||
            extent.width > properties.limits.maxFramebufferWidth || extent.height > properties.limits.maxFramebufferHeight)
            return lfs::Status::failure(offscreenError(lfs::ErrorCode::InvalidArgument, "Offscreen viewport dimensions exceed the Vulkan limits"));
        if (several_renders) {
            const std::uint64_t scene_copy_bytes = std::uint64_t{4} * extent.width * extent.height;
            effect_scratch_bytes += (context->framesInFlight() - 1) * (effect_scratch_bytes + scene_copy_bytes);
        }
        if (!context->fitsOffscreenCaptureAttachments(extent, effect_scratch_bytes))
            return lfs::Status::failure(offscreenError(
                lfs::ErrorCode::ResourceExhausted,
                std::format("Offscreen viewport {} x {} exceeds the available Vulkan memory budget", extent.width, extent.height)));
        return {};
    }

    lfs::Result<ViewRenderState*> OffscreenViewportRenderer::begin() {
        auto* const context = impl_->context;
        if (!context)
            return offscreenError(lfs::ErrorCode::Unsupported, "Offscreen viewport rendering needs the Vulkan viewport");
        if (context->hasActiveFrame())
            return offscreenError(lfs::ErrorCode::FailedPrecondition, "Cannot export camera effects during an active Vulkan frame");
        if (!context->waitForSubmittedFrames())
            return offscreenError(lfs::ErrorCode::Internal, "Unable to retire Vulkan frames before the offscreen export");
        impl_->dropView();
        impl_->view = std::make_unique<ViewRenderState>();
        return impl_->view.get();
    }

    lfs::Result<WindowCapture> OffscreenViewportRenderer::compose(const ViewportFrameResult& output,
                                                                  const ViewportFrameDesc& scene, const bool keep_targets) {
        if (!impl_->context || !impl_->view)
            return offscreenError(lfs::ErrorCode::FailedPrecondition, "Offscreen viewport has no render to compose");
        auto& context = *impl_->context;
        auto& view = *impl_->view;
        auto& interop = vulkanViewRenderState(view).viewport_interop_;
        publishViewportReference(view, output, false);
        interop.prepareFrame(context, false);
        VkClearValue clear{};
        clear.color.float32[3] = 1.0f;
        VulkanContext::Frame frame{};
        if (!context.beginOffscreenFrame({static_cast<std::uint32_t>(output.size.x), static_cast<std::uint32_t>(output.size.y)},
                                         clear, frame))
            return offscreenError(lfs::ErrorCode::Internal, context.lastError());
        impl_->frame_slots.insert(frame.frame_slot);

        const bool finished = context.finishActiveRendering(frame.command_buffer);
        const bool synchronized = finished && recordInterop(context, frame, interop);
        if (!finished || !context.restartActiveRendering(frame.command_buffer, frame) || !synchronized)
            return offscreenError(lfs::ErrorCode::Internal, context.lastError());

        ViewportFrameDesc desc = scene;
        desc.frame_slot = frame.frame_slot;
        desc.framebuffer_extent = {frame.extent.width, frame.extent.height};
        desc.viewport_pos = {0.0f, 0.0f};
        desc.viewport_size = {static_cast<float>(frame.extent.width), static_cast<float>(frame.extent.height)};
        desc.framebuffer_scale = {1.0f, 1.0f};
        std::array<std::shared_ptr<void>, 2> lifetimes;
        auto params = referenceParams(desc, view, lifetimes);
        params.camera_effects_frame = &frame;
        if (params.camera_dof.needsDepth() && (!params.camera_dof_depth_ready || !context.sceneDepthSampleView(frame)))
            return offscreenError(lfs::ErrorCode::Unsupported, "Camera effects have no depth for the offscreen viewport");
        if (!impl_->pass.init(context))
            return offscreenError(lfs::ErrorCode::Internal, "Unable to initialize the offscreen viewport pass");
        bool recorded = false;
        params.camera_effects_recorded = &recorded;
        impl_->pass.prepare(context, params);
        impl_->pass.record(frame.command_buffer, frame.extent, params);
        if (!recorded)
            return offscreenError(lfs::ErrorCode::Internal, "Unable to compose the offscreen viewport with camera effects");
        auto capture = context.captureAndEndActiveFrameRgba(false, keep_targets);
        if (!capture)
            return offscreenError(lfs::ErrorCode::Internal, std::move(capture.error()));
        return WindowCapture{capture->width, capture->height, std::move(capture->rgba)};
    }

    void OffscreenViewportRenderer::release() {
        auto* const context = impl_->context;
        if (!context)
            return;
        context->discardOffscreenFrame();
        if (!context->waitForSubmittedFrames())
            return;
        for (const auto slot : impl_->frame_slots)
            impl_->pass.releaseOffscreenResources(slot);
        impl_->frame_slots.clear();
        impl_->dropView();
    }

    std::unique_ptr<ViewportReferenceRenderer> createViewportReferenceRenderer(
        GraphicsContext&, std::shared_ptr<ViewportReferenceResources>& resources) {
        if (!resources)
            resources = std::make_shared<ViewportReferenceResources>();
        return std::make_unique<ViewportReferenceRenderer>(resources);
    }
} // namespace lfs::vis
