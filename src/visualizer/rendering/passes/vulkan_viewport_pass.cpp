/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "vulkan_viewport_pass.hpp"

#include "config.h"
#include "core/logger.hpp"
#include "core/services.hpp"
#include "core/tensor_vignette.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "gui/ui_texture.hpp"
#include "gui/vulkan_ui_texture.hpp"
#include "rendering/output_image_pool.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/scene_upscaler_plugin.hpp"
#include "rendering/viewport_geometry.hpp"
#include "rendering/vulkan_wait.hpp"
#include "shared_viewport_gpu_assets.hpp"
#include "viewport_pass_graph.hpp"
#include "vulkan_environment_pass.hpp"
#include "vulkan_mesh_pass.hpp"
#include "vulkan_scene_image_uploader.hpp"
#include "window/vulkan_barrier2.hpp"
#include "window/vulkan_context.hpp"
#include "window/vulkan_result.hpp"

#include "viewport/frustum.vert.spv.h"
#include "viewport/grid.frag.spv.h"
#include "viewport/grid.vert.spv.h"
#include "viewport/overlay.frag.spv.h"
#include "viewport/overlay.vert.spv.h"
#include "viewport/pivot.frag.spv.h"
#include "viewport/pivot.vert.spv.h"
#include "viewport/scene.frag.spv.h"
#include "viewport/scene_spatial.frag.spv.h"
#include "viewport/screen_quad.vert.spv.h"
#include "viewport/shape_overlay.frag.spv.h"
#include "viewport/shape_overlay.vert.spv.h"
#include "viewport/textured_overlay.frag.spv.h"
#include "viewport/textured_overlay.vert.spv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lfs::vis {

    namespace {

        [[nodiscard]] const char* waitOutcomeLabel(const lfs::rendering::WaitOutcome outcome) noexcept {
            using lfs::rendering::WaitOutcome;
            switch (outcome) {
            case WaitOutcome::Ready: return "Ready";
            case WaitOutcome::Cancelled: return "Cancelled";
            case WaitOutcome::Shutdown: return "Shutdown";
            case WaitOutcome::Quarantined: return "Quarantined";
            }
            return "Unknown";
        }

        [[nodiscard]] std::string formatWaitFailure(
            const lfs::Result<lfs::rendering::WaitOutcome>& outcome) {
            if (outcome.has_value()) {
                return waitOutcomeLabel(*outcome);
            }
            return std::string(outcome.error().detail());
        }

        struct Vertex {
            glm::vec2 position;
            glm::vec2 uv;
        };

        struct GridUniform {
            glm::mat4 view_projection{1.0f};
            glm::vec4 view_position_plane{0.0f};
            glm::vec4 opacity_ortho{0.0f};
            glm::vec4 pivot_radius{0.0f};
            glm::vec4 ray_origin{0.0f};
            glm::vec4 ray_origin_x{0.0f};
            glm::vec4 ray_origin_y{0.0f};
            glm::vec4 ray_dir{0.0f};
            glm::vec4 ray_dir_x{0.0f};
            glm::vec4 ray_dir_y{0.0f};
        };

        struct GridPush {
            std::int32_t grid_index = 0;
        };

        struct PivotPush {
            glm::vec4 center_size{0.0f};
            glm::vec4 color_opacity{0.26f, 0.59f, 0.98f, 1.0f};
        };

        struct ScenePush {
            glm::vec2 uv_scale{1.0f, 1.0f};
            glm::vec2 uv_clamp_max{1.0f, 1.0f};
        };

        struct TexturedOverlayPush {
            glm::vec4 tint_opacity{1.0f, 1.0f, 1.0f, 0.8f};
            glm::vec4 effects{0.0f};
            // x,y: viewport origin (framebuffer px). z,w: viewport size (framebuffer px).
            glm::vec4 viewport_rect{0.0f, 0.0f, 0.0f, 0.0f};
            // x: depth_available, y: flip-y, z/w unused.
            glm::vec4 depth_params{0.0f, 0.0f, 0.0f, 0.0f};
            // xy = uv_scale, zw = uv_clamp_max for padded splat depth.
            glm::vec4 uv_region{1.0f, 1.0f, 1.0f, 1.0f};
            glm::vec4 ndc_to_view_coeffs{0.0f};
        };

        struct ShapeOverlayPush {
            // x,y: viewport origin (framebuffer px). z,w: viewport size (framebuffer px).
            glm::vec4 viewport_rect{0.0f, 0.0f, 0.0f, 0.0f};
            // x: depth_available (1.0 = sample splat depth, 0.0 = skip fade),
            // y: flip-y when sampling depth UV. z,w unused (or thickness/projection).
            glm::vec4 params{0.0f, 0.0f, 0.0f, 0.0f};
            // xy = uv_scale, zw = uv_clamp_max for padded splat depth.
            glm::vec4 uv_region{1.0f, 1.0f, 1.0f, 1.0f};
            glm::vec4 ndc_to_view_coeffs{0.0f};
        };

        struct FrustumPush {
            glm::vec4 viewport_rect{0.0f, 0.0f, 0.0f, 0.0f};
            glm::vec4 params{0.0f, 0.0f, 0.0f, 0.0f};
            glm::vec4 uv_region{1.0f, 1.0f, 1.0f, 1.0f};
            glm::vec4 ndc_to_view_coeffs{0.0f};
            glm::mat4 view{1.0f};
            glm::vec4 viewport_panel{0.0f, 0.0f, 0.0f, 0.0f};
            glm::vec4 projection{0.0f, 0.0f, 0.0f, 0.0f};
        };
        // 160 bytes exceeds the 128-byte Vulkan minimum for maxPushConstantsSize.
        // createPipeline checks the actual physical-device limit before creating the layout.
        static_assert(sizeof(FrustumPush) <= 256);

        constexpr std::uint32_t kFrustumVertexCount = 13 * 6;
        constexpr float kFrustumLineThickness = 1.5f;

        [[nodiscard]] VkDescriptorSet descriptorSetFromId(const std::uintptr_t texture_id) {
            return reinterpret_cast<VkDescriptorSet>(texture_id);
        }

        [[nodiscard]] FramebufferRect toFramebufferRect(
            const VulkanViewportPassParams& params,
            const glm::vec2& viewport_pos,
            const glm::vec2& viewport_size,
            const VkExtent2D extent) {
            return scaledFramebufferRect(viewport_pos, viewport_size, params.framebuffer_scale,
                                         glm::ivec2(static_cast<int>(extent.width), static_cast<int>(extent.height)));
        }

        [[nodiscard]] FramebufferRect toFramebufferRect(
            const VulkanViewportPassParams& params,
            const VkExtent2D extent) {
            return toFramebufferRect(params, params.viewport_pos, params.viewport_size, extent);
        }

        [[nodiscard]] FramebufferRect toFramebufferRect(
            const VulkanViewportPassParams& params,
            const VulkanViewportGridOverlay& grid,
            const VkExtent2D extent) {
            return toFramebufferRect(params, grid.viewport_pos, grid.viewport_size, extent);
        }
    } // namespace

    struct VulkanViewportPass::Impl {
        VkDevice device = VK_NULL_HANDLE;
        VulkanContext* context = nullptr;
        VmaAllocator allocator = VK_NULL_HANDLE;
        VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
        VkQueue graphics_queue = VK_NULL_HANDLE;
        std::uint32_t graphics_queue_family = 0;
        VkFormat color_format = VK_FORMAT_UNDEFINED;
        VkFormat depth_stencil_format = VK_FORMAT_UNDEFINED;
        std::size_t frames_in_flight = 1;

        VkBuffer quad_buffer = VK_NULL_HANDLE;
        VmaAllocation quad_allocation = VK_NULL_HANDLE;
        bool quad_flip_y = false;
        bool quad_initialized = false;

        struct DynamicBuffer {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            std::size_t capacity = 0;
            std::uint32_t count = 0;
        };

        struct FrameResources {
            DynamicBuffer overlay;
            DynamicBuffer shape_overlay;
            DynamicBuffer ui_shape_overlay;
            DynamicBuffer textured_overlay;
            DynamicBuffer ui_textured_overlay;
            DynamicBuffer grid_uniform;
            DynamicBuffer frustum_instances;
            const VulkanViewportFrustumOverlayData* uploaded_frustum_overlay = nullptr;
            std::uint64_t uploaded_frustum_overlay_generation = 0;
            VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;
            VkDescriptorSet grid_descriptor_set = VK_NULL_HANDLE;
            VkDescriptorSet frustum_descriptor_set = VK_NULL_HANDLE;
            VkDescriptorSet shape_overlay_descriptor_set = VK_NULL_HANDLE;
            VkImageView bound_shape_overlay_depth_view = VK_NULL_HANDLE;
            bool temporal_presentation = false;
            bool temporal_split_presentation = false;
            VulkanSplitViewParams effective_split_view;
            std::uint64_t bound_shape_overlay_depth_revision = 0;
            VkDescriptorSet split_right_shape_overlay_descriptor_set = VK_NULL_HANDLE;
            VkImageView bound_split_right_shape_overlay_depth_view = VK_NULL_HANDLE;
            std::uint64_t bound_split_right_shape_overlay_depth_revision = 0;
            bool scene_split_active = false;
            bool use_left_mesh_depth = false;
            bool split_has_left_depth = false;
            bool split_has_right_depth = false;
        };
        std::vector<FrameResources> frame_resources;

        VkSampler scene_sampler = VK_NULL_HANDLE;
        VkDescriptorSetLayout scene_descriptor_layout = VK_NULL_HANDLE;
        VkDescriptorPool scene_descriptor_pool = VK_NULL_HANDLE;
        VulkanSceneImageUploader scene_image_uploader;
        std::shared_ptr<SharedViewportGpuAssets> gpu_assets;
        VulkanSceneImageUploader offscreen_scene_image_uploader;
        VkDescriptorSet offscreen_scene_descriptor_set = VK_NULL_HANDLE;
        VulkanMeshPass mesh_pass;
        VulkanEnvironmentPass environment_pass;
        VulkanDepthBlitPass depth_blit_pass;
        VulkanCameraEffectsPass camera_effects_pass;
        bool camera_depth_missing = false;
        VulkanDepthBlitPass split_depth_blit_pass;
        VulkanSplitViewPass split_view_pass;
        VulkanSceneTemporalPipeline temporal_pipeline;
        bool temporal_pipeline_initialized = false;
        VulkanScenePluginPipeline plugin_pipeline;
        bool plugin_pipeline_initialized = false;
        bool plugin_resources_active = false;
        // Backend whose runtime or request contract failed; stays latched until the
        // user selects another backend.
        std::optional<SceneUpscalerBackend> plugin_failure_backend;

        VkDescriptorSetLayout grid_descriptor_layout = VK_NULL_HANDLE;
        VkDescriptorPool grid_descriptor_pool = VK_NULL_HANDLE;

        VkDescriptorSetLayout frustum_descriptor_layout = VK_NULL_HANDLE;
        VkDescriptorPool frustum_descriptor_pool = VK_NULL_HANDLE;

        VkSampler shape_overlay_depth_sampler = VK_NULL_HANDLE;
        VkImage shape_overlay_dummy_depth_image = VK_NULL_HANDLE;
        VmaAllocation shape_overlay_dummy_depth_alloc = VK_NULL_HANDLE;
        VkImageView shape_overlay_dummy_depth_view = VK_NULL_HANDLE;
        std::string shape_overlay_dummy_depth_vram_label;
        VkDescriptorSetLayout shape_overlay_descriptor_layout = VK_NULL_HANDLE;
        VkDescriptorPool shape_overlay_descriptor_pool = VK_NULL_HANDLE;

        VkPipelineLayout scene_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline scene_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout scene_spatial_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline scene_spatial_pipeline = VK_NULL_HANDLE;
        bool scene_spatial_pipeline_failed = false;
        SceneUpscalerSelection scene_upscaler_selection{};
        std::optional<SceneUpscalerSelection> logged_scene_upscaler_selection;
        std::string temporal_failure;
        std::string plugin_failure;
        gui::UiTexture vignette_texture;
        std::optional<std::tuple<uint32_t, uint32_t, float, float, float>> vignette_key;
        VkPipelineLayout grid_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline grid_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout overlay_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline overlay_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout shape_overlay_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline shape_overlay_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout textured_overlay_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline textured_overlay_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout pivot_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline pivot_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout frustum_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline frustum_pipeline = VK_NULL_HANDLE;

        // Declarative pass-graph: record() runs this ordered set of sub-passes, each gated by its
        // own active() condition, rebinding shared viewport/quad state between them.
        ViewportPassGraph graph_;
        std::vector<std::unique_ptr<ViewportSubPass>> graph_passes_;

        [[nodiscard]] bool init(VulkanContext& ctx) {
            if (device != VK_NULL_HANDLE) {
                return true;
            }
            this->context = &ctx;
            device = ctx.device();
            allocator = ctx.allocator();
            pipeline_cache = ctx.pipelineCache();
            graphics_queue = ctx.graphicsQueue();
            graphics_queue_family = ctx.graphicsQueueFamily();
            color_format = ctx.swapchainFormat();
            depth_stencil_format = ctx.depthStencilFormat();
            frames_in_flight = std::max<std::size_t>(1, ctx.framesInFlight());
            frame_resources.resize(frames_in_flight);
            if (device == VK_NULL_HANDLE || allocator == VK_NULL_HANDLE ||
                graphics_queue == VK_NULL_HANDLE || color_format == VK_FORMAT_UNDEFINED ||
                depth_stencil_format == VK_FORMAT_UNDEFINED) {
                LOG_ERROR("Vulkan viewport pass requires an initialized context (device={:#x}, allocator={:#x}, graphics_queue={:#x}, color_format={}, depth_stencil_format={}, frame_count={}) ({}:{})",
                          vkHandleValue(device),
                          reinterpret_cast<std::uintptr_t>(allocator),
                          vkHandleValue(graphics_queue),
                          static_cast<int>(color_format),
                          static_cast<int>(depth_stencil_format),
                          frames_in_flight,
                          __FILE__,
                          __LINE__);
                device = VK_NULL_HANDLE;
                return false;
            }

            if (!createSampler() || !scene_image_uploader.init(ctx, scene_sampler) ||
                !createSceneDescriptors() || !createGridResources() ||
                !createFrustumResources() ||
                !createShapeOverlayDescriptors() ||
                !createQuadBuffer() || !createPipelines()) {
                reset();
                return false;
            }
            if (!gpu_assets) {
                gpu_assets = std::make_shared<SharedViewportGpuAssets>();
            }
            if (!gpu_assets->ensureContext(ctx)) {
                LOG_ERROR("Vulkan viewport pass: shared scene GPU assets init failed");
                reset();
                return false;
            }
            if (!mesh_pass.init(ctx, color_format, depth_stencil_format, gpu_assets,
                                [rendering = services().renderingOrNull()] {
                                    if (rendering)
                                        rendering->markDirty(DirtyFlag::OVERLAY, FrameReason::AsyncCompletion, "collision_upload");
                                })) {
                LOG_ERROR("Vulkan viewport pass: mesh sub-pass init failed");
                reset();
                return false;
            }
            if (!environment_pass.init(ctx, color_format, depth_stencil_format, quad_buffer, gpu_assets)) {
                LOG_ERROR("Vulkan viewport pass: environment sub-pass init failed");
                reset();
                return false;
            }
            if (!depth_blit_pass.init(ctx, color_format, depth_stencil_format, quad_buffer)) {
                LOG_ERROR("Vulkan viewport pass: depth-blit sub-pass init failed");
                reset();
                return false;
            }
            if (!split_depth_blit_pass.init(ctx, color_format, depth_stencil_format, quad_buffer)) {
                LOG_ERROR("Vulkan viewport pass: split depth-blit sub-pass init failed");
                reset();
                return false;
            }
            if (!split_view_pass.init(ctx, color_format, depth_stencil_format, quad_buffer)) {
                LOG_ERROR("Vulkan viewport pass: split-view sub-pass init failed");
                reset();
                return false;
            }
            registerGraphPasses();
            graph_.finalize();
            return true;
        }

        // Registers a sub-pass into graph_. active() is the authoritative draw condition: the graph
        // skips the pass when it returns false, so the matching recordXxx asserts the precondition
        // rather than re-checking it.
        void addGraphPass(const char* name, ViewportPhase phase,
                          LambdaSubPass::ActiveFn active, LambdaSubPass::RecordFn record) {
            graph_passes_.push_back(
                std::make_unique<LambdaSubPass>(name, phase, std::move(active), std::move(record)));
            graph_.add(*graph_passes_.back());
        }

        void registerGraphPasses() {
            using P = ViewportPhase;
            const auto rect_of = [](const ViewportRecordContext& c) {
                return FramebufferRect{c.rect_x, c.rect_y, c.rect_w, c.rect_h};
            };
            addGraphPass(
                "environment", P::Background,
                [this](const VulkanViewportPassParams& p) {
                    return p.environment.enabled && environment_pass.hasTexture(p.frame_slot);
                },
                [this, rect_of](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordEnvironmentPass(c.cmd, rect_of(c), p);
                });
            addGraphPass(
                "scene", P::Scene,
                [this](const VulkanViewportPassParams& p) {
                    if (sceneSplitActive(p)) {
                        return true;
                    }
                    const auto [uploader, descriptor_set] = sceneBinding(p.frame_slot);
                    return uploader.hasImage() && scene_pipeline != VK_NULL_HANDLE &&
                           descriptor_set != VK_NULL_HANDLE;
                },
                [this, rect_of](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordScenePass(c.cmd, rect_of(c), p);
                });
            addGraphPass(
                "point_pick_surface_hover", P::WorldOverlay,
                [this](const VulkanViewportPassParams& p) {
                    return surfaceHoverDepth(p) != nullptr &&
                           surfaceHoverPass(p).hasDepth(p.frame_slot);
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordSurfaceHover(c, p);
                });
            addGraphPass(
                "depth_blit", P::DepthBlit,
                [this](const VulkanViewportPassParams& p) {
                    if (p.mesh_items.empty()) {
                        return false;
                    }
                    if (!sceneSplitActive(p)) {
                        return depth_blit_pass.hasDepth(p.frame_slot);
                    }
                    return (!p.mesh_panels.empty() && depth_blit_pass.hasDepth(p.frame_slot)) ||
                           (p.mesh_panels.size() > 1 && split_depth_blit_pass.hasDepth(p.frame_slot));
                },
                [this, rect_of](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordDepthBlitPass(c.cmd, rect_of(c), p);
                });
            addGraphPass(
                "mesh", P::Geometry,
                [](const VulkanViewportPassParams& p) { return !p.mesh_items.empty(); },
                [this, rect_of](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordMeshPass(c.cmd, rect_of(c), p);
                });
            addGraphPass(
                "camera_effects", P::Geometry,
                [this](const VulkanViewportPassParams& p) {
                    if (!p.camera_effects_frame)
                        return false;
                    const bool has_color = p.external_scene_image_view != VK_NULL_HANDLE ||
                                           p.scene_image || !p.mesh_items.empty();
                    return (p.camera_dof.chromatic.x != 0.0f && has_color) ||
                           (p.camera_dof.needsDepth() && cameraDepthMatched(p));
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    auto optics = p.camera_dof;
                    if (optics.needsDepth() && !cameraDepthMatched(p)) {
                        // Live aberration can continue while depth catches up. A
                        // still export must include every requested camera effect.
                        if (p.camera_effects_recorded)
                            return;
                        optics.lens.pupil_radius = 0.0f;
                        optics.air.w = 0.0f;
                    }
                    const bool recorded = camera_effects_pass.record(
                        *context, *p.camera_effects_frame, {{c.rect_x, c.rect_y}, {c.rect_w, c.rect_h}},
                        optics, p.depth_blit, p.depth_blit.external_image_view,
                        [this](auto shader, auto descriptors, auto extra_descriptors, const auto& push, auto& layout, auto& pipeline) {
                            return createPipeline(viewport_shaders::kScreenQuadVertSpv, shader, "camera_effects", descriptors, &push,
                                                  false, PipelineVertexLayout::ScreenQuad, layout, pipeline,
                                                  extra_descriptors, false, false);
                        });
                    if (p.camera_effects_recorded)
                        *p.camera_effects_recorded = recorded;
                });
            addGraphPass(
                "scene_capture", P::Geometry,
                [](const VulkanViewportPassParams& p) {
                    return p.needsComposedSceneCapture() && p.record_scene_capture != nullptr;
                },
                [](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    (void)p.record_scene_capture(p.scene_capture_context, c.cmd);
                });
            addGraphPass(
                "textured_overlay", P::WorldOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return frame.textured_overlay.count > 0 && textured_overlay_pipeline != VK_NULL_HANDLE &&
                           frame.textured_overlay.buffer != VK_NULL_HANDLE && !texturedOverlays(p).empty();
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    recordTexturedOverlayPass(c, p, texturedOverlays(p), frame.textured_overlay,
                                              c.world_depth_params_push, /*apply_depth_test=*/true);
                });
            addGraphPass(
                "base_overlay", P::WorldOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return overlaySplit(frame, p).base > 0 && overlay_pipeline != VK_NULL_HANDLE &&
                           frame.overlay.buffer != VK_NULL_HANDLE;
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordBaseOverlayPass(c.cmd, p);
                });
            addGraphPass(
                "world_shape_overlay", P::WorldOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return frame.shape_overlay.count > 0 && shape_overlay_pipeline != VK_NULL_HANDLE &&
                           frame.shape_overlay.buffer != VK_NULL_HANDLE;
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordWorldShapePass(c, p);
                });
            addGraphPass(
                "frustum", P::WorldOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return frame.frustum_instances.count > 0 && frustum_pipeline != VK_NULL_HANDLE &&
                           frame.frustum_descriptor_set != VK_NULL_HANDLE &&
                           frame.shape_overlay_descriptor_set != VK_NULL_HANDLE &&
                           frame.frustum_instances.buffer != VK_NULL_HANDLE && !frustumBatches(p).empty();
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordFrustumPass(c, p);
                });
            addGraphPass(
                "pivot", P::WorldOverlay,
                [this](const VulkanViewportPassParams& p) {
                    return !p.pivot_overlays.empty() && pivot_pipeline != VK_NULL_HANDLE;
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordPivotPass(c.cmd, p);
                });
            addGraphPass(
                "grid", P::WorldOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return frame.grid_uniform.count > 0 && grid_pipeline != VK_NULL_HANDLE &&
                           frame.grid_descriptor_set != VK_NULL_HANDLE &&
                           frame.grid_uniform.buffer != VK_NULL_HANDLE;
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordGridOverlays(c.cmd, c.extent, p);
                });
            addGraphPass(
                "vignette", P::Effect,
                [this](const VulkanViewportPassParams& p) {
                    return p.vignette_enabled && scene_pipeline != VK_NULL_HANDLE;
                },
                [this, rect_of](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordVignettePass(c.cmd, rect_of(c), p);
                });
            addGraphPass(
                "ui_shape_overlay", P::UiOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return frame.ui_shape_overlay.count > 0 && shape_overlay_pipeline != VK_NULL_HANDLE &&
                           frame.ui_shape_overlay.buffer != VK_NULL_HANDLE;
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordUiShapePass(c, p);
                });
            addGraphPass(
                "ui_textured_overlay", P::UiOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return frame.ui_textured_overlay.count > 0 && textured_overlay_pipeline != VK_NULL_HANDLE &&
                           frame.ui_textured_overlay.buffer != VK_NULL_HANDLE && !p.ui_textured_overlays.empty();
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    // depth_params = 0 → UI text/icons always render in front of the scene.
                    recordTexturedOverlayPass(c, p, p.ui_textured_overlays, frame.ui_textured_overlay,
                                              glm::vec4(0.0f), /*apply_depth_test=*/false);
                });
            addGraphPass(
                "post_ui_overlay", P::UiOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return overlaySplit(frame, p).post_ui > 0 && overlay_pipeline != VK_NULL_HANDLE &&
                           frame.overlay.buffer != VK_NULL_HANDLE;
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordPostUiOverlayPass(c.cmd, p);
                });
        }

        [[nodiscard]] const std::vector<VulkanViewportTexturedOverlay>& texturedOverlays(
            const VulkanViewportPassParams& params) const {
            return params.frustum_overlay_data
                       ? params.frustum_overlay_data->textured_overlays
                       : params.textured_overlays;
        }

        [[nodiscard]] const std::vector<VulkanViewportTexturedOverlayVertex>& texturedMeshVertices(
            const VulkanViewportPassParams& params) const {
            return params.frustum_overlay_data
                       ? params.frustum_overlay_data->textured_mesh_vertices
                       : params.textured_mesh_vertices;
        }

        [[nodiscard]] const std::vector<VulkanViewportFrustumInstance>& frustumInstances(
            const VulkanViewportPassParams& params) const {
            return params.frustum_overlay_data
                       ? params.frustum_overlay_data->frustum_instances
                       : params.frustum_instances;
        }

        [[nodiscard]] const std::vector<VulkanViewportFrustumBatch>& frustumBatches(
            const VulkanViewportPassParams& params) const {
            return params.frustum_overlay_data
                       ? params.frustum_overlay_data->frustum_batches
                       : params.frustum_batches;
        }

        [[nodiscard]] bool createBuffer(const VkDeviceSize size,
                                        const VkBufferUsageFlags usage,
                                        VkBuffer& buffer,
                                        VmaAllocation& allocation) const {
            VkBufferCreateInfo buffer_info{};
            buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            buffer_info.size = size;
            buffer_info.usage = usage;
            buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VmaAllocationCreateInfo allocation_info{};
            allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            allocation_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;

            const VkResult result =
                vmaCreateBuffer(allocator, &buffer_info, &allocation_info, &buffer, &allocation, nullptr);
            if (result != VK_SUCCESS) {
                buffer = VK_NULL_HANDLE;
                allocation = VK_NULL_HANDLE;
                return reportVkFailure(
                    "vmaCreateBuffer(allocator, &buffer_info, &allocation_info, &buffer, &allocation, nullptr)",
                    result,
                    std::format("Viewport host-visible buffer allocation failed (allocator={:#x}, requested_size={}, usage={:#x})",
                                reinterpret_cast<std::uintptr_t>(allocator),
                                size,
                                static_cast<std::uint32_t>(usage)));
            }
            return true;
        }

        [[nodiscard]] bool writeAllocation(const VmaAllocation allocation,
                                           const void* const source,
                                           const VkDeviceSize size) const {
            if (allocation == VK_NULL_HANDLE || !source || size == 0) {
                return logVkFailure(std::format(
                    "Viewport buffer write requires an allocation, source pointer, and non-zero size (allocation={:#x}, source={:#x}, write_size={}) ({}:{})",
                    reinterpret_cast<std::uintptr_t>(allocation),
                    reinterpret_cast<std::uintptr_t>(source),
                    size,
                    __FILE__,
                    __LINE__));
            }
            void* mapped = nullptr;
            const VkResult map_result = vmaMapMemory(allocator, allocation, &mapped);
            if (map_result != VK_SUCCESS) {
                return reportVkFailure(
                    "vmaMapMemory(allocator, allocation, &mapped)",
                    map_result,
                    std::format("Viewport buffer allocation could not be mapped (allocator={:#x}, allocation={:#x}, source={:#x}, write_size={})",
                                reinterpret_cast<std::uintptr_t>(allocator),
                                reinterpret_cast<std::uintptr_t>(allocation),
                                reinterpret_cast<std::uintptr_t>(source),
                                size));
            }
            if (mapped == nullptr) {
                return logVkFailure(std::format(
                    "Viewport buffer mapping returned success with a null pointer (allocator={:#x}, allocation={:#x}, source={:#x}, write_size={}, mapped={:#x}) ({}:{})",
                    reinterpret_cast<std::uintptr_t>(allocator),
                    reinterpret_cast<std::uintptr_t>(allocation),
                    reinterpret_cast<std::uintptr_t>(source),
                    size,
                    reinterpret_cast<std::uintptr_t>(mapped),
                    __FILE__,
                    __LINE__));
            }
            std::memcpy(mapped, source, static_cast<std::size_t>(size));
            const VkResult flush_result = vmaFlushAllocation(allocator, allocation, 0, size);
            vmaUnmapMemory(allocator, allocation);
            if (flush_result != VK_SUCCESS) {
                return reportVkFailure(
                    "vmaFlushAllocation(allocator, allocation, 0, size)",
                    flush_result,
                    std::format("Viewport buffer flush failed (allocator={:#x}, allocation={:#x}, offset=0, flush_size={})",
                                reinterpret_cast<std::uintptr_t>(allocator),
                                reinterpret_cast<std::uintptr_t>(allocation),
                                size));
            }
            return true;
        }

        [[nodiscard]] FrameResources& resourcesForFrame(const std::size_t frame_slot) {
            if (frame_slot >= frame_resources.size()) [[unlikely]] {
                throw std::logic_error(std::format(
                    "Viewport frame slot is outside the resource ring (frame_slot={}, ring_size={}) ({}:{})",
                    frame_slot,
                    frame_resources.size(),
                    __FILE__,
                    __LINE__));
            }
            return frame_resources[frame_slot];
        }

        [[nodiscard]] const FrameResources& resourcesForFrame(const std::size_t frame_slot) const {
            if (frame_slot >= frame_resources.size()) [[unlikely]] {
                throw std::logic_error(std::format(
                    "Viewport frame slot is outside the resource ring (frame_slot={}, ring_size={}) ({}:{})",
                    frame_slot,
                    frame_resources.size(),
                    __FILE__,
                    __LINE__));
            }
            return frame_resources[frame_slot];
        }

        void destroyDynamicBuffer(DynamicBuffer& resource) const {
            if (resource.buffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator, resource.buffer, resource.allocation);
            }
            resource = {};
        }

        [[nodiscard]] bool ensureDynamicBuffer(DynamicBuffer& resource,
                                               const std::size_t element_count,
                                               const std::size_t element_size,
                                               const std::size_t initial_capacity,
                                               const VkBufferUsageFlags usage) const {
            if (element_count == 0) {
                resource.count = 0;
                return true;
            }
            if (resource.buffer != VK_NULL_HANDLE && resource.capacity >= element_count) {
                return true;
            }

            destroyDynamicBuffer(resource);
            std::size_t capacity = initial_capacity;
            while (capacity < element_count) {
                capacity *= 2;
            }
            if (!createBuffer(static_cast<VkDeviceSize>(element_size * capacity),
                              usage,
                              resource.buffer,
                              resource.allocation)) {
                resource = {};
                return false;
            }
            resource.capacity = capacity;
            return true;
        }

        [[nodiscard]] bool createSampler() {
            VkSamplerCreateInfo sampler_info{};
            sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sampler_info.magFilter = VK_FILTER_LINEAR;
            sampler_info.minFilter = VK_FILTER_LINEAR;
            sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
            sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sampler_info.maxLod = 1.0f;
            if (!vk_try_bool(
                    vkCreateSampler(device, &sampler_info, nullptr, &scene_sampler),
                    "vkCreateSampler(device, &sampler_info, nullptr, &scene_sampler)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport scene sampler creation failed (device={:#x}, mag_filter={}, min_filter={}, address_mode={})",
                        vkHandleValue(device),
                        static_cast<int>(sampler_info.magFilter),
                        static_cast<int>(sampler_info.minFilter),
                        static_cast<int>(sampler_info.addressModeU)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_SAMPLER,
                                        scene_sampler,
                                        "viewport.scene.sampler");
            return true;
        }

        [[nodiscard]] bool createSceneDescriptors() {
            VkDescriptorSetLayoutBinding binding{};
            binding.binding = 0;
            binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            VkDescriptorSetLayoutCreateInfo layout_info{};
            layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            layout_info.bindingCount = 1;
            layout_info.pBindings = &binding;
            if (!vk_try_bool(
                    vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &scene_descriptor_layout),
                    "vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &scene_descriptor_layout)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport scene descriptor-set layout creation failed (device={:#x}, binding_count={}, descriptor_type={})",
                        vkHandleValue(device),
                        layout_info.bindingCount,
                        static_cast<int>(binding.descriptorType)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT,
                                        scene_descriptor_layout,
                                        "viewport.scene.descriptor.layout");

            // The offscreen image expires after readback. The live descriptor
            // must keep its own binding when resize defers new interop uploads.
            const auto descriptor_count = static_cast<std::uint32_t>(frame_resources.size() + 1);
            VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptor_count};
            VkDescriptorPoolCreateInfo pool_info{};
            pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pool_info.maxSets = descriptor_count;
            pool_info.poolSizeCount = 1;
            pool_info.pPoolSizes = &pool_size;
            if (!vk_try_bool(
                    vkCreateDescriptorPool(device, &pool_info, nullptr, &scene_descriptor_pool),
                    "vkCreateDescriptorPool(device, &pool_info, nullptr, &scene_descriptor_pool)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport scene descriptor-pool creation failed (device={:#x}, frame_count={}, max_sets={}, descriptor_count={})",
                        vkHandleValue(device),
                        frame_resources.size(),
                        pool_info.maxSets,
                        pool_size.descriptorCount),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL,
                                        scene_descriptor_pool,
                                        "viewport.scene.descriptor.pool");

            std::vector<VkDescriptorSetLayout> layouts(descriptor_count, scene_descriptor_layout);
            std::vector<VkDescriptorSet> sets(descriptor_count, VK_NULL_HANDLE);
            VkDescriptorSetAllocateInfo alloc_info{};
            alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            alloc_info.descriptorPool = scene_descriptor_pool;
            alloc_info.descriptorSetCount = descriptor_count;
            alloc_info.pSetLayouts = layouts.data();
            if (!vk_try_bool(
                    vkAllocateDescriptorSets(device, &alloc_info, sets.data()),
                    "vkAllocateDescriptorSets(device, &alloc_info, sets.data())",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport scene descriptor-set allocation failed (device={:#x}, descriptor_pool={:#x}, descriptor_layout={:#x}, requested_count={})",
                        vkHandleValue(device),
                        vkHandleValue(scene_descriptor_pool),
                        vkHandleValue(scene_descriptor_layout),
                        alloc_info.descriptorSetCount),
                    std::source_location::current())) {
                return false;
            }
            for (std::size_t i = 0; i < frame_resources.size(); ++i) {
                frame_resources[i].scene_descriptor_set = sets[i];
                context->setDebugObjectNamef(VK_OBJECT_TYPE_DESCRIPTOR_SET,
                                             sets[i],
                                             "viewport.scene.descriptor[{}]",
                                             i);
            }
            offscreen_scene_descriptor_set = sets.back();
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET, offscreen_scene_descriptor_set,
                                        "viewport.scene.descriptor.offscreen");
            return true;
        }

        [[nodiscard]] bool createGridResources() {
            VkDescriptorSetLayoutBinding binding{};
            binding.binding = 0;
            binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            VkDescriptorSetLayoutCreateInfo layout_info{};
            layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            layout_info.bindingCount = 1;
            layout_info.pBindings = &binding;
            if (!vk_try_bool(
                    vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &grid_descriptor_layout),
                    "vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &grid_descriptor_layout)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport grid descriptor-set layout creation failed (device={:#x}, binding_count={}, descriptor_type={})",
                        vkHandleValue(device),
                        layout_info.bindingCount,
                        static_cast<int>(binding.descriptorType)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT,
                                        grid_descriptor_layout,
                                        "viewport.grid.descriptor.layout");

            const auto descriptor_count = static_cast<std::uint32_t>(frame_resources.size());
            VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptor_count};
            VkDescriptorPoolCreateInfo pool_info{};
            pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pool_info.maxSets = descriptor_count;
            pool_info.poolSizeCount = 1;
            pool_info.pPoolSizes = &pool_size;
            if (!vk_try_bool(
                    vkCreateDescriptorPool(device, &pool_info, nullptr, &grid_descriptor_pool),
                    "vkCreateDescriptorPool(device, &pool_info, nullptr, &grid_descriptor_pool)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport grid descriptor-pool creation failed (device={:#x}, frame_count={}, max_sets={}, descriptor_count={})",
                        vkHandleValue(device),
                        frame_resources.size(),
                        pool_info.maxSets,
                        pool_size.descriptorCount),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL,
                                        grid_descriptor_pool,
                                        "viewport.grid.descriptor.pool");

            std::vector<VkDescriptorSetLayout> layouts(frame_resources.size(), grid_descriptor_layout);
            std::vector<VkDescriptorSet> sets(frame_resources.size(), VK_NULL_HANDLE);
            VkDescriptorSetAllocateInfo alloc_info{};
            alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            alloc_info.descriptorPool = grid_descriptor_pool;
            alloc_info.descriptorSetCount = descriptor_count;
            alloc_info.pSetLayouts = layouts.data();
            if (!vk_try_bool(
                    vkAllocateDescriptorSets(device, &alloc_info, sets.data()),
                    "vkAllocateDescriptorSets(device, &alloc_info, sets.data())",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport grid descriptor-set allocation failed (device={:#x}, descriptor_pool={:#x}, descriptor_layout={:#x}, requested_count={})",
                        vkHandleValue(device),
                        vkHandleValue(grid_descriptor_pool),
                        vkHandleValue(grid_descriptor_layout),
                        alloc_info.descriptorSetCount),
                    std::source_location::current())) {
                return false;
            }
            for (std::size_t i = 0; i < frame_resources.size(); ++i) {
                frame_resources[i].grid_descriptor_set = sets[i];
                context->setDebugObjectNamef(VK_OBJECT_TYPE_DESCRIPTOR_SET,
                                             sets[i],
                                             "viewport.grid.descriptor[{}]",
                                             i);
            }

            return true;
        }

        [[nodiscard]] bool createFrustumResources() {
            VkDescriptorSetLayoutBinding binding{};
            binding.binding = 0;
            binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
            VkDescriptorSetLayoutCreateInfo layout_info{};
            layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            layout_info.bindingCount = 1;
            layout_info.pBindings = &binding;
            if (!vk_try_bool(
                    vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &frustum_descriptor_layout),
                    "vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &frustum_descriptor_layout)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport frustum descriptor-set layout creation failed (device={:#x}, binding_count={}, descriptor_type={})",
                        vkHandleValue(device),
                        layout_info.bindingCount,
                        static_cast<int>(binding.descriptorType)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT,
                                        frustum_descriptor_layout,
                                        "viewport.frustum.descriptor.layout");

            const auto descriptor_count = static_cast<std::uint32_t>(frame_resources.size());
            VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptor_count};
            VkDescriptorPoolCreateInfo pool_info{};
            pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pool_info.maxSets = descriptor_count;
            pool_info.poolSizeCount = 1;
            pool_info.pPoolSizes = &pool_size;
            if (!vk_try_bool(
                    vkCreateDescriptorPool(device, &pool_info, nullptr, &frustum_descriptor_pool),
                    "vkCreateDescriptorPool(device, &pool_info, nullptr, &frustum_descriptor_pool)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport frustum descriptor-pool creation failed (device={:#x}, frame_count={}, max_sets={}, descriptor_count={})",
                        vkHandleValue(device),
                        frame_resources.size(),
                        pool_info.maxSets,
                        pool_size.descriptorCount),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL,
                                        frustum_descriptor_pool,
                                        "viewport.frustum.descriptor.pool");

            std::vector<VkDescriptorSetLayout> layouts(frame_resources.size(), frustum_descriptor_layout);
            std::vector<VkDescriptorSet> sets(frame_resources.size(), VK_NULL_HANDLE);
            VkDescriptorSetAllocateInfo alloc_info{};
            alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            alloc_info.descriptorPool = frustum_descriptor_pool;
            alloc_info.descriptorSetCount = descriptor_count;
            alloc_info.pSetLayouts = layouts.data();
            if (!vk_try_bool(
                    vkAllocateDescriptorSets(device, &alloc_info, sets.data()),
                    "vkAllocateDescriptorSets(device, &alloc_info, sets.data())",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport frustum descriptor-set allocation failed (device={:#x}, descriptor_pool={:#x}, descriptor_layout={:#x}, requested_count={})",
                        vkHandleValue(device),
                        vkHandleValue(frustum_descriptor_pool),
                        vkHandleValue(frustum_descriptor_layout),
                        alloc_info.descriptorSetCount),
                    std::source_location::current())) {
                return false;
            }
            for (std::size_t i = 0; i < frame_resources.size(); ++i) {
                frame_resources[i].frustum_descriptor_set = sets[i];
                context->setDebugObjectNamef(VK_OBJECT_TYPE_DESCRIPTOR_SET,
                                             sets[i],
                                             "viewport.frustum.descriptor[{}]",
                                             i);
            }
            return true;
        }

        // Submit a single command buffer to the graphics queue and wait for it.
        // Mirrors depth_blit_pass's pattern: lets init() do GPU-side setup even
        // when called during an active frame (host-side
        // transitionImageLayoutImmediate refuses in that case).
        [[nodiscard]] bool runOneShotGraphics(const std::function<void(VkCommandBuffer)>& record) {
            VkCommandPoolCreateInfo pool_info{};
            pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pool_info.queueFamilyIndex = graphics_queue_family;
            pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            VkCommandPool pool = VK_NULL_HANDLE;
            VkResult result = vkCreateCommandPool(device, &pool_info, nullptr, &pool);
            if (result != VK_SUCCESS) {
                return reportVkFailure(
                    "vkCreateCommandPool(device, &pool_info, nullptr, &pool)",
                    result,
                    std::format("One-shot graphics command-pool creation failed (device={:#x}, queue_family={})",
                                vkHandleValue(device),
                                graphics_queue_family));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_COMMAND_POOL,
                                        pool,
                                        "viewport.oneshot.pool");
            VkCommandBufferAllocateInfo cb_alloc{};
            cb_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cb_alloc.commandPool = pool;
            cb_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cb_alloc.commandBufferCount = 1;
            VkCommandBuffer cb = VK_NULL_HANDLE;
            result = vkAllocateCommandBuffers(device, &cb_alloc, &cb);
            if (result != VK_SUCCESS) {
                const std::string error = formatVkCheckFailure(
                    "vkAllocateCommandBuffers(device, &cb_alloc, &cb)",
                    result,
                    std::format("One-shot graphics command-buffer allocation failed (device={:#x}, command_pool={:#x}, requested_count=1)",
                                vkHandleValue(device),
                                vkHandleValue(pool)),
                    __FILE__,
                    __LINE__);
                vkDestroyCommandPool(device, pool, nullptr);
                return logVkFailure(error);
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_COMMAND_BUFFER,
                                        cb,
                                        "viewport.oneshot.command");
            VkCommandBufferBeginInfo begin{};
            begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            result = vkBeginCommandBuffer(cb, &begin);
            if (result != VK_SUCCESS) {
                const std::string error = formatVkCheckFailure(
                    "vkBeginCommandBuffer(cb, &begin)",
                    result,
                    std::format("One-shot graphics command buffer did not enter recording state (command_buffer={:#x}, command_pool={:#x})",
                                vkHandleValue(cb),
                                vkHandleValue(pool)),
                    __FILE__,
                    __LINE__);
                vkFreeCommandBuffers(device, pool, 1, &cb);
                vkDestroyCommandPool(device, pool, nullptr);
                return logVkFailure(error);
            }
            record(cb);
            result = vkEndCommandBuffer(cb);
            if (result != VK_SUCCESS) {
                const std::string error = formatVkCheckFailure(
                    "vkEndCommandBuffer(cb)",
                    result,
                    std::format("One-shot graphics command buffer did not leave recording state (command_buffer={:#x}, command_pool={:#x})",
                                vkHandleValue(cb),
                                vkHandleValue(pool)),
                    __FILE__,
                    __LINE__);
                vkFreeCommandBuffers(device, pool, 1, &cb);
                vkDestroyCommandPool(device, pool, nullptr);
                return logVkFailure(error);
            }
            VkSubmitInfo submit{};
            submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cb;
            VkFenceCreateInfo fence_info{};
            fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            VkFence fence = VK_NULL_HANDLE;
            result = vkCreateFence(device, &fence_info, nullptr, &fence);
            std::string error;
            bool submitted = false;
            bool wait_ready = false;
            if (result != VK_SUCCESS) {
                error = formatVkCheckFailure(
                    "vkCreateFence(device, &fence_info, nullptr, &fence)",
                    result,
                    std::format("One-shot graphics submission fence creation failed (device={:#x}, command_buffer={:#x})",
                                vkHandleValue(device),
                                vkHandleValue(cb)),
                    __FILE__,
                    __LINE__);
            } else {
                context->setDebugObjectName(VK_OBJECT_TYPE_FENCE,
                                            fence,
                                            "viewport.oneshot.fence");
                if (graphics_queue == VK_NULL_HANDLE || cb == VK_NULL_HANDLE ||
                    fence == VK_NULL_HANDLE || submit.commandBufferCount != 1 ||
                    submit.pCommandBuffers == nullptr || submit.pCommandBuffers[0] != cb) {
                    error = std::format(
                        "One-shot graphics submit requires a non-null queue, one expected command buffer, and a non-null fence (queue={:#x}, command_buffer={:#x}, fence={:#x}, command_buffer_count={}, command_buffer_array={:#x}, submitted_command_buffer={:#x}) ({}:{})",
                        vkHandleValue(graphics_queue),
                        vkHandleValue(cb),
                        vkHandleValue(fence),
                        submit.commandBufferCount,
                        reinterpret_cast<std::uintptr_t>(submit.pCommandBuffers),
                        submit.pCommandBuffers != nullptr
                            ? vkHandleValue(submit.pCommandBuffers[0])
                            : 0,
                        __FILE__,
                        __LINE__);
                } else {
                    result = lfs::rendering::vk_queue_submit_synced(graphics_queue, 1, &submit, fence);
                }
                if (error.empty() && result != VK_SUCCESS) {
                    error = formatVkCheckFailure(
                        "lfs::rendering::vk_queue_submit_synced(graphics_queue, 1, &submit, fence)",
                        result,
                        std::format("One-shot graphics submission failed (queue={:#x}, command_buffer={:#x}, command_buffer_count=1, wait_semaphore_count=0, signal_semaphore_count=0, fence={:#x})",
                                    vkHandleValue(graphics_queue),
                                    vkHandleValue(cb),
                                    vkHandleValue(fence)),
                        __FILE__,
                        __LINE__);
                } else if (error.empty()) {
                    submitted = true;
                    lfs::rendering::WaitContext wait_ctx;
                    wait_ctx.fingerprint = "pass.viewport.oneshot_wait";
                    auto wait_outcome = lfs::rendering::wait_fence_bounded(
                        device,
                        fence,
                        std::stop_token{},
                        lfs::rendering::VulkanWaitPolicy{},
                        wait_ctx);
                    if (wait_outcome.has_value() &&
                        *wait_outcome == lfs::rendering::WaitOutcome::Ready) {
                        wait_ready = true;
                    } else {
                        error = std::format(
                            "wait_fence_bounded(pass.viewport.oneshot_wait) did not reach Ready "
                            "(device={:#x}, fence={:#x}, command_buffer={:#x}): {} ({}:{})",
                            vkHandleValue(device),
                            vkHandleValue(fence),
                            vkHandleValue(cb),
                            formatWaitFailure(wait_outcome),
                            __FILE__,
                            __LINE__);
                    }
                }
            }
            // AMB-4: free one-shot resources only when never submitted or wait Ready.
            if (fence != VK_NULL_HANDLE) {
                if (!submitted || wait_ready) {
                    vkDestroyFence(device, fence, nullptr);
                } else {
                    LOG_ERROR(
                        "Vulkan: retaining viewport one-shot fence after non-Ready wait "
                        "(fence={:#x}, command_buffer={:#x})",
                        vkHandleValue(fence),
                        vkHandleValue(cb));
                }
            }
            if (!submitted || wait_ready) {
                vkFreeCommandBuffers(device, pool, 1, &cb);
                vkDestroyCommandPool(device, pool, nullptr);
            } else {
                LOG_ERROR(
                    "Vulkan: retaining viewport one-shot command pool/buffer after non-Ready wait "
                    "(pool={:#x}, command_buffer={:#x})",
                    vkHandleValue(pool),
                    vkHandleValue(cb));
            }
            if (!error.empty()) {
                return logVkFailure(std::move(error));
            }
            return true;
        }

        [[nodiscard]] bool createShapeOverlayDescriptors() {
            VkSamplerCreateInfo sampler_info{};
            sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sampler_info.magFilter = VK_FILTER_NEAREST;
            sampler_info.minFilter = VK_FILTER_NEAREST;
            sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            if (!vk_try_bool(
                    vkCreateSampler(device, &sampler_info, nullptr, &shape_overlay_depth_sampler),
                    "vkCreateSampler(device, &sampler_info, nullptr, &shape_overlay_depth_sampler)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport shape-overlay depth sampler creation failed (device={:#x}, mag_filter={}, min_filter={}, address_mode={})",
                        vkHandleValue(device),
                        static_cast<int>(sampler_info.magFilter),
                        static_cast<int>(sampler_info.minFilter),
                        static_cast<int>(sampler_info.addressModeU)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_SAMPLER,
                                        shape_overlay_depth_sampler,
                                        "viewport.shape_overlay.depth.sampler");

            // 1x1 dummy depth image bound while the real splat depth view is not
            // available. The depth_available push flag is 0 in that case so the
            // frag never samples it, but the descriptor still needs a valid view
            // in SHADER_READ_ONLY layout.
            VkImageCreateInfo img_info{};
            img_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            img_info.imageType = VK_IMAGE_TYPE_2D;
            img_info.format = VK_FORMAT_R32_SFLOAT;
            img_info.extent = {1, 1, 1};
            img_info.mipLevels = 1;
            img_info.arrayLayers = 1;
            img_info.samples = VK_SAMPLE_COUNT_1_BIT;
            img_info.tiling = VK_IMAGE_TILING_OPTIMAL;
            img_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
            img_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            img_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VmaAllocationCreateInfo alloc{};
            alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            VmaAllocationInfo allocation_info{};
            if (!vk_try_bool(
                    vmaCreateImage(allocator,
                                   &img_info,
                                   &alloc,
                                   &shape_overlay_dummy_depth_image,
                                   &shape_overlay_dummy_depth_alloc,
                                   &allocation_info),
                    "vmaCreateImage(allocator, &img_info, &alloc, &shape_overlay_dummy_depth_image, &shape_overlay_dummy_depth_alloc, &allocation_info)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport shape-overlay dummy-depth image allocation failed (allocator={:#x}, requested_extent={}x{}, format={}, usage={:#x})",
                        reinterpret_cast<std::uintptr_t>(allocator),
                        img_info.extent.width,
                        img_info.extent.height,
                        static_cast<int>(img_info.format),
                        static_cast<std::uint32_t>(img_info.usage)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_IMAGE,
                                        shape_overlay_dummy_depth_image,
                                        "viewport.shape_overlay.depth.dummy");
            vmaSetAllocationName(allocator,
                                 shape_overlay_dummy_depth_alloc,
                                 "Viewport shape-overlay dummy depth");
            shape_overlay_dummy_depth_vram_label = "r32_float:1x1";
            lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                "vulkan.viewport.shape_overlay_dummy_depth",
                shape_overlay_dummy_depth_vram_label,
                static_cast<std::size_t>(allocation_info.size));
            VkImageViewCreateInfo view_info{};
            view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            view_info.image = shape_overlay_dummy_depth_image;
            view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
            view_info.format = VK_FORMAT_R32_SFLOAT;
            view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (!vk_try_bool(
                    vkCreateImageView(device, &view_info, nullptr, &shape_overlay_dummy_depth_view),
                    "vkCreateImageView(device, &view_info, nullptr, &shape_overlay_dummy_depth_view)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport shape-overlay dummy-depth image-view creation failed (device={:#x}, image={:#x}, format={}, aspect_mask={:#x})",
                        vkHandleValue(device),
                        vkHandleValue(view_info.image),
                        static_cast<int>(view_info.format),
                        static_cast<std::uint32_t>(view_info.subresourceRange.aspectMask)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_IMAGE_VIEW,
                                        shape_overlay_dummy_depth_view,
                                        "viewport.shape_overlay.depth.dummy.view");
            const bool transitioned = runOneShotGraphics([this](VkCommandBuffer cb) {
                cmdImageBarrier2(cb, shape_overlay_dummy_depth_image, VK_IMAGE_ASPECT_COLOR_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
                                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
            });
            if (!transitioned) {
                return false;
            }

            VkDescriptorSetLayoutBinding binding{};
            binding.binding = 0;
            binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            VkDescriptorSetLayoutCreateInfo layout_info{};
            layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            layout_info.bindingCount = 1;
            layout_info.pBindings = &binding;
            if (!vk_try_bool(
                    vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &shape_overlay_descriptor_layout),
                    "vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &shape_overlay_descriptor_layout)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport shape-overlay descriptor-set layout creation failed (device={:#x}, binding_count={}, descriptor_type={})",
                        vkHandleValue(device),
                        layout_info.bindingCount,
                        static_cast<int>(binding.descriptorType)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT,
                                        shape_overlay_descriptor_layout,
                                        "viewport.shape_overlay.descriptor.layout");

            const auto descriptor_count = static_cast<std::uint32_t>(frame_resources.size() * 2u);
            VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptor_count};
            VkDescriptorPoolCreateInfo desc_pool_info{};
            desc_pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            desc_pool_info.maxSets = descriptor_count;
            desc_pool_info.poolSizeCount = 1;
            desc_pool_info.pPoolSizes = &pool_size;
            if (!vk_try_bool(
                    vkCreateDescriptorPool(device, &desc_pool_info, nullptr, &shape_overlay_descriptor_pool),
                    "vkCreateDescriptorPool(device, &desc_pool_info, nullptr, &shape_overlay_descriptor_pool)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport shape-overlay descriptor-pool creation failed (device={:#x}, frame_count={}, max_sets={}, descriptor_count={})",
                        vkHandleValue(device),
                        frame_resources.size(),
                        desc_pool_info.maxSets,
                        pool_size.descriptorCount),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL,
                                        shape_overlay_descriptor_pool,
                                        "viewport.shape_overlay.descriptor.pool");

            std::vector<VkDescriptorSetLayout> layouts(descriptor_count, shape_overlay_descriptor_layout);
            std::vector<VkDescriptorSet> sets(descriptor_count, VK_NULL_HANDLE);
            VkDescriptorSetAllocateInfo alloc_info{};
            alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            alloc_info.descriptorPool = shape_overlay_descriptor_pool;
            alloc_info.descriptorSetCount = descriptor_count;
            alloc_info.pSetLayouts = layouts.data();
            if (!vk_try_bool(
                    vkAllocateDescriptorSets(device, &alloc_info, sets.data()),
                    "vkAllocateDescriptorSets(device, &alloc_info, sets.data())",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport shape-overlay descriptor-set allocation failed (device={:#x}, descriptor_pool={:#x}, descriptor_layout={:#x}, requested_count={})",
                        vkHandleValue(device),
                        vkHandleValue(shape_overlay_descriptor_pool),
                        vkHandleValue(shape_overlay_descriptor_layout),
                        alloc_info.descriptorSetCount),
                    std::source_location::current())) {
                return false;
            }
            for (std::size_t i = 0; i < frame_resources.size(); ++i) {
                frame_resources[i].shape_overlay_descriptor_set = sets[i * 2u];
                frame_resources[i].split_right_shape_overlay_descriptor_set = sets[i * 2u + 1u];
                context->setDebugObjectNamef(VK_OBJECT_TYPE_DESCRIPTOR_SET,
                                             sets[i * 2u],
                                             "viewport.shape_overlay.descriptor[{}]",
                                             i);
                context->setDebugObjectNamef(VK_OBJECT_TYPE_DESCRIPTOR_SET,
                                             sets[i * 2u + 1u],
                                             "viewport.shape_overlay.descriptor_right[{}]",
                                             i);
                bindShapeOverlayDepth(frame_resources[i], shape_overlay_dummy_depth_view);
                bindSplitRightShapeOverlayDepth(frame_resources[i], shape_overlay_dummy_depth_view);
            }
            return true;
        }

        void bindShapeOverlayDepthSet(VkDescriptorSet descriptor_set,
                                      VkImageView& bound_view,
                                      std::uint64_t& bound_revision,
                                      VkImageView view,
                                      const std::uint64_t binding_revision = 0) {
            if (descriptor_set == VK_NULL_HANDLE) {
                return;
            }
            if (view == VK_NULL_HANDLE) {
                view = shape_overlay_dummy_depth_view;
            }
            // A recreated depth image can reuse the same Vulkan handle.
            if (bound_view == view && bound_revision == binding_revision) {
                return;
            }
            VkDescriptorImageInfo di{};
            di.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            di.imageView = view;
            di.sampler = shape_overlay_depth_sampler;
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = descriptor_set;
            w.dstBinding = 0;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo = &di;
            vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
            bound_view = view;
            bound_revision = binding_revision;
        }

        void bindShapeOverlayDepth(FrameResources& frame, VkImageView view,
                                   const std::uint64_t binding_revision = 0) {
            bindShapeOverlayDepthSet(frame.shape_overlay_descriptor_set,
                                     frame.bound_shape_overlay_depth_view,
                                     frame.bound_shape_overlay_depth_revision,
                                     view,
                                     binding_revision);
        }

        void bindSplitRightShapeOverlayDepth(FrameResources& frame, VkImageView view,
                                             const std::uint64_t binding_revision = 0) {
            bindShapeOverlayDepthSet(frame.split_right_shape_overlay_descriptor_set,
                                     frame.bound_split_right_shape_overlay_depth_view,
                                     frame.bound_split_right_shape_overlay_depth_revision,
                                     view,
                                     binding_revision);
        }

        [[nodiscard]] bool createQuadBuffer() {
            if (!createBuffer(sizeof(Vertex) * 6,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                              quad_buffer,
                              quad_allocation)) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_BUFFER,
                                        quad_buffer,
                                        "viewport.screen_quad.vertex");
            return true;
        }

        enum class PipelineVertexLayout {
            ScreenQuad,
            PositionOnly,
            ColorOverlay,
            TexturedOverlay,
            ShapeOverlay,
            Procedural
        };

        [[nodiscard]] bool createPipeline(const std::span<const std::uint32_t> vertex_spv,
                                          const std::span<const std::uint32_t> fragment_spv,
                                          const char* label,
                                          VkDescriptorSetLayout descriptor_layout,
                                          const VkPushConstantRange* push_constant,
                                          bool enable_blend,
                                          PipelineVertexLayout vertex_layout,
                                          VkPipelineLayout& pipeline_layout,
                                          VkPipeline& pipeline,
                                          VkDescriptorSetLayout extra_descriptor_layout = VK_NULL_HANDLE,
                                          bool depth_test = false,
                                          bool has_depth_attachment = true,
                                          bool premultiplied_blend = false) {
            if (push_constant) {
                VkPhysicalDeviceProperties properties{};
                vkGetPhysicalDeviceProperties(context->physicalDevice(), &properties);
                if (push_constant->offset + push_constant->size > properties.limits.maxPushConstantsSize) {
                    LOG_ERROR("Viewport {} push constants require {} bytes, but the device supports {}",
                              label, push_constant->offset + push_constant->size,
                              properties.limits.maxPushConstantsSize);
                    return false;
                }
            }

            VkShaderModule vertex_module = lfs::vis::createShaderModule(device, vertex_spv, "Viewport");
            VkShaderModule fragment_module = lfs::vis::createShaderModule(device, fragment_spv, "Viewport");
            if (vertex_module == VK_NULL_HANDLE || fragment_module == VK_NULL_HANDLE) {
                if (vertex_module != VK_NULL_HANDLE)
                    vkDestroyShaderModule(device, vertex_module, nullptr);
                if (fragment_module != VK_NULL_HANDLE)
                    vkDestroyShaderModule(device, fragment_module, nullptr);
                LOG_ERROR("Failed to create Vulkan viewport shader modules for {}", label);
                return false;
            }

            VkPipelineShaderStageCreateInfo stages[2]{};
            stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = vertex_module;
            stages[0].pName = "main";
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = fragment_module;
            stages[1].pName = "main";

            std::array<VkVertexInputAttributeDescription, 7> attributes{};
            VkVertexInputBindingDescription binding{};
            VkPipelineVertexInputStateCreateInfo vertex_input{};
            vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
            if (vertex_layout != PipelineVertexLayout::Procedural) {
                binding.binding = 0;
                binding.stride = sizeof(Vertex);
                if (vertex_layout == PipelineVertexLayout::ColorOverlay) {
                    binding.stride = sizeof(VulkanViewportOverlayVertex);
                } else if (vertex_layout == PipelineVertexLayout::TexturedOverlay) {
                    binding.stride = sizeof(VulkanViewportTexturedOverlayVertex);
                } else if (vertex_layout == PipelineVertexLayout::ShapeOverlay) {
                    binding.stride = sizeof(VulkanViewportShapeOverlayVertex);
                }
                binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
                attributes[0].location = 0;
                attributes[0].binding = 0;
                attributes[0].format = VK_FORMAT_R32G32_SFLOAT;
                if (vertex_layout == PipelineVertexLayout::ColorOverlay) {
                    attributes[0].offset = offsetof(VulkanViewportOverlayVertex, position);
                } else if (vertex_layout == PipelineVertexLayout::TexturedOverlay) {
                    attributes[0].offset = offsetof(VulkanViewportTexturedOverlayVertex, position);
                } else if (vertex_layout == PipelineVertexLayout::ShapeOverlay) {
                    attributes[0].offset = offsetof(VulkanViewportShapeOverlayVertex, position);
                } else {
                    attributes[0].offset = offsetof(Vertex, position);
                }
                attributes[1].location = 1;
                attributes[1].binding = 0;
                attributes[1].format = vertex_layout == PipelineVertexLayout::ColorOverlay
                                           ? VK_FORMAT_R32G32B32A32_SFLOAT
                                           : VK_FORMAT_R32G32_SFLOAT;
                if (vertex_layout == PipelineVertexLayout::ColorOverlay) {
                    attributes[1].offset = offsetof(VulkanViewportOverlayVertex, color);
                } else if (vertex_layout == PipelineVertexLayout::TexturedOverlay) {
                    attributes[1].offset = offsetof(VulkanViewportTexturedOverlayVertex, uv);
                } else if (vertex_layout == PipelineVertexLayout::ShapeOverlay) {
                    attributes[1].offset = offsetof(VulkanViewportShapeOverlayVertex, screen_position);
                } else {
                    attributes[1].offset = offsetof(Vertex, uv);
                }
                if (vertex_layout == PipelineVertexLayout::ShapeOverlay) {
                    attributes[2].location = 2;
                    attributes[2].binding = 0;
                    attributes[2].format = VK_FORMAT_R32G32_SFLOAT;
                    attributes[2].offset = offsetof(VulkanViewportShapeOverlayVertex, p0);
                    attributes[3].location = 3;
                    attributes[3].binding = 0;
                    attributes[3].format = VK_FORMAT_R32G32_SFLOAT;
                    attributes[3].offset = offsetof(VulkanViewportShapeOverlayVertex, p1);
                    attributes[4].location = 4;
                    attributes[4].binding = 0;
                    attributes[4].format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attributes[4].offset = offsetof(VulkanViewportShapeOverlayVertex, color);
                    attributes[5].location = 5;
                    attributes[5].binding = 0;
                    attributes[5].format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attributes[5].offset = offsetof(VulkanViewportShapeOverlayVertex, params);
                    attributes[6].location = 6;
                    attributes[6].binding = 0;
                    attributes[6].format = VK_FORMAT_R32G32_SFLOAT;
                    attributes[6].offset = offsetof(VulkanViewportShapeOverlayVertex, view_depth);
                } else if (vertex_layout == PipelineVertexLayout::TexturedOverlay) {
                    attributes[2].location = 2;
                    attributes[2].binding = 0;
                    attributes[2].format = VK_FORMAT_R32G32_SFLOAT;
                    attributes[2].offset = offsetof(VulkanViewportTexturedOverlayVertex, view_depth);
                }

                vertex_input.vertexBindingDescriptionCount = 1;
                vertex_input.pVertexBindingDescriptions = &binding;
                vertex_input.vertexAttributeDescriptionCount =
                    vertex_layout == PipelineVertexLayout::ShapeOverlay      ? 7u
                    : vertex_layout == PipelineVertexLayout::TexturedOverlay ? 3u
                    : vertex_layout == PipelineVertexLayout::PositionOnly    ? 1u
                                                                             : 2u;
                vertex_input.pVertexAttributeDescriptions = attributes.data();
            }

            VkPipelineInputAssemblyStateCreateInfo input_assembly{};
            input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
            input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

            VkPipelineViewportStateCreateInfo viewport_state{};
            viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
            viewport_state.viewportCount = 1;
            viewport_state.scissorCount = 1;

            VkPipelineRasterizationStateCreateInfo raster{};
            raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
            raster.polygonMode = VK_POLYGON_MODE_FILL;
            raster.cullMode = VK_CULL_MODE_NONE;
            raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            raster.lineWidth = 1.0f;

            VkPipelineMultisampleStateCreateInfo multisample{};
            multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
            multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

            VkPipelineDepthStencilStateCreateInfo depth{};
            depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
            // World-space passes opt in so geometry drawn earlier in the frame occludes
            // them. They never write depth: they are blended overlays, and occluding the
            // overlays that follow them in the same phase is not wanted.
            depth.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
            depth.depthWriteEnable = VK_FALSE;
            depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

            VkPipelineColorBlendAttachmentState blend_attachment{};
            blend_attachment.colorWriteMask =
                VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            blend_attachment.blendEnable = enable_blend ? VK_TRUE : VK_FALSE;
            blend_attachment.srcColorBlendFactor =
                premultiplied_blend ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_SRC_ALPHA;
            blend_attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            blend_attachment.colorBlendOp = VK_BLEND_OP_ADD;
            blend_attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            blend_attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            blend_attachment.alphaBlendOp = VK_BLEND_OP_ADD;

            VkPipelineColorBlendStateCreateInfo blend{};
            blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
            blend.attachmentCount = 1;
            blend.pAttachments = &blend_attachment;

            std::array<VkDynamicState, 2> dynamic_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
            VkPipelineDynamicStateCreateInfo dynamic{};
            dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
            dynamic.dynamicStateCount = static_cast<std::uint32_t>(dynamic_states.size());
            dynamic.pDynamicStates = dynamic_states.data();

            VkPipelineLayoutCreateInfo layout_info{};
            layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            std::array<VkDescriptorSetLayout, 2> set_layouts{descriptor_layout, extra_descriptor_layout};
            if (descriptor_layout != VK_NULL_HANDLE && extra_descriptor_layout != VK_NULL_HANDLE) {
                layout_info.setLayoutCount = 2;
                layout_info.pSetLayouts = set_layouts.data();
            } else if (descriptor_layout != VK_NULL_HANDLE) {
                layout_info.setLayoutCount = 1;
                layout_info.pSetLayouts = &descriptor_layout;
            }
            if (push_constant) {
                layout_info.pushConstantRangeCount = 1;
                layout_info.pPushConstantRanges = push_constant;
            }
            const VkResult layout_result =
                vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline_layout);
            if (layout_result != VK_SUCCESS) {
                vkDestroyShaderModule(device, vertex_module, nullptr);
                vkDestroyShaderModule(device, fragment_module, nullptr);
                return reportVkFailure(
                    "vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline_layout)",
                    layout_result,
                    std::format("Viewport pipeline-layout creation failed (label='{}', device={:#x}, descriptor_layout={:#x}, extra_descriptor_layout={:#x}, set_layout_count={}, push_constant_bytes={})",
                                label,
                                vkHandleValue(device),
                                vkHandleValue(descriptor_layout),
                                vkHandleValue(extra_descriptor_layout),
                                layout_info.setLayoutCount,
                                push_constant != nullptr ? push_constant->size : 0));
            }
            context->setDebugObjectNamef(VK_OBJECT_TYPE_PIPELINE_LAYOUT,
                                         pipeline_layout,
                                         "viewport.{}.pipeline.layout",
                                         label);

            VkPipelineRenderingCreateInfo rendering_info{};
            rendering_info.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
            rendering_info.colorAttachmentCount = 1;
            rendering_info.pColorAttachmentFormats = &color_format;
            rendering_info.depthAttachmentFormat = has_depth_attachment ? depth_stencil_format : VK_FORMAT_UNDEFINED;
            rendering_info.stencilAttachmentFormat = rendering_info.depthAttachmentFormat;

            VkGraphicsPipelineCreateInfo pipeline_info{};
            pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            pipeline_info.pNext = &rendering_info;
            pipeline_info.stageCount = 2;
            pipeline_info.pStages = stages;
            pipeline_info.pVertexInputState = &vertex_input;
            pipeline_info.pInputAssemblyState = &input_assembly;
            pipeline_info.pViewportState = &viewport_state;
            pipeline_info.pRasterizationState = &raster;
            pipeline_info.pMultisampleState = &multisample;
            pipeline_info.pDepthStencilState = &depth;
            pipeline_info.pColorBlendState = &blend;
            pipeline_info.pDynamicState = &dynamic;
            pipeline_info.layout = pipeline_layout;
            pipeline_info.renderPass = VK_NULL_HANDLE;
            pipeline_info.subpass = 0;

            const VkResult pipeline_result =
                vkCreateGraphicsPipelines(device, pipeline_cache, 1, &pipeline_info, nullptr, &pipeline);
            vkDestroyShaderModule(device, vertex_module, nullptr);
            vkDestroyShaderModule(device, fragment_module, nullptr);
            if (pipeline_result != VK_SUCCESS) {
                return reportVkFailure(
                    "vkCreateGraphicsPipelines(device, pipeline_cache, 1, &pipeline_info, nullptr, &pipeline)",
                    pipeline_result,
                    std::format("Viewport graphics pipeline creation failed (device={:#x}, pipeline_cache={:#x}, pipeline_layout={:#x}, color_format={}, depth_stencil_format={})",
                                vkHandleValue(device),
                                vkHandleValue(pipeline_cache),
                                vkHandleValue(pipeline_layout),
                                static_cast<int>(color_format),
                                static_cast<int>(depth_stencil_format)));
            }
            context->setDebugObjectNamef(VK_OBJECT_TYPE_PIPELINE,
                                         pipeline,
                                         "viewport.{}.pipeline",
                                         label);
            return true;
        }

        [[nodiscard]] bool createPipelines() {
            VkPushConstantRange grid_push{};
            grid_push.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            grid_push.offset = 0;
            grid_push.size = sizeof(GridPush);
            VkPushConstantRange pivot_push{};
            pivot_push.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            pivot_push.offset = 0;
            pivot_push.size = sizeof(PivotPush);
            VkPushConstantRange textured_overlay_push{};
            textured_overlay_push.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            textured_overlay_push.offset = 0;
            textured_overlay_push.size = sizeof(TexturedOverlayPush);
            VkPushConstantRange shape_overlay_push{};
            shape_overlay_push.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            shape_overlay_push.offset = 0;
            shape_overlay_push.size = sizeof(ShapeOverlayPush);
            VkPushConstantRange frustum_push{};
            frustum_push.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            frustum_push.offset = 0;
            frustum_push.size = sizeof(FrustumPush);
            using namespace viewport_shaders;

            VkPushConstantRange scene_push{};
            scene_push.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            scene_push.offset = 0;
            scene_push.size = sizeof(ScenePush);
            return createPipeline(kScreenQuadVertSpv, kSceneFragSpv, "scene",
                                  scene_descriptor_layout, &scene_push, true, PipelineVertexLayout::ScreenQuad,
                                  scene_pipeline_layout, scene_pipeline, VK_NULL_HANDLE, false, true,
                                  /*premultiplied_blend=*/true) &&
                   createPipeline(kGridVertSpv, kGridFragSpv, "grid",
                                  grid_descriptor_layout, &grid_push, true, PipelineVertexLayout::PositionOnly,
                                  grid_pipeline_layout, grid_pipeline, VK_NULL_HANDLE, /*depth_test=*/true) &&
                   createPipeline(kOverlayVertSpv, kOverlayFragSpv, "overlay",
                                  VK_NULL_HANDLE, nullptr, true, PipelineVertexLayout::ColorOverlay,
                                  overlay_pipeline_layout, overlay_pipeline) &&
                   createPipeline(kShapeOverlayVertSpv, kShapeOverlayFragSpv, "shape_overlay",
                                  shape_overlay_descriptor_layout, &shape_overlay_push, true,
                                  PipelineVertexLayout::ShapeOverlay,
                                  shape_overlay_pipeline_layout, shape_overlay_pipeline) &&
                   createPipeline(kTexturedOverlayVertSpv, kTexturedOverlayFragSpv, "textured_overlay",
                                  scene_descriptor_layout, &textured_overlay_push, true,
                                  PipelineVertexLayout::TexturedOverlay,
                                  textured_overlay_pipeline_layout, textured_overlay_pipeline,
                                  shape_overlay_descriptor_layout) &&
                   createPipeline(kPivotVertSpv, kPivotFragSpv, "pivot",
                                  VK_NULL_HANDLE, &pivot_push, true, PipelineVertexLayout::Procedural,
                                  pivot_pipeline_layout, pivot_pipeline) &&
                   createPipeline(kFrustumVertSpv, kShapeOverlayFragSpv, "frustum",
                                  shape_overlay_descriptor_layout, &frustum_push, true,
                                  PipelineVertexLayout::Procedural,
                                  frustum_pipeline_layout, frustum_pipeline,
                                  frustum_descriptor_layout);
        }

        [[nodiscard]] bool ensureSpatialScenePipeline() {
            if (scene_spatial_pipeline != VK_NULL_HANDLE)
                return true;
            if (scene_spatial_pipeline_failed)
                return false;
            VkPushConstantRange scene_push{};
            scene_push.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            scene_push.offset = 0;
            scene_push.size = sizeof(ScenePush);
            using namespace viewport_shaders;
            if (createPipeline(kScreenQuadVertSpv,
                               kSceneSpatialFragSpv,
                               "scene_spatial",
                               scene_descriptor_layout,
                               &scene_push,
                               true,
                               PipelineVertexLayout::ScreenQuad,
                               scene_spatial_pipeline_layout,
                               scene_spatial_pipeline,
                               VK_NULL_HANDLE,
                               false,
                               true,
                               /*premultiplied_blend=*/true)) {
                return true;
            }
            if (scene_spatial_pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(device, scene_spatial_pipeline, nullptr);
                scene_spatial_pipeline = VK_NULL_HANDLE;
            }
            if (scene_spatial_pipeline_layout != VK_NULL_HANDLE) {
                vkDestroyPipelineLayout(device, scene_spatial_pipeline_layout, nullptr);
                scene_spatial_pipeline_layout = VK_NULL_HANDLE;
            }
            scene_spatial_pipeline_failed = true;
            return false;
        }

        void updateQuadBuffer(const bool flip_y) {
            if (quad_initialized && quad_flip_y == flip_y) {
                return;
            }
            const float top_v = flip_y ? 1.0f : 0.0f;
            const float bottom_v = flip_y ? 0.0f : 1.0f;
            const std::array<Vertex, 6> vertices{{
                {{-1.0f, -1.0f}, {0.0f, top_v}},
                {{1.0f, -1.0f}, {1.0f, top_v}},
                {{1.0f, 1.0f}, {1.0f, bottom_v}},
                {{-1.0f, -1.0f}, {0.0f, top_v}},
                {{1.0f, 1.0f}, {1.0f, bottom_v}},
                {{-1.0f, 1.0f}, {0.0f, bottom_v}},
            }};
            if (writeAllocation(quad_allocation, vertices.data(), sizeof(vertices))) {
                quad_flip_y = flip_y;
                quad_initialized = true;
            }
        }

        void updateOverlayBuffer(FrameResources& frame, const VulkanViewportPassParams& params) {
            frame.overlay.count = 0;
            if (params.overlay_triangles.empty()) {
                return;
            }
            const VkBuffer previous_buffer = frame.overlay.buffer;
            if (!ensureDynamicBuffer(frame.overlay,
                                     params.overlay_triangles.size(),
                                     sizeof(VulkanViewportOverlayVertex),
                                     256,
                                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) {
                return;
            }
            if (frame.overlay.buffer != previous_buffer) {
                context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                             frame.overlay.buffer,
                                             "viewport.overlay[{}].vertex[{}]",
                                             params.frame_slot,
                                             frame.overlay.capacity);
            }
            const VkDeviceSize bytes =
                static_cast<VkDeviceSize>(sizeof(VulkanViewportOverlayVertex) * params.overlay_triangles.size());
            if (!writeAllocation(frame.overlay.allocation, params.overlay_triangles.data(), bytes)) {
                return;
            }
            frame.overlay.count = static_cast<std::uint32_t>(
                std::min<std::size_t>(params.overlay_triangles.size(), std::numeric_limits<std::uint32_t>::max()));
        }

        void updateShapeOverlayBuffer(const std::vector<VulkanViewportShapeOverlayVertex>& vertices,
                                      DynamicBuffer& resource,
                                      const std::size_t frame_slot,
                                      const std::string_view label) {
            resource.count = 0;
            if (vertices.empty()) {
                return;
            }
            const VkBuffer previous_buffer = resource.buffer;
            if (!ensureDynamicBuffer(resource,
                                     vertices.size(),
                                     sizeof(VulkanViewportShapeOverlayVertex),
                                     256,
                                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) {
                return;
            }
            if (resource.buffer != previous_buffer) {
                context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                             resource.buffer,
                                             "viewport.{}[{}].vertex[{}]",
                                             label,
                                             frame_slot,
                                             resource.capacity);
            }
            const VkDeviceSize bytes =
                static_cast<VkDeviceSize>(sizeof(VulkanViewportShapeOverlayVertex) * vertices.size());
            if (!writeAllocation(resource.allocation, vertices.data(), bytes)) {
                return;
            }
            resource.count = static_cast<std::uint32_t>(
                std::min<std::size_t>(vertices.size(), std::numeric_limits<std::uint32_t>::max()));
        }

        void updateTexturedOverlayBuffer(const std::vector<VulkanViewportTexturedOverlay>& overlays,
                                         const std::vector<VulkanViewportTexturedOverlayVertex>& mesh_vertices,
                                         DynamicBuffer& resource,
                                         const std::size_t frame_slot,
                                         const std::string_view label) {
            resource.count = 0;
            if (overlays.empty()) {
                return;
            }
            std::size_t vertex_count = 0;
            for (const auto& overlay : overlays) {
                if (overlay.mesh_vertex_count > 0 &&
                    static_cast<std::size_t>(overlay.mesh_vertex_offset) + overlay.mesh_vertex_count <=
                        mesh_vertices.size()) {
                    vertex_count += overlay.mesh_vertex_count;
                } else {
                    vertex_count += 6u;
                }
            }
            if (vertex_count == 0) {
                return;
            }
            const VkBuffer previous_buffer = resource.buffer;
            if (!ensureDynamicBuffer(resource,
                                     vertex_count,
                                     sizeof(VulkanViewportTexturedOverlayVertex),
                                     64,
                                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) {
                return;
            }
            if (resource.buffer != previous_buffer) {
                context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                             resource.buffer,
                                             "viewport.{}[{}].vertex[{}]",
                                             label,
                                             frame_slot,
                                             resource.capacity);
            }

            std::vector<VulkanViewportTexturedOverlayVertex> vertices;
            vertices.reserve(vertex_count);
            for (const auto& overlay : overlays) {
                if (overlay.mesh_vertex_count > 0 &&
                    static_cast<std::size_t>(overlay.mesh_vertex_offset) + overlay.mesh_vertex_count <=
                        mesh_vertices.size()) {
                    const auto begin = mesh_vertices.begin() + static_cast<std::ptrdiff_t>(overlay.mesh_vertex_offset);
                    vertices.insert(vertices.end(), begin, begin + static_cast<std::ptrdiff_t>(overlay.mesh_vertex_count));
                } else {
                    vertices.insert(vertices.end(), overlay.vertices.begin(), overlay.vertices.end());
                }
            }

            const VkDeviceSize bytes =
                static_cast<VkDeviceSize>(sizeof(VulkanViewportTexturedOverlayVertex) * vertices.size());
            if (!writeAllocation(resource.allocation, vertices.data(), bytes)) {
                return;
            }
            resource.count = static_cast<std::uint32_t>(
                std::min<std::size_t>(vertices.size(), std::numeric_limits<std::uint32_t>::max()));
        }

        void updateGridDescriptor(FrameResources& frame, const VkDeviceSize range) const {
            if (frame.grid_descriptor_set == VK_NULL_HANDLE || frame.grid_uniform.buffer == VK_NULL_HANDLE) {
                return;
            }
            VkDescriptorBufferInfo buffer_info{};
            buffer_info.buffer = frame.grid_uniform.buffer;
            buffer_info.offset = 0;
            buffer_info.range = range;
            VkWriteDescriptorSet write{};
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = frame.grid_descriptor_set;
            write.dstBinding = 0;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &buffer_info;
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        }

        [[nodiscard]] bool ensureGridUniformBuffer(FrameResources& frame, const std::size_t grid_count) {
            if (grid_count == 0) {
                frame.grid_uniform.count = 0;
                return true;
            }
            if (frame.grid_uniform.buffer != VK_NULL_HANDLE && frame.grid_uniform.capacity >= grid_count) {
                return true;
            }

            // Reserve spare overlay slots to avoid replacing a descriptor-backed buffer.
            std::size_t capacity = 2;
            while (capacity < grid_count) {
                capacity *= 2;
            }
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(sizeof(GridUniform) * capacity);
            destroyDynamicBuffer(frame.grid_uniform);
            if (!createBuffer(bytes,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              frame.grid_uniform.buffer,
                              frame.grid_uniform.allocation)) {
                frame.grid_uniform = {};
                return false;
            }
            frame.grid_uniform.capacity = capacity;
            const std::size_t frame_slot = static_cast<std::size_t>(&frame - frame_resources.data());
            context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                         frame.grid_uniform.buffer,
                                         "viewport.grid[{}].uniform[{}]",
                                         frame_slot,
                                         capacity);
            updateGridDescriptor(frame, bytes);
            return true;
        }

        [[nodiscard]] static GridUniform makeGridUniform(const VulkanViewportGridOverlay& grid) {
            const auto rays = gridRays(grid.view, grid.projection, grid.pivot, grid.orthographic);
            GridUniform uniform{};
            uniform.view_projection = grid.view_projection;
            uniform.view_position_plane = glm::vec4(grid.view_position,
                                                    static_cast<float>(std::clamp(grid.plane, 0, 2)));
            uniform.opacity_ortho = glm::vec4(std::clamp(grid.opacity, 0.0f, 1.0f), grid.orthographic ? 1.0f : 0.0f,
                                              0.0f, 0.0f);
            uniform.pivot_radius = glm::vec4(grid.pivot, rays.floor_radius);
            uniform.ray_origin = glm::vec4(rays.origin, 0.0f);
            uniform.ray_origin_x = glm::vec4(rays.origin_x, 0.0f);
            uniform.ray_origin_y = glm::vec4(rays.origin_y, 0.0f);
            uniform.ray_dir = glm::vec4(rays.dir, 0.0f);
            uniform.ray_dir_x = glm::vec4(rays.dir_x, 0.0f);
            uniform.ray_dir_y = glm::vec4(rays.dir_y, 0.0f);
            return uniform;
        }

        [[nodiscard]] static std::vector<VulkanViewportGridOverlay> collectGridOverlays(
            const VulkanViewportPassParams& params) {
            if (!params.grid_overlays.empty()) {
                return params.grid_overlays;
            }
            if (!params.grid_enabled) {
                return {};
            }
            return {VulkanViewportGridOverlay{
                .viewport_pos = params.viewport_pos,
                .viewport_size = params.viewport_size,
                .render_size = {
                    std::max(static_cast<int>(std::lround(params.viewport_size.x)), 1),
                    std::max(static_cast<int>(std::lround(params.viewport_size.y)), 1)},
                .view = params.grid_view,
                .projection = params.grid_projection,
                .view_projection = params.grid_view_projection,
                .view_position = params.grid_view_position,
                .pivot = params.grid_pivot,
                .plane = params.grid_plane,
                .opacity = params.grid_opacity,
                .orthographic = params.grid_orthographic,
            }};
        }

        void updateGridUniforms(const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            const auto grids = collectGridOverlays(params);
            if (grids.empty()) {
                frame.grid_uniform.count = 0;
                return;
            }
            if (!ensureGridUniformBuffer(frame, grids.size())) {
                return;
            }

            std::vector<GridUniform> uniforms;
            uniforms.reserve(grids.size());
            for (const auto& grid : grids) {
                uniforms.push_back(makeGridUniform(grid));
            }
            if (uniforms.empty()) {
                frame.grid_uniform.count = 0;
                return;
            }

            const VkDeviceSize bytes =
                static_cast<VkDeviceSize>(sizeof(GridUniform) * uniforms.size());
            if (writeAllocation(frame.grid_uniform.allocation, uniforms.data(), bytes)) {
                frame.grid_uniform.count = static_cast<std::uint32_t>(
                    std::min<std::size_t>(uniforms.size(), std::numeric_limits<std::uint32_t>::max()));
            }
        }

        void updateFrustumDescriptor(FrameResources& frame, const VkDeviceSize range) const {
            if (frame.frustum_descriptor_set == VK_NULL_HANDLE ||
                frame.frustum_instances.buffer == VK_NULL_HANDLE) {
                return;
            }
            VkDescriptorBufferInfo buffer_info{};
            buffer_info.buffer = frame.frustum_instances.buffer;
            buffer_info.offset = 0;
            buffer_info.range = range;
            VkWriteDescriptorSet write{};
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = frame.frustum_descriptor_set;
            write.dstBinding = 0;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &buffer_info;
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        }

        [[nodiscard]] bool ensureFrustumInstanceBuffer(FrameResources& frame, const std::size_t instance_count) {
            if (instance_count == 0) {
                frame.frustum_instances.count = 0;
                return true;
            }
            if (frame.frustum_instances.buffer != VK_NULL_HANDLE &&
                frame.frustum_instances.capacity >= instance_count) {
                return true;
            }

            std::size_t capacity = 1;
            while (capacity < instance_count) {
                capacity *= 2;
            }
            const VkDeviceSize bytes =
                static_cast<VkDeviceSize>(sizeof(VulkanViewportFrustumInstance) * capacity);
            destroyDynamicBuffer(frame.frustum_instances);
            if (!createBuffer(bytes,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              frame.frustum_instances.buffer,
                              frame.frustum_instances.allocation)) {
                frame.frustum_instances = {};
                return false;
            }
            frame.frustum_instances.capacity = capacity;
            const std::size_t frame_slot = static_cast<std::size_t>(&frame - frame_resources.data());
            context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                         frame.frustum_instances.buffer,
                                         "viewport.frustum[{}].instance[{}]",
                                         frame_slot,
                                         capacity);
            updateFrustumDescriptor(frame, bytes);
            return true;
        }

        void updateFrustumInstances(const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            const auto& instances = frustumInstances(params);
            if (instances.empty()) {
                frame.frustum_instances.count = 0;
                return;
            }
            if (!ensureFrustumInstanceBuffer(frame, instances.size())) {
                return;
            }
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(
                sizeof(VulkanViewportFrustumInstance) * instances.size());
            if (writeAllocation(frame.frustum_instances.allocation, instances.data(), bytes)) {
                frame.frustum_instances.count = static_cast<std::uint32_t>(
                    std::min<std::size_t>(instances.size(), std::numeric_limits<std::uint32_t>::max()));
            }
        }

        struct SceneBinding {
            VulkanSceneImageUploader& uploader;
            VkDescriptorSet descriptor_set;
        };

        [[nodiscard]] SceneBinding sceneBinding(const std::size_t frame_slot) {
            if (context->recordingOffscreenFrame())
                return {offscreen_scene_image_uploader, offscreen_scene_descriptor_set};
            return {scene_image_uploader, resourcesForFrame(frame_slot).scene_descriptor_set};
        }

        void uploadSceneImage(const VulkanViewportPassParams& params) {
            auto [uploader, descriptor_set] = sceneBinding(params.frame_slot);
            if (uploader.init(*context, scene_sampler))
                uploader.upload(params, descriptor_set);
        }

        [[nodiscard]] SceneUpscalerFallback sceneUpscalerFallback(
            const VulkanViewportPassParams& params,
            const bool runtime_failure = false) const noexcept {
            return params.scene_upscaler_mode_unsupported && !runtime_failure
                       ? SceneUpscalerFallback::UnsupportedMode
                       : SceneUpscalerFallback::RuntimeUnavailable;
        }

        void updateSceneUpscalerSelection(const SceneUpscalerBackend requested,
                                          const bool runtime_available,
                                          const bool log_fallback_transition = true,
                                          const SceneUpscalerFallback fallback =
                                              SceneUpscalerFallback::RuntimeUnavailable) {
            scene_upscaler_selection = resolveSceneUpscalerSelection(
                requested, runtime_available, fallback);
            auto& profiler = lfs::diagnostics::VramProfiler::instance();
            profiler.setGauge("viewer.upscaler.requested",
                              static_cast<double>(scene_upscaler_selection.requested));
            profiler.setGauge("viewer.upscaler.effective",
                              static_cast<double>(scene_upscaler_selection.effective));
            profiler.setGauge("viewer.upscaler.fallback",
                              scene_upscaler_selection.fellBack() ? 1.0 : 0.0);
            profiler.setGauge("viewer.upscaler.runtime_ready", runtime_available ? 1.0 : 0.0);
            if (!logged_scene_upscaler_selection ||
                *logged_scene_upscaler_selection != scene_upscaler_selection) {
                if (scene_upscaler_selection.fellBack() && log_fallback_transition) {
                    LOG_WARN("Scene reconstruction '{}' unavailable; using native presentation",
                             sceneUpscalerBackendId(scene_upscaler_selection.requested));
                }
                // Expected startup/backend-transition warm-up may temporarily present Native
                // before the paired reconstruction inputs exist. Do not consume the transition
                // while its log is suppressed: a later, definitive runtime failure must still
                // report the requested -> Native fallback exactly once.
                if (!scene_upscaler_selection.fellBack() || log_fallback_transition)
                    logged_scene_upscaler_selection = scene_upscaler_selection;
            }
        }

        void reportTemporalFailure(std::string reason) {
            if (temporal_failure == reason)
                return;
            temporal_failure = std::move(reason);
            LOG_WARN("Temporal reconstruction unavailable: {}", temporal_failure);
        }

        void clearTemporalFailure() {
            temporal_failure.clear();
        }

        [[nodiscard]] bool pluginFailureLatched(const SceneUpscalerBackend backend) const noexcept {
            return plugin_failure_backend == backend;
        }

        void reportPluginFailure(const SceneUpscalerBackend backend, std::string reason) {
            plugin_failure_backend = backend;
            auto* const plugin = sceneUpscalerPlugin(backend);
            if (plugin == nullptr)
                return;
            const auto plugin_diagnostic = plugin->diagnostic();
            if (!plugin_diagnostic.empty())
                reason += std::format(": {}", plugin_diagnostic);
            if (plugin_failure == reason)
                return;
            plugin_failure = std::move(reason);
            LOG_WARN("{} reconstruction unavailable: {}", plugin->info().name, plugin_failure);
        }

        [[nodiscard]] static std::string_view temporalStatusName(
            const VulkanSceneTemporalPipelineStatus status) {
            switch (status) {
            case VulkanSceneTemporalPipelineStatus::Inactive:
                return "inactive";
            case VulkanSceneTemporalPipelineStatus::Resolved:
                return "resolved";
            case VulkanSceneTemporalPipelineStatus::InvalidRequest:
                return "invalid-request";
            case VulkanSceneTemporalPipelineStatus::MotionUnavailable:
                return "motion-unavailable";
            case VulkanSceneTemporalPipelineStatus::MotionFailure:
                return "motion-failure";
            case VulkanSceneTemporalPipelineStatus::ResolveUnavailable:
                return "resolve-unavailable";
            case VulkanSceneTemporalPipelineStatus::ResolveFailure:
                return "resolve-failure";
            case VulkanSceneTemporalPipelineStatus::CommitFailure:
                return "commit-failure";
            }
            return "unknown";
        }

        [[nodiscard]] static std::string_view pluginStatusName(
            const VulkanScenePluginPipelineStatus status) {
            switch (status) {
            case VulkanScenePluginPipelineStatus::Inactive:
                return "inactive";
            case VulkanScenePluginPipelineStatus::Resolved:
                return "resolved";
            case VulkanScenePluginPipelineStatus::InvalidRequest:
                return "invalid-request";
            case VulkanScenePluginPipelineStatus::RuntimeUnavailable:
                return "runtime-unavailable";
            case VulkanScenePluginPipelineStatus::MotionUnavailable:
                return "motion-unavailable";
            case VulkanScenePluginPipelineStatus::MotionFailure:
                return "motion-failure";
            case VulkanScenePluginPipelineStatus::DepthUnavailable:
                return "depth-unavailable";
            case VulkanScenePluginPipelineStatus::DepthFailure:
                return "depth-failure";
            case VulkanScenePluginPipelineStatus::OutputFailure:
                return "output-failure";
            case VulkanScenePluginPipelineStatus::FeatureFailure:
                return "feature-failure";
            case VulkanScenePluginPipelineStatus::EvaluateFailure:
                return "evaluate-failure";
            case VulkanScenePluginPipelineStatus::CommitFailure:
                return "commit-failure";
            }
            return "unknown";
        }

        [[nodiscard]] bool hasPreRenderWork(const VulkanViewportPassParams& params) const {
            if (params.scene_upscaler == SceneUpscalerBackend::Temporal) {
                if (params.split_view.enabled) {
                    return params.split_temporal[0].has_value() &&
                           params.split_temporal[1].has_value() &&
                           validVulkanSceneTemporalPipelineRequest(*params.split_temporal[0]) &&
                           validVulkanSceneTemporalPipelineRequest(*params.split_temporal[1]);
                }
                return params.temporal.has_value() &&
                       validVulkanSceneTemporalPipelineRequest(*params.temporal);
            }
            if (sceneUpscalerPlugin(params.scene_upscaler) == nullptr ||
                pluginFailureLatched(params.scene_upscaler))
                return false;
            if (params.split_view.enabled) {
                return params.split_plugin[0].has_value() &&
                       params.split_plugin[1].has_value() &&
                       validVulkanScenePluginPipelineRequest(*params.split_plugin[0]) &&
                       validVulkanScenePluginPipelineRequest(*params.split_plugin[1]);
            }
            return params.plugin.has_value() &&
                   validVulkanScenePluginPipelineRequest(*params.plugin);
        }

        void releaseTemporalHistory() {
            if (!temporal_pipeline_initialized)
                return;
            if (temporal_pipeline.resourceStats().history_images == 0)
                return;
            if (context != nullptr && !context->waitForSubmittedFrames()) {
                temporal_pipeline.resetAll(TemporalResetReason::HistoryDisabled);
                LOG_WARN("Scene temporal resources could not be released after leaving Temporal: {}",
                         context->lastError());
                return;
            }
            temporal_pipeline.releaseHistory();
        }

        void releasePluginResources() {
            if (!plugin_resources_active)
                return;
            if (context != nullptr && !context->waitForSubmittedFrames()) {
                plugin_pipeline.resetAll(TemporalResetReason::HistoryDisabled);
                LOG_WARN("Scene reconstruction plugin resources could not be released: {}",
                         context->lastError());
                return;
            }
            plugin_pipeline.releaseResources();
            plugin_resources_active = false;
        }

        [[nodiscard]] bool recordPreRenderWork(const VkCommandBuffer command_buffer,
                                               const VulkanViewportPassParams& params) {
            if (!hasPreRenderWork(params)) {
                if (params.scene_upscaler == SceneUpscalerBackend::Temporal) {
                    temporal_pipeline.resetAll(TemporalResetReason::InvalidInput);
                } else if (sceneUpscalerPlugin(params.scene_upscaler) != nullptr) {
                    const bool latched = pluginFailureLatched(params.scene_upscaler);
                    const bool invalid_request = !latched &&
                                                 (params.plugin.has_value() ||
                                                  params.split_plugin[0].has_value() ||
                                                  params.split_plugin[1].has_value());
                    if (invalid_request) {
                        plugin_pipeline.resetAll(TemporalResetReason::InvalidInput);
                        reportPluginFailure(params.scene_upscaler, "request contract is invalid");
                    }
                    updateSceneUpscalerSelection(
                        params.scene_upscaler,
                        false,
                        invalid_request,
                        sceneUpscalerFallback(params, invalid_request || latched));
                    return false;
                } else {
                    releaseTemporalHistory();
                }
                updateSceneUpscalerSelection(
                    params.scene_upscaler,
                    false,
                    true,
                    sceneUpscalerFallback(params));
                return false;
            }

            if (auto* const plugin = sceneUpscalerPlugin(params.scene_upscaler)) {
                const auto backend = params.scene_upscaler;
                if (!plugin_pipeline_initialized || plugin_pipeline.plugin() != plugin) {
                    plugin_pipeline.shutdown();
                    plugin_pipeline_initialized = plugin_pipeline.init(*context, *plugin);
                }
                if (!plugin_pipeline_initialized) {
                    reportPluginFailure(backend, "pipeline initialization failed");
                    updateSceneUpscalerSelection(backend, false);
                    return false;
                }

                plugin_resources_active = true;
                auto& frame = resourcesForFrame(params.frame_slot);
                if (params.split_view.enabled) {
                    const auto left = plugin_pipeline.record(command_buffer, *params.split_plugin[0]);
                    const auto right = plugin_pipeline.record(command_buffer, *params.split_plugin[1]);
                    if (!left.resolved() || !right.resolved()) {
                        plugin_pipeline.reset(TemporalViewId::SplitLeft,
                                              TemporalResetReason::ResolveFailure);
                        plugin_pipeline.reset(TemporalViewId::SplitRight,
                                              TemporalResetReason::ResolveFailure);
                        reportPluginFailure(backend,
                                            std::format("split pipeline status left={} right={}",
                                                        pluginStatusName(left.status),
                                                        pluginStatusName(right.status)));
                        updateSceneUpscalerSelection(backend, false);
                        return false;
                    }
                    frame.effective_split_view = params.split_view;
                    frame.effective_split_view.left.external_image_view = left.output_view;
                    frame.effective_split_view.left.external_image_layout = left.output_layout;
                    frame.effective_split_view.left.external_image_generation = left.sequence;
                    frame.effective_split_view.left.uv_scale = {1.0f, 1.0f};
                    frame.effective_split_view.left.uv_clamp_max = {1.0f, 1.0f};
                    frame.effective_split_view.left.spatial_filter = false;
                    frame.effective_split_view.right.external_image_view = right.output_view;
                    frame.effective_split_view.right.external_image_layout = right.output_layout;
                    frame.effective_split_view.right.external_image_generation = right.sequence;
                    frame.effective_split_view.right.uv_scale = {1.0f, 1.0f};
                    frame.effective_split_view.right.uv_clamp_max = {1.0f, 1.0f};
                    frame.effective_split_view.right.spatial_filter = false;
                    split_view_pass.prepare(frame.effective_split_view, params.frame_slot);
                    frame.temporal_split_presentation = true;
                    plugin_failure.clear();
                    updateSceneUpscalerSelection(backend, true);
                    return true;
                }

                const auto result = plugin_pipeline.record(command_buffer, *params.plugin);
                if (!result.resolved()) {
                    reportPluginFailure(
                        backend, std::format("pipeline status {}", pluginStatusName(result.status)));
                    updateSceneUpscalerSelection(backend, false);
                    return false;
                }
                const auto scene = sceneBinding(params.frame_slot);
                if (!scene.uploader.bindPresentationView(scene.descriptor_set,
                                                         result.output_view,
                                                         result.output_layout)) {
                    plugin_pipeline.reset(result.view, TemporalResetReason::ResolveFailure);
                    reportPluginFailure(backend, "presentation descriptor bind failed");
                    updateSceneUpscalerSelection(backend, false);
                    return false;
                }
                frame.temporal_presentation = true;
                plugin_failure.clear();
                updateSceneUpscalerSelection(backend, true);
                return true;
            }

            if (!temporal_pipeline_initialized) {
                temporal_pipeline_initialized = temporal_pipeline.init(*context);
            }
            if (!temporal_pipeline_initialized) {
                reportTemporalFailure("pipeline initialization failed");
                updateSceneUpscalerSelection(params.scene_upscaler, false);
                return false;
            }

            auto& frame = resourcesForFrame(params.frame_slot);
            if (params.split_view.enabled) {
                const auto left = temporal_pipeline.record(command_buffer, *params.split_temporal[0]);
                const auto right = temporal_pipeline.record(command_buffer, *params.split_temporal[1]);
                if (!left.resolved() || !right.resolved()) {
                    temporal_pipeline.reset(TemporalViewId::SplitLeft,
                                            TemporalResetReason::ResolveFailure);
                    temporal_pipeline.reset(TemporalViewId::SplitRight,
                                            TemporalResetReason::ResolveFailure);
                    reportTemporalFailure(std::format(
                        "split pipeline status left={} right={}",
                        temporalStatusName(left.status),
                        temporalStatusName(right.status)));
                    updateSceneUpscalerSelection(params.scene_upscaler, false);
                    return false;
                }
                frame.effective_split_view = params.split_view;
                frame.effective_split_view.left.external_image_view = left.output_view;
                frame.effective_split_view.left.external_image_layout = VK_IMAGE_LAYOUT_GENERAL;
                frame.effective_split_view.left.external_image_generation = left.sequence;
                frame.effective_split_view.left.uv_scale = {1.0f, 1.0f};
                frame.effective_split_view.left.uv_clamp_max = {1.0f, 1.0f};
                frame.effective_split_view.left.spatial_filter = false;
                frame.effective_split_view.right.external_image_view = right.output_view;
                frame.effective_split_view.right.external_image_layout = VK_IMAGE_LAYOUT_GENERAL;
                frame.effective_split_view.right.external_image_generation = right.sequence;
                frame.effective_split_view.right.uv_scale = {1.0f, 1.0f};
                frame.effective_split_view.right.uv_clamp_max = {1.0f, 1.0f};
                frame.effective_split_view.right.spatial_filter = false;
                split_view_pass.prepare(frame.effective_split_view, params.frame_slot);
                frame.temporal_split_presentation = true;
                clearTemporalFailure();
                updateSceneUpscalerSelection(params.scene_upscaler, true);
                return true;
            }

            const auto result = temporal_pipeline.record(command_buffer, *params.temporal);
            if (!result.resolved()) {
                reportTemporalFailure(std::format("pipeline status {}", temporalStatusName(result.status)));
                updateSceneUpscalerSelection(params.scene_upscaler, false);
                return false;
            }
            const auto scene = sceneBinding(params.frame_slot);
            if (!scene.uploader.bindPresentationView(scene.descriptor_set,
                                                     result.output_view,
                                                     VK_IMAGE_LAYOUT_GENERAL)) {
                temporal_pipeline.reset(result.view, TemporalResetReason::ResolveFailure);
                reportTemporalFailure("presentation descriptor bind failed");
                updateSceneUpscalerSelection(params.scene_upscaler, false);
                return false;
            }
            frame.temporal_presentation = true;
            clearTemporalFailure();
            updateSceneUpscalerSelection(params.scene_upscaler, true);
            return true;
        }

        void prepare(const VulkanViewportPassParams& params) {
            if (params.scene_upscaler != SceneUpscalerBackend::Temporal)
                releaseTemporalHistory();
            if (plugin_pipeline.plugin() != sceneUpscalerPlugin(params.scene_upscaler))
                releasePluginResources();
            if (plugin_failure_backend && *plugin_failure_backend != params.scene_upscaler) {
                plugin_failure_backend.reset();
                plugin_failure.clear();
            }
            if (params.scene_upscaler == SceneUpscalerBackend::Native) {
                scene_spatial_pipeline_failed = false;
            } else if (params.scene_upscaler == SceneUpscalerBackend::Spatial) {
                static_cast<void>(ensureSpatialScenePipeline());
            }
            auto& frame = resourcesForFrame(params.frame_slot);
            frame.temporal_presentation = false;
            frame.temporal_split_presentation = false;
            frame.effective_split_view = params.split_view;
            updateQuadBuffer(params.scene_image_flip_y);
            updateGridUniforms(params);
            const auto* const frustum_overlay = params.frustum_overlay_data.get();
            const bool frustum_overlay_unchanged =
                frustum_overlay != nullptr &&
                frame.uploaded_frustum_overlay == frustum_overlay &&
                frame.uploaded_frustum_overlay_generation == frustum_overlay->generation;
            if (!frustum_overlay_unchanged) {
                updateFrustumInstances(params);
                updateTexturedOverlayBuffer(texturedOverlays(params),
                                            texturedMeshVertices(params),
                                            frame.textured_overlay,
                                            params.frame_slot,
                                            "textured_overlay");
                frame.uploaded_frustum_overlay = frustum_overlay;
                frame.uploaded_frustum_overlay_generation =
                    frustum_overlay ? frustum_overlay->generation : 0;
            }
            static const std::vector<VulkanViewportTexturedOverlayVertex> kEmptyMeshVertices;
            updateTexturedOverlayBuffer(params.ui_textured_overlays,
                                        kEmptyMeshVertices,
                                        frame.ui_textured_overlay,
                                        params.frame_slot,
                                        "ui_textured_overlay");
            updateOverlayBuffer(frame, params);
            updateShapeOverlayBuffer(params.shape_overlay_triangles,
                                     frame.shape_overlay,
                                     params.frame_slot,
                                     "shape_overlay");
            updateShapeOverlayBuffer(params.ui_shape_overlay_triangles,
                                     frame.ui_shape_overlay,
                                     params.frame_slot,
                                     "ui_shape_overlay");
            uploadSceneImage(params);

            VulkanMeshPassParams mesh_params{
                .view_projection = params.mesh_view_projection,
                .camera_position = params.mesh_camera_position,
                .camera_backward = params.mesh_camera_backward,
                .orthographic = params.mesh_orthographic,
                .depth_view = params.mesh_depth_view,
                .depth_view_min = params.mesh_depth_view_min,
                .depth_view_max = params.mesh_depth_view_max,
                .depth_grayscale = params.mesh_depth_grayscale,
                .items = params.mesh_items,
                .panels = params.mesh_panels,
                .frame_slot = params.frame_slot,
                .draw_group_count = std::max<std::size_t>(1, params.mesh_panels.size()),
            };
            mesh_pass.prepare(*context, mesh_params);
            environment_pass.prepare(params.environment, params.frame_slot);
            prepareSplitDepth(params);
            if (params.scene_upscaler == SceneUpscalerBackend::Temporal &&
                !hasPreRenderWork(params)) {
                const bool invalid_request = params.temporal.has_value();
                if (invalid_request) {
                    reportTemporalFailure("request contract is invalid");
                }
                temporal_pipeline.resetAll(invalid_request
                                               ? TemporalResetReason::InvalidInput
                                               : TemporalResetReason::RuntimeUnavailable);
                // A temporal request can legitimately precede the first paired color/depth
                // frame (at startup and for one frame after a backend transition). Keep the
                // effective native fallback observable without reporting expected warm-up as
                // an unavailable backend. Invalid requests and pipeline failures remain noisy.
                updateSceneUpscalerSelection(
                    params.scene_upscaler,
                    false,
                    invalid_request,
                    sceneUpscalerFallback(params, invalid_request));
                return;
            }
            if (sceneUpscalerPlugin(params.scene_upscaler) != nullptr &&
                !hasPreRenderWork(params)) {
                const bool latched = pluginFailureLatched(params.scene_upscaler);
                const auto invalid = [](const auto& request) {
                    return request && !validVulkanScenePluginPipelineRequest(*request);
                };
                const bool invalid_request =
                    !latched && (params.split_view.enabled
                                     ? invalid(params.split_plugin[0]) || invalid(params.split_plugin[1])
                                     : invalid(params.plugin));
                if (invalid_request) {
                    plugin_pipeline.resetAll(TemporalResetReason::InvalidInput);
                    reportPluginFailure(params.scene_upscaler, "request contract is invalid");
                }
                // A valid plugin selection can precede the first paired color/depth frame.
                // Keep the expected warm-up fallback quiet; malformed requests and runtime
                // failures stay latched until the user selects another backend.
                updateSceneUpscalerSelection(
                    params.scene_upscaler,
                    false,
                    invalid_request,
                    sceneUpscalerFallback(params, invalid_request || latched));
                return;
            }
            const auto runtime_available = [&]() -> std::optional<bool> {
                switch (params.scene_upscaler) {
                case SceneUpscalerBackend::Native:
                    return true;
                case SceneUpscalerBackend::Spatial:
                    return params.split_view.enabled
                               ? split_view_pass.available()
                               : scene_spatial_pipeline != VK_NULL_HANDLE;
                case SceneUpscalerBackend::Temporal:
                    return std::nullopt;
                default:
                    if (sceneUpscalerPlugin(params.scene_upscaler) != nullptr)
                        return std::nullopt;
                    return false;
                }
                return false;
            }();
            if (runtime_available.has_value()) {
                updateSceneUpscalerSelection(params.scene_upscaler, *runtime_available);
            }
        }

        void bindViewport(VkCommandBuffer command_buffer, const FramebufferRect& rect) const {
            VkViewport viewport{};
            viewport.x = static_cast<float>(rect.x);
            viewport.y = static_cast<float>(rect.y);
            viewport.width = static_cast<float>(rect.width);
            viewport.height = static_cast<float>(rect.height);
            viewport.minDepth = 0.0f;
            viewport.maxDepth = 1.0f;
            VkRect2D scissor{};
            scissor.offset = {rect.x, rect.y};
            scissor.extent = {rect.width, rect.height};
            vkCmdSetViewport(command_buffer, 0, 1, &viewport);
            vkCmdSetScissor(command_buffer, 0, 1, &scissor);
        }

        void bindQuad(VkCommandBuffer command_buffer) const {
            const VkDeviceSize offset = 0;
            vkCmdBindVertexBuffers(command_buffer, 0, 1, &quad_buffer, &offset);
        }

        void clearViewport(VkCommandBuffer command_buffer, const FramebufferRect& rect, const glm::vec3 color) const {
            VkClearAttachment attachment{};
            attachment.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            attachment.colorAttachment = 0;
            attachment.clearValue.color = VkClearColorValue{{color.r, color.g, color.b, 1.0f}};
            VkClearRect clear_rect{};
            clear_rect.rect.offset = {rect.x, rect.y};
            clear_rect.rect.extent = {rect.width, rect.height};
            clear_rect.baseArrayLayer = 0;
            clear_rect.layerCount = 1;
            vkCmdClearAttachments(command_buffer, 1, &attachment, 1, &clear_rect);
        }

        void recordGridOverlays(VkCommandBuffer command_buffer,
                                const VkExtent2D extent,
                                const VulkanViewportPassParams& params) const {
            const auto& frame = resourcesForFrame(params.frame_slot);
            LFS_VK_DEBUG_ASSERT(
                frame.grid_uniform.count > 0 && grid_pipeline != VK_NULL_HANDLE &&
                    frame.grid_descriptor_set != VK_NULL_HANDLE && frame.grid_uniform.buffer != VK_NULL_HANDLE,
                "Viewport grid pass requires uploaded uniforms, pipeline, descriptor set, and buffer (frame_slot={}, uniform_count={}, pipeline={:#x}, descriptor_set={:#x}, uniform_buffer={:#x})",
                params.frame_slot,
                frame.grid_uniform.count,
                vkHandleValue(grid_pipeline),
                vkHandleValue(frame.grid_descriptor_set),
                vkHandleValue(frame.grid_uniform.buffer));

            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, grid_pipeline);
            vkCmdBindDescriptorSets(command_buffer,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    grid_pipeline_layout,
                                    0,
                                    1,
                                    &frame.grid_descriptor_set,
                                    0,
                                    nullptr);
            const auto grids = collectGridOverlays(params);
            for (std::uint32_t i = 0;
                 i < std::min<std::uint32_t>(frame.grid_uniform.count, static_cast<std::uint32_t>(grids.size()));
                 ++i) {
                const auto& grid = grids[i];
                if (grid.viewport_size.x <= 0.0f || grid.viewport_size.y <= 0.0f ||
                    grid.render_size.x <= 0 || grid.render_size.y <= 0 ||
                    grid.opacity <= 0.0f) {
                    continue;
                }
                const FramebufferRect grid_rect = toFramebufferRect(params, grid, extent);
                if (grid_rect.width == 0 || grid_rect.height == 0) {
                    continue;
                }
                bindViewport(command_buffer, grid_rect);
                GridPush push{};
                push.grid_index = static_cast<std::int32_t>(i);
                vkCmdPushConstants(command_buffer,
                                   grid_pipeline_layout,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0,
                                   sizeof(push),
                                   &push);
                vkCmdDraw(command_buffer, 6, 1, 0, 0);
            }
        }

        void recordShapeOverlays(VkCommandBuffer command_buffer,
                                 const DynamicBuffer& resource,
                                 const VkDescriptorSet depth_descriptor_set,
                                 const ShapeOverlayPush& push) const {
            LFS_VK_DEBUG_ASSERT(
                resource.count > 0 && resource.buffer != VK_NULL_HANDLE &&
                    shape_overlay_pipeline != VK_NULL_HANDLE,
                "Viewport shape-overlay pass requires vertices, a vertex buffer, and a pipeline (vertex_count={}, vertex_buffer={:#x}, pipeline={:#x}, descriptor_set={:#x})",
                resource.count,
                vkHandleValue(resource.buffer),
                vkHandleValue(shape_overlay_pipeline),
                vkHandleValue(depth_descriptor_set));
            const VkDeviceSize offset = 0;
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shape_overlay_pipeline);
            if (depth_descriptor_set != VK_NULL_HANDLE) {
                vkCmdBindDescriptorSets(command_buffer,
                                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        shape_overlay_pipeline_layout,
                                        0,
                                        1,
                                        &depth_descriptor_set,
                                        0,
                                        nullptr);
            }
            vkCmdPushConstants(command_buffer,
                               shape_overlay_pipeline_layout,
                               VK_SHADER_STAGE_FRAGMENT_BIT,
                               0,
                               sizeof(ShapeOverlayPush),
                               &push);
            vkCmdBindVertexBuffers(command_buffer, 0, 1, &resource.buffer, &offset);
            vkCmdDraw(command_buffer, resource.count, 1, 0, 0);
        }

        // --- Sub-pass record steps -----------------------------------------------------------
        // One method per graph pass. The graph calls these only when the pass's active() gate holds
        // and rebinds shared viewport/quad state between passes, so each asserts its precondition and
        // does not restore shared state on exit.

        [[nodiscard]] bool sceneSplitActive(const VulkanViewportPassParams& params) const {
            return resourcesForFrame(params.frame_slot).scene_split_active;
        }

        [[nodiscard]] static bool hasDepthSource(const VulkanDepthBlitParams& depth) {
            return static_cast<bool>(depth.depth) || depth.external_image_view != VK_NULL_HANDLE;
        }

        struct OverlayDepthBinding {
            VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
            VkRect2D scissor{};
            glm::vec4 depth_viewport_rect{0.0f};
            glm::vec4 depth_params{0.0f};
            glm::vec4 uv_region{1.0f, 1.0f, 1.0f, 1.0f};
            glm::vec4 ndc_to_view_coeffs{0.0f};
        };

        [[nodiscard]] OverlayDepthBinding resolvePanelOverlayDepth(
            const ViewportRecordContext& ctx,
            const VulkanViewportPassParams& params,
            const bool right_panel) const {
            const auto& frame = resourcesForFrame(params.frame_slot);
            const auto& split_panel = right_panel ? params.split_view.right : params.split_view.left;
            const auto& depth_blit = split_panel.depth_blit;

            int content_x = ctx.rect_x;
            int content_y = ctx.rect_y;
            float content_w = static_cast<float>(std::max(ctx.rect_w, 1u));
            float content_h = static_cast<float>(std::max(ctx.rect_h, 1u));
            if (params.split_view.content_rect.z > 0 && params.split_view.content_rect.w > 0) {
                const glm::ivec4 content = params.split_view.contentRectAt(
                    {static_cast<int>(ctx.rect_w), static_cast<int>(ctx.rect_h)});
                content_x = ctx.rect_x + content.x;
                content_y = ctx.rect_y + content.y;
                content_w = static_cast<float>(std::max(content.z, 1));
                content_h = static_cast<float>(std::max(content.w, 1));
            }

            const int rect_min_x = ctx.rect_x;
            const int rect_max_x = ctx.rect_x + static_cast<int>(ctx.rect_w);
            const int divider_x = std::clamp(
                content_x + static_cast<int>(std::floor(
                                std::clamp(params.split_view.split_position, 0.0f, 1.0f) * content_w + 0.5f)),
                rect_min_x,
                rect_max_x);
            const int scissor_x0 = params.split_view.loss_visualization
                                       ? rect_min_x
                                       : (right_panel ? divider_x : rect_min_x);
            const int scissor_x1 = params.split_view.loss_visualization
                                       ? rect_max_x
                                       : (right_panel ? rect_max_x : divider_x);
            const VkRect2D scissor{
                .offset = {scissor_x0, ctx.rect_y},
                .extent = {static_cast<std::uint32_t>(std::max(scissor_x1 - scissor_x0, 0)), ctx.rect_h},
            };

            // Matches split_view.frag's sample_panel UV mapping (panel normalization + texcoord_scale/offset).
            const float span = std::max(split_panel.end_position - split_panel.start_position, 1.0e-6f);
            const float base_x = static_cast<float>(content_x) +
                                 (split_panel.normalize_x_to_panel ? split_panel.start_position * content_w : 0.0f);
            const float base_w = split_panel.normalize_x_to_panel ? std::max(span * content_w, 1.0f) : content_w;
            const float sx = std::max(split_panel.texcoord_scale.x, 1.0e-6f);
            const float eff_w = base_w / sx;
            const float eff_x = base_x - split_panel.texcoord_offset.x * eff_w;
            const float sy = std::max(split_panel.texcoord_scale.y, 1.0e-6f);
            const float eff_h = content_h / sy;
            const float eff_y = static_cast<float>(content_y) - split_panel.texcoord_offset.y * eff_h;

            const bool available =
                right_panel
                    ? (frame.split_has_right_depth && split_depth_blit_pass.hasDepth(params.frame_slot))
                    : (frame.split_has_left_depth && depth_blit_pass.hasDepth(params.frame_slot));
            return OverlayDepthBinding{
                .descriptor_set = right_panel
                                      ? frame.split_right_shape_overlay_descriptor_set
                                      : frame.shape_overlay_descriptor_set,
                .scissor = scissor,
                .depth_viewport_rect = {eff_x, eff_y, eff_w, eff_h},
                .depth_params = {
                    available ? 1.0f : 0.0f,
                    depth_blit.flip_y ? 1.0f : 0.0f,
                    0.0f,
                    depth_blit.orthographic ? 1.0f : 0.0f},
                .uv_region = glm::vec4(depth_blit.uv_scale, depth_blit.uv_clamp_max),
                .ndc_to_view_coeffs = depth_blit.ndc_to_view_coeffs,
            };
        }

        [[nodiscard]] VulkanDepthBlitPass& surfaceHoverPass(const VulkanViewportPassParams& params) {
            if (!sceneSplitActive(params)) {
                return depth_blit_pass;
            }
            return (params.surface_hover && params.surface_hover->right_panel)
                       ? split_depth_blit_pass
                       : depth_blit_pass;
        }

        [[nodiscard]] bool cameraDepthMatched(const VulkanViewportPassParams& params) const {
            if (!params.camera_dof_depth_ready)
                return false;
            const auto depth_view = params.depth_blit.external_image_view;
            return depth_view != VK_NULL_HANDLE ? depth_blit_pass.depthView(params.frame_slot) == depth_view
                                                : !params.mesh_items.empty();
        }

        [[nodiscard]] const VulkanDepthBlitParams* surfaceHoverDepth(const VulkanViewportPassParams& params) const {
            // Meshes can occlude the Gaussian depth used for picking.
            if (!params.surface_hover || !params.mesh_items.empty())
                return nullptr;
            if (params.split_view.enabled && !sceneSplitActive(params))
                return nullptr;
            const auto& panel = params.surface_hover->right_panel ? params.split_view.right : params.split_view.left;
            // Orthographic view depth is signed: a surface at or behind the eye plane is
            // drawn, so its hover depth is valid as long as it is finite.
            const bool orthographic = (sceneSplitActive(params) ? panel.depth_blit : params.depth_blit).orthographic;
            if (!lfs::rendering::isValidViewDepth(params.surface_hover->view_depth, orthographic))
                return nullptr;
            // Only reuse a split depth image when its UVs cover this panel directly.
            if (sceneSplitActive(params) &&
                (!panel.normalize_x_to_panel || panel.texcoord_scale != glm::vec2(1.0f) ||
                 panel.texcoord_offset != glm::vec2(0.0f)))
                return nullptr;
            const auto& depth = sceneSplitActive(params) ? panel.depth_blit : params.depth_blit;
            // The halo compares linear depths. Point Cloud mode only provides NDC depth.
            return !depth.depth_is_ndc && depth.external_image_view != VK_NULL_HANDLE ? &depth : nullptr;
        }

        void recordSurfaceHover(const ViewportRecordContext& record, const VulkanViewportPassParams& params) {
            const auto* depth = surfaceHoverDepth(params);
            if (!depth)
                return;

            const auto& hover = *params.surface_hover;
            const auto min = glm::ivec2(glm::round(hover.panel.min * params.framebuffer_scale));
            const auto max = glm::ivec2(glm::round(hover.panel.max * params.framebuffer_scale));
            if (min.x < 0 || min.y < 0 || max.x <= min.x || max.y <= min.y ||
                max.x > static_cast<int>(record.extent.width) || max.y > static_cast<int>(record.extent.height))
                return;
            const VkRect2D rect{{min.x, min.y}, {static_cast<uint32_t>(max.x - min.x), static_cast<uint32_t>(max.y - min.y)}};
            surfaceHoverPass(params).recordSurfaceHover(record.cmd, rect, *depth, params.frame_slot,
                                                        {.center = hover.center * params.framebuffer_scale,
                                                         .radius = hover.radius * params.framebuffer_scale,
                                                         .view_depth = hover.view_depth,
                                                         .color = hover.color});
        }

        void prepareSplitDepth(const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            split_view_pass.prepare(params.split_view, params.frame_slot);
            frame.scene_split_active = params.split_view.enabled && split_view_pass.ready(params.frame_slot);
            frame.use_left_mesh_depth = meshUsesLeftDepth(params, frame.scene_split_active);
            frame.split_has_left_depth =
                frame.scene_split_active && hasDepthSource(params.split_view.left.depth_blit);
            frame.split_has_right_depth =
                frame.scene_split_active && hasDepthSource(params.split_view.right.depth_blit);
            const auto& primary_depth = (frame.use_left_mesh_depth || frame.split_has_left_depth)
                                            ? params.split_view.left.depth_blit
                                            : params.depth_blit;
            depth_blit_pass.prepare(primary_depth, params.frame_slot);
            if (frame.split_has_right_depth) {
                split_depth_blit_pass.prepare(params.split_view.right.depth_blit, params.frame_slot);
            }
        }

        struct OverlayVertexSplit {
            std::uint32_t base = 0;
            std::uint32_t post_ui = 0;
        };

        // Splits the shared overlay buffer into the world-space (pre-UI) head and the post-UI tail.
        [[nodiscard]] OverlayVertexSplit overlaySplit(const FrameResources& frame,
                                                      const VulkanViewportPassParams& params) const {
            const std::uint32_t post_ui = std::min(params.post_ui_overlay_vertex_count, frame.overlay.count);
            return {frame.overlay.count - post_ui, post_ui};
        }

        void recordEnvironmentPass(VkCommandBuffer command_buffer, const FramebufferRect& rect,
                                   const VulkanViewportPassParams& params) {
            LFS_VK_DEBUG_ASSERT(
                params.environment.enabled && environment_pass.hasTexture(params.frame_slot),
                "Viewport environment pass must be enabled and have a texture for its frame slot (frame_slot={}, enabled={}, texture_ready={})",
                params.frame_slot,
                params.environment.enabled,
                environment_pass.hasTexture(params.frame_slot));
            if (sceneSplitActive(params) && params.split_view.left.normalize_x_to_panel &&
                params.split_view.left.environment.enabled && params.split_view.right.environment.enabled) {
                const auto record_panel = [&](const VulkanSplitViewPanel& panel) {
                    const int left = static_cast<int>(std::lround(panel.start_position * rect.width));
                    const int right = static_cast<int>(std::lround(panel.end_position * rect.width));
                    if (right > left) {
                        environment_pass.record(command_buffer,
                                                VkRect2D{{rect.x + left, rect.y},
                                                         {static_cast<std::uint32_t>(right - left),
                                                          static_cast<std::uint32_t>(rect.height)}},
                                                panel.environment, params.frame_slot);
                    }
                };
                record_panel(params.split_view.left);
                record_panel(params.split_view.right);
                return;
            }
            environment_pass.record(command_buffer,
                                    VkRect2D{
                                        .offset = {rect.x, rect.y},
                                        .extent = {static_cast<std::uint32_t>(rect.width),
                                                   static_cast<std::uint32_t>(rect.height)}},
                                    params.environment,
                                    params.frame_slot);
        }

        void recordScenePass(VkCommandBuffer command_buffer, const FramebufferRect& rect,
                             const VulkanViewportPassParams& params) {
            const auto& frame = resourcesForFrame(params.frame_slot);
            const auto [uploader, descriptor_set] = sceneBinding(params.frame_slot);
            const bool has_scene =
                uploader.hasImage() &&
                descriptor_set != VK_NULL_HANDLE && scene_pipeline != VK_NULL_HANDLE;
            const bool split_active = sceneSplitActive(params);
            LFS_VK_DEBUG_ASSERT(
                split_active || has_scene,
                "Viewport scene pass requires either a ready split view or a complete scene-image binding (frame_slot={}, split_enabled={}, split_ready={}, scene_image_ready={}, descriptor_set={:#x}, pipeline={:#x})",
                params.frame_slot,
                params.split_view.enabled,
                split_active,
                uploader.hasImage(),
                vkHandleValue(descriptor_set),
                vkHandleValue(scene_pipeline));
            if (split_active) {
                // content_rect arrives panel-local; lift it into framebuffer
                // coords so the shader's letterbox check matches gl_FragCoord.
                const auto& source_split = frame.temporal_split_presentation
                                               ? frame.effective_split_view
                                               : params.split_view;
                VulkanSplitViewParams adjusted = source_split;
                adjusted.content_rect = adjusted.contentRectAt({rect.width, rect.height});
                adjusted.content_rect.x += rect.x;
                adjusted.content_rect.y += rect.y;
                const VkRect2D panel_rect{
                    .offset = {rect.x, rect.y},
                    .extent = {static_cast<std::uint32_t>(rect.width),
                               static_cast<std::uint32_t>(rect.height)},
                };
                split_view_pass.record(command_buffer, panel_rect, adjusted, params.frame_slot);
            } else if (has_scene) {
                const bool use_spatial =
                    scene_upscaler_selection.effective == SceneUpscalerBackend::Spatial &&
                    scene_spatial_pipeline != VK_NULL_HANDLE;
                const VkPipeline selected_pipeline = use_spatial ? scene_spatial_pipeline : scene_pipeline;
                const VkPipelineLayout selected_layout =
                    use_spatial ? scene_spatial_pipeline_layout : scene_pipeline_layout;
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, selected_pipeline);
                vkCmdBindDescriptorSets(command_buffer,
                                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        selected_layout,
                                        0,
                                        1,
                                        &descriptor_set,
                                        0,
                                        nullptr);
                const glm::ivec2 valid = params.scene_image_size;
                const glm::ivec2 alloc =
                    params.scene_image_alloc_size.x > 0 && params.scene_image_alloc_size.y > 0
                        ? params.scene_image_alloc_size
                        : valid;
                const ScenePush scene_push = frame.temporal_presentation
                                                 ? ScenePush{}
                                                 : ScenePush{
                                                       .uv_scale = outputUvScale(valid, alloc),
                                                       .uv_clamp_max = outputUvClampMax(valid, alloc),
                                                   };
                vkCmdPushConstants(command_buffer,
                                   selected_layout,
                                   VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0,
                                   sizeof(scene_push),
                                   &scene_push);
                const bool crop = params.scene_image_crop_to_fill && valid.x > 0 && valid.y > 0 &&
                                  rect.width > 0 && rect.height > 0;
                if (crop) {
                    // A centered viewport larger than the panel: the scissor,
                    // still the panel, cuts off what overflows.
                    const float scale = std::max(static_cast<float>(rect.width) / static_cast<float>(valid.x),
                                                 static_cast<float>(rect.height) / static_cast<float>(valid.y));
                    VkViewport viewport{};
                    viewport.width = static_cast<float>(valid.x) * scale;
                    viewport.height = static_cast<float>(valid.y) * scale;
                    viewport.x = static_cast<float>(rect.x) + (static_cast<float>(rect.width) - viewport.width) * 0.5f;
                    viewport.y = static_cast<float>(rect.y) + (static_cast<float>(rect.height) - viewport.height) * 0.5f;
                    viewport.maxDepth = 1.0f;
                    vkCmdSetViewport(command_buffer, 0, 1, &viewport);
                }
                vkCmdDraw(command_buffer, 6, 1, 0, 0);
                if (crop)
                    bindViewport(command_buffer, rect);
            }
        }

        void recordDepthBlitPass(VkCommandBuffer command_buffer, const FramebufferRect& rect,
                                 const VulkanViewportPassParams& params) {
            const bool split_active = sceneSplitActive(params);
            const auto& primary_depth = resourcesForFrame(params.frame_slot).use_left_mesh_depth
                                            ? params.split_view.left.depth_blit
                                            : params.depth_blit;
            LFS_VK_DEBUG_ASSERT(
                !params.mesh_items.empty() &&
                    (split_active
                         ? ((!params.mesh_panels.empty() && depth_blit_pass.hasDepth(params.frame_slot)) ||
                            (params.mesh_panels.size() > 1 &&
                             split_depth_blit_pass.hasDepth(params.frame_slot)))
                         : depth_blit_pass.hasDepth(params.frame_slot)),
                "Viewport depth-blit pass requires mesh items and at least one matching depth image (frame_slot={}, split_active={}, mesh_items={}, mesh_panels={}, primary_ready={}, secondary_ready={})",
                params.frame_slot,
                split_active,
                params.mesh_items.size(),
                params.mesh_panels.size(),
                depth_blit_pass.hasDepth(params.frame_slot),
                split_depth_blit_pass.hasDepth(params.frame_slot));
            if (split_active) {
                const auto panel_count = params.mesh_panels.size();
                for (std::size_t panel_index = 0; panel_index < panel_count; ++panel_index) {
                    const bool ready = panel_index == 0
                                           ? depth_blit_pass.hasDepth(params.frame_slot)
                                           : split_depth_blit_pass.hasDepth(params.frame_slot);
                    if (!ready) {
                        continue;
                    }
                    const auto& panel = params.mesh_panels[panel_index];
                    const int x0 = std::clamp(
                        rect.x + static_cast<int>(std::lround(panel.start_position * static_cast<float>(rect.width))),
                        rect.x,
                        rect.x + static_cast<int>(rect.width));
                    const int x1 = std::clamp(
                        rect.x + static_cast<int>(std::lround(panel.end_position * static_cast<float>(rect.width))),
                        rect.x,
                        rect.x + static_cast<int>(rect.width));
                    if (x1 <= x0) {
                        continue;
                    }
                    const VkRect2D depth_rect{
                        .offset = {x0, rect.y},
                        .extent = {static_cast<std::uint32_t>(x1 - x0),
                                   static_cast<std::uint32_t>(rect.height)},
                    };
                    if (panel_index == 0) {
                        depth_blit_pass.record(command_buffer,
                                               depth_rect,
                                               primary_depth,
                                               params.frame_slot);
                    } else {
                        split_depth_blit_pass.record(command_buffer,
                                                     depth_rect,
                                                     params.split_view.right.depth_blit,
                                                     params.frame_slot);
                    }
                }
                return;
            }
            const VkRect2D depth_rect{
                .offset = {rect.x, rect.y},
                .extent = {static_cast<std::uint32_t>(rect.width),
                           static_cast<std::uint32_t>(rect.height)},
            };
            depth_blit_pass.record(command_buffer, depth_rect, primary_depth, params.frame_slot);
        }

        void recordMeshPass(VkCommandBuffer command_buffer, const FramebufferRect& rect,
                            const VulkanViewportPassParams& params) {
            if (params.mesh_items.empty()) {
                return;
            }
            LFS_VK_DEBUG_ASSERT(
                !params.mesh_items.empty(),
                "Viewport mesh pass requires at least one mesh draw item (frame_slot={}, mesh_items={}, mesh_panels={}, split_enabled={})",
                params.frame_slot,
                params.mesh_items.size(),
                params.mesh_panels.size(),
                params.split_view.enabled);
            const bool split_active = sceneSplitActive(params);
            const bool split_mesh_panels_active = split_active && !params.mesh_panels.empty();
            VulkanMeshPassParams mesh_params{
                .camera_backward = params.mesh_camera_backward,
                .orthographic = params.mesh_orthographic,
                .depth_view = params.mesh_depth_view,
                .depth_view_min = params.mesh_depth_view_min,
                .depth_view_max = params.mesh_depth_view_max,
                .depth_grayscale = params.mesh_depth_grayscale,
                .items = params.mesh_items,
                .panels = params.mesh_panels,
                .frame_slot = params.frame_slot,
                .draw_group_count = std::max<std::size_t>(1, params.mesh_panels.size()),
            };
            if (split_mesh_panels_active) {
                const int rect_min_x = rect.x;
                const int rect_max_x = rect.x + static_cast<int>(rect.width);
                for (std::size_t panel_index = 0; panel_index < params.mesh_panels.size(); ++panel_index) {
                    const auto& panel = params.mesh_panels[panel_index];
                    const int x0 = std::clamp(
                        rect.x + static_cast<int>(std::lround(panel.start_position * static_cast<float>(rect.width))),
                        rect_min_x,
                        rect_max_x);
                    const int x1 = std::clamp(
                        rect.x + static_cast<int>(std::lround(panel.end_position * static_cast<float>(rect.width))),
                        rect_min_x,
                        rect_max_x);
                    if (x1 <= x0) {
                        continue;
                    }
                    mesh_params.view_projection = panel.view_projection;
                    mesh_params.camera_position = panel.camera_position;
                    mesh_params.camera_backward = panel.camera_backward;
                    mesh_params.orthographic = panel.orthographic;
                    mesh_params.draw_group = panel_index;
                    const VkRect2D mesh_rect{
                        .offset = {x0, rect.y},
                        .extent = {static_cast<std::uint32_t>(x1 - x0),
                                   static_cast<std::uint32_t>(rect.height)},
                    };
                    if (panel.full_viewport_projection) {
                        mesh_pass.record(command_buffer,
                                         {.offset = {rect.x, rect.y},
                                          .extent = {static_cast<std::uint32_t>(rect.width),
                                                     static_cast<std::uint32_t>(rect.height)}},
                                         mesh_params, mesh_rect);
                    } else {
                        mesh_pass.record(command_buffer, mesh_rect, mesh_params);
                    }
                }
            } else if (!split_active) {
                mesh_params.view_projection = params.mesh_view_projection;
                mesh_params.camera_position = params.mesh_camera_position;
                mesh_params.camera_backward = params.mesh_camera_backward;
                mesh_params.orthographic = params.mesh_orthographic;
                if (params.environment.equirectangular_view) {
                    glm::mat4 camera_to_world(params.environment.camera_to_world);
                    camera_to_world[3] = glm::vec4(params.mesh_camera_position, 1.0f);
                    VulkanMeshViewportPanel projection_state;
                    projection_state.view_projection = params.mesh_view_projection;
                    projection_state.view = glm::inverse(camera_to_world);
                    projection_state.projection = params.mesh_view_projection * camera_to_world;
                    projection_state.camera_position = params.mesh_camera_position;
                    projection_state.camera_backward = params.mesh_camera_backward;
                    projection_state.equirectangular = true;
                    mesh_params.panels.push_back(projection_state);
                    mesh_params.draw_group_count = 1;
                    const VkRect2D mesh_rect{
                        .offset = {rect.x, rect.y},
                        .extent = {static_cast<std::uint32_t>(rect.width),
                                   static_cast<std::uint32_t>(rect.height)},
                    };
                    mesh_pass.record(command_buffer, mesh_rect, mesh_params);
                    return;
                }
                const VkRect2D mesh_rect{
                    .offset = {rect.x, rect.y},
                    .extent = {static_cast<std::uint32_t>(rect.width),
                               static_cast<std::uint32_t>(rect.height)},
                };
                mesh_pass.record(command_buffer, mesh_rect, mesh_params);
            }
        }

        void recordTexturedOverlayPass(const ViewportRecordContext& ctx,
                                       const VulkanViewportPassParams& params,
                                       const std::vector<VulkanViewportTexturedOverlay>& overlays,
                                       const DynamicBuffer& resource,
                                       const glm::vec4& depth_params,
                                       const bool apply_depth_test) {
            const VkCommandBuffer command_buffer = ctx.cmd;
            auto& frame = resourcesForFrame(params.frame_slot);
            LFS_VK_DEBUG_ASSERT(
                resource.count > 0 && textured_overlay_pipeline != VK_NULL_HANDLE &&
                    resource.buffer != VK_NULL_HANDLE && !overlays.empty(),
                "Viewport textured-overlay pass requires vertices, overlays, a vertex buffer, and a pipeline (frame_slot={}, vertex_count={}, overlay_count={}, vertex_buffer={:#x}, pipeline={:#x})",
                params.frame_slot,
                resource.count,
                overlays.size(),
                vkHandleValue(resource.buffer),
                vkHandleValue(textured_overlay_pipeline));
            const VkDeviceSize offset = 0;
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, textured_overlay_pipeline);
            vkCmdBindVertexBuffers(command_buffer, 0, 1, &resource.buffer, &offset);
            const auto& mesh_vertices = texturedMeshVertices(params);
            const auto draw_all_with_binding = [&](const VkDescriptorSet depth_set,
                                                   const glm::vec4& viewport_rect,
                                                   const glm::vec4& panel_depth_params,
                                                   const glm::vec4& uv_region,
                                                   const glm::vec4& ndc_coeffs) {
                if (depth_set != VK_NULL_HANDLE) {
                    vkCmdBindDescriptorSets(command_buffer,
                                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                                            textured_overlay_pipeline_layout,
                                            1,
                                            1,
                                            &depth_set,
                                            0,
                                            nullptr);
                }
                std::uint32_t first_vertex = 0;
                for (const auto& overlay : overlays) {
                    const bool valid_mesh =
                        overlay.mesh_vertex_count > 0 &&
                        static_cast<std::size_t>(overlay.mesh_vertex_offset) + overlay.mesh_vertex_count <=
                            mesh_vertices.size();
                    const std::uint32_t draw_vertices = valid_mesh ? overlay.mesh_vertex_count : 6u;
                    if (!overlay.image || first_vertex + draw_vertices > resource.count) {
                        first_vertex += draw_vertices;
                        continue;
                    }
                    const VkDescriptorSet descriptor_set = gui::referenceUiTextureDescriptor(*overlay.image);
                    if (descriptor_set == VK_NULL_HANDLE) {
                        first_vertex += draw_vertices;
                        continue;
                    }
                    TexturedOverlayPush push{};
                    push.tint_opacity = overlay.tint_opacity;
                    push.effects = overlay.effects;
                    push.viewport_rect = viewport_rect;
                    push.depth_params = panel_depth_params;
                    push.ndc_to_view_coeffs = ndc_coeffs;
                    push.uv_region = uv_region;
                    vkCmdBindDescriptorSets(command_buffer,
                                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                                            textured_overlay_pipeline_layout,
                                            0,
                                            1,
                                            &descriptor_set,
                                            0,
                                            nullptr);
                    vkCmdPushConstants(command_buffer,
                                       textured_overlay_pipeline_layout,
                                       VK_SHADER_STAGE_FRAGMENT_BIT,
                                       0,
                                       sizeof(push),
                                       &push);
                    vkCmdDraw(command_buffer, draw_vertices, 1, first_vertex, 0);
                    first_vertex += draw_vertices;
                }
            };

            const bool use_split_depth = apply_depth_test && sceneSplitActive(params);
            if (use_split_depth && !params.split_view.loss_visualization) {
                for (const bool right_panel : {false, true}) {
                    const auto binding = resolvePanelOverlayDepth(ctx, params, right_panel);
                    if (binding.scissor.extent.width == 0 || binding.scissor.extent.height == 0) {
                        continue;
                    }
                    vkCmdSetScissor(command_buffer, 0, 1, &binding.scissor);
                    draw_all_with_binding(binding.descriptor_set, binding.depth_viewport_rect,
                                          binding.depth_params, binding.uv_region, binding.ndc_to_view_coeffs);
                }
                const VkRect2D full_scissor{{ctx.rect_x, ctx.rect_y}, {ctx.rect_w, ctx.rect_h}};
                vkCmdSetScissor(command_buffer, 0, 1, &full_scissor);
                return;
            }
            if (use_split_depth && params.split_view.loss_visualization) {
                const auto binding = resolvePanelOverlayDepth(ctx, params, true);
                draw_all_with_binding(binding.descriptor_set, binding.depth_viewport_rect,
                                      binding.depth_params, binding.uv_region, binding.ndc_to_view_coeffs);
                return;
            }
            draw_all_with_binding(frame.shape_overlay_descriptor_set,
                                  ctx.viewport_rect_push,
                                  depth_params,
                                  glm::vec4(params.depth_blit.uv_scale, params.depth_blit.uv_clamp_max),
                                  params.depth_blit.ndc_to_view_coeffs);
        }

        void recordBaseOverlayPass(VkCommandBuffer command_buffer, const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            const std::uint32_t overlay_vertices = overlaySplit(frame, params).base;
            LFS_VK_DEBUG_ASSERT(
                overlay_vertices > 0 && overlay_pipeline != VK_NULL_HANDLE &&
                    frame.overlay.buffer != VK_NULL_HANDLE,
                "Viewport base-overlay pass requires vertices, a vertex buffer, and a pipeline (frame_slot={}, base_vertices={}, total_vertices={}, vertex_buffer={:#x}, pipeline={:#x})",
                params.frame_slot,
                overlay_vertices,
                frame.overlay.count,
                vkHandleValue(frame.overlay.buffer),
                vkHandleValue(overlay_pipeline));
            const VkDeviceSize offset = 0;
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, overlay_pipeline);
            vkCmdBindVertexBuffers(command_buffer, 0, 1, &frame.overlay.buffer, &offset);
            vkCmdDraw(command_buffer, overlay_vertices, 1, 0, 0);
        }

        void recordWorldShapePass(const ViewportRecordContext& ctx,
                                  const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            if (sceneSplitActive(params)) {
                if (params.split_view.loss_visualization) {
                    const auto binding = resolvePanelOverlayDepth(ctx, params, true);
                    const ShapeOverlayPush push{
                        .viewport_rect = binding.depth_viewport_rect,
                        .params = binding.depth_params,
                        .uv_region = binding.uv_region,
                        .ndc_to_view_coeffs = binding.ndc_to_view_coeffs};
                    recordShapeOverlays(ctx.cmd, frame.shape_overlay, binding.descriptor_set, push);
                    return;
                }
                for (const bool right_panel : {false, true}) {
                    const auto binding = resolvePanelOverlayDepth(ctx, params, right_panel);
                    if (binding.scissor.extent.width == 0 || binding.scissor.extent.height == 0) {
                        continue;
                    }
                    vkCmdSetScissor(ctx.cmd, 0, 1, &binding.scissor);
                    const ShapeOverlayPush push{
                        .viewport_rect = binding.depth_viewport_rect,
                        .params = binding.depth_params,
                        .uv_region = binding.uv_region,
                        .ndc_to_view_coeffs = binding.ndc_to_view_coeffs};
                    recordShapeOverlays(ctx.cmd, frame.shape_overlay, binding.descriptor_set, push);
                }
                const VkRect2D full_scissor{{ctx.rect_x, ctx.rect_y}, {ctx.rect_w, ctx.rect_h}};
                vkCmdSetScissor(ctx.cmd, 0, 1, &full_scissor);
                return;
            }
            const ShapeOverlayPush world_shape_overlay_push{
                .viewport_rect = ctx.viewport_rect_push,
                .params = ctx.world_depth_params_push,
                .uv_region = glm::vec4(params.depth_blit.uv_scale,
                                       params.depth_blit.uv_clamp_max),
                .ndc_to_view_coeffs = params.depth_blit.ndc_to_view_coeffs};
            recordShapeOverlays(ctx.cmd, frame.shape_overlay, frame.shape_overlay_descriptor_set,
                                world_shape_overlay_push);
        }

        void recordFrustumPass(const ViewportRecordContext& ctx,
                               const VulkanViewportPassParams& params) {
            const VkCommandBuffer command_buffer = ctx.cmd;
            auto& frame = resourcesForFrame(params.frame_slot);
            LFS_VK_DEBUG_ASSERT(
                frame.frustum_instances.count > 0 && frustum_pipeline != VK_NULL_HANDLE &&
                    frame.frustum_descriptor_set != VK_NULL_HANDLE &&
                    frame.shape_overlay_descriptor_set != VK_NULL_HANDLE &&
                    frame.frustum_instances.buffer != VK_NULL_HANDLE,
                "Viewport frustum pass requires instances, pipeline, both descriptor sets, and an instance buffer (frame_slot={}, instance_count={}, batch_count={}, pipeline={:#x}, frustum_descriptor_set={:#x}, shape_descriptor_set={:#x}, instance_buffer={:#x})",
                params.frame_slot,
                frame.frustum_instances.count,
                frustumBatches(params).size(),
                vkHandleValue(frustum_pipeline),
                vkHandleValue(frame.frustum_descriptor_set),
                vkHandleValue(frame.shape_overlay_descriptor_set),
                vkHandleValue(frame.frustum_instances.buffer));
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, frustum_pipeline);
            const bool split_active = sceneSplitActive(params);
            for (const auto& batch : frustumBatches(params)) {
                if (batch.instance_count == 0 ||
                    batch.first_instance + batch.instance_count > frame.frustum_instances.count) {
                    continue;
                }
                const FramebufferRect rect =
                    toFramebufferRect(params, batch.viewport_pos, batch.viewport_size, ctx.extent);
                if (rect.width == 0 || rect.height == 0) {
                    continue;
                }
                bindViewport(command_buffer, rect);
                const float projection_mode = batch.equirectangular ? 2.0f : (batch.orthographic ? 1.0f : 0.0f);
                const std::uint32_t vertex_count =
                    batch.edge_count > 0 ? batch.edge_count * 6u : kFrustumVertexCount;

                const auto emit_frustum_draw = [&](const VkDescriptorSet depth_set,
                                                   const glm::vec4& depth_viewport_rect,
                                                   const glm::vec4& depth_params,
                                                   const glm::vec4& uv_region,
                                                   const glm::vec4& ndc_coeffs) {
                    const std::array<VkDescriptorSet, 2> sets{depth_set, frame.frustum_descriptor_set};
                    vkCmdBindDescriptorSets(command_buffer,
                                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                                            frustum_pipeline_layout,
                                            0,
                                            static_cast<std::uint32_t>(sets.size()),
                                            sets.data(),
                                            0,
                                            nullptr);
                    FrustumPush push{};
                    push.viewport_rect = depth_viewport_rect;
                    push.params = glm::vec4(depth_params.x,
                                            depth_params.y,
                                            kFrustumLineThickness,
                                            projection_mode);
                    push.uv_region = uv_region;
                    push.ndc_to_view_coeffs = ndc_coeffs;
                    push.view = batch.view;
                    push.viewport_panel = glm::vec4(batch.viewport_pos, batch.viewport_size);
                    push.projection = glm::vec4(batch.render_size, batch.focal_x, batch.focal_y);
                    vkCmdPushConstants(command_buffer,
                                       frustum_pipeline_layout,
                                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                       0,
                                       sizeof(push),
                                       &push);
                    vkCmdDraw(command_buffer, vertex_count, batch.instance_count, 0, batch.first_instance);
                };

                if (split_active && params.split_view.left.normalize_x_to_panel) {
                    // Independent dual view: each batch belongs to its own panel and depth buffer.
                    const bool right_panel = batch.panel == SplitViewPanelId::Right;
                    const auto binding = resolvePanelOverlayDepth(ctx, params, right_panel);
                    emit_frustum_draw(binding.descriptor_set, binding.depth_viewport_rect,
                                      binding.depth_params, binding.uv_region, binding.ndc_to_view_coeffs);
                } else if (split_active && !params.split_view.loss_visualization) {
                    // Shared-viewport split (wipe / node comparison / GT comparison): test each half against its panel depth.
                    for (const bool right_panel : {false, true}) {
                        const auto binding = resolvePanelOverlayDepth(ctx, params, right_panel);
                        const int sx0 = std::max(rect.x, binding.scissor.offset.x);
                        const int sy0 = std::max(rect.y, binding.scissor.offset.y);
                        const int sx1 = std::min(rect.x + static_cast<int>(rect.width),
                                                 binding.scissor.offset.x + static_cast<int>(binding.scissor.extent.width));
                        const int sy1 = std::min(rect.y + static_cast<int>(rect.height),
                                                 binding.scissor.offset.y + static_cast<int>(binding.scissor.extent.height));
                        if (sx1 <= sx0 || sy1 <= sy0) {
                            continue;
                        }
                        const VkRect2D clipped{
                            .offset = {sx0, sy0},
                            .extent = {static_cast<std::uint32_t>(sx1 - sx0), static_cast<std::uint32_t>(sy1 - sy0)},
                        };
                        vkCmdSetScissor(command_buffer, 0, 1, &clipped);
                        emit_frustum_draw(binding.descriptor_set, binding.depth_viewport_rect,
                                          binding.depth_params, binding.uv_region, binding.ndc_to_view_coeffs);
                    }
                } else if (split_active && params.split_view.loss_visualization) {
                    const auto binding = resolvePanelOverlayDepth(ctx, params, true);
                    emit_frustum_draw(binding.descriptor_set, binding.depth_viewport_rect,
                                      binding.depth_params, binding.uv_region, binding.ndc_to_view_coeffs);
                } else {
                    emit_frustum_draw(frame.shape_overlay_descriptor_set,
                                      glm::vec4(static_cast<float>(rect.x),
                                                static_cast<float>(rect.y),
                                                static_cast<float>(rect.width),
                                                static_cast<float>(rect.height)),
                                      ctx.world_depth_params_push,
                                      glm::vec4(params.depth_blit.uv_scale, params.depth_blit.uv_clamp_max),
                                      params.depth_blit.ndc_to_view_coeffs);
                }
            }
        }

        void recordPivotPass(VkCommandBuffer command_buffer, const VulkanViewportPassParams& params) {
            LFS_VK_DEBUG_ASSERT(
                !params.pivot_overlays.empty() && pivot_pipeline != VK_NULL_HANDLE,
                "Viewport pivot pass requires at least one pivot and a valid pipeline (frame_slot={}, pivot_count={}, pipeline={:#x})",
                params.frame_slot,
                params.pivot_overlays.size(),
                vkHandleValue(pivot_pipeline));
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pivot_pipeline);
            for (const auto& pivot : params.pivot_overlays) {
                PivotPush push{};
                push.center_size = {
                    pivot.center_ndc.x,
                    pivot.center_ndc.y,
                    pivot.size_ndc.x,
                    pivot.size_ndc.y,
                };
                push.color_opacity = {
                    pivot.color.r,
                    pivot.color.g,
                    pivot.color.b,
                    std::clamp(pivot.opacity, 0.0f, 1.0f),
                };
                vkCmdPushConstants(command_buffer,
                                   pivot_pipeline_layout,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0,
                                   sizeof(push),
                                   &push);
                vkCmdDraw(command_buffer, 6, 1, 0, 0);
            }
        }

        void recordVignettePass(VkCommandBuffer command_buffer, const FramebufferRect& rect,
                                const VulkanViewportPassParams& params) {
            const auto key = std::tuple{rect.width, rect.height, params.vignette_intensity,
                                        params.vignette_radius, params.vignette_softness};
            if (vignette_key != key) {
                auto image = lfs::core::vignette_image(rect.width, rect.height, params.vignette_intensity,
                                                       params.vignette_radius, params.vignette_softness);
                if (!image)
                    throw lfs::Exception(std::move(image).error());
                auto uploaded = vignette_texture.uploadLinearRgba(*image);
                if (!uploaded)
                    throw lfs::Exception(std::move(uploaded).error());
                vignette_key = key;
            }
            // The effect is already evaluated by the tensor program. The legacy
            // reference only samples/blends its cached, full-precision image.
            const auto descriptor = descriptorSetFromId(vignette_texture.textureId());
            const ScenePush push{};
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pipeline_layout,
                                    0, 1, &descriptor, 0, nullptr);
            vkCmdPushConstants(command_buffer,
                               scene_pipeline_layout,
                               VK_SHADER_STAGE_FRAGMENT_BIT,
                               0,
                               sizeof(push),
                               &push);
            vkCmdDraw(command_buffer, 6, 1, 0, 0);
        }

        void recordUiShapePass(const ViewportRecordContext& ctx,
                               const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            // depth_available = 0 → UI shapes (gizmos, pivot) always render in front.
            const ShapeOverlayPush ui_shape_overlay_push{.viewport_rect = ctx.viewport_rect_push};
            recordShapeOverlays(ctx.cmd, frame.ui_shape_overlay, frame.shape_overlay_descriptor_set,
                                ui_shape_overlay_push);
        }

        void recordPostUiOverlayPass(VkCommandBuffer command_buffer, const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            const OverlayVertexSplit split = overlaySplit(frame, params);
            LFS_VK_DEBUG_ASSERT(
                split.post_ui > 0 && overlay_pipeline != VK_NULL_HANDLE &&
                    frame.overlay.buffer != VK_NULL_HANDLE,
                "Viewport post-UI overlay pass requires trailing vertices, a vertex buffer, and a pipeline (frame_slot={}, post_ui_vertices={}, base_vertices={}, total_vertices={}, vertex_buffer={:#x}, pipeline={:#x})",
                params.frame_slot,
                split.post_ui,
                split.base,
                frame.overlay.count,
                vkHandleValue(frame.overlay.buffer),
                vkHandleValue(overlay_pipeline));
            const VkDeviceSize offset = 0;
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, overlay_pipeline);
            vkCmdBindVertexBuffers(command_buffer, 0, 1, &frame.overlay.buffer, &offset);
            vkCmdDraw(command_buffer, split.post_ui, 1, split.base, 0);
        }

        void record(VkCommandBuffer command_buffer,
                    const VkExtent2D extent,
                    const VulkanViewportPassParams& params) {
            if (params.camera_effects_frame) {
                camera_effects_pass.releaseUnused(*context, params.frame_slot, params.camera_effects_enabled,
                                                  params.camera_dof.lens.pupil_radius > 0.0f);
                // The graph can skip the pass, so report here. Exports fail with their own error.
                if (!params.camera_effects_recorded) {
                    const bool depth_missing = params.camera_dof.needsDepth() && !cameraDepthMatched(params);
                    if (depth_missing && !camera_depth_missing)
                        LOG_INFO("Depth of field and haze are skipped until depth matches the displayed scene");
                    camera_depth_missing = depth_missing;
                }
            }
            auto& frame = resourcesForFrame(params.frame_slot);
            const FramebufferRect rect = toFramebufferRect(params, extent);
            if (rect.width == 0 || rect.height == 0 || quad_buffer == VK_NULL_HANDLE) {
                return;
            }
            const ScopedNvtxRange viewport_range{"viewport_pass_graph", 0xFFECEFF1};
            const glm::vec4 viewport_rect_push{
                static_cast<float>(rect.x),
                static_cast<float>(rect.y),
                static_cast<float>(rect.width),
                static_cast<float>(rect.height)};
            const bool depth_available = depth_blit_pass.hasDepth(params.frame_slot);
            const bool split_right_depth_available =
                frame.split_has_right_depth && split_depth_blit_pass.hasDepth(params.frame_slot);
            // w tells the overlay shaders that view depth is orthographic, hence signed:
            // overlay vertices and the sampled surface may lie at or behind the eye plane.
            const glm::vec4 world_depth_params_push{
                depth_available ? 1.0f : 0.0f,
                params.depth_blit.flip_y ? 1.0f : 0.0f,
                0.0f,
                params.depth_blit.orthographic ? 1.0f : 0.0f};
            bindShapeOverlayDepth(
                frame,
                depth_available ? depth_blit_pass.depthView(params.frame_slot) : VK_NULL_HANDLE,
                depth_available ? depth_blit_pass.depthBindingRevision(params.frame_slot) : 0);
            bindSplitRightShapeOverlayDepth(
                frame,
                split_right_depth_available ? split_depth_blit_pass.depthView(params.frame_slot) : VK_NULL_HANDLE,
                split_right_depth_available ? split_depth_blit_pass.depthBindingRevision(params.frame_slot) : 0);

            bindViewport(command_buffer, rect);
            bindQuad(command_buffer);
            clearViewport(command_buffer, rect, params.background_color);

            ViewportRecordContext rc{};
            rc.cmd = command_buffer;
            rc.extent = extent;
            rc.rect_x = rect.x;
            rc.rect_y = rect.y;
            rc.rect_w = rect.width;
            rc.rect_h = rect.height;
            rc.depth_available = depth_available;
            rc.frame_slot = params.frame_slot;
            rc.viewport_rect_push = viewport_rect_push;
            rc.world_depth_params_push = world_depth_params_push;
            graph_.record(rc, params, [this, command_buffer, rect]() {
                bindViewport(command_buffer, rect);
                bindQuad(command_buffer);
            });
        }

        void reset() {
            if (device != VK_NULL_HANDLE) {
                if (context != nullptr) {
                    if (!context->waitForSubmittedFrames()) {
                        LOG_WARN("Vulkan viewport pass shutdown could not wait for submitted frames: {}",
                                 context->lastError());
                        if (!context->deviceWaitIdle()) {
                            LOG_WARN("Vulkan viewport pass shutdown could not idle device: {}",
                                     context->lastError());
                        }
                    }
                    if (!context->waitForImmediateSubmits()) {
                        LOG_WARN("Vulkan viewport pass shutdown could not drain immediate submits: {}",
                                 context->lastError());
                    }
                }
                temporal_pipeline.shutdown();
                plugin_pipeline.shutdown();
                camera_effects_pass.shutdown();
                scene_image_uploader.shutdown();
                offscreen_scene_image_uploader.shutdown();
                mesh_pass.shutdown();
                environment_pass.shutdown();
                depth_blit_pass.shutdown();
                split_depth_blit_pass.shutdown();
                split_view_pass.shutdown();
                if (scene_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, scene_pipeline, nullptr);
                if (scene_spatial_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, scene_spatial_pipeline, nullptr);
                vignette_texture.reset();
                vignette_key.reset();
                if (grid_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, grid_pipeline, nullptr);
                if (overlay_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, overlay_pipeline, nullptr);
                if (shape_overlay_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, shape_overlay_pipeline, nullptr);
                if (textured_overlay_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, textured_overlay_pipeline, nullptr);
                if (pivot_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, pivot_pipeline, nullptr);
                if (frustum_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, frustum_pipeline, nullptr);
                if (scene_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, scene_pipeline_layout, nullptr);
                if (scene_spatial_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, scene_spatial_pipeline_layout, nullptr);
                if (grid_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, grid_pipeline_layout, nullptr);
                if (overlay_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, overlay_pipeline_layout, nullptr);
                if (shape_overlay_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, shape_overlay_pipeline_layout, nullptr);
                if (textured_overlay_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, textured_overlay_pipeline_layout, nullptr);
                if (pivot_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, pivot_pipeline_layout, nullptr);
                if (frustum_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, frustum_pipeline_layout, nullptr);
                if (quad_buffer != VK_NULL_HANDLE)
                    vmaDestroyBuffer(allocator, quad_buffer, quad_allocation);
                for (auto& frame : frame_resources) {
                    destroyDynamicBuffer(frame.overlay);
                    destroyDynamicBuffer(frame.shape_overlay);
                    destroyDynamicBuffer(frame.ui_shape_overlay);
                    destroyDynamicBuffer(frame.textured_overlay);
                    destroyDynamicBuffer(frame.ui_textured_overlay);
                    destroyDynamicBuffer(frame.grid_uniform);
                    destroyDynamicBuffer(frame.frustum_instances);
                }
                if (scene_sampler != VK_NULL_HANDLE)
                    vkDestroySampler(device, scene_sampler, nullptr);
                if (scene_descriptor_pool != VK_NULL_HANDLE)
                    vkDestroyDescriptorPool(device, scene_descriptor_pool, nullptr);
                if (scene_descriptor_layout != VK_NULL_HANDLE)
                    vkDestroyDescriptorSetLayout(device, scene_descriptor_layout, nullptr);
                if (grid_descriptor_pool != VK_NULL_HANDLE)
                    vkDestroyDescriptorPool(device, grid_descriptor_pool, nullptr);
                if (grid_descriptor_layout != VK_NULL_HANDLE)
                    vkDestroyDescriptorSetLayout(device, grid_descriptor_layout, nullptr);
                if (frustum_descriptor_pool != VK_NULL_HANDLE)
                    vkDestroyDescriptorPool(device, frustum_descriptor_pool, nullptr);
                if (frustum_descriptor_layout != VK_NULL_HANDLE)
                    vkDestroyDescriptorSetLayout(device, frustum_descriptor_layout, nullptr);
                if (shape_overlay_descriptor_pool != VK_NULL_HANDLE)
                    vkDestroyDescriptorPool(device, shape_overlay_descriptor_pool, nullptr);
                if (shape_overlay_descriptor_layout != VK_NULL_HANDLE)
                    vkDestroyDescriptorSetLayout(device, shape_overlay_descriptor_layout, nullptr);
                if (shape_overlay_dummy_depth_view != VK_NULL_HANDLE)
                    vkDestroyImageView(device, shape_overlay_dummy_depth_view, nullptr);
                if (shape_overlay_dummy_depth_image != VK_NULL_HANDLE) {
                    if (!shape_overlay_dummy_depth_vram_label.empty()) {
                        lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                            "vulkan.viewport.shape_overlay_dummy_depth",
                            shape_overlay_dummy_depth_vram_label,
                            0);
                    }
                    vmaDestroyImage(allocator, shape_overlay_dummy_depth_image, shape_overlay_dummy_depth_alloc);
                }
                if (shape_overlay_depth_sampler != VK_NULL_HANDLE)
                    vkDestroySampler(device, shape_overlay_depth_sampler, nullptr);
            }
            *this = {};
        }
    };

    VulkanViewportPass::VulkanViewportPass() = default;

    VulkanViewportPass::VulkanViewportPass(std::shared_ptr<SharedViewportGpuAssets> shared_assets)
        : impl_(std::make_unique<Impl>()) {
        impl_->gpu_assets = std::move(shared_assets);
    }

    VulkanViewportPass::~VulkanViewportPass() {
        shutdown();
    }

    bool VulkanViewportPass::init(VulkanContext& context) {
        if (!impl_) {
            impl_ = std::make_unique<Impl>();
        }
        return impl_->init(context);
    }

    void VulkanViewportPass::releaseOffscreenResources(const std::size_t frame_slot) {
        if (impl_) {
            if (frame_slot < impl_->frame_resources.size()) {
                auto& frame = impl_->frame_resources[frame_slot];
                if (frame.shape_overlay_descriptor_set != VK_NULL_HANDLE)
                    impl_->bindShapeOverlayDepth(frame, VK_NULL_HANDLE);
                if (frame.split_right_shape_overlay_descriptor_set != VK_NULL_HANDLE)
                    impl_->bindSplitRightShapeOverlayDepth(frame, VK_NULL_HANDLE);
            }
            impl_->depth_blit_pass.clearFrameBinding(frame_slot);
            impl_->split_depth_blit_pass.clearFrameBinding(frame_slot);
            impl_->offscreen_scene_image_uploader.shutdown();
            impl_->camera_effects_pass.releaseFrame(frame_slot);
        }
    }

    void VulkanViewportPass::discardImportMesh(uint64_t mesh_id) {
        if (impl_)
            impl_->mesh_pass.discardImport(mesh_id);
    }

    void VulkanViewportPass::prepareImport(VulkanContext& context, const VulkanViewportPassParams& params,
                                           VulkanViewportPass* resident_mesh_resources) {
        std::string error;
        GraphicsImportErrorScope capture(error);
        if (!init(context) || (resident_mesh_resources && !resident_mesh_resources->init(context)))
            throw std::runtime_error(error.empty() ? "Could not prepare the viewport" : error);
        if (!context.waitForSubmittedFrames())
            throw std::runtime_error("Could not finish the previous viewport work");
        {
            const auto slot = params.frame_slot;
            const VulkanMeshPassParams mesh_params{
                .view_projection = params.mesh_view_projection,
                .camera_position = params.mesh_camera_position,
                .camera_backward = params.mesh_camera_backward,
                .orthographic = params.mesh_orthographic,
                .depth_view = params.mesh_depth_view,
                .depth_view_min = params.mesh_depth_view_min,
                .depth_view_max = params.mesh_depth_view_max,
                .depth_grayscale = params.mesh_depth_grayscale,
                .items = params.mesh_items,
                .panels = params.mesh_panels,
                .frame_slot = slot,
                .draw_group_count = std::max<size_t>(1, params.mesh_panels.size())};
            // Preparation does not write per-draw presentation uniforms. Reuse the
            // resident geometry, material textures and shadows without copying
            // them into the temporary pass. Missing uploads are retained there.
            auto& mesh_owner = resident_mesh_resources ? *resident_mesh_resources : *this;
            mesh_owner.impl_->mesh_pass.prepare(context, mesh_params);
            impl_->environment_pass.prepare(params.environment, slot);
            impl_->prepareSplitDepth(params);
            if (!error.empty())
                throw std::runtime_error(error);
            LOG_DEBUG("Prepared import viewport resources: meshes={}, frame_slot={}", params.mesh_items.size(), slot);
        }
    }

    void VulkanViewportPass::prepare(VulkanContext& context, const VulkanViewportPassParams& params) {
        if (!impl_) {
            impl_ = std::make_unique<Impl>();
        }
        if (impl_->device != VK_NULL_HANDLE &&
            (impl_->context != &context || impl_->device != context.device() ||
             impl_->allocator != context.allocator())) {
            auto assets = impl_->gpu_assets;
            impl_->reset();
            impl_->gpu_assets = std::move(assets);
        }
        if (impl_->device == VK_NULL_HANDLE && !impl_->init(context)) {
            return;
        }
        impl_->prepare(params);
    }

    bool VulkanViewportPass::hasPreRenderWork(const VulkanViewportPassParams& params) const {
        return impl_ && impl_->hasPreRenderWork(params);
    }

    bool VulkanViewportPass::recordPreRenderWork(
        const VkCommandBuffer command_buffer,
        const VulkanViewportPassParams& params) {
        return impl_ && impl_->recordPreRenderWork(command_buffer, params);
    }

    void VulkanViewportPass::record(VkCommandBuffer command_buffer,
                                    VkExtent2D framebuffer_extent,
                                    const VulkanViewportPassParams& params) {
        if (impl_) {
            impl_->record(command_buffer, framebuffer_extent, params);
        }
    }

    SceneUpscalerSelection VulkanViewportPass::sceneUpscalerSelection() const {
        return impl_ ? impl_->scene_upscaler_selection : SceneUpscalerSelection{};
    }

    void VulkanViewportPass::shutdown() {
        if (impl_) {
            impl_->reset();
        }
    }

} // namespace lfs::vis
