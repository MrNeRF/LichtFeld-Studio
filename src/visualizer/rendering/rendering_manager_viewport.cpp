/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/logger.hpp"
#include "core/parameter_manager.hpp"
#include "core/services.hpp"
#include "core/splat_data_transform.hpp"
#include "mesh_offscreen_renderer.hpp"
#include "model_renderability.hpp"
#include "point_cloud_vulkan_renderer.hpp"
#include "python/python_runtime.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/viewport_request_builder.hpp"
#include "rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "scene/scene_render_state.hpp"
#include "training/trainer.hpp"
#include "training/training_manager.hpp"
#include "visualizer/scene_coordinate_utils.hpp"
#include "vksplat_viewport_renderer.hpp"
#include "vulkan_external_tensor.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <shared_mutex>
#include <string_view>
#include <utility>
#include <vector>

namespace lfs::vis {

    namespace {
        constexpr std::size_t kPreviewPixelStateBytesPerPixel = 4u * sizeof(float);
        // Large exports render in bands of at most this much per-pixel state. Rendering is cheap
        // next to encoding, so small bands keep export VRAM flat at any output size.
        constexpr std::size_t kMaxNativePreviewPixelStateBytes = std::size_t{256} << 20;
        constexpr int kMinPreviewSubdivisionHeight = 512;
        constexpr int kPreviewTileHeightAlignment = HIGS_MACRO_TILE_HEIGHT_TILES * HIGS_TILE_HEIGHT;
        static_assert(kPreviewTileHeightAlignment % TILE_HEIGHT == 0);
        static_assert(kMinPreviewSubdivisionHeight % kPreviewTileHeightAlignment == 0);

        [[nodiscard]] bool isTileInstanceOverflow(const std::string_view error) {
            return error.find("tile-instance prefix sum overflowed signed 32-bit capacity") !=
                   std::string_view::npos;
        }
        [[nodiscard]] bool isTrainerConcurrentlyMutating(const SceneManager* const scene_manager) {
            const auto* tm = scene_manager ? scene_manager->getTrainerManager() : nullptr;
            if (!tm) {
                return false;
            }
            const auto state = tm->getState();
            return tm->isTrainingActive() ||
                   state == TrainingState::Starting ||
                   state == TrainingState::Stopping;
        }

        [[nodiscard]] lfs::core::Scene::LiveModelSharedLock acquireLiveModelRenderLock(
            const SceneManager* const scene_manager,
            const bool try_lock = false) {
            if (const auto* tm = scene_manager ? scene_manager->getTrainerManager() : nullptr) {
                if (const auto* trainer = tm->getTrainer()) {
                    return lfs::core::Scene::LiveModelSharedLock(&trainer->getRenderMutex(), try_lock);
                }
            }
            return lfs::core::Scene::LiveModelSharedLock(nullptr, try_lock);
        }

        [[nodiscard]] bool previewRenderNeedsTiling(const int width, const int height) {
            if (width <= 0 || height <= 0) {
                return false;
            }
            const auto pixel_count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
            return pixel_count > kMaxNativePreviewPixelStateBytes / kPreviewPixelStateBytesPerPixel;
        }

        [[nodiscard]] int previewTileHeightForWidth(const int width) {
            if (width <= 0) {
                return 1;
            }
            const std::size_t max_pixels = kMaxNativePreviewPixelStateBytes / kPreviewPixelStateBytesPerPixel;
            const int height = static_cast<int>(max_pixels / static_cast<std::size_t>(width));
            // Preserve the full image's macro/legacy tile boundaries. Changing
            // the tile grouping changes blend rounding and median depth.
            return std::max(kPreviewTileHeightAlignment,
                            height / kPreviewTileHeightAlignment * kPreviewTileHeightAlignment);
        }

        [[nodiscard]] lfs::rendering::CameraIntrinsics previewTileIntrinsics(
            const int full_width,
            const int full_height,
            const float focal_length_mm) {
            const auto [fx, fy] = lfs::rendering::computePixelFocalLengths(
                {full_width, full_height},
                focal_length_mm);
            return lfs::rendering::CameraIntrinsics{
                .focal_x = fx,
                .focal_y = fy,
                .center_x = static_cast<float>(full_width) * 0.5f,
                .center_y = static_cast<float>(full_height) * 0.5f,
            };
        }

        // Mesh layers carry float RGBA and depth per pixel; small bands keep them cheap.
        constexpr std::size_t kMaxExportMeshBandPixels = std::size_t{1} << 22;

        struct PixelRect {
            glm::ivec2 origin{0};
            glm::ivec2 size{0};
        };

        // Projected vertices bound every triangle unless one crosses the camera plane.
        [[nodiscard]] PixelRect meshScreenRect(const std::vector<VulkanMeshDrawItem>& items,
                                               const glm::mat4& view_projection,
                                               const glm::ivec2 image_size,
                                               const int margin) {
            glm::vec2 ndc_min(std::numeric_limits<float>::max());
            glm::vec2 ndc_max(std::numeric_limits<float>::lowest());
            for (const auto& item : items) {
                const auto vertices = item.mesh->vertices.cpu().contiguous();
                assert(vertices.ndim() == 2 && vertices.size(1) == 3);
                const float* const xyz = vertices.ptr<float>();
                const glm::mat4 mvp = view_projection * item.model;
                for (std::size_t i = 0; i < vertices.size(0); ++i) {
                    const glm::vec4 clip = mvp * glm::vec4(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2], 1.0f);
                    if (clip.w <= 1e-6f) {
                        return {{0, 0}, image_size};
                    }
                    const glm::vec2 ndc = glm::vec2(clip) / clip.w;
                    ndc_min = glm::min(ndc_min, ndc);
                    ndc_max = glm::max(ndc_max, ndc);
                }
            }
            if (ndc_min.x > ndc_max.x) {
                return {};
            }
            const auto pixel = [margin](const double position, const int extent, const bool upper) {
                const double edge = upper ? std::ceil(position * extent) + margin : std::floor(position * extent) - margin;
                return static_cast<int>(std::clamp(edge, 0.0, static_cast<double>(extent)));
            };
            const glm::ivec2 begin{pixel((ndc_min.x + 1.0) * 0.5, image_size.x, false),
                                   pixel((1.0 - ndc_max.y) * 0.5, image_size.y, false)};
            const glm::ivec2 end{pixel((ndc_max.x + 1.0) * 0.5, image_size.x, true),
                                 pixel((1.0 - ndc_min.y) * 0.5, image_size.y, true)};
            if (end.x <= begin.x || end.y <= begin.y) {
                return {};
            }
            return {begin, end - begin};
        }

        // The meshes a viewport export composites, and the pixels they cover; none when off screen.
        struct ExportMeshPass {
            VulkanMeshPassParams params;
            glm::mat4 projection{1.0f};
            glm::mat4 view_matrix{1.0f};
            PixelRect rect;
        };
        [[nodiscard]] std::optional<ExportMeshPass> exportMeshPass(const SceneRenderState& state,
                                                                   const RenderSettings& settings,
                                                                   const RenderingManager::ExportImageRequest& request,
                                                                   const float rasterization_scale,
                                                                   const std::optional<float> ortho_scale) {
            const bool orthographic = request.orthographic_override.value_or(settings.orthographic);
            const lfs::rendering::ViewportData view{
                .rotation = request.rotation,
                .translation = request.translation,
                .size = {request.width, request.height},
                .focal_length_mm = std::clamp(request.focal_length_mm,
                                              lfs::rendering::MIN_FOCAL_LENGTH_MM,
                                              lfs::rendering::MAX_FOCAL_LENGTH_MM),
                .orthographic = orthographic,
                .ortho_scale = ortho_scale && lfs::rendering::isValidRasterOrthoScale(*ortho_scale)
                                   ? *ortho_scale
                                   : settings.ortho_scale,
                .near_plane = lfs::rendering::defaultNearPlane(orthographic),
                .far_plane = lfs::rendering::effectiveFarPlane(settings.depth_clip_enabled,
                                                               settings.depth_clip_far),
            };
            ExportMeshPass pass{
                .params = {
                    .view_projection = {},
                    .camera_position = view.translation,
                    .camera_backward = view.rotation[2],
                    .orthographic = view.orthographic,
                    .items = buildViewportMeshDrawItems(state, settings, view.rotation[2]),
                    .panels = {},
                },
            };
            if (pass.params.items.empty()) {
                return std::nullopt;
            }
            for (auto& item : pass.params.items) {
                item.wireframe_width *= rasterization_scale;
            }
            pass.projection = view.getProjectionMatrix();
            pass.view_matrix = view.getViewMatrix();
            const int line_margin = static_cast<int>(std::ceil(settings.mesh_wireframe_width * rasterization_scale)) + 1;
            pass.rect = meshScreenRect(pass.params.items, pass.projection * pass.view_matrix,
                                       {request.width, request.height}, line_margin);
            if (pass.rect.size.x <= 0 || pass.rect.size.y <= 0) {
                return std::nullopt;
            }
            return pass;
        }

        [[nodiscard]] lfs::Error meshExportError(std::string detail) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Internal,
                .domain = lfs::ErrorDomain::Rendering,
                .detail = std::move(detail),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        // The image an export starts from when no splat is visible: background color, or zero alpha
        // for transparent and environment exports.
        [[nodiscard]] lfs::core::Tensor emptyExportImage(const int width,
                                                         const int height,
                                                         const ExportPostProcessMode mode,
                                                         const glm::vec3& background_color) {
            if (mode != ExportPostProcessMode::Opaque) {
                return lfs::core::Tensor::zeros(
                    {static_cast<size_t>(height), static_cast<size_t>(width), size_t{4}},
                    lfs::core::Device::CPU,
                    lfs::core::DataType::UInt8);
            }
            auto image = lfs::core::Tensor::empty(
                {static_cast<size_t>(height), static_cast<size_t>(width), size_t{3}},
                lfs::core::Device::CPU,
                lfs::core::DataType::UInt8);
            if (!image.is_valid()) {
                return image;
            }
            std::vector<std::uint8_t> row(static_cast<std::size_t>(width) * 3);
            for (std::size_t x = 0; x < row.size(); ++x) {
                row[x] = static_cast<std::uint8_t>(std::clamp(background_color[x % 3], 0.0f, 1.0f) * 255.0f + 0.5f);
            }
            auto* const pixels = image.ptr<std::uint8_t>();
            for (std::size_t y = 0; y < static_cast<std::size_t>(height); ++y) {
                std::memcpy(pixels + y * row.size(), row.data(), row.size());
            }
            return image;
        }

    } // namespace

    // Defined in rendering_manager_vulkan.cpp. Fills the shared raster fields only.
    glm::mat4 fillPointCloudVulkanRequest(
        PointCloudVulkanRenderer::RenderRequest& vk_req,
        const lfs::rendering::PointCloudRenderRequest& pc_request,
        const RenderSettings& frame_settings);

    RenderingManager::ContentBounds RenderingManager::getContentBounds(const glm::ivec2& viewport_size) const {
        if (split_view_service_.isGTComparisonActive(settings_) && viewport_size.x > 0 && viewport_size.y > 0) {
            std::lock_guard lock(vulkan_mesh_frame_mutex_);
            const auto& split = vulkan_mesh_frame_.split_view;
            if (split.enabled) {
                const auto rect = split.contentRectAt(viewport_size);
                return {float(rect.x), float(rect.y), float(rect.z), float(rect.w), true};
            }
        }
        return {0.0f, 0.0f, float(std::max(viewport_size.x, 0)), float(std::max(viewport_size.y, 0)), false};
    }

    RenderingManager::ContentBounds RenderingManager::resolveGTComparisonContentBounds(
        const GTComparisonGuideCamera& gt_camera,
        const glm::ivec2& viewport_size) const {
        if (viewport_size.x <= 0 || viewport_size.y <= 0) {
            return {0.0f, 0.0f, 0.0f, 0.0f, false};
        }
        const glm::ivec2 content_size =
            (gt_camera.content_size.x > 0 && gt_camera.content_size.y > 0)
                ? gt_camera.content_size
                : gt_camera.render_size;
        if (content_size.x <= 0 || content_size.y <= 0) {
            return getContentBounds(viewport_size);
        }
        const glm::ivec2 coord_extent =
            (gt_camera.coordinate_extent.x > 0 && gt_camera.coordinate_extent.y > 0)
                ? gt_camera.coordinate_extent
                : detail::gtComparisonOutputSize(viewport_size, settings_.render_scale);
        const auto rect = detail::resolveSplitCompositeContentRect(coord_extent, true, content_size);
        VulkanSplitViewParams split_params{};
        split_params.content_rect = {rect.x, rect.y, rect.width, rect.height};
        split_params.coordinate_extent = coord_extent;
        const auto scaled = split_params.contentRectAt(viewport_size);
        return {float(scaled.x), float(scaled.y), float(scaled.z), float(scaled.w), true};
    }

    std::optional<RenderingManager::ViewerPanelInfo> RenderingManager::resolveViewerPanelCore(
        const Viewport& primary_viewport,
        const glm::vec2& viewport_pos,
        const glm::vec2& viewport_size,
        const std::optional<glm::vec2> screen_point,
        const std::optional<SplitViewPanelId> panel_override) const {
        if (viewport_size.x <= 0.0f || viewport_size.y <= 0.0f)
            return std::nullopt;
        if (screen_point &&
            (screen_point->x < viewport_pos.x || screen_point->y < viewport_pos.y ||
             screen_point->x >= viewport_pos.x + viewport_size.x ||
             screen_point->y >= viewport_pos.y + viewport_size.y)) {
            return std::nullopt;
        }

        const glm::ivec2 rendered_size = getRenderedSize();
        const int full_render_width =
            rendered_size.x > 0 ? rendered_size.x : std::max(static_cast<int>(viewport_size.x), 1);
        const int full_render_height =
            rendered_size.y > 0 ? rendered_size.y : std::max(static_cast<int>(viewport_size.y), 1);

        ViewerPanelInfo info{
            .panel = SplitViewPanelId::Left,
            .camera_panel = SplitViewPanelId::Left,
            .viewport = &primary_viewport,
            .x = viewport_pos.x,
            .y = viewport_pos.y,
            .width = viewport_size.x,
            .height = viewport_size.y,
            .render_width = full_render_width,
            .render_height = full_render_height,
            .depth_slot = ViewerArtifactSlot::Main,
            .equirectangular = settings_.equirectangular,
        };
        const auto finish = [&](ViewerPanelInfo resolved) -> std::optional<ViewerPanelInfo> {
            if (!resolved.valid())
                return std::nullopt;
            resolved.raster_ortho_scale = resolved.viewport->rasterOrthoScale(
                settings_.ortho_scale, resolved.render_height, resolved.height);
            if (!resolved.sampling_frame) {
                resolved.sampling_frame = lfs::rendering::FrameView{
                    .rotation = resolved.viewport->getRotationMatrix(),
                    .translation = resolved.viewport->getTranslation(),
                    .size = {resolved.render_width, resolved.render_height},
                    .focal_length_mm = settings_.focal_length_mm,
                    .near_plane = lfs::rendering::defaultNearPlane(settings_.orthographic),
                    .far_plane = lfs::rendering::effectiveFarPlane(settings_.depth_clip_enabled,
                                                                   settings_.depth_clip_far),
                    .orthographic = settings_.orthographic,
                    .ortho_scale = resolved.raster_ortho_scale,
                    .background_color = settings_.background_color,
                };
            }
            return resolved;
        };

        if (!split_view_service_.isActive(settings_)) {
            return finish(info);
        }

        SplitViewPanelId panel = panel_override.value_or(split_view_service_.focusedPanel());

        if (splitViewUsesGTComparison(settings_.split_view_mode)) {
            const glm::ivec2 vp_size_i(std::max(static_cast<int>(std::lround(viewport_size.x)), 1),
                                       std::max(static_cast<int>(std::lround(viewport_size.y)), 1));
            const auto gt_camera = resolveGTComparisonGuideCamera(vp_size_i);
            const ContentBounds bounds = gt_camera
                                             ? resolveGTComparisonContentBounds(*gt_camera, vp_size_i)
                                             : getContentBounds(vp_size_i);
            info.x = viewport_pos.x + bounds.x;
            info.y = viewport_pos.y + bounds.y;
            info.width = bounds.width;
            info.height = bounds.height;
            if (screen_point &&
                (screen_point->x < info.x || screen_point->y < info.y ||
                 screen_point->x >= info.x + info.width ||
                 screen_point->y >= info.y + info.height)) {
                return std::nullopt;
            }
            if (gtComparisonShowsLoss(settings_.gt_comparison_mode)) {
                panel = SplitViewPanelId::Right;
            } else if (screen_point && !panel_override) {
                const int divider = splitViewDividerPixel(
                    std::max(static_cast<int>(std::lround(info.width)), 1),
                    settings_.split_position);
                panel = screen_point->x >= info.x + static_cast<float>(divider)
                            ? SplitViewPanelId::Right
                            : SplitViewPanelId::Left;
            }
            info.panel = panel;
            info.depth_slot = panel == SplitViewPanelId::Right
                                  ? ViewerArtifactSlot::SplitRight
                                  : ViewerArtifactSlot::None;
            if (gt_camera) {
                info.render_width = gt_camera->render_size.x;
                info.render_height = gt_camera->render_size.y;
                info.equirectangular = gt_camera->camera.equirectangular;
                info.sampling_frame = lfs::rendering::FrameView{
                    .rotation = gt_camera->camera.rotation,
                    .translation = gt_camera->camera.translation,
                    .size = gt_camera->render_size,
                    .focal_length_mm = settings_.focal_length_mm,
                    .intrinsics_override = gt_camera->camera.intrinsics,
                    .near_plane = lfs::rendering::DEFAULT_NEAR_PLANE,
                    .far_plane = lfs::rendering::DEFAULT_FAR_PLANE,
                    .orthographic = false,
                    .ortho_scale = lfs::rendering::DEFAULT_ORTHO_SCALE,
                    .background_color = settings_.background_color,
                };
            }
            return finish(info);
        }

        if (isSplitWipeActive() || splitViewUsesNodeComparison(settings_.split_view_mode)) {
            if (screen_point && !panel_override) {
                const int divider = splitViewDividerPixel(
                    std::max(static_cast<int>(std::lround(viewport_size.x)), 1),
                    settings_.split_position);
                panel = screen_point->x >= viewport_pos.x + static_cast<float>(divider)
                            ? SplitViewPanelId::Right
                            : SplitViewPanelId::Left;
            }
            info.panel = panel;
            info.depth_slot = panel == SplitViewPanelId::Right
                                  ? ViewerArtifactSlot::SplitRight
                                  : ViewerArtifactSlot::SplitLeft;
            if (splitViewUsesNodeComparison(settings_.split_view_mode)) {
                info.content_node_id = panel == SplitViewPanelId::Right
                                           ? settings_.split_view_right_node_id
                                           : settings_.split_view_left_node_id;
            }
            return finish(info);
        }

        const auto screen_layouts = split_view_service_.panelLayouts(
            settings_, std::max(static_cast<int>(viewport_size.x), 1));
        const auto render_layouts = split_view_service_.panelLayouts(settings_, full_render_width);
        if (!screen_layouts || !render_layouts)
            return finish(info);
        if (screen_point && !panel_override) {
            const float divider_x = viewport_pos.x + (*screen_layouts)[0].width;
            panel = screen_point->x >= divider_x ? SplitViewPanelId::Right : SplitViewPanelId::Left;
        }

        const size_t index = splitViewPanelIndex(panel);
        info.panel = panel;
        info.camera_panel = panel;
        info.viewport = (panel == SplitViewPanelId::Right)
                            ? &split_view_service_.secondaryViewport()
                            : &primary_viewport;
        info.x = viewport_pos.x + static_cast<float>((*screen_layouts)[index].x);
        info.y = viewport_pos.y;
        info.width = static_cast<float>((*screen_layouts)[index].width);
        info.height = viewport_size.y;
        info.render_width = std::max((*render_layouts)[index].width, 1);
        info.render_height = full_render_height;
        info.depth_slot = panel == SplitViewPanelId::Right
                              ? ViewerArtifactSlot::SplitRight
                              : ViewerArtifactSlot::SplitLeft;
        return finish(info);
    }

    std::optional<RenderingManager::MutableViewerPanelInfo> RenderingManager::resolveViewerPanel(
        Viewport& primary_viewport,
        const glm::vec2& viewport_pos,
        const glm::vec2& viewport_size,
        const std::optional<glm::vec2> screen_point,
        const std::optional<SplitViewPanelId> panel_override) {
        const auto resolved = resolveViewerPanelCore(
            std::as_const(primary_viewport), viewport_pos, viewport_size, screen_point, panel_override);
        if (!resolved)
            return std::nullopt;
        MutableViewerPanelInfo mutable_info{
            .panel = resolved->panel,
            .camera_panel = resolved->camera_panel,
            .viewport = resolved->camera_panel == SplitViewPanelId::Right
                            ? &split_view_service_.secondaryViewport()
                            : &primary_viewport,
            .x = resolved->x,
            .y = resolved->y,
            .width = resolved->width,
            .height = resolved->height,
            .render_width = resolved->render_width,
            .render_height = resolved->render_height,
            .raster_ortho_scale = resolved->raster_ortho_scale,
            .depth_slot = resolved->depth_slot,
            .content_node_id = resolved->content_node_id,
            .equirectangular = resolved->equirectangular,
            .sampling_frame = resolved->sampling_frame,
        };
        return mutable_info.valid() ? std::optional{std::move(mutable_info)} : std::nullopt;
    }

    std::optional<RenderingManager::GTComparisonGuideCamera>
    RenderingManager::resolveGTComparisonGuideCamera(const glm::ivec2 viewport_size) const {
        const auto cached = getGTComparisonGuideCamera();
        if (!splitViewUsesGTComparison(settings_.split_view_mode)) {
            return cached;
        }
        auto* const scene_manager = services().sceneOrNull();
        const int cam_id = camera_interaction_service_.currentCameraId();
        const int requested_view = camera_interaction_service_.currentCameraViewIndex();
        const auto* const params_mgr = services().paramsOrNull();
        const bool undistort_enabled = params_mgr && params_mgr->getActiveParams().undistort;
        const bool has_viewport_size = viewport_size.x > 0 && viewport_size.y > 0;
        const glm::ivec2 gt_output_size =
            has_viewport_size ? detail::gtComparisonOutputSize(viewport_size, settings_.render_scale)
                              : glm::ivec2{0, 0};
        const std::uint64_t cache_gen =
            gt_comparison_image_cache_generation_.load(std::memory_order_acquire);
        if (cached && cached->camera_uid >= 0 && scene_manager) {
            const auto& scene = scene_manager->getScene();
            const bool pose_valid =
                cached->scene == &scene &&
                cached->camera_list_generation == scene.cameraListGeneration() &&
                cached->render_generation == scene.renderGeneration() &&
                (cam_id < 0 || cached->camera_uid == cam_id) &&
                cached->requested_view_index == requested_view &&
                cached->undistort_enabled == undistort_enabled;
            if (pose_valid) {
                const bool sizing_valid =
                    cached->gt_mode == settings_.gt_comparison_mode &&
                    !cached->content_size_provisional &&
                    cached->gt_image_cache_generation == cache_gen &&
                    (!has_viewport_size || cached->coordinate_extent.x <= 0 ||
                     cached->coordinate_extent == gt_output_size);
                if (sizing_valid) {
                    return cached;
                }
                if (cached->active_camera) {
                    GTComparisonGuideCamera updated = *cached;
                    updated.gt_mode = settings_.gt_comparison_mode;
                    updated.gt_image_cache_generation = cache_gen;
                    if (has_viewport_size) {
                        std::tie(updated.content_size, updated.content_size_provisional) =
                            resolveGTComparisonDisplayContentSize(
                                cached->camera_uid, cached->active_view_index, *cached->active_camera,
                                gt_output_size);
                        updated.coordinate_extent = gt_output_size;
                    }
                    return updated;
                }
            }
        }
        if (scene_manager) {
            auto& scene = scene_manager->getScene();
            std::shared_ptr<lfs::core::Camera> camera;
            if (cam_id >= 0) {
                camera = scene.getCameraByUid(cam_id);
            }
            if (!camera) {
                for (const auto& candidate : scene.getAllCameras()) {
                    if (candidate) {
                        camera = candidate;
                        break;
                    }
                }
            }
            if (camera) {
                const auto resolved =
                    detail::resolveGTComparisonCameraView(camera, requested_view, undistort_enabled);
                const auto& active_camera = resolved.active_camera;
                glm::ivec2 content_size{std::max(active_camera->image_width(), 1),
                                        std::max(active_camera->image_height(), 1)};
                bool content_size_provisional = true;
                if (has_viewport_size) {
                    std::tie(content_size, content_size_provisional) =
                        resolveGTComparisonDisplayContentSize(
                            camera->uid(), resolved.active_view_index, *active_camera, gt_output_size);
                }
                const glm::mat4 scene_transform =
                    detail::currentSceneTransform(scene_manager, camera->uid());
                if (const auto built =
                        detail::buildGTRenderCamera(*active_camera, content_size, scene_transform)) {
                    return GTComparisonGuideCamera{
                        .camera = *built,
                        .render_size = content_size,
                        .content_size = content_size,
                        .coordinate_extent = gt_output_size,
                        .camera_uid = camera->uid(),
                        .requested_view_index = requested_view,
                        .active_view_index = resolved.active_view_index,
                        .gt_mode = settings_.gt_comparison_mode,
                        .undistort_enabled = undistort_enabled,
                        .content_size_provisional = content_size_provisional,
                        .scene = &scene,
                        .camera_list_generation = scene.cameraListGeneration(),
                        .render_generation = scene.renderGeneration(),
                        .gt_image_cache_generation = cache_gen,
                        .active_camera = active_camera};
                }
            }
            // Never resurrect a rejected scene-backed guide if the scene no longer has a camera.
            if (cached && cached->scene != nullptr) {
                return std::nullopt;
            }
        }
        return cached;
    }

    std::optional<RenderingManager::ViewerPanelInfo> RenderingManager::resolveViewerPanel(
        const Viewport& primary_viewport,
        const glm::vec2& viewport_pos,
        const glm::vec2& viewport_size,
        const std::optional<glm::vec2> screen_point,
        const std::optional<SplitViewPanelId> panel_override) const {
        return resolveViewerPanelCore(
            primary_viewport, viewport_pos, viewport_size, screen_point, panel_override);
    }

    std::pair<float, float> RenderingManager::resolveDepthFilterBoxLayout(
        const Viewport& primary_viewport,
        const glm::vec2& viewport_pos,
        const glm::vec2& viewport_size,
        const SplitViewPanelId panel) const {
        const float aspect = (viewport_size.y > 0.0f)
                                 ? std::max(viewport_size.x / viewport_size.y, 0.1f)
                                 : 1.0f;
        float panel_width_fraction = 1.0f;
        if (viewport_size.x > 0.0f) {
            if (const auto info = resolveViewerPanel(primary_viewport,
                                                     viewport_pos,
                                                     viewport_size,
                                                     std::nullopt,
                                                     panel)) {
                panel_width_fraction = std::clamp(info->width / viewport_size.x, 0.0f, 1.0f);
            }
        }
        return {aspect, panel_width_fraction};
    }

    lfs::rendering::RenderingEngine* RenderingManager::getRenderingEngine() {
        // The Vulkan path sets initialized_ without creating engine_ — it only
        // builds the auxiliary CPU engine lazily for point-cloud renders. Other
        // callers (camera frustum picking, masked depth queries) still need it,
        // so create it on demand here too.
        if (!engine_) {
            initialize();
        }
        return engine_.get();
    }

    std::shared_ptr<lfs::core::Tensor> RenderingManager::getViewportImageIfAvailable() const {
        return viewport_artifact_service_.getCapturedImageIfCurrent();
    }

    std::shared_ptr<lfs::core::Tensor> RenderingManager::captureViewportImage() {
        if (viewport_artifact_service_.hasLazyCapture()) {
            return viewport_artifact_service_.resolveLazyCapture();
        }

        if (auto image = getViewportImageIfAvailable()) {
            return image;
        }

        if (!engine_ || !viewport_artifact_service_.hasGpuFrame()) {
            return {};
        }

        const auto render_lock = acquireLiveModelRenderLock(viewport_interaction_context_.scene_manager);

        auto readback_result = engine_->readbackGpuFrameColor(*viewport_artifact_service_.gpuFrame());
        if (!readback_result) {
            LOG_ERROR("Failed to capture viewport image from GPU frame: {}", readback_result.error());
            return {};
        }

        viewport_artifact_service_.storeCapturedImage(*readback_result);
        return viewport_artifact_service_.getCapturedImageIfCurrent();
    }

    int RenderingManager::pickCameraFrustum(const glm::vec2& mouse_pos, const bool bypass_throttle) {
        const int previous_hovered_camera = camera_interaction_service_.hoveredCameraId();
        bool hover_changed = false;
        auto* const engine = getRenderingEngine();
        const int hovered_camera = camera_interaction_service_.pickCameraFrustum(
            engine,
            viewport_interaction_context_.scene_manager,
            viewport_interaction_context_,
            settings_,
            mouse_pos,
            hover_changed,
            bypass_throttle);

        if (hover_changed) {
            LOG_DEBUG("Camera hover changed: {} -> {}", previous_hovered_camera, hovered_camera);
            markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
        }

        return hovered_camera;
    }

    RenderingManager::PreviewImageReadbackConfig RenderingManager::previewImageReadbackConfig(
        const PreviewImageReadback readback,
        const bool has_background_color_override) {
        PreviewImageReadbackConfig config{};
        switch (readback) {
        case PreviewImageReadback::FloatRgb:
            config.dtype = lfs::core::DataType::Float32;
            config.channels = 3;
            break;
        case PreviewImageReadback::UInt8Rgb:
            config.dtype = lfs::core::DataType::UInt8;
            config.channels = 3;
            break;
        case PreviewImageReadback::UInt8Rgba:
            config.dtype = lfs::core::DataType::UInt8;
            config.channels = 4;
            config.transparent_background_override = true;
            break;
        }
        if (has_background_color_override && !config.transparent_background_override.has_value()) {
            config.transparent_background_override = false;
        }
        return config;
    }

    std::shared_ptr<lfs::core::Tensor> RenderingManager::renderPreviewImage(SceneManager* const scene_manager,
                                                                            const glm::mat3& rotation,
                                                                            const glm::vec3& position,
                                                                            const float focal_length_mm,
                                                                            const int width,
                                                                            const int height,
                                                                            std::optional<glm::vec3> background_color_override,
                                                                            std::optional<bool> orthographic_override,
                                                                            std::optional<float> ortho_scale_override,
                                                                            const bool equirectangular,
                                                                            const bool deterministic_export,
                                                                            const std::optional<float> scene_time,
                                                                            const int reference_height) {
        if (width <= 0 || height <= 0) {
            return {};
        }
        if (ortho_scale_override) {
            ortho_scale_override = exportOrthoScale(ortho_scale_override, height, reference_height);
        } else if (reference_height > 0) {
            ortho_scale_override = lfs::rendering::orthoScaleForRasterHeight(
                lfs::rendering::sanitizeOrthoScale(getCameraProjectionSettings().ortho_scale),
                height,
                reference_height);
        }
        auto render_lock = acquireLiveModelRenderLock(scene_manager);
        auto render_state = scene_manager ? scene_manager->buildRenderState({.current_geometry = true}) : SceneRenderState{};
        applyTemporalPoseToSceneState(scene_manager, render_state);
        const auto* const model = render_state.combined_model;
        if (!hasRenderableGaussians(model)) {
            return {};
        }
        attachCustomEffect(render_state, *scene_manager, scene_time.value_or(scene_time_));

        if (previewRenderNeedsTiling(width, height)) {
            return renderPreviewImageTiledWithState(
                scene_manager,
                *model,
                std::move(render_state),
                rotation,
                position,
                focal_length_mm,
                width,
                height,
                render_lock.owns_lock(),
                background_color_override,
                orthographic_override,
                ortho_scale_override,
                PreviewImageReadback::FloatRgb, 1.0f, equirectangular, deterministic_export);
        }

        return renderPreviewImageWithState(
            scene_manager,
            *model,
            std::move(render_state),
            rotation,
            position,
            focal_length_mm,
            width,
            height,
            render_lock.owns_lock(),
            std::nullopt,
            orthographic_override,
            ortho_scale_override,
            background_color_override,
            PreviewImageReadback::FloatRgb, 1.0f, equirectangular, nullptr, true, deterministic_export);
    }

    std::expected<void, std::string> RenderingManager::renderDepthCaptureToPreviewSlotWithState(
        SceneManager* const scene_manager,
        const lfs::core::SplatData& source_model,
        SceneRenderState scene_state,
        const glm::mat3& rotation,
        const glm::vec3& position,
        const float focal_length_mm,
        const int width,
        const int height,
        const bool render_lock_held,
        const bool expected_depth,
        std::optional<lfs::rendering::CameraIntrinsics> intrinsics_override,
        std::optional<glm::vec3> background_color_override,
        std::optional<bool> orthographic_override,
        std::optional<float> ortho_scale_override,
        const bool equirectangular) {
        if (width <= 0 || height <= 0) {
            return std::unexpected("invalid preview depth render dimensions");
        }
        const auto leaf_view = lodLeafRenderView(source_model);
        const lfs::core::SplatData& model = leaf_view ? *leaf_view : source_model;
        if (scene_state.combined_model == &source_model) {
            scene_state.combined_model = &model;
        }
        if (!hasRenderableGaussians(&model)) {
            return std::unexpected("no renderable Gaussian model is available");
        }
        if (previewRenderNeedsTiling(width, height)) {
            // Depth comes from the single per-frame pixel_depth scratch; a tiled
            // render would need per-tile depth assembly, which isn't wired yet.
            LOG_WARN("render_view depth unavailable for tiled preview size {}x{}", width, height);
            return std::unexpected("preview depth render would require tiled depth assembly");
        }

        // The macro-tile (HiGS) chain only yields per-macro-tile median depth;
        // force the legacy per-pixel chain for the depth-capture render so the
        // readback matches the image resolution.
        if (!vksplat_viewport_renderer_) {
            vksplat_viewport_renderer_ = std::make_unique<VksplatViewportRenderer>();
        }
        vksplat_viewport_renderer_->setDepthCaptureMode(true, expected_depth);
        struct DepthCaptureModeGuard {
            VksplatViewportRenderer* renderer;
            ~DepthCaptureModeGuard() { renderer->setDepthCaptureMode(false); }
        } depth_capture_guard{vksplat_viewport_renderer_.get()};

        auto rendered = renderPreviewImageToPreviewSlotWithState(
            scene_manager,
            model,
            scene_state,
            rotation,
            position,
            focal_length_mm,
            width,
            height,
            render_lock_held,
            std::move(intrinsics_override),
            {},
            {},
            orthographic_override,
            ortho_scale_override,
            background_color_override,
            std::nullopt,
            1.0f,
            false,
            equirectangular,
            nullptr,
            true,
            /*require_exact_depth=*/true);
        return rendered;
    }

    RenderingManager::PreviewRgbd RenderingManager::renderPreviewImageAndDepth(
        SceneManager* const scene_manager,
        const glm::mat3& rotation,
        const glm::vec3& position,
        const float focal_length_mm,
        const int width,
        const int height,
        const bool expected_depth,
        std::optional<glm::vec3> background_color_override,
        std::optional<bool> orthographic_override,
        std::optional<float> ortho_scale_override,
        const int reference_height) {
        PreviewRgbd result{};
        if (width <= 0 || height <= 0) {
            return result;
        }
        if (ortho_scale_override) {
            ortho_scale_override = exportOrthoScale(ortho_scale_override, height, reference_height);
        } else if (reference_height > 0) {
            ortho_scale_override = lfs::rendering::orthoScaleForRasterHeight(
                lfs::rendering::sanitizeOrthoScale(getCameraProjectionSettings().ortho_scale),
                height,
                reference_height);
        }
        auto render_lock = acquireLiveModelRenderLock(scene_manager);
        auto render_state = scene_manager ? scene_manager->buildRenderState({.current_geometry = true}) : SceneRenderState{};
        applyTemporalPoseToSceneState(scene_manager, render_state);
        const auto* const model = render_state.combined_model;
        if (!hasRenderableGaussians(model)) {
            return result;
        }
        attachCustomEffect(render_state, *scene_manager, scene_time_);

        auto rendered = renderDepthCaptureToPreviewSlotWithState(
            scene_manager,
            *model,
            std::move(render_state),
            rotation,
            position,
            focal_length_mm,
            width,
            height,
            render_lock.owns_lock(),
            expected_depth,
            std::nullopt,
            background_color_override,
            orthographic_override,
            ortho_scale_override,
            false);
        if (!rendered) {
            LOG_ERROR("Gaussian preview rgbd render failed: {}", rendered.error());
            return result;
        }

        // image and depth are read from the same render: the Preview output slot
        // and the pixel_depth scratch it just wrote (still resident — the Preview
        // path uses private scratch, which render() does not release).
        auto image = vksplat_viewport_renderer_->readOutputImage(
            *last_vulkan_context_, VksplatViewportRenderer::OutputSlot::Preview);
        if (!image) {
            LOG_ERROR("Gaussian preview rgbd image readback failed: {}", image.error());
            return result;
        }
        auto depth = vksplat_viewport_renderer_->readPreviewDepth(
            *last_vulkan_context_, VksplatViewportRenderer::OutputSlot::Preview);
        if (!depth) {
            LOG_ERROR("Gaussian preview depth readback failed: {}", depth.error());
            return result;
        }
        result.image = std::move(*image);
        result.depth = std::move(*depth);
        return result;
    }

    float RenderingManager::exportRasterizationScale(const int target_height, const int reference_height) const {
        if (reference_height <= 0) {
            return 1.0f;
        }
        // Use the actual viewport render resolution, including render scale.
        // The caller's reference height covers exports before a frame is ready.
        const int source_height = vulkan_viewport_image_size_.y > 0
                                      ? vulkan_viewport_image_size_.y
                                      : reference_height;
        return static_cast<float>(target_height) / source_height;
    }

    RenderingManager::OffscreenRevision RenderingManager::offscreenRevision(const SceneManager& scene_manager,
                                                                            const int target_height,
                                                                            const int reference_height) const {
        const auto& scene = scene_manager.getScene();
        std::lock_guard lock(settings_mutex_);
        return {.render_generation = scene.renderGeneration(),
                .selection_generation = scene.selectionGeneration(),
                .replacement_epoch = scene.replacementEpoch(),
                .custom_effect_generation = custom_effect_generation_,
                .scene_time = scene_time_,
                .temporal_seconds = temporal_splat_seconds_,
                .temporal_previews = temporal_preview_times_,
                .reveal = sequencer_reveal_,
                .custom_reveal = sequencer_custom_reveal_,
                .environment_map = environment_map_path_,
                .skybox = scene_manager.learnedSkyboxVisible() ? learned_skybox_ : nullptr,
                .rasterization_scale = exportRasterizationScale(target_height, reference_height),
                .orthographic = settings_.orthographic,
                .ortho_scale = settings_.ortho_scale};
    }

    std::optional<float> RenderingManager::exportOrthoScale(const std::optional<float> scale,
                                                            const int target_height,
                                                            const int reference_height) const {
        if (!scale || reference_height <= 0) {
            return scale;
        }
        // The caller's scale is on-screen viewport pixels per world unit at
        // reference_height, whatever resolution the viewport is rendered at.
        return lfs::rendering::orthoScaleForRasterHeight(*scale, target_height, reference_height);
    }

    float RenderingManager::liveOrthoScaleForHeight(const int target_height,
                                                    const std::optional<SplitViewPanelId> panel) const {
        SplitViewPanelId resolved_panel = SplitViewPanelId::Left;
        if (panel) {
            resolved_panel = *panel;
        } else {
            const auto settings = getSettings();
            if (splitViewUsesIndependentPanels(settings.split_view_mode)) {
                resolved_panel = split_view_service_.focusedPanel();
            }
        }
        const float override_scale =
            live_ortho_scale_overrides_[splitViewPanelIndex(resolved_panel)].load(std::memory_order_relaxed);
        const float scale = lfs::rendering::sanitizeOrthoScale(
            override_scale > 0.0f ? override_scale : getCameraProjectionSettings().ortho_scale);
        return lfs::rendering::orthoScaleForRasterHeight(
            scale, target_height, live_ortho_reference_height_.load(std::memory_order_relaxed));
    }

    std::shared_ptr<lfs::core::Tensor> RenderingManager::renderPreviewImageRgb8(SceneManager* const scene_manager,
                                                                                const glm::mat3& rotation,
                                                                                const glm::vec3& position,
                                                                                const float focal_length_mm,
                                                                                const int width,
                                                                                const int height,
                                                                                std::optional<glm::vec3> background_color_override,
                                                                                std::optional<bool> orthographic_override,
                                                                                std::optional<float> ortho_scale_override,
                                                                                const int reference_height,
                                                                                const bool equirectangular) {
        if (width <= 0 || height <= 0) {
            return {};
        }
        const float rasterization_scale = exportRasterizationScale(height, reference_height);
        ortho_scale_override = exportOrthoScale(ortho_scale_override, height, reference_height);
        auto render_lock = acquireLiveModelRenderLock(scene_manager);
        auto render_state = scene_manager ? scene_manager->buildRenderState({.current_geometry = true}) : SceneRenderState{};
        applyTemporalPoseToSceneState(scene_manager, render_state);
        const auto* const model = render_state.combined_model;
        if (!hasRenderableGaussians(model)) {
            return {};
        }
        attachCustomEffect(render_state, *scene_manager, scene_time_);

        if (previewRenderNeedsTiling(width, height)) {
            return renderPreviewImageTiledWithState(
                scene_manager,
                *model,
                std::move(render_state),
                rotation,
                position,
                focal_length_mm,
                width,
                height,
                render_lock.owns_lock(),
                background_color_override,
                orthographic_override,
                ortho_scale_override,
                PreviewImageReadback::UInt8Rgb,
                rasterization_scale, equirectangular);
        }

        return renderPreviewImageWithState(
            scene_manager,
            *model,
            std::move(render_state),
            rotation,
            position,
            focal_length_mm,
            width,
            height,
            render_lock.owns_lock(),
            std::nullopt,
            orthographic_override,
            ortho_scale_override,
            background_color_override,
            PreviewImageReadback::UInt8Rgb,
            rasterization_scale, equirectangular);
    }

    std::shared_ptr<lfs::core::Tensor> RenderingManager::renderLightFieldViewRgb8(
        SceneManager* scene_manager, const glm::mat3& rotation, const glm::vec3& position,
        const int width, const int height, const float fov_degrees, const float principal_shift_x,
        const float near_distance, const float far_distance) {
        if (width <= 0 || height <= 0 || width > 2048 || height > 2048 ||
            !std::isfinite(fov_degrees) || fov_degrees < 1.0f || fov_degrees > 120.0f ||
            !std::isfinite(principal_shift_x) || !std::isfinite(near_distance) ||
            !std::isfinite(far_distance) || near_distance < 0.0f || far_distance <= near_distance) {
            return {};
        }
        auto render_lock = acquireLiveModelRenderLock(scene_manager);
        auto state = scene_manager ? scene_manager->buildRenderState({.current_geometry = true}) : SceneRenderState{};
        applyTemporalPoseToSceneState(scene_manager, state);
        const auto* model = state.combined_model;
        if (!hasRenderableGaussians(model))
            return {};
        attachCustomEffect(state, *scene_manager, scene_time_);

        auto settings = getSettings();
        settings.scaling_modifier = 1.0f;
        settings.depth_clip_enabled = false;
        settings.orthographic = false;
        settings.depth_view = false;
        settings.normal_view = false;
        settings.point_cloud_mode = false;
        settings.show_rings = false;
        settings.show_center_markers = false;
        settings.selection_outline = false;
        settings.desaturate_unselected = false;
        settings.depth_filter_enabled = true;
        settings.hide_outside_depth_box = true;
        settings.depth_filter_transform = lfs::geometry::EuclideanTransform(glm::quat_cast(rotation), position);
        settings.depth_filter_min =
            glm::vec3(-kDepthFilterUnboundedExtent, -kDepthFilterUnboundedExtent, -far_distance);
        settings.depth_filter_max =
            glm::vec3(kDepthFilterUnboundedExtent, kDepthFilterUnboundedExtent, -near_distance);
        const float focal = height / (2.0f * std::tan(glm::radians(fov_degrees) * 0.5f));
        const lfs::rendering::CameraIntrinsics intrinsics{
            .focal_x = focal,
            .focal_y = focal,
            .center_x = width * 0.5f + principal_shift_x,
            .center_y = height * 0.5f};
        auto image = renderPreviewImageWithState(
            scene_manager, *model, std::move(state), rotation, position,
            lfs::rendering::vFovToFocalLength(fov_degrees), width, height,
            render_lock.owns_lock(), intrinsics, false, std::nullopt, std::nullopt,
            PreviewImageReadback::UInt8Rgb, 1.0f, false, &settings, false);
        releasePreviewImageResources();
        return image;
    }

    std::shared_ptr<lfs::core::Tensor> RenderingManager::renderPreviewImageRgba8(SceneManager* const scene_manager,
                                                                                 const glm::mat3& rotation,
                                                                                 const glm::vec3& position,
                                                                                 const float focal_length_mm,
                                                                                 const int width,
                                                                                 const int height,
                                                                                 std::optional<bool> orthographic_override,
                                                                                 std::optional<float> ortho_scale_override,
                                                                                 const int reference_height,
                                                                                 const bool equirectangular) {
        if (width <= 0 || height <= 0) {
            return {};
        }
        const float rasterization_scale = exportRasterizationScale(height, reference_height);
        ortho_scale_override = exportOrthoScale(ortho_scale_override, height, reference_height);
        auto render_lock = acquireLiveModelRenderLock(scene_manager);
        auto render_state = scene_manager ? scene_manager->buildRenderState({.current_geometry = true}) : SceneRenderState{};
        applyTemporalPoseToSceneState(scene_manager, render_state);
        const auto* const model = render_state.combined_model;
        if (!hasRenderableGaussians(model)) {
            return {};
        }
        attachCustomEffect(render_state, *scene_manager, scene_time_);

        if (previewRenderNeedsTiling(width, height)) {
            return renderPreviewImageTiledWithState(
                scene_manager,
                *model,
                std::move(render_state),
                rotation,
                position,
                focal_length_mm,
                width,
                height,
                render_lock.owns_lock(),
                std::nullopt,
                orthographic_override,
                ortho_scale_override,
                PreviewImageReadback::UInt8Rgba,
                rasterization_scale, equirectangular);
        }

        return renderPreviewImageWithState(
            scene_manager,
            *model,
            std::move(render_state),
            rotation,
            position,
            focal_length_mm,
            width,
            height,
            render_lock.owns_lock(),
            std::nullopt,
            orthographic_override,
            ortho_scale_override,
            std::nullopt,
            PreviewImageReadback::UInt8Rgba,
            rasterization_scale, equirectangular);
    }

    std::shared_ptr<lfs::core::Tensor> RenderingManager::renderPreviewImage(const lfs::core::SplatData& model,
                                                                            SceneRenderState scene_state,
                                                                            const glm::mat3& rotation,
                                                                            const glm::vec3& position,
                                                                            const float focal_length_mm,
                                                                            const int width,
                                                                            const int height,
                                                                            std::optional<glm::vec3> background_color_override,
                                                                            std::optional<bool> orthographic_override,
                                                                            std::optional<float> ortho_scale_override,
                                                                            const bool equirectangular,
                                                                            const bool deterministic_export) {
        if (width <= 0 || height <= 0) {
            return {};
        }
        if (previewRenderNeedsTiling(width, height)) {
            return renderPreviewImageTiledWithState(
                nullptr,
                model,
                std::move(scene_state),
                rotation,
                position,
                focal_length_mm,
                width,
                height,
                false,
                background_color_override,
                orthographic_override,
                ortho_scale_override,
                PreviewImageReadback::FloatRgb, 1.0f, equirectangular, deterministic_export);
        }

        return renderPreviewImageWithState(
            nullptr,
            model,
            std::move(scene_state),
            rotation,
            position,
            focal_length_mm,
            width,
            height,
            false,
            std::nullopt,
            orthographic_override,
            ortho_scale_override,
            background_color_override,
            PreviewImageReadback::FloatRgb, 1.0f, equirectangular, nullptr, true, deterministic_export);
    }

    std::shared_ptr<lfs::core::Tensor> RenderingManager::renderPreviewImageRgb8(const lfs::core::SplatData& model,
                                                                                SceneRenderState scene_state,
                                                                                const glm::mat3& rotation,
                                                                                const glm::vec3& position,
                                                                                const float focal_length_mm,
                                                                                const int width,
                                                                                const int height,
                                                                                std::optional<glm::vec3> background_color_override,
                                                                                std::optional<bool> orthographic_override,
                                                                                std::optional<float> ortho_scale_override,
                                                                                const bool equirectangular) {
        if (width <= 0 || height <= 0) {
            return {};
        }
        if (previewRenderNeedsTiling(width, height)) {
            return renderPreviewImageTiledWithState(
                nullptr,
                model,
                std::move(scene_state),
                rotation,
                position,
                focal_length_mm,
                width,
                height,
                false,
                background_color_override,
                orthographic_override,
                ortho_scale_override,
                PreviewImageReadback::UInt8Rgb, 1.0f, equirectangular);
        }

        return renderPreviewImageWithState(
            nullptr,
            model,
            std::move(scene_state),
            rotation,
            position,
            focal_length_mm,
            width,
            height,
            false,
            std::nullopt,
            orthographic_override,
            ortho_scale_override,
            background_color_override,
            PreviewImageReadback::UInt8Rgb, 1.0f, equirectangular);
    }

    std::shared_ptr<lfs::core::Tensor> RenderingManager::renderPreviewImageRgba8(const lfs::core::SplatData& model,
                                                                                 SceneRenderState scene_state,
                                                                                 const glm::mat3& rotation,
                                                                                 const glm::vec3& position,
                                                                                 const float focal_length_mm,
                                                                                 const int width,
                                                                                 const int height,
                                                                                 std::optional<bool> orthographic_override,
                                                                                 std::optional<float> ortho_scale_override,
                                                                                 const bool equirectangular) {
        if (width <= 0 || height <= 0) {
            return {};
        }
        if (previewRenderNeedsTiling(width, height)) {
            return renderPreviewImageTiledWithState(
                nullptr,
                model,
                std::move(scene_state),
                rotation,
                position,
                focal_length_mm,
                width,
                height,
                false,
                std::nullopt,
                orthographic_override,
                ortho_scale_override,
                PreviewImageReadback::UInt8Rgba, 1.0f, equirectangular);
        }

        return renderPreviewImageWithState(
            nullptr,
            model,
            std::move(scene_state),
            rotation,
            position,
            focal_length_mm,
            width,
            height,
            false,
            std::nullopt,
            orthographic_override,
            ortho_scale_override,
            std::nullopt,
            PreviewImageReadback::UInt8Rgba, 1.0f, equirectangular);
    }

    void RenderingManager::releasePreviewImageResources() {
        if (vksplat_viewport_renderer_) {
            vksplat_viewport_renderer_->releasePreviewResources();
        }
        const std::lock_guard lock(lod_leaf_view_mutex_);
        lod_leaf_view_.reset();
        lod_leaf_view_source_ = nullptr;
        lod_leaf_view_tree_ = nullptr;
    }

    void RenderingManager::releaseLodLeafRenderViewUnlessFor(const lfs::core::SplatData* const model) {
        const std::lock_guard lock(lod_leaf_view_mutex_);
        if (lod_leaf_view_ && lod_leaf_view_source_ != model) {
            lod_leaf_view_.reset();
            lod_leaf_view_source_ = nullptr;
            lod_leaf_view_tree_ = nullptr;
        }
    }

    Result<bool> RenderingManager::prepareShaderExport(const ExportLease& lease, const core::SplatData* model, const RenderSettings* settings) {
        if (lease.error)
            return *lease.error;
        if (lease.ended())
            return make_error(ErrorInit{.code = ErrorCode::Cancelled, .domain = ErrorDomain::Rendering, .user_message = "The export was cancelled.", .detection = LFS_SOURCE_SITE_CURRENT()});
        if (!lease.request)
            return true;
        if (lease.per_frame && !settings) {
            auto* scene = services().sceneOrNull();
            if (!scene)
                return shadersNotReady();
            auto lock = acquireLiveModelRenderLock(scene);
            const auto state = scene->buildRenderState({.current_geometry = true});
            const auto current = getSettings();
            return prepareShaderExport(lease, state.combined_model, &current);
        }
        const auto failure = [](std::string message) { return make_error(ErrorInit{.code = ErrorCode::Unavailable, .domain = ErrorDomain::Rendering, .user_message = std::move(message), .detection = LFS_SOURCE_SITE_CURRENT()}); };
        if (!last_vulkan_context_)
            return failure("No Vulkan context is available for shader export.");
        if (!vksplat_viewport_renderer_)
            vksplat_viewport_renderer_ = std::make_unique<VksplatViewportRenderer>();
        if (auto initialized = vksplat_viewport_renderer_->initializePrograms(*last_vulkan_context_); !initialized)
            return failure(initialized.error());
        std::vector<std::string> hosts;
        if (settings && (settings->point_cloud_mode || !model || model->size() == 0))
            return true;
        const auto& frame = lease.frame;
        const bool framed = frame.width > 0 && frame.height > 0;
        if (model && settings && framed) {
            const auto leaf_view = lodLeafRenderView(*model);
            if (leaf_view)
                model = leaf_view.get();
            rendering::ViewportRenderRequest request;
            request.gut = rendering::isGutBackend(rendering::normalizeViewerRasterBackend(settings->raster_backend, settings->gut));
            request.sh_degree = settings->sh_degree;
            request.frame_view.size = {1, 1};
            request.deterministic_export = true; // exports and scripted previews keep stable ties
            if (auto prepared = vksplat_viewport_renderer_->prepare(*last_vulkan_context_, *model, request, VksplatViewportRenderer::OutputSlot::Preview); !prepared)
                return failure(prepared.error());
            const auto plan = [&](const bool banded, const bool capture) {
                request.frame_view.subregion_full_size = banded ? glm::ivec2(1) : glm::ivec2(0);
                const auto host = vksplat_viewport_renderer_->prepareDecision(request, VksplatViewportRenderer::OutputSlot::Preview, false, capture).hosts.host;
                if (!host.empty() && !std::ranges::contains(hosts, host))
                    hosts.emplace_back(host);
            };
            // The size alone decides banding; a depth capture is never tiled.
            plan(!frame.depth && previewRenderNeedsTiling(frame.width, frame.height), frame.depth);
            if (frame.bands)
                plan(true, false);
        }
        if (!lease.missing.empty()) {
            for (auto& host : std::exchange(lease.missing, {}))
                if (!std::ranges::contains(hosts, host))
                    hosts.push_back(std::move(host));
            lease.snapshot.reset(); // the draw found it incomplete
            lease.discovered = true;
        }
        if (!framed && !lease.discovered)
            return true; // nothing planned: the draw links what it finds missing
        if (!lease.snapshot || !hosts.empty()) {
            auto snapshot = shader_service_->exportSnapshot(lease, hosts);
            if (!snapshot)
                return snapshot.error();
            if (!*snapshot)
                return false;
            lease.snapshot = *snapshot;
        }
        return vksplat_viewport_renderer_->preparePrograms(lease.snapshot->programs, lease.programs, [changes = lease.changes] { changes->notify(); });
    }

    std::shared_ptr<const lfs::core::SplatData> RenderingManager::lodLeafRenderView(
        const lfs::core::SplatData& model) {
        if (!model.lod_tree || !model.lod_tree->has_tree()) {
            return nullptr;
        }
        const std::lock_guard lock(lod_leaf_view_mutex_);
        const auto rows = static_cast<std::size_t>(model.size());
        const auto deleted_version = model.deleted_mask_version();
        if (!lod_leaf_view_ || lod_leaf_view_source_ != &model || lod_leaf_view_tree_ != model.lod_tree.get() ||
            lod_leaf_view_rows_ != rows || lod_leaf_view_deleted_version_ != deleted_version) {
            auto view = lfs::core::make_lod_leaf_view(model);
            // The decoded opacity is a new tensor; the renderer only reads Vulkan-external storage.
            if (view->opacity_raw().data_ptr() != model.opacity_raw().data_ptr()) {
                if (const auto allocator = makeViewerSplatTensorAllocator()) {
                    auto opacity = allocator(view->opacity_raw().shape(), rows,
                                             lfs::core::DataType::Float32, "SplatData.opacity");
                    opacity.copy_from(view->opacity_raw());
                    view->opacity_raw() = std::move(opacity);
                }
            }
            lod_leaf_view_ = std::move(view);
            lod_leaf_view_source_ = &model;
            lod_leaf_view_tree_ = model.lod_tree.get();
            lod_leaf_view_rows_ = rows;
            lod_leaf_view_deleted_version_ = deleted_version;
        }
        return lod_leaf_view_;
    }

    std::expected<lfs::core::Tensor, std::string> RenderingManager::renderExportImage(
        SceneManager* const scene_manager, const ExportImageRequest& request) {
        if (request.width <= 0 || request.height <= 0) {
            return std::unexpected("invalid export image dimensions");
        }

        const bool needs_alpha = request.mode != ExportPostProcessMode::Opaque;
        const auto rendered =
            needs_alpha
                ? renderPreviewImageRgba8(scene_manager,
                                          request.rotation,
                                          request.translation,
                                          request.focal_length_mm,
                                          request.width,
                                          request.height,
                                          request.orthographic_override,
                                          request.ortho_scale_override,
                                          request.reference_height)
                : renderPreviewImageRgb8(scene_manager,
                                         request.rotation,
                                         request.translation,
                                         request.focal_length_mm,
                                         request.width,
                                         request.height,
                                         std::nullopt,
                                         request.orthographic_override,
                                         request.ortho_scale_override,
                                         request.reference_height);
        if (last_vulkan_context_ &&
            last_vulkan_context_->rendererTerminalState() != RendererTerminalState::Running) {
            return std::unexpected("renderer is unavailable after a GPU failure; restart LichtFeld Studio");
        }
        releasePreviewImageResources();

        const auto settings = getSettings();
        lfs::core::Tensor image;
        if (rendered && rendered->is_valid()) {
            image = std::move(*rendered);
        } else {
            // Scene content only. Grid and camera frustums stay viewport overlays.
            // An empty result means no point cloud; error is a render failure.
            struct PointCloudExport {
                lfs::core::Tensor image;
                bool present = false;
                std::string error;
            };
            auto point_cloud = [&]() -> PointCloudExport {
                if (!scene_manager) {
                    return {};
                }
                auto render_lock = acquireLiveModelRenderLock(scene_manager);
                auto render_state = scene_manager->buildRenderState({.current_geometry = true});
                const auto* const cloud = render_state.point_cloud;
                if (!cloud || cloud->size() <= 0 || !cloud->means.is_valid() || !cloud->colors.is_valid()) {
                    return {};
                }
                if (!last_vulkan_context_) {
                    return {.image = {}, .present = false, .error = "no Vulkan context is available"};
                }
                if (last_vulkan_context_->rendererTerminalState() != RendererTerminalState::Running) {
                    return {.image = {},
                            .present = false,
                            .error = "renderer is unavailable after a GPU failure; restart LichtFeld Studio"};
                }

                const int width = request.width;
                const int height = request.height;
                const bool transparent = request.mode != ExportPostProcessMode::Opaque;
                RenderSettings preview_settings = settings;
                preview_settings.focal_length_mm = std::clamp(
                    request.focal_length_mm, lfs::rendering::MIN_FOCAL_LENGTH_MM, lfs::rendering::MAX_FOCAL_LENGTH_MM);
                preview_settings.split_view_mode = SplitViewMode::Disabled;
                preview_settings.equirectangular = false;
                if (request.orthographic_override) {
                    preview_settings.orthographic = *request.orthographic_override;
                }
                const std::optional<float> exported_ortho_scale =
                    request.ortho_scale_override
                        ? exportOrthoScale(request.ortho_scale_override, height, request.reference_height)
                        : (request.reference_height > 0
                               ? std::optional<float>{lfs::rendering::orthoScaleForRasterHeight(
                                     lfs::rendering::sanitizeOrthoScale(preview_settings.ortho_scale),
                                     height,
                                     request.reference_height)}
                               : std::nullopt);

                Viewport viewport(static_cast<std::size_t>(width), static_cast<std::size_t>(height));
                viewport.setViewMatrix(request.rotation, request.translation);
                const bool use_multi_pc = render_state.point_cloud_model_transforms.size() > 1;
                std::vector<glm::mat4> transforms =
                    use_multi_pc ? render_state.point_cloud_model_transforms
                                 : std::vector<glm::mat4>{render_state.point_cloud_transform};
                const auto multi_pc_indices = use_multi_pc ? render_state.point_cloud_transform_indices : nullptr;
                const auto multi_pc_visibility = use_multi_pc ? render_state.point_cloud_visibility_mask : std::vector<bool>{};
                FrameContext frame_ctx{
                    .viewport = viewport,
                    .scene_manager = scene_manager,
                    .scene_state = std::move(render_state),
                    .settings = preview_settings,
                    .render_size = {width, height},
                    .viewport_pos = {0, 0},
                    .gaussian_selection_visible = gaussian_selection_visible_,
                    .cursor_preview = {},
                    .gizmo = {},
                    .view_panels = {},
                };
                auto pc_request = buildPointCloudRenderRequest(frame_ctx, {width, height}, transforms);
                if (exported_ortho_scale && lfs::rendering::isValidRasterOrthoScale(*exported_ortho_scale)) {
                    // Preserve valid sub-minimum raster scales without re-clamping through logical UI limits.
                    pc_request.frame_view.ortho_scale = *exported_ortho_scale;
                }
                if (use_multi_pc) {
                    pc_request.scene.transform_indices = multi_pc_indices;
                    pc_request.scene.node_visibility_mask = multi_pc_visibility;
                }
                PointCloudVulkanRenderer::RenderRequest vk_req{};
                fillPointCloudVulkanRequest(vk_req, pc_request, preview_settings);
                const std::uint64_t pc_revision =
                    use_multi_pc ? render_state.point_cloud_revision : cloud->render_cache_revision;
                const std::uint64_t pc_positions_revision =
                    use_multi_pc
                        ? (render_state.point_cloud_positions_revision != 0
                               ? render_state.point_cloud_positions_revision
                               : pc_revision)
                        : cloud->effectivePositionsRevision();
                vk_req.positions = &cloud->means;
                vk_req.colors = &cloud->colors;
                vk_req.positions_revision = pc_positions_revision;
                vk_req.colors_revision = pc_revision;
                vk_req.prefer_linear_streaming =
                    use_multi_pc ? render_state.point_cloud_prefer_linear_streaming : cloud->prefer_linear_streaming;
                vk_req.transparent_background = transparent;
                vk_req.equirectangular = false;
                vk_req.disable_lod = true;
                if (transparent) {
                    vk_req.background_color = glm::vec3(0.0f);
                }

                if (!point_cloud_vulkan_renderer_) {
                    point_cloud_vulkan_renderer_ = std::make_unique<PointCloudVulkanRenderer>();
                }
                constexpr auto kExportSlot = PointCloudVulkanRenderer::OutputSlot::SplitRight;
                if (auto rendered_points = point_cloud_vulkan_renderer_->render(
                        *last_vulkan_context_, vk_req, kExportSlot);
                    !rendered_points) {
                    return {.image = {}, .present = false, .error = rendered_points.error()};
                }
                auto readback = point_cloud_vulkan_renderer_->readOutputImage(
                    *last_vulkan_context_, kExportSlot, true);
                if (!readback || !*readback || !(*readback)->is_valid()) {
                    return {.image = {},
                            .present = false,
                            .error = readback ? "export render produced no image" : readback.error()};
                }
                auto exported = transparent ? std::move(**readback) : (*readback)->slice(2, 0, 3).contiguous();
                if (!exported.is_valid() || !exported.is_contiguous()) {
                    return {.image = {}, .present = false, .error = "export render produced no image"};
                }
                return {.image = std::move(exported), .present = true, .error = {}};
            }();
            if (!point_cloud.error.empty()) {
                return std::unexpected(std::move(point_cloud.error));
            }
            if (point_cloud.present) {
                image = std::move(point_cloud.image);
            } else if (request.mode == ExportPostProcessMode::EnvironmentComposite ||
                       (scene_manager && !scene_manager->getScene().getVisibleMeshes().empty())) {
                // No Gaussians or point cloud: environment (zero alpha) or background, then meshes.
                image = emptyExportImage(request.width, request.height, request.mode, settings.background_color);
                if (!image.is_valid()) {
                    return std::unexpected("export failed to allocate the background image");
                }
            } else {
                return std::unexpected("export render produced no image");
            }
        }

        const glm::mat3 skybox_world_to_data =
            scene_manager
                ? scene_manager->buildRenderState({.metadata_only = true}).skybox_world_to_data
                : lfs::rendering::DATA_TO_VISUALIZER_WORLD_AXES;
        const ExportPostProcessView view{
            .rotation = request.rotation,
            .focal_length_mm = request.focal_length_mm,
            .equirectangular_view = settings.equirectangular,
            .orthographic = request.orthographic_override.value_or(settings.orthographic),
            .skybox_sh = learnedSkyboxSnapshot(),
            .skybox_world_to_data = skybox_world_to_data,
            .controller_predict_size = frame_lifecycle_service_.lastViewportSize(),
        };
        auto processed = applyExportPostProcess(
            std::move(image), scene_manager, settings, getCurrentCameraId(), request.mode, view);
        if (!processed) {
            return processed;
        }
        // Meshes go on last: the viewport draws them after appearance correction and environment.
        auto meshes = compositeExportMeshes(scene_manager, request, *processed);
        releasePreviewImageResources();
        if (!meshes) {
            return std::unexpected(lfs::format_for_developer(meshes.error()));
        }
        return processed;
    }

    Result<core::Tensor> RenderingManager::renderTransparentExportFallback(
        SceneManager* const scene_manager, const ExportImageRequest& request) {
        const auto settings = getSettings();
        const float rasterization_scale = exportRasterizationScale(request.height, request.reference_height);
        const auto ortho_scale = exportOrthoScale(request.ortho_scale_override, request.height, request.reference_height);
        auto render_lock = acquireLiveModelRenderLock(scene_manager);
        auto base_render_state = scene_manager ? scene_manager->buildRenderState({.current_geometry = true}) : SceneRenderState{};
        applyTemporalPoseToSceneState(scene_manager, base_render_state);
        const auto* const model = base_render_state.combined_model;
        if (!hasRenderableGaussians(model)) {
            return make_error(ErrorInit{
                .code = ErrorCode::FailedPrecondition,
                .domain = ErrorDomain::Rendering,
                .user_message = "transparent viewport export has no renderable Gaussian model",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        attachCustomEffect(base_render_state, *scene_manager, scene_time_);

        // Use direct GPU straight-alpha transparent composition (vksplat_compose.comp
        // transparent_background == 1u): computes exact GPU alpha = 1 - transmittance and
        // applies display tonemapping to unclamped HDR straight RGB before RGBA8 quantization.
        // Fail closed if direct RGBA capture fails rather than differencing clamped RGBA8 outputs.
        const auto direct_rgba = renderPreviewImageWithState(
            scene_manager,
            *model,
            base_render_state,
            request.rotation,
            request.translation,
            request.focal_length_mm,
            request.width,
            request.height,
            render_lock.owns_lock(),
            std::nullopt,
            request.orthographic_override,
            ortho_scale,
            std::nullopt,
            PreviewImageReadback::UInt8Rgba,
            rasterization_scale,
            false,
            &settings);
        if (!direct_rgba || !direct_rgba->is_valid() || direct_rgba->ndim() != 3 ||
            direct_rgba->shape()[2] != 4) {
            return make_error(ErrorInit{
                .code = ErrorCode::FailedPrecondition,
                .domain = ErrorDomain::Rendering,
                .user_message = "transparent viewport export direct RGBA render failed",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        core::Tensor rgba = direct_rgba->to(core::Device::CPU).to(core::DataType::UInt8).contiguous();
        const glm::mat3 skybox_world_to_data = base_render_state.skybox_world_to_data;
        render_lock.reset();
        const ExportPostProcessView view{
            .rotation = request.rotation,
            .focal_length_mm = request.focal_length_mm,
            .equirectangular_view = settings.equirectangular,
            .orthographic = request.orthographic_override.value_or(settings.orthographic),
            .skybox_sh = learnedSkyboxSnapshot(),
            .skybox_world_to_data = skybox_world_to_data,
            .controller_predict_size = frame_lifecycle_service_.lastViewportSize(),
        };
        return from_legacy_expected(
            applyExportPostProcess(std::move(rgba), scene_manager, settings, getCurrentCameraId(),
                                   ExportPostProcessMode::Transparent, view),
            LegacyErrorContext{
                .code = ErrorCode::FailedPrecondition,
                .domain = ErrorDomain::Rendering,
                .operation = "Post-process transparent export",
                .source = LFS_SOURCE_SITE_CURRENT(),
            });
    }

    RenderingManager::ExportFrame RenderingManager::exportImageFrame(SceneManager* const scene_manager,
                                                                     const ExportImageRequest& request) {
        ExportFrame frame{.width = request.width, .height = request.height};
        if (!scene_manager) {
            return frame;
        }
        auto render_lock = acquireLiveModelRenderLock(scene_manager);
        const auto render_state = scene_manager->buildRenderState({.current_geometry = true});
        const int height = request.height;
        frame.bands = hasRenderableGaussians(render_state.combined_model) &&
                      exportMeshPass(render_state, getSettings(), request,
                                     exportRasterizationScale(height, request.reference_height),
                                     exportOrthoScale(request.ortho_scale_override, height, request.reference_height));
        return frame;
    }

    lfs::Status RenderingManager::compositeExportMeshes(
        SceneManager* const scene_manager,
        const ExportImageRequest& request,
        lfs::core::Tensor& image) {
        if (!scene_manager || !last_vulkan_context_) {
            return {};
        }
        const int width = request.width;
        const int height = request.height;
        assert(image.is_valid() && image.device() == lfs::core::Device::CPU &&
               image.dtype() == lfs::core::DataType::UInt8 && image.ndim() == 3 && image.is_contiguous());
        assert(static_cast<int>(image.size(0)) == height && static_cast<int>(image.size(1)) == width);
        assert(image.size(2) == 3 || image.size(2) == 4);

        auto render_lock = acquireLiveModelRenderLock(scene_manager);
        auto render_state = scene_manager->buildRenderState({.current_geometry = true});
        applyTemporalPoseToSceneState(scene_manager, render_state);
        const auto settings = getSettings();
        const float rasterization_scale = exportRasterizationScale(height, request.reference_height);
        const auto ortho_scale = exportOrthoScale(request.ortho_scale_override, height, request.reference_height);
        auto pass = exportMeshPass(render_state, settings, request, rasterization_scale, ortho_scale);
        if (!pass) {
            return {};
        }
        auto& mesh_params = pass->params;
        const glm::mat4& projection = pass->projection;
        const glm::mat4& view_matrix = pass->view_matrix;
        const auto mesh_rect = pass->rect;
        const int rows_begin = mesh_rect.origin.y;
        const int rows_end = mesh_rect.origin.y + mesh_rect.size.y;

        const auto* const model = render_state.combined_model;
        const bool has_splats = hasRenderableGaussians(model);
        const auto intrinsics = previewTileIntrinsics(width, height, request.focal_length_mm);
        const int mesh_rows_limit =
            std::max(1, static_cast<int>(kMaxExportMeshBandPixels / static_cast<std::size_t>(mesh_rect.size.x)));
        MeshOffscreenRenderer mesh_renderer;
        lfs::core::Tensor splat_depth;
        int band_height_limit = previewTileHeightForWidth(width);
        for (int band_y = rows_begin / kPreviewTileHeightAlignment * kPreviewTileHeightAlignment;
             band_y < rows_end;) {
            const int aligned_rows_left = (rows_end - band_y + kPreviewTileHeightAlignment - 1) /
                                          kPreviewTileHeightAlignment * kPreviewTileHeightAlignment;
            int band_height = std::min({band_height_limit, height - band_y, aligned_rows_left});
            if (has_splats) {
                while (true) {
                    auto rendered = renderPreviewImageToPreviewSlotWithState(
                        scene_manager,
                        *model,
                        render_state,
                        request.rotation,
                        request.translation,
                        request.focal_length_mm,
                        width,
                        band_height,
                        render_lock.owns_lock(),
                        intrinsics,
                        {0, band_y},
                        {width, height},
                        request.orthographic_override,
                        ortho_scale,
                        std::nullopt,
                        std::nullopt,
                        rasterization_scale,
                        true);
                    if (rendered) {
                        break;
                    }
                    if (!isTileInstanceOverflow(rendered.error()) || band_height <= kMinPreviewSubdivisionHeight) {
                        return lfs::Status::failure(meshExportError(std::format("mesh export depth render failed: {}", rendered.error())));
                    }
                    band_height = std::max(kMinPreviewSubdivisionHeight,
                                           (band_height / 2) / kPreviewTileHeightAlignment * kPreviewTileHeightAlignment);
                    band_height_limit = band_height;
                }
                splat_depth = lfs::core::Tensor::empty(
                    {static_cast<std::size_t>(band_height), static_cast<std::size_t>(width)},
                    lfs::core::Device::CPU,
                    lfs::core::DataType::Float32);
                auto ticket = vksplat_viewport_renderer_->submitReadOutputDepthImageTicket(
                    *last_vulkan_context_, VksplatViewportRenderer::OutputSlot::Preview, splat_depth);
                if (!ticket) {
                    return lfs::Status::failure(meshExportError(std::format("mesh export depth readback failed: {}", ticket.error())));
                }
                if (auto waited = vksplat_viewport_renderer_->waitReadbackTicket(*ticket); !waited) {
                    return lfs::Status::failure(meshExportError(std::format("mesh export depth readback failed: {}", waited.error())));
                }
            }
            const int mesh_end = std::min(band_y + band_height, rows_end);
            for (int mesh_y = std::max(band_y, rows_begin); mesh_y < mesh_end;) {
                const int mesh_rows = std::min(mesh_rows_limit, mesh_end - mesh_y);
                const glm::ivec2 origin{mesh_rect.origin.x, mesh_y};
                const glm::ivec2 size{mesh_rect.size.x, mesh_rows};
                mesh_params.view_projection =
                    cropProjectionToRect(projection, {width, height}, origin, size) * view_matrix;
                auto layer = mesh_renderer.render(*last_vulkan_context_, mesh_params, projection, size.x, size.y);
                if (!layer) {
                    return lfs::Status::failure(meshExportError(std::format("mesh export render failed: {}", layer.error())));
                }
                compositeMeshLayer(
                    *layer,
                    has_splats ? splat_depth.ptr<float>() + static_cast<std::size_t>(mesh_y - band_y) * width + origin.x
                               : nullptr,
                    static_cast<std::size_t>(width),
                    image,
                    origin);
                mesh_y += mesh_rows;
            }
            band_y += band_height;
        }
        return {};
    }

    void RenderingManager::releaseVrResources() {
        if (vksplat_viewport_renderer_)
            vksplat_viewport_renderer_->releaseVrResources();
    }

    RenderSettings RenderingManager::vrRenderSettings(RenderSettings settings) {
        settings.split_view_mode = SplitViewMode::Disabled;
        settings.orthographic = settings.equirectangular = settings.depth_view = settings.normal_view = false;
        settings.point_cloud_mode = false;
        settings.show_grid = settings.show_coord_axes = settings.show_pivot = false;
        settings.show_camera_frustums = settings.show_rings = settings.show_center_markers = false;
        settings.desaturate_unselected = false;
        return settings;
    }

    lfs::Result<std::array<RenderingManager::VulkanFrameResult, 2>> RenderingManager::renderVrEyes(
        VulkanContext& context, SceneManager& scene,
        const std::array<lfs::rendering::FrameView, 2>& views) {
        const auto unavailable = [](std::string message) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Unavailable,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        };
        last_vulkan_context_ = &context;
        // The desktop mirror of the previous frame still samples the eye images.
        if (!context.waitForSubmittedFrames())
            return unavailable("Could not retire the desktop VR mirror.");
        auto snapshot = scene.buildRenderState({.current_geometry = true});
        applyTemporalPoseToSceneState(&scene, snapshot);
        if (!hasRenderableGaussians(snapshot.combined_model))
            return unavailable("VR requires a visible Gaussian model in edit mode.");
        // LoD files hold hierarchy nodes besides the renderable leaves.
        const auto leaves = lodLeafRenderView(*snapshot.combined_model);
        const auto& model = leaves ? *leaves : *snapshot.combined_model;
        if (!vksplat_viewport_renderer_)
            vksplat_viewport_renderer_ = std::make_unique<VksplatViewportRenderer>();
        vksplat_viewport_renderer_->setLiveSubmitCallback({});
        const auto settings = vrRenderSettings(getSettings());
        std::array<VulkanFrameResult, 2> eyes{};
        for (std::size_t i = 0; i < eyes.size(); ++i) {
            Viewport viewport(static_cast<std::size_t>(views[i].size.x), static_cast<std::size_t>(views[i].size.y));
            viewport.setViewMatrix(views[i].rotation, views[i].translation);
            const FrameContext frame{
                .viewport = viewport,
                .scene_manager = &scene,
                .model = &model,
                .scene_state = snapshot,
                .settings = settings,
                .render_size = views[i].size,
                .viewport_pos = {0, 0},
                .gaussian_selection_visible = false,
                .cursor_preview = {},
                .gizmo = {},
                .view_panels = {},
            };
            auto request = buildViewportRenderRequest(frame, views[i].size);
            request.frame_view = views[i];
            request.frame_view.background_color = settings.background_color;
            request.overlay = {};
            request.transparent_background = false;
            request.require_exact_depth = false;
            request.raster_backend = lfs::rendering::normalizeViewerRasterBackend(request.raster_backend, request.gut);
            request.gut = lfs::rendering::isGutBackend(request.raster_backend);
            const auto result = vksplat_viewport_renderer_->render(
                context, model, request, false,
                i == 0 ? VksplatViewportRenderer::OutputSlot::VrLeft : VksplatViewportRenderer::OutputSlot::VrRight);
            if (!result)
                return unavailable(result.error());
            eyes[i] = {.external_image = result->image,
                       .external_image_view = result->image_view,
                       .external_image_layout = result->image_layout,
                       .external_image_generation = result->generation,
                       .completion_semaphore = result->completion_semaphore,
                       .completion_value = result->completion_value,
                       .image_generation = result->generation,
                       .size = result->size,
                       .alloc_size = result->alloc_size,
                       .flip_y = result->flip_y,
                       .matches_viewport_extent = true,
                       .rendered = true};
        }
        retainVksplatScratch();
        return eyes;
    }

    std::shared_ptr<lfs::core::Tensor> RenderingManager::renderPreviewImageWithState(
        SceneManager* const scene_manager,
        const lfs::core::SplatData& model,
        SceneRenderState scene_state,
        const glm::mat3& rotation,
        const glm::vec3& position,
        const float focal_length_mm,
        const int width,
        const int height,
        const bool render_lock_held,
        std::optional<lfs::rendering::CameraIntrinsics> intrinsics_override,
        std::optional<bool> orthographic_override,
        std::optional<float> ortho_scale_override,
        std::optional<glm::vec3> background_color_override,
        const PreviewImageReadback readback,
        const float rasterization_scale,
        const bool equirectangular,
        const RenderSettings* settings_override,
        const bool gaussian_selection_visible,
        const bool deterministic_export) {
        const auto readback_config =
            previewImageReadbackConfig(readback, background_color_override.has_value());

        // Output purpose, not pixel format, selects stable ties. Interactive
        // thumbnails explicitly retain the fast sort and cold-frame warmup.
        auto rendered = renderPreviewImageToPreviewSlotWithState(
            scene_manager,
            model,
            scene_state,
            rotation,
            position,
            focal_length_mm,
            width,
            height,
            render_lock_held,
            intrinsics_override,
            {},
            {},
            orthographic_override,
            ortho_scale_override,
            background_color_override,
            readback_config.transparent_background_override,
            rasterization_scale,
            deterministic_export, equirectangular,
            settings_override, gaussian_selection_visible);
        if (!rendered) {
            if (!intrinsics_override && isTileInstanceOverflow(rendered.error()) &&
                height > kMinPreviewSubdivisionHeight) {
                return renderPreviewImageTiledWithState(
                    scene_manager,
                    model,
                    std::move(scene_state),
                    rotation,
                    position,
                    focal_length_mm,
                    width,
                    height,
                    render_lock_held,
                    background_color_override,
                    orthographic_override,
                    ortho_scale_override,
                    readback,
                    rasterization_scale, equirectangular, deterministic_export);
            }
            LOG_ERROR("Gaussian preview image render failed: {}", rendered.error());
            return {};
        }

        std::expected<std::shared_ptr<lfs::core::Tensor>, std::string> image =
            std::unexpected("unsupported preview image readback format");
        if (readback_config.dtype == lfs::core::DataType::UInt8 &&
            readback_config.channels == 4) {
            image = vksplat_viewport_renderer_->readOutputImageRgba8(
                *last_vulkan_context_,
                VksplatViewportRenderer::OutputSlot::Preview);
        } else if (readback_config.dtype == lfs::core::DataType::UInt8) {
            image = vksplat_viewport_renderer_->readOutputImageRgb8(
                *last_vulkan_context_,
                VksplatViewportRenderer::OutputSlot::Preview);
        } else {
            image = vksplat_viewport_renderer_->readOutputImage(
                *last_vulkan_context_,
                VksplatViewportRenderer::OutputSlot::Preview);
        }
        if (!image) {
            LOG_ERROR("Gaussian preview image readback failed: {}", image.error());
            return {};
        }
        return std::move(*image);
    }

    std::expected<void, std::string> RenderingManager::renderPreviewImageToPreviewSlotWithState(
        SceneManager* const scene_manager,
        const lfs::core::SplatData& source_model,
        SceneRenderState scene_state,
        const glm::mat3& rotation,
        const glm::vec3& position,
        const float focal_length_mm,
        const int width,
        const int height,
        const bool render_lock_held,
        std::optional<lfs::rendering::CameraIntrinsics> intrinsics_override,
        const glm::ivec2 subregion_origin,
        const glm::ivec2 subregion_full_size,
        std::optional<bool> orthographic_override,
        std::optional<float> ortho_scale_override,
        std::optional<glm::vec3> background_color_override,
        std::optional<bool> transparent_background_override,
        const float rasterization_scale,
        const bool deterministic_export,
        const bool equirectangular,
        const RenderSettings* settings_override,
        const bool gaussian_selection_visible,
        const bool require_exact_depth) {
        if (width <= 0 || height <= 0) {
            return std::unexpected("invalid preview render dimensions");
        }
        if (!last_vulkan_context_) {
            return std::unexpected("no Vulkan context is available");
        }
        if (last_vulkan_context_->rendererTerminalState() != RendererTerminalState::Running) {
            return std::unexpected("renderer is unavailable after a GPU failure; restart LichtFeld Studio");
        }
        const auto leaf_view = lodLeafRenderView(source_model);
        const lfs::core::SplatData& model = leaf_view ? *leaf_view : source_model;
        if (!hasRenderableGaussians(&model)) {
            return std::unexpected("no renderable Gaussian model is available");
        }
        if (!scene_state.combined_model || scene_state.combined_model == &source_model) {
            scene_state.combined_model = &model;
        }

        RenderSettings preview_settings = settings_override ? *settings_override : getSettings();
        preview_settings.focal_length_mm = std::clamp(
            focal_length_mm,
            lfs::rendering::MIN_FOCAL_LENGTH_MM,
            lfs::rendering::MAX_FOCAL_LENGTH_MM);
        preview_settings.split_view_mode = SplitViewMode::Disabled;
        preview_settings.equirectangular = equirectangular;
        if (background_color_override) {
            preview_settings.background_color = *background_color_override;
        }
        if (orthographic_override) {
            preview_settings.orthographic = *orthographic_override;
        }

        Viewport preview_viewport(
            static_cast<std::size_t>(width),
            static_cast<std::size_t>(height));
        preview_viewport.setViewMatrix(rotation, position);

        FrameContext frame_ctx{
            .viewport = preview_viewport,
            .render_lock_held = render_lock_held,
            .scene_manager = scene_manager,
            .model = &model,
            .scene_state = std::move(scene_state),
            .settings = preview_settings,
            .render_size = {width, height},
            .viewport_pos = {0, 0},
            .gaussian_selection_visible = gaussian_selection_visible,
            .cursor_preview = {},
            .gizmo = {},
            .view_panels = {},
        };

        auto request = buildViewportRenderRequest(frame_ctx, frame_ctx.render_size);
        if (ortho_scale_override && lfs::rendering::isValidRasterOrthoScale(*ortho_scale_override)) {
            // Preserve valid sub-minimum raster scales without re-clamping through logical UI limits.
            request.frame_view.ortho_scale = *ortho_scale_override;
        }
        if (require_exact_depth) {
            request.require_exact_depth = true;
            request.exact_depth_sample_mask.clear();
        }
        if (transparent_background_override) {
            request.transparent_background = *transparent_background_override;
        }
        request.deterministic_export = deterministic_export;
        request.frame_view.intrinsics_override = std::move(intrinsics_override);
        request.frame_view.subregion_origin = subregion_origin;
        request.frame_view.subregion_full_size = subregion_full_size;
        request.frame_view.rasterization_scale = rasterization_scale;
        request.raster_backend =
            lfs::rendering::normalizeViewerRasterBackend(request.raster_backend, request.gut);
        request.gut = lfs::rendering::isGutBackend(request.raster_backend);
        if (!lfs::rendering::isVkSplatBackend(request.raster_backend)) {
            return std::unexpected(std::format(
                "unsupported raster backend '{}'",
                lfs::rendering::gaussianRasterBackendId(request.raster_backend)));
        }

        if (!vksplat_viewport_renderer_) {
            vksplat_viewport_renderer_ = std::make_unique<VksplatViewportRenderer>();
        }

        vksplat_viewport_renderer_->prepare_custom = [this](const auto& prepared, const auto&) -> Status {
            if (export_draw_)
                return selectExportPrograms(prepared.hosts.host);
            else {
                if (shader_service_ && shader_service_->hasBindings() && shader_service_->hasApplicableBindings(sequencer_custom_reveal_))
                    shader_service_->demandLive(std::array{std::string(prepared.hosts.host)}, last_complete_);
                vksplat_viewport_renderer_->usePrograms(live_programs_);
            }
            return {};
        };
        // Preview/export uses the renderer's exact two-batch count gate; one
        // render is complete for this view and can be read back immediately.
        auto render_result = vksplat_viewport_renderer_->render(
            *last_vulkan_context_,
            model,
            request,
            false,
            VksplatViewportRenderer::OutputSlot::Preview,
            false);
        if (!render_result) {
            return std::unexpected(render_result.error());
        }
        return {};
    }

    std::shared_ptr<lfs::core::Tensor> RenderingManager::renderPreviewImageTiledWithState(
        SceneManager* const scene_manager,
        const lfs::core::SplatData& model,
        SceneRenderState scene_state,
        const glm::mat3& rotation,
        const glm::vec3& position,
        const float focal_length_mm,
        const int width,
        const int height,
        const bool render_lock_held,
        std::optional<glm::vec3> background_color_override,
        std::optional<bool> orthographic_override,
        std::optional<float> ortho_scale_override,
        const PreviewImageReadback readback,
        const float rasterization_scale,
        const bool equirectangular,
        const bool deterministic_export) {
        if (width <= 0 || height <= 0) {
            return {};
        }
        const auto readback_config =
            previewImageReadbackConfig(readback, background_color_override.has_value());

        const int tile_width = width;
        const int tile_height_limit = previewTileHeightForWidth(tile_width);
        if (tile_height_limit <= 0) {
            return {};
        }

        LOG_INFO("Gaussian preview image {}x{} uses tiled render readback: tile_width={} max_tile_height={}",
                 width,
                 height,
                 tile_width,
                 tile_height_limit);

        auto output = lfs::core::Tensor::empty(
            {static_cast<std::size_t>(height),
             static_cast<std::size_t>(width),
             static_cast<std::size_t>(readback_config.channels)},
            lfs::core::Device::CPU,
            readback_config.dtype);
        if (!output.is_valid()) {
            LOG_TRACE("Gaussian preview tiled render failed to allocate output tensor");
            return {};
        }

        // Normals sample adjacent pixels. Keep the halo tile-aligned so raster
        // grouping stays stable, then read back only each band's interior rows.
        const auto settings = getSettings();
        const int halo = viewportDisplayMode(settings) == ViewportDisplayMode::Normal ? kPreviewTileHeightAlignment : 0;
        int band_height_limit = std::max(kPreviewTileHeightAlignment, tile_height_limit - 2 * halo);
        // #1574 1-deep export pipelining: submit ticket for band N, render band N+1,
        // then wait ticket N (memcpy on deliver), submit N+1, ... At most one outstanding
        // export ticket. With the 3-deep OutputSlotRing + cell pin, Preview reuse of the
        // sourced ring cell blocks until that ticket retires — so a second outstanding
        // export ticket is unnecessary for source-image safety.
        std::optional<std::uint64_t> outstanding_export_ticket;
        for (int tile_y = 0; tile_y < height;) {
            int tile_height = std::min(band_height_limit, height - tile_y);
            const int render_y = std::max(tile_y - halo, 0);
            const auto intrinsics = equirectangular ? std::nullopt : std::optional{previewTileIntrinsics(width, height, focal_length_mm)};
            while (true) {
                const int render_height = std::min(tile_y + tile_height + halo, height) - render_y;
                auto rendered = renderPreviewImageToPreviewSlotWithState(
                    scene_manager,
                    model,
                    scene_state,
                    rotation,
                    position,
                    focal_length_mm,
                    tile_width,
                    render_height,
                    render_lock_held,
                    intrinsics,
                    {0, render_y},
                    {width, height},
                    orthographic_override,
                    ortho_scale_override,
                    background_color_override,
                    readback_config.transparent_background_override,
                    rasterization_scale,
                    deterministic_export, equirectangular);
                if (rendered) {
                    break;
                }
                if (!isTileInstanceOverflow(rendered.error()) ||
                    tile_height <= kMinPreviewSubdivisionHeight) {
                    LOG_TRACE("Gaussian preview tiled render failed at tile y={} height={}: {}",
                              tile_y,
                              tile_height,
                              rendered.error());
                    if (outstanding_export_ticket) {
                        (void)vksplat_viewport_renderer_->waitReadbackTicket(*outstanding_export_ticket);
                    }
                    return {};
                }
                tile_height = std::max(kMinPreviewSubdivisionHeight,
                                       (tile_height / 2) / kPreviewTileHeightAlignment * kPreviewTileHeightAlignment);
                band_height_limit = tile_height;
                LOG_WARN("Gaussian preview band overflow at y={}; retrying with height={}",
                         tile_y,
                         tile_height);
            }
            // After render of band N: wait prior band's copy (if any), then submit band N.
            if (outstanding_export_ticket) {
                auto waited = vksplat_viewport_renderer_->waitReadbackTicket(*outstanding_export_ticket);
                if (!waited) {
                    LOG_TRACE("Gaussian preview tiled prior-band readback failed at tile y={}: {}",
                              tile_y,
                              waited.error());
                    return {};
                }
                outstanding_export_ticket.reset();
            }
            auto ticket = vksplat_viewport_renderer_->submitReadOutputImageIntoCpuHwcTicket(
                *last_vulkan_context_,
                VksplatViewportRenderer::OutputSlot::Preview,
                output,
                0,
                tile_y,
                tile_y - render_y,
                tile_height);
            if (!ticket) {
                LOG_TRACE("Gaussian preview tiled readback submit failed at tile y={} height={}: {}",
                          tile_y,
                          tile_height,
                          ticket.error());
                return {};
            }
            outstanding_export_ticket = *ticket;
            tile_y += tile_height;
        }
        if (outstanding_export_ticket) {
            auto waited = vksplat_viewport_renderer_->waitReadbackTicket(*outstanding_export_ticket);
            if (!waited) {
                LOG_TRACE("Gaussian preview tiled final-band readback failed: {}", waited.error());
                return {};
            }
        }

        return std::make_shared<lfs::core::Tensor>(std::move(output));
    }

    lfs::rendering::DepthSample RenderingManager::sampleDepthAt(const glm::ivec2 pixel,
                                                                const glm::ivec2 source_size,
                                                                const std::optional<SplitViewPanelId> panel,
                                                                const bool nonblocking) const {
        return sampleDepthAtPixel(pixel, source_size, panel, nonblocking, false);
    }

    lfs::rendering::DepthSample RenderingManager::sampleSurfaceDepthAt(const glm::ivec2 pixel,
                                                                       const glm::ivec2 source_size,
                                                                       const std::optional<SplitViewPanelId> panel) {
        const auto depth = sampleDepthAtPixel(
            pixel, source_size, panel, true, exactSurfacePicking());
        // Point-cloud readback already schedules its own GUI-only retry.
        if (depth.pending() && !viewport_artifact_service_.hasDepthSampler()) {
            markDirty(DirtyFlag::VIEWPORT, FrameReason::Overlay);
            // Resolve a pending click after the requested image has been published,
            // even if there is no further mouse or camera input.
            lfs::python::request_redraw_after(1.0 / 60.0);
        }
        return depth;
    }

    lfs::rendering::DepthSample RenderingManager::sampleDepthAtPixel(const glm::ivec2 pixel,
                                                                     const glm::ivec2 source_size,
                                                                     const std::optional<SplitViewPanelId> panel,
                                                                     const bool nonblocking,
                                                                     const bool require_exact_depth) const {
        using lfs::rendering::DepthSample;
        if (source_size.x <= 0 || source_size.y <= 0 ||
            pixel.x < 0 || pixel.y < 0 ||
            pixel.x >= source_size.x || pixel.y >= source_size.y) {
            return DepthSample::unavailable();
        }

        const bool split = split_view_service_.isActive(settings_);
        if (split && !panel)
            return DepthSample::unavailable();
        if (splitViewUsesGTComparison(settings_.split_view_mode) &&
            panel != SplitViewPanelId::Right) {
            return DepthSample::unavailable();
        }

        const DepthSample cached_depth =
            viewport_artifact_service_.sampleLinearDepth(pixel, source_size, panel, nonblocking);
        // Captured Gaussian tensors do not carry the published exact-depth coverage.
        // Dedicated samplers and exact CUDA point-cloud depth panels own their panel's depth.
        const bool panel_owns_cached_depth =
            viewport_artifact_service_.hasDepthSampler() ||
            viewport_artifact_service_.panelHasExactCachedDepth(panel);
        const bool full_frame_depth = !require_exact_depth || panel_owns_cached_depth ||
                                      splitViewUsesGTComparison(settings_.split_view_mode) ||
                                      splitViewUsesNodeComparison(settings_.split_view_mode);
        if (panel_owns_cached_depth ||
            (full_frame_depth && cached_depth.status != lfs::rendering::DepthStatus::Unavailable)) {
            return cached_depth;
        }

        if (!vksplat_viewport_renderer_ || !last_vulkan_context_) {
            return DepthSample::unavailable();
        }

        VksplatViewportRenderer::OutputSlot output_slot = VksplatViewportRenderer::OutputSlot::Main;
        if (split && panel) {
            output_slot = *panel == SplitViewPanelId::Right
                              ? VksplatViewportRenderer::OutputSlot::SplitRight
                              : VksplatViewportRenderer::OutputSlot::SplitLeft;
        }
        const auto depth = vksplat_viewport_renderer_->sampleDepth(
            *last_vulkan_context_,
            VksplatViewportRenderer::DepthSampleRequest(
                pixel, source_size, output_slot, require_exact_depth));
        if (!depth) {
            LOG_TRACE("VkSplat depth sample failed: {}", depth.error());
            return DepthSample::unavailable();
        }
        return *depth;
    }

    lfs::rendering::DepthSample RenderingManager::renderExpectedDepthSampleAt(const ExpectedDepthSampleRequest& request) {
        using lfs::rendering::DepthSample;
        if (!request.scene_manager ||
            request.frame_view.size.x <= 0 ||
            request.frame_view.size.y <= 0 ||
            request.source_size.x <= 0 ||
            request.source_size.y <= 0 ||
            request.pixel.x < 0 ||
            request.pixel.y < 0 ||
            request.pixel.x >= request.source_size.x ||
            request.pixel.y >= request.source_size.y) {
            return DepthSample::unavailable();
        }

        const bool nonblocking = isTrainerConcurrentlyMutating(request.scene_manager);
        auto render_lock = acquireLiveModelRenderLock(request.scene_manager, nonblocking);
        if (!render_lock.acquired()) {
            return DepthSample::unavailable();
        }
        const auto settings = getSettings();
        SceneRenderState scene_state;
        const lfs::core::SplatData* model = nullptr;
        if (splitViewUsesNodeComparison(settings.split_view_mode)) {
            scene_state = request.scene_manager->buildRenderState({.metadata_only = true});
            attachCustomEffect(scene_state, *request.scene_manager, scene_time_);
            const auto& scene = request.scene_manager->getScene();
            const auto sample = resolveNodeComparisonDepthSample(
                scene,
                settings.split_view_offset,
                request.panel.value_or(SplitViewPanelId::Left),
                settings.split_view_left_node_id,
                settings.split_view_right_node_id);
            if (sample.uses_owned_node_model && sample.node && hasRenderableGaussians(sample.model)) {
                scopeSceneRenderStateToVisibleSplatNode(
                    scene_state,
                    scene,
                    *sample.node,
                    sample.visible_index,
                    scene_coords::nodeVisualizerWorldTransform(scene, sample.node->id));
                model = sample.model;
            } else if (hasRenderableGaussians(sample.model)) {
                scene_state.combined_model = sample.model;
                scene_state.transform_indices = scene.peekTransformIndices();
                scene_state.node_visibility_mask.assign(scene_state.model_transforms.size(), false);
                if (sample.visible_index >= 0 &&
                    static_cast<size_t>(sample.visible_index) < scene_state.node_visibility_mask.size()) {
                    scene_state.node_visibility_mask[static_cast<size_t>(sample.visible_index)] = true;
                }
                model = sample.model;
            }
        } else {
            scene_state = request.scene_manager->buildRenderState();
            applyTemporalPoseToSceneState(request.scene_manager, scene_state);
            if (settings.isolate_selected_gaussians) {
                (void)applySelectionIsolation(*request.scene_manager, scene_state, true, settings.split_view_mode);
            }
            attachCustomEffect(scene_state, *request.scene_manager, scene_time_);
            model = scene_state.combined_model;
        }
        if (!hasRenderableGaussians(model)) {
            return DepthSample::unavailable();
        }

        auto rendered = renderDepthCaptureToPreviewSlotWithState(
            request.scene_manager,
            *model,
            std::move(scene_state),
            request.frame_view.rotation,
            request.frame_view.translation,
            request.frame_view.focal_length_mm,
            request.frame_view.size.x,
            request.frame_view.size.y,
            render_lock.owns_lock(),
            true,
            request.frame_view.intrinsics_override,
            std::nullopt,
            request.frame_view.orthographic,
            request.frame_view.ortho_scale,
            request.equirectangular);
        if (!rendered) {
            LOG_TRACE("Expected-depth pixel render failed: {}", rendered.error());
            return DepthSample::unavailable();
        }

        auto depth = vksplat_viewport_renderer_->sampleDepth(
            *last_vulkan_context_,
            VksplatViewportRenderer::DepthSampleRequest(
                request.pixel,
                request.source_size,
                VksplatViewportRenderer::OutputSlot::Preview,
                true));
        if (!depth) {
            LOG_TRACE("Expected-depth pixel readback failed: {}", depth.error());
            return DepthSample::unavailable();
        }
        return *depth;
    }

} // namespace lfs::vis
