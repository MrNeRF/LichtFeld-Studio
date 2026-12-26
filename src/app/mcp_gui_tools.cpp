/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define GLM_ENABLE_EXPERIMENTAL

#include "app/mcp_gui_tools.hpp"
#include "app/mcp_app_utils.hpp"
#include "app/mcp_editor_tools.hpp"
#include "app/mcp_event_handlers.hpp"
#include "app/mcp_media_tools.hpp"
#include "app/mcp_node_tools.hpp"
#include "app/mcp_operator_tools.hpp"
#include "app/mcp_runtime_tools.hpp"
#include "app/mcp_screen_tools.hpp"
#include "app/mcp_sequencer_tools.hpp"
#include "app/mcp_shader_event_handlers.hpp"
#include "app/mcp_shader_tools.hpp"
#include "app/mcp_ui_registry_tools.hpp"
#include "app/view_info_json.hpp"
#include "core/error_envelope.hpp"
#include "core/tensor_sh.hpp"

#include "core/error.hpp"
#include "core/event_bridge/command_center_bridge.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/event_bridge/scoped_handler.hpp"
#include "core/events.hpp"
#include "core/json_utils.hpp"
#include "core/logger.hpp"
#include "core/optimization_properties.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/property_display_name.hpp"
#include "core/property_registry.hpp"
#include "core/provenance.hpp"
#include "core/scene.hpp"
#include "core/scene_export_path.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "core/training_manager.hpp"
#include "io/exporter.hpp"
#include "io/formats/colmap.hpp"
#include "mcp/llm_client.hpp"
#include "mcp/mcp_tools.hpp"
#include "mcp/render_capture_utils.hpp"
#include "mcp/shared_scene_tools.hpp"
#include "python/python_runtime.hpp"
#include "python/runner.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/render_constants.hpp"
#include "screen/screen.hpp"
#include "screen/view3d_space.hpp"
#include "sequencer/keyframe.hpp"
#include "training/components/temporal_capture.hpp"
#include "training/noise_infill.hpp"
#include "visualizer/apriltag_calibration.hpp"
#include "visualizer/core/editor_context.hpp"
#include "visualizer/core/services.hpp"
#include "visualizer/gui/editor/python_editor.hpp"
#include "visualizer/gui/panels/python_console_panel.hpp"
#include "visualizer/gui/string_keys.hpp"
#include "visualizer/gui_capabilities.hpp"
#include "visualizer/ipc/view_context.hpp"
#include "visualizer/operation/undo_entry.hpp"
#include "visualizer/operation/undo_history.hpp"
#include "visualizer/operator/operator_properties.hpp"
#include "visualizer/operator/operator_registry.hpp"
#include "visualizer/rendering/rendering_manager.hpp"
#include "visualizer/rendering/scene_upscaler_registry.hpp"
#include "visualizer/scene/scene_manager.hpp"
#include "visualizer/scene_coordinate_utils.hpp"
#include "visualizer/tools/selection_tool.hpp"
#include "visualizer/visualizer.hpp"
#include "visualizer/visualizer_impl.hpp"
#include "visualizer/window/graphics_context.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cmath>
#include <deque>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/euler_angles.hpp>

namespace lfs::app {

    using json = nlohmann::json;
    using mcp::McpResource;
    using mcp::McpResourceContent;
    using mcp::McpTool;
    using mcp::ResourceRegistry;
    using mcp::ToolRegistry;

    namespace {

        using TransformComponents = vis::cap::TransformComponents;

        constexpr size_t MAX_MCP_EVENT_SUBSCRIPTIONS = 64;
        constexpr size_t MAX_MCP_EVENT_TYPES_PER_SUBSCRIPTION = 32;
        constexpr size_t MAX_MCP_EVENT_QUEUE = 1024;
        constexpr size_t MAX_MCP_EVENT_POLL = 256;
        constexpr size_t MAX_MCP_EVENT_BYTES = 64 * 1024;
        constexpr size_t MAX_MCP_EVENT_QUEUE_BYTES = 4 * 1024 * 1024;
        constexpr size_t MAX_MCP_EVENT_TOTAL_QUEUE_BYTES = 16 * 1024 * 1024;
        constexpr auto MCP_EVENT_SUBSCRIPTION_TTL = std::chrono::minutes(15);

        constexpr size_t MAX_MCP_GAUSSIAN_ROWS = 1024;
        constexpr size_t MAX_MCP_GAUSSIAN_FIELDS = 6;
        constexpr size_t MAX_MCP_GAUSSIAN_VALUES = 64 * 1024;

        const core::SceneNode* find_first_visible_splat_node(const core::Scene& scene) {
            for (const auto* node : scene.getNodes()) {
                if (node->type == core::NodeType::SPLAT && node->model &&
                    scene.isNodeEffectivelyVisible(node->id))
                    return node;
            }
            return nullptr;
        }

        std::expected<int64_t, std::string> count_visible_model_gaussians(const core::Scene& scene) {
            int64_t total = 0;
            bool has_model = false;
            for (const auto* node : scene.getVisibleNodes()) {
                if (!node)
                    continue;
                has_model = true;
                total += static_cast<int64_t>(node->gaussian_count.load(std::memory_order_acquire));
            }

            if (!has_model)
                return std::unexpected("No model loaded");

            return total;
        }

        json project_info_json(
            const vis::ProjectInfo& info) {
            json payloads = json::array();
            for (const auto& payload : info.payloads) {
                payloads.push_back({
                    {"chapter", payload.chapter},
                    {"node_uuid", payload.node_uuid},
                    {"hydration_state",
                     payload.hydration_state},
                });
            }
            json recent = json::array();
            for (const auto& entry :
                 info.recent_projects) {
                recent.push_back({
                    {"project_uuid",
                     entry.project_uuid},
                    {"last_known_path",
                     core::path_to_utf8(
                         entry.last_known_path)},
                });
            }
            return json{
                {"success", true},
                {"path",
                 info.path
                     ? json(core::path_to_utf8(
                           *info.path))
                     : json(nullptr)},
                {"project_uuid", info.project_uuid},
                {"license_identifier", info.license_identifier},
                {"generation", info.generation},
                {"dirty", info.dirty},
                {"session_dirty",
                 info.session_dirty},
                {"dirty_chapters",
                 info.dirty_chapters},
                {"hydration_state",
                 info.hydration_state},
                {"payloads", std::move(payloads)},
                {"contains_embedded_secrets",
                 info.contains_embedded_secrets},
                {"reopen_last_project",
                 info.reopen_last_project},
                {"auto_save_on_close",
                 info.auto_save_on_close},
                {"dataset_external_available",
                 info.dataset_external_available},
                {"dataset_embedding_supported", info.dataset_embedding_supported},
                {"embedded_dataset_complete",
                 info.embedded_dataset_complete},
                {"embedded_dataset_entries",
                 info.embedded_dataset_entries},
                {"autosave_interval_seconds",
                 info.autosave_interval_seconds},
                {"autosave_dirty_epoch_threshold",
                 info
                     .autosave_dirty_epoch_threshold},
                {"project_write_running",
                 info.project_write_running},
                {"project_write_stage",
                 info.project_write_stage},
                {"project_write_progress",
                 info.project_write_progress},
                {"project_write_error",
                 info.project_write_error.empty()
                     ? json(nullptr)
                     : json(
                           info
                               .project_write_error)},
                {"project_write_error_code",
                 info.project_write_error_code
                     ? json(lfs::to_string(
                           *info.project_write_error_code))
                     : json(nullptr)},
                {"autosave_sequence",
                 info.autosave_sequence},
                {"recovery_session",
                 info.recovery_session},
                {"compaction_suggested",
                 info.compaction_suggested},
                {"physical_bytes",
                 info.physical_bytes},
                {"estimated_live_bytes",
                 info.estimated_live_bytes},
                {"dead_bytes",
                 info.dead_bytes},
                {"dead_ratio",
                 info.dead_ratio},
                {"hydration_error",
                 info.hydration_error.empty()
                     ? json(nullptr)
                     : json(info.hydration_error)},
                {"recent_projects",
                 std::move(recent)},
            };
        }

        json project_error_json(
            const lfs::Error& error) {
            return json{
                {"error",
                 {
                     {"code",
                      lfs::to_string(error.code())},
                     {"user_message",
                      std::string(
                          error.user_message())},
                     {"detail",
                      std::string(error.detail())},
                 }},
            };
        }

        json project_error_json(
            const lfs::ErrorCode code,
            std::string user_message,
            std::string detail) {
            return project_error_json(
                lfs::make_error(
                    lfs::ErrorInit{
                        .code = code,
                        .domain =
                            lfs::ErrorDomain::MCP,
                        .severity =
                            lfs::Severity::Error,
                        .retryability =
                            lfs::Retryability::
                                NotRetryable,
                        .operation_id = {},
                        .user_message =
                            std::move(user_message),
                        .detail =
                            std::move(detail),
                        .detection =
                            LFS_SOURCE_SITE_CURRENT(),
                        .fields = {},
                        .native = std::nullopt,
                    }));
        }

        // Render a dataset camera UID with its pose and intrinsics. Viewer thread only.
        std::expected<std::string, std::string> render_dataset_camera_to_base64(vis::Visualizer* viewer,
                                                                                const int camera_index, const int width, const int height, const bool use_uid = true) {
            auto* const scene_manager = viewer->getSceneManager();
            auto* const rendering_manager = viewer->getRenderingManager();
            if (!scene_manager || !rendering_manager)
                return std::unexpected("Dataset camera rendering requires the GUI scene and renderer");

            int camera_uid = camera_index;
            if (!use_uid) {
                // Selection and camera resources retain their camera-list index contract.
                const auto cameras = scene_manager->getScene().getAllCameras();
                if (camera_index < 0 || static_cast<size_t>(camera_index) >= cameras.size() || !cameras[camera_index])
                    return std::unexpected(std::format("Camera index {} is out of range; the scene has {} dataset cameras",
                                                       camera_index, cameras.size()));
                camera_uid = cameras[camera_index]->uid();
            }
            const auto camera_ptr = scene_manager->getScene().getCameraByUid(camera_uid);
            if (!camera_ptr)
                return std::unexpected("Camera UID not found: " + std::to_string(camera_uid));
            const auto& camera = *camera_ptr;
            if (camera.camera_model_type() == core::CameraModelType::EQUIRECTANGULAR)
                return std::unexpected(std::format(
                    "Dataset camera {} is equirectangular; only pinhole-projected cameras can be rendered",
                    camera_index));

            const auto image = rendering_manager->renderDatasetCameraImage(scene_manager, camera);
            if (!image || !image->is_valid())
                return std::unexpected(std::format(
                    "Rendering dataset camera {} failed: the scene has no renderable Gaussian model, "
                    "or the renderer rejected the frame (see the log)",
                    camera_index));
            auto encoded = mcp::encode_render_tensor_to_base64(*image, width, height);
            if (!encoded)
                return std::unexpected(std::string(encoded.error().user_message()));
            return std::move(*encoded);
        }

        template <typename F>
        auto post_render_and_wait(vis::VisualizerImpl* viewer_impl, F&& fn) {
            using R = std::invoke_result_t<F>;

            if (viewer_impl->isOnViewerThread()) {
                if (!viewer_impl->acceptsPostedWork())
                    return make_post_failure<R>("Viewer is shutting down");
                if (!viewer_impl->isProcessingRenderWork())
                    return make_post_failure<R>(
                        "Composited capture must be requested from a non-viewer thread unless already running in render work");
                return std::invoke(std::forward<F>(fn));
            }

            return detail::post_and_wait_impl(
                [viewer_impl](vis::Visualizer::WorkItem work) {
                    return viewer_impl->postRenderWork(std::move(work));
                },
                std::forward<F>(fn));
        }

        template <typename F>
        auto capture_after_gui_render(vis::Visualizer* viewer, F&& fn,
                                      const bool scene_before_overlays = false) {
            using R = std::invoke_result_t<F>;

            auto* const viewer_impl = dynamic_cast<vis::VisualizerImpl*>(viewer);
            if (!viewer_impl)
                return make_post_failure<R>("Composited capture requires a GUI visualizer");

            if (scene_before_overlays) {
                if (viewer_impl->isOnViewerThread()) {
                    // A synchronous caller cannot wait for a later frame on the
                    // render thread. Still defer its capture so this frame's
                    // already-passed gate cannot be armed or consumed inline.
                    auto task = std::make_shared<std::decay_t<F>>(std::forward<F>(fn));
                    const bool posted = viewer_impl->postSceneCaptureWork({
                        .run = [task] {
                            try {
                                (void)std::invoke(*task);
                            } catch (...) {
                                LOG_WARN("Deferred viewport capture failed after the MCP caller returned");
                            } },
                        .cancel = [] {},
                    });
                    return make_post_failure<R>(posted ? "No rendered viewport image is available yet"
                                                       : "Viewer is shutting down");
                }
                return detail::post_and_wait_impl(
                    [viewer_impl](vis::Visualizer::WorkItem work) {
                        return viewer_impl->postSceneCaptureWork(std::move(work));
                    },
                    std::forward<F>(fn));
            }
            return post_render_and_wait(viewer_impl, std::forward<F>(fn));
        }

        // Draws `render` through `post` with the shaders the viewport binds: an
        // export freezes them, a live render draws what the viewport would; see
        // RenderingManager::drawWithShaders. `frame` is what `render` draws.
        template <typename Post, typename Render>
        auto draw_with_viewport_shaders(vis::Visualizer* viewer, Post post, Render render,
                                        const std::function<vis::RenderingManager::ExportFrame()>& frame,
                                        const bool exporting = false) {
            auto* const rendering_manager = viewer->getRenderingManager();
            if (!rendering_manager)
                return post(render);
            return rendering_manager->drawWithShaders(exporting, post, render, frame);
        }

        // The preview render_dataset_camera_to_base64 draws: the camera's image size.
        vis::RenderingManager::ExportFrame dataset_camera_frame(vis::Visualizer* viewer, const int camera_index,
                                                                const bool use_uid = true) {
            auto* const scene_manager = viewer->getSceneManager();
            if (!scene_manager)
                return {};
            std::shared_ptr<core::Camera> camera;
            if (use_uid) {
                camera = scene_manager->getScene().getCameraByUid(camera_index);
            } else {
                const auto cameras = scene_manager->getScene().getAllCameras();
                if (camera_index >= 0 && static_cast<size_t>(camera_index) < cameras.size())
                    camera = cameras[camera_index];
            }
            if (!camera)
                return {};
            return {.width = camera->image_width(), .height = camera->image_height()};
        }

        // `use_uid` as for render_dataset_camera_to_base64.
        std::expected<std::string, std::string> render_dataset_camera_with_shaders(vis::Visualizer* viewer,
                                                                                   const int camera_index,
                                                                                   const bool use_uid = true) {
            return draw_with_viewport_shaders(
                viewer, [viewer](auto draw) { return post_and_wait(viewer, std::move(draw)); },
                [viewer, camera_index, use_uid] { return render_dataset_camera_to_base64(viewer, camera_index, 0, 0, use_uid); },
                [viewer, camera_index, use_uid] { return dataset_camera_frame(viewer, camera_index, use_uid); });
        }

        lfs::Result<std::string> capture_viewport_from_window(
            vis::VisualizerImpl* viewer_impl,
            const vis::RenderingManager& rendering_manager,
            const int width,
            const int height,
            const bool scene_before_overlays = false) {
            const auto rect = rendering_manager.framebufferViewportRect();
            if (!rect.valid())
                return mcp::capture_error(lfs::ErrorCode::Unavailable, "No rendered viewport image is available yet");

            auto* const window_manager = viewer_impl->getWindowManager();
            auto* const graphics_context = window_manager ? window_manager->getGraphicsContext() : nullptr;
            if (!graphics_context)
                return mcp::capture_error(lfs::ErrorCode::FailedPrecondition, "Viewport capture requires a graphics window");

            vis::WindowCapture capture;
            if (scene_before_overlays) {
                auto scene_capture = graphics_context->captureSceneRgba();
                if (!scene_capture)
                    return scene_capture.error();
                capture = std::move(*scene_capture);
            } else {
                auto final_capture = graphics_context->captureFinalFrameRgba();
                if (!final_capture)
                    return final_capture.error();
                capture = std::move(*final_capture);
            }

            const int left = std::clamp(rect.top_left.x, 0, capture.width);
            const int top = std::clamp(rect.top_left.y, 0, capture.height);
            const int right = std::clamp(left + rect.size.x, left, capture.width);
            const int bottom = std::clamp(top + rect.size.y, top, capture.height);
            const int crop_width = right - left;
            const int crop_height = bottom - top;
            if (crop_width <= 0 || crop_height <= 0)
                return mcp::capture_error(lfs::ErrorCode::Unavailable,
                                          std::format("Viewport region at ({}, {}) size {}x{} lies outside the {}x{} window",
                                                      rect.top_left.x, rect.top_left.y, rect.size.x, rect.size.y,
                                                      capture.width, capture.height));

            constexpr int kChannels = 4;
            std::vector<std::uint8_t> cropped(
                static_cast<std::size_t>(crop_width) * crop_height * kChannels);
            for (int row = 0; row < crop_height; ++row) {
                const auto src = (static_cast<std::size_t>(top + row) * capture.width + left) * kChannels;
                const auto dst = static_cast<std::size_t>(row) * crop_width * kChannels;
                std::copy_n(capture.rgba.begin() + static_cast<std::ptrdiff_t>(src),
                            static_cast<std::size_t>(crop_width) * kChannels,
                            cropped.begin() + static_cast<std::ptrdiff_t>(dst));
            }

            return mcp::encode_pixels_to_base64(cropped.data(),
                                                crop_width,
                                                crop_height,
                                                kChannels,
                                                width,
                                                height);
        }

        lfs::Result<std::string> capture_live_viewport_to_base64(
            vis::Visualizer* viewer,
            int width = 0,
            int height = 0,
            bool presented = false) {
            auto* const viewer_impl = dynamic_cast<vis::VisualizerImpl*>(viewer);
            if (!viewer_impl)
                return mcp::capture_error(lfs::ErrorCode::FailedPrecondition, "Live viewport capture requires a GUI visualizer");

            auto* const rendering_manager = viewer_impl->getRenderingManager();
            if (!rendering_manager)
                return mcp::capture_error(lfs::ErrorCode::Unavailable, "Viewport capture is not initialized");

            // Meshes and camera effects are composited after the offscreen splat image. Read the
            // scene before viewport overlays whenever one of those passes contributes.
            const auto* const scene_manager = viewer_impl->getSceneManager();
            const auto* const gui = viewer_impl->getGuiManager();
            const bool export_locked = gui && gui->isViewportExportLocked();
            const auto settings = rendering_manager->getSettings();
            const bool composed_scene = (scene_manager && !scene_manager->getScene().getVisibleMeshes().empty()) ||
                                        (!export_locked &&
                                         vis::RenderingManager::viewportCameraEffectsActive(settings, scene_manager) &&
                                         (vis::hasChromaticAberration(settings) ||
                                          rendering_manager->hasViewportDepthOfFieldSource()));
            if (!presented && !composed_scene) {
                if (auto image = rendering_manager->captureViewportImage(); image && image->is_valid())
                    return mcp::encode_render_tensor_to_base64(*image, width, height);
            }

            // GPU-only scenes also have no offscreen image to read back.
            return capture_viewport_from_window(viewer_impl, *rendering_manager, width, height, composed_scene);
        }

        lfs::Result<std::string> capture_full_window_to_base64(
            vis::Visualizer* viewer,
            int width = 0,
            int height = 0) {
            auto* const viewer_impl = dynamic_cast<vis::VisualizerImpl*>(viewer);
            if (!viewer_impl)
                return mcp::capture_error(lfs::ErrorCode::FailedPrecondition, "Full-window capture requires a GUI visualizer");

            auto* const window_manager = viewer_impl->getWindowManager();
            auto* const graphics_context = window_manager ? window_manager->getGraphicsContext() : nullptr;
            if (!graphics_context)
                return mcp::capture_error(lfs::ErrorCode::FailedPrecondition, "Full-window capture requires a graphics window");

            auto capture = graphics_context->captureFinalFrameRgba();
            if (!capture)
                return capture.error();

            return mcp::encode_pixels_to_base64(capture->rgba.data(),
                                                capture->width,
                                                capture->height,
                                                4,
                                                width,
                                                height);
        }

        json selection_state_json(core::Scene& scene, const int max_indices = 100000) {
            auto mask = scene.getSelectionMask();
            const int64_t count = static_cast<int64_t>(scene.selectedCount());
            if (!mask || max_indices == 0)
                return json{{"selected_count", count}, {"indices", json::array()}, {"truncated", count > 0}};

            auto mask_vec = mask->to_vector_uint8();

            std::vector<int64_t> indices;
            for (size_t i = 0; i < mask_vec.size(); ++i) {
                if (mask_vec[i] == 0)
                    continue;
                if (static_cast<int>(indices.size()) < max_indices)
                    indices.push_back(static_cast<int64_t>(i));
            }

            return json{
                {"selected_count", count},
                {"indices", indices},
                {"truncated", count > static_cast<int64_t>(indices.size())}};
        }

        json vec3_to_json(const glm::vec3& value) {
            return json::array({value.x, value.y, value.z});
        }

        json mat4_to_json(const glm::mat4& value) {
            return json::array({
                json::array({value[0][0], value[1][0], value[2][0], value[3][0]}),
                json::array({value[0][1], value[1][1], value[2][1], value[3][1]}),
                json::array({value[0][2], value[1][2], value[2][2], value[3][2]}),
                json::array({value[0][3], value[1][3], value[2][3], value[3][3]}),
            });
        }

        const char* node_type_to_string(const core::NodeType type) {
            switch (type) {
            case core::NodeType::SPLAT:
                return "splat";
            case core::NodeType::POINTCLOUD:
                return "pointcloud";
            case core::NodeType::GROUP:
                return "group";
            case core::NodeType::PLY_SEQUENCE:
                return "ply_sequence";
            case core::NodeType::CROPBOX:
                return "crop_box";
            case core::NodeType::ELLIPSOID:
                return "ellipsoid";
            case core::NodeType::CROP_POLYGON:
                return "crop_polygon";
            case core::NodeType::DATASET:
                return "dataset";
            case core::NodeType::CAMERA_GROUP:
                return "camera_group";
            case core::NodeType::CAMERA:
                return "camera";
            case core::NodeType::IMAGE_GROUP:
                return "image_group";
            case core::NodeType::IMAGE:
                return "image";
            case core::NodeType::MESH:
                return "mesh";
            case core::NodeType::COLLISION:
                return "collision";
            case core::NodeType::KEYFRAME_GROUP:
                return "keyframe_group";
            case core::NodeType::KEYFRAME:
                return "keyframe";
            }
            return "unknown";
        }

        TransformComponents decompose_transform(const glm::mat4& matrix) {
            return vis::cap::decomposeTransform(matrix);
        }

        int64_t selected_gaussian_count(vis::SceneManager& scene_manager) {
            scene_manager.completePendingSelectionCounts();
            return static_cast<int64_t>(scene_manager.getScene().selectedCount());
        }

        json node_summary_json(const core::Scene& scene, const core::SceneNode& node,
                               SceneNodeCounts* counts = nullptr) {
            SceneNodeCounts local_counts(scene);
            json result{
                {"name", node.name},
                {"uuid", node.uuid.to_string()},
                {"type", node_type_to_string(node.type)},
                {"visible", static_cast<bool>(node.visible)},
                {"locked", static_cast<bool>(node.locked)},
                {"gaussian_count", (counts ? *counts : local_counts).get(node)},
            };

            if (node.parent_id != core::NULL_NODE) {
                if (const auto* const parent = scene.getNodeById(node.parent_id)) {
                    result["parent"] = parent->name;
                    const auto role = node.cropRole();
                    if (role && (vis::isPreTrainingPointCloud(scene, *parent) || vis::isTrainingRoi(scene, node)))
                        result["crop_role"] = *role == core::CropRole::Secondary ? "crop" : "roi";
                }
            }

            if (node.type == core::NodeType::SPLAT || node.type == core::NodeType::POINTCLOUD) {
                result["has_crop_box"] = scene.getCropBoxForSplat(node.id) != core::NULL_NODE;
                result["has_ellipsoid"] = scene.getEllipsoidForSplat(node.id) != core::NULL_NODE;
            }

            return result;
        }

        enum class NodeReferenceErrorCode : uint8_t {
            INVALID_UUID,
            UUID_NOT_FOUND,
            NAME_NOT_FOUND,
            MISSING_REFERENCE,
        };

        struct NodeReferenceError {
            NodeReferenceErrorCode code = NodeReferenceErrorCode::MISSING_REFERENCE;
            std::string message;
        };

        std::expected<const core::SceneNode*, NodeReferenceError> resolve_node_reference(
            const core::Scene& scene,
            const json& args,
            const std::string_view name_key = "name",
            const std::string_view uuid_key = "uuid") {
            const std::string uuid_key_string(uuid_key);
            if (args.contains(uuid_key_string) && !args[uuid_key_string].is_null()) {
                if (!args[uuid_key_string].is_string())
                    return std::unexpected(NodeReferenceError{
                        .code = NodeReferenceErrorCode::INVALID_UUID,
                        .message = "Field '" + uuid_key_string + "' must be a UUID string",
                    });
                const std::string uuid_text = args[uuid_key_string].get<std::string>();
                const auto uuid = core::Uuid::from_string(uuid_text);
                if (!uuid)
                    return std::unexpected(NodeReferenceError{
                        .code = NodeReferenceErrorCode::INVALID_UUID,
                        .message = "Invalid node UUID: " + uuid_text,
                    });
                const auto* node = scene.getNodeByUuid(*uuid);
                if (!node)
                    return std::unexpected(NodeReferenceError{
                        .code = NodeReferenceErrorCode::UUID_NOT_FOUND,
                        .message = "Node UUID does not resolve: " + uuid_text,
                    });
                return node;
            }

            const std::string name_key_string(name_key);
            if (!args.contains(name_key_string) || !args[name_key_string].is_string())
                return std::unexpected(NodeReferenceError{
                    .code = NodeReferenceErrorCode::MISSING_REFERENCE,
                    .message = "Either '" + uuid_key_string + "' or '" + name_key_string + "' is required",
                });
            const std::string name = args[name_key_string].get<std::string>();
            const auto* node = scene.getNode(name);
            if (!node)
                return std::unexpected(NodeReferenceError{
                    .code = NodeReferenceErrorCode::NAME_NOT_FOUND,
                    .message = "Node not found: " + name,
                });
            return node;
        }

        json transform_info_json(const core::Scene& scene, const core::SceneNode& node) {
            const glm::mat4 local = scene.getNodeTransform(node.id);
            const glm::mat4 world = vis::scene_coords::nodeVisualizerWorldTransform(scene, node.id);
            const auto local_components = decompose_transform(local);
            const auto world_components = decompose_transform(world);

            return json{
                {"name", node.name},
                {"uuid", node.uuid.to_string()},
                {"type", node_type_to_string(node.type)},
                {"local", json{
                              {"translation", vec3_to_json(local_components.translation)},
                              {"rotation", vec3_to_json(local_components.rotation)},
                              {"scale", vec3_to_json(local_components.scale)},
                              {"matrix", mat4_to_json(local)},
                          }},
                {"world", json{
                              {"translation", vec3_to_json(world_components.translation)},
                              {"rotation", vec3_to_json(world_components.rotation)},
                              {"scale", vec3_to_json(world_components.scale)},
                              {"matrix", mat4_to_json(world)},
                          }},
            };
        }

        // Runs a selection command and reports how many Gaussians it changed. The service's
        // SelectionResult::affected_count is the post-command selected count, which its
        // deferred group counts can still hold at the previous selection size.
        template <typename Command>
        json selection_command_json(vis::SceneManager& scene_manager, Command&& command) {
            const auto before = scene_manager.getScene().getSelectionMask();
#if defined(_WIN32) && defined(LFS_BUILD_CUDA_PTX_ONLY)
            constexpr auto comparison = SelectionMaskComparison::Host;
#else
            constexpr auto comparison = SelectionMaskComparison::Native;
#endif
            const auto has_point_cloud_mask = [&] {
                return static_cast<bool>(scene_manager.getScene().getSelectionMask(core::SelectionDomain::PointCloud));
            };
            const auto before_count = comparison == SelectionMaskComparison::Host && before && !has_point_cloud_mask()
                                          ? std::optional{selected_gaussian_count(scene_manager)}
                                          : std::nullopt;
            const vis::SelectionResult result = std::forward<Command>(command)();
            if (!result.success)
                return json{{"error", result.error}};

            const auto selected_count = selected_gaussian_count(scene_manager);
            return json{
                {"success", true},
                {"affected_count", changed_selection_count(before, scene_manager.getScene().getSelectionMask(),
                                                           comparison, before_count,
                                                           has_point_cloud_mask() ? std::nullopt : std::optional{selected_count})},
                {"selected_count", selected_count},
            };
        }

        std::optional<std::string> optional_string_arg(const json& args, const char* key) {
            if (!args.contains(key) || args[key].is_null())
                return std::nullopt;
            return args[key].get<std::string>();
        }

        // Tool schemas reject malformed vectors before the handler; this keeps a direct
        // caller from indexing a short array and rejects values that overflow float.
        std::expected<std::optional<glm::vec3>, std::string> optional_vec3_arg(const json& args, const char* key) {
            if (!args.contains(key) || args[key].is_null())
                return std::optional<glm::vec3>{};

            const auto& value = args[key];
            if (!value.is_array() || value.size() != 3 ||
                !std::ranges::all_of(value, [](const json& v) { return v.is_number(); }))
                return std::unexpected(std::format("Field '{}' must be a 3-element number array (got {})", key,
                                                   value.dump()));

            const glm::vec3 result(value[0].get<float>(), value[1].get<float>(), value[2].get<float>());
            if (!std::isfinite(result.x) || !std::isfinite(result.y) || !std::isfinite(result.z))
                return std::unexpected(std::format("Field '{}' must contain finite float values (got {})", key,
                                                   value.dump()));
            return result;
        }

        struct ViewArguments {
            glm::vec3 eye{};
            glm::vec3 target{};
            glm::vec3 up{0.0f, 1.0f, 0.0f};
            std::optional<float> fov_degrees;
            bool fov_was_clamped = false;
        };

        struct ViewArgumentsError {
            std::string message;
            std::string parameter;
        };

        std::expected<ViewArguments, ViewArgumentsError> parse_view_arguments(const json& args) {
            auto eye = optional_vec3_arg(args, "eye");
            if (!eye)
                return std::unexpected(ViewArgumentsError{eye.error(), "eye"});
            auto target = optional_vec3_arg(args, "target");
            if (!target)
                return std::unexpected(ViewArgumentsError{target.error(), "target"});
            auto up = optional_vec3_arg(args, "up");
            if (!up)
                return std::unexpected(ViewArgumentsError{up.error(), "up"});
            if (!eye->has_value() || !target->has_value())
                return std::unexpected(ViewArgumentsError{"Fields 'eye' and 'target' must be provided", "eye"});

            ViewArguments result{
                .eye = **eye,
                .target = **target,
                .up = up->value_or(glm::vec3(0.0f, 1.0f, 0.0f)),
            };
            if (auto error = view_vectors_error(result.eye, result.target, result.up))
                return std::unexpected(ViewArgumentsError{std::move(*error), "eye"});
            if (args.contains("fov_degrees")) {
                const float requested = args["fov_degrees"].get<float>();
                if (!std::isfinite(requested) || requested <= 0.0f || requested >= 180.0f)
                    return std::unexpected(ViewArgumentsError{
                        LOC("runtime.camera_fov_out_of_range"), "fov_degrees"});
                const float min_fov = lfs::rendering::focalLengthToVFov(
                    lfs::rendering::MAX_FOCAL_LENGTH_MM);
                const float max_fov = lfs::rendering::focalLengthToVFov(
                    lfs::rendering::MIN_FOCAL_LENGTH_MM);
                result.fov_was_clamped = requested < min_fov || requested > max_fov;
                result.fov_degrees = std::clamp(requested, min_fov, max_fov);
            }
            return result;
        }

        void apply_view_arguments(const ViewArguments& view) {
            vis::apply_set_view(vis::SetViewParams{
                .eye = {view.eye.x, view.eye.y, view.eye.z},
                .target = {view.target.x, view.target.y, view.target.z},
                .up = {view.up.x, view.up.y, view.up.z},
            });
            if (view.fov_degrees)
                vis::apply_set_fov(*view.fov_degrees);
        }

        std::expected<std::vector<std::string>, std::string> resolve_transform_targets(
            const vis::SceneManager& scene_manager,
            const std::optional<std::string>& requested_node) {
            return vis::cap::resolveTransformTargets(scene_manager, requested_node);
        }

        std::expected<std::vector<std::string>, std::string> resolve_editable_transform_targets(
            const vis::SceneManager& scene_manager,
            const std::optional<std::string>& requested_node) {
            auto resolved = vis::cap::resolveEditableTransformSelection(
                scene_manager, requested_node, vis::cap::TransformTargetPolicy::AllowEditableSubset);
            if (!resolved)
                return std::unexpected(resolved.error());
            return resolved->node_names;
        }

        std::expected<core::NodeId, std::string> resolve_cropbox_parent_id(
            const vis::SceneManager& scene_manager,
            const std::optional<std::string>& requested_node) {
            return vis::cap::resolveCropBoxParentId(scene_manager, requested_node);
        }

        std::expected<core::NodeId, std::string> resolve_cropbox_id(
            const vis::SceneManager& scene_manager,
            const std::optional<std::string>& requested_node) {
            return vis::cap::resolveCropBoxId(scene_manager, requested_node);
        }
        std::expected<core::NodeId, std::string> resolve_legacy_render_cropbox_id(
            const vis::SceneManager& scene_manager) {
            if (auto selected = vis::cap::resolveCropBoxId(scene_manager, std::nullopt))
                return selected;

            if (const core::NodeId active_id = scene_manager.getActiveSelectionCropBoxId();
                active_id != core::NULL_NODE) {
                return active_id;
            }

            core::NodeId single_id = core::NULL_NODE;
            for (const auto* const node : scene_manager.getScene().getNodes()) {
                if (!node || node->type != core::NodeType::CROPBOX || !node->cropbox) {
                    continue;
                }
                if (single_id != core::NULL_NODE) {
                    return std::unexpected("Legacy crop box render settings are ambiguous; select a target crop box");
                }
                single_id = node->id;
            }

            if (single_id == core::NULL_NODE)
                return std::unexpected("Legacy crop box render settings require an existing crop box node");
            return single_id;
        }

        json crop_box_info_json(const vis::SceneManager& scene_manager,
                                const core::NodeId cropbox_id) {
            const auto& scene = scene_manager.getScene();
            const auto* const node = scene.getNodeById(cropbox_id);
            assert(node && node->cropbox);

            const auto components = decompose_transform(scene.getNodeTransform(node->name));
            json crop_box{
                {"node", node->name},
                {"type", node_type_to_string(node->type)},
                {"min", vec3_to_json(node->cropbox->min)},
                {"max", vec3_to_json(node->cropbox->max)},
                {"inverse", node->cropbox->inverse},
                {"enabled", node->cropbox->enabled},
                {"translation", vec3_to_json(components.translation)},
                {"rotation", vec3_to_json(components.rotation)},
                {"scale", vec3_to_json(components.scale)},
                {"local_matrix", mat4_to_json(scene.getNodeTransform(node->name))},
                {"world_matrix", mat4_to_json(vis::scene_coords::nodeVisualizerWorldTransform(scene, cropbox_id))},
            };

            if (node->parent_id != core::NULL_NODE) {
                if (const auto* const parent = scene.getNodeById(node->parent_id)) {
                    crop_box["parent"] = parent->name;
                }
            }

            crop_box["show"] = node->visible.get();
            crop_box["use"] = node->cropbox->enabled;

            return json{{"success", true}, {"crop_box", crop_box}};
        }

        std::expected<core::NodeId, std::string> ensure_cropbox(
            vis::SceneManager& scene_manager,
            vis::RenderingManager* rendering_manager,
            const core::NodeId parent_id) {
            return vis::cap::ensureCropBox(scene_manager, rendering_manager, parent_id);
        }

        std::expected<void, std::string> fit_cropbox_to_parent(
            vis::SceneManager& scene_manager,
            vis::RenderingManager* rendering_manager,
            const core::NodeId cropbox_id,
            const bool use_percentile) {
            return vis::cap::fitCropBoxToParent(scene_manager, rendering_manager, cropbox_id, use_percentile);
        }

        std::expected<void, std::string> reset_cropbox(
            vis::SceneManager& scene_manager,
            vis::RenderingManager* rendering_manager,
            const core::NodeId cropbox_id) {
            return vis::cap::resetCropBox(scene_manager, rendering_manager, cropbox_id);
        }

        const char* optimization_property_type(const core::prop::PropType type) {
            using core::prop::PropType;
            switch (type) {
            case PropType::Bool: return "bool";
            case PropType::Int: return "int";
            case PropType::Float: return "float";
            case PropType::String: return "string";
            case PropType::SizeT: return "size";
            case PropType::Enum: return "enum";
            default: return "unsupported";
            }
        }

        std::string_view enum_wire_value(const core::prop::EnumItem& item) {
            return item.wire_value.empty() ? item.identifier : item.wire_value;
        }

        json optimization_value_json(const core::prop::PropertyMeta& meta, const std::any& value) {
            using core::prop::PropType;
            switch (meta.type) {
            case PropType::Bool: return std::any_cast<bool>(value);
            case PropType::Int: return std::any_cast<int>(value);
            case PropType::Float: return std::any_cast<float>(value);
            case PropType::String: return std::any_cast<std::string>(value);
            case PropType::SizeT: return std::any_cast<size_t>(value);
            case PropType::Enum: {
                const int raw = std::any_cast<int>(value);
                for (const auto& item : meta.enum_items)
                    if (item.value == raw)
                        return std::string(enum_wire_value(item));
                return raw;
            }
            default: return nullptr;
            }
        }

        lfs::Error optimization_value_error(const core::prop::PropertyMeta& meta, std::string message) {
            lfs::SmallFields fields;
            fields.add("property", meta.id);
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::MCP,
                .severity = lfs::Severity::Error,
                .retryability = lfs::Retryability::NotRetryable,
                .operation_id = {},
                .user_message = message,
                .detail = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
                .fields = std::move(fields),
                .native = std::nullopt,
            });
        }

        lfs::Result<std::any> optimization_value_from_json(const core::prop::PropertyMeta& meta,
                                                           const json& value) {
            using core::prop::PropType;
            const auto in_range = [&meta](const double v) -> lfs::Result<void> {
                if ((meta.min_value && v < *meta.min_value) || (meta.max_value && v > *meta.max_value))
                    return lfs::Result<void>::failure(optimization_value_error(
                        meta, std::format("{} must be within [{}, {}]", meta.id, meta.min_value.value_or(-INFINITY),
                                          meta.max_value.value_or(INFINITY))));
                return {};
            };
            try {
                switch (meta.type) {
                case PropType::Bool:
                    return std::any(value.get<bool>());
                case PropType::Int:
                case PropType::Float:
                case PropType::SizeT: {
                    if (!value.is_number())
                        return optimization_value_error(meta, meta.id + " must be a number");
                    if (auto checked = in_range(value.get<double>()); !checked)
                        return checked.error();
                    if (meta.type == PropType::Float)
                        return std::any(value.get<float>());
                    if (!value.is_number_integer())
                        return optimization_value_error(meta, meta.id + " must be an integer");
                    if (meta.type == PropType::Int)
                        return std::any(value.get<int>());
                    return std::any(value.get<size_t>());
                }
                case PropType::String:
                    return std::any(value.get<std::string>());
                case PropType::Enum: {
                    const auto wire = value.get<std::string>();
                    for (const auto& item : meta.enum_items)
                        if (enum_wire_value(item) == wire)
                            return std::any(item.value);
                    return optimization_value_error(meta, meta.id + " must be one of the listed options");
                }
                default:
                    return optimization_value_error(meta, meta.id + " cannot be set over MCP");
                }
            } catch (const json::exception&) {
                return optimization_value_error(meta, meta.id + " has the wrong value type");
            }
        }

        json optimization_params_json(core::param::OptimizationParameters params, const bool advanced_only, const vis::TrainerManager* trainer) {
            if (trainer && trainer->isTemporalTraining()) {
                for (const auto& property : core::param::temporal_calibration_properties())
                    params.*property.field = false;
            }
            params.resolve_mrnf_capacity_defaults();
            auto ref = core::prop::PropertyObjectRef::cpp(&params);
            const auto group = core::prop::PropertyRegistry::instance().get_group_snapshot("optimization");
            json properties = json::array();
            if (group) {
                for (const auto& meta : group->properties) {
                    if ((advanced_only && !meta.is_advanced()) || !meta.getter)
                        continue;
                    json entry{{"id", meta.id},
                               {"name", meta.name},
                               {"description", meta.description},
                               {"type", optimization_property_type(meta.type)},
                               {"value", optimization_value_json(meta, meta.getter(ref))},
                               {"advanced", meta.is_advanced()},
                               {"live_update", meta.is_live_update()},
                               {"readonly", meta.is_readonly()}};
                    if (meta.min_value)
                        entry["min"] = *meta.min_value;
                    if (meta.max_value)
                        entry["max"] = *meta.max_value;
                    if (meta.type == core::prop::PropType::Enum) {
                        json options = json::array();
                        for (const auto& item : meta.enum_items)
                            options.push_back(std::string(enum_wire_value(item)));
                        entry["options"] = std::move(options);
                    }
                    if (!meta.strategies.empty())
                        entry["strategies"] = meta.strategies;
                    properties.push_back(std::move(entry));
                }
            }
            return json{{"strategy", params.strategy}, {"properties", std::move(properties)}};
        }

        // Near and far depth of the filter; the defaults of the Selection tool while no range was set.
        [[nodiscard]] vis::DepthFilterRange depth_filter_range(const vis::RenderSettingsProxy& settings) {
            const auto vec3 = [](const std::array<float, 3>& value) { return glm::vec3(value[0], value[1], value[2]); };
            return vis::tools::depthFilterRangeOfBox(vec3(settings.depth_filter_min), vec3(settings.depth_filter_max))
                .value_or(vis::DepthFilterRange{.depth_near = 0.0f, .depth_far = vis::kDefaultDepthFilterFar});
        }

        json render_settings_json(const vis::RenderSettingsProxy& settings) {
            const auto depth_range = depth_filter_range(settings);
            return json{
                {"success", true},
                {"settings", {
                                 {"focal_length_mm", settings.focal_length_mm},
                                 {"depth_of_field", settings.depth_of_field},
                                 {"focus_distance", settings.focus_distance},
                                 {"aperture_fstop", settings.aperture_fstop},
                                 {"lens_scene_units_per_meter", settings.lens_scene_units_per_meter},
                                 {"show_focus_point", settings.show_focus_point},
                                 {"scaling_modifier", settings.scaling_modifier},
                                 {"antialiasing", settings.antialiasing},
                                 {"mip_filter", settings.mip_filter},
                                 {"sh_degree", settings.sh_degree},
                                 {"render_scale", settings.render_scale},
                                 {"scene_upscaler", settings.scene_upscaler},
                                 {"scene_upscaler_preset", settings.scene_upscaler_preset},
                                 {"show_crop_box", settings.show_crop_box},
                                 {"use_crop_box", settings.use_crop_box},
                                 {"show_ellipsoid", settings.show_ellipsoid},
                                 {"use_ellipsoid", settings.use_ellipsoid},
                                 {"selection_outline", settings.selection_outline},
                                 {"selection_outline_opacity", settings.selection_outline_opacity},
                                 {"selection_outline_width", settings.selection_outline_width},
                                 {"selection_outline_threshold", settings.selection_outline_threshold},
                                 {"selection_outline_holes", settings.selection_outline_holes},
                                 {"selection_outline_color", settings.selection_outline_color},
                                 {vis::RenderSettingsProxy::ISOLATION_PROPERTY, settings.isolate_selected_gaussians},
                                 {"desaturate_unselected", settings.desaturate_unselected},
                                 {"desaturate_cropping", settings.desaturate_cropping},
                                 {"hide_outside_depth_box", settings.depth_filter_viz_mode == 2},
                                 {"depth_filter_viz_mode", settings.depth_filter_viz_mode},
                                 {"crop_filter_for_selection", settings.crop_filter_for_selection},
                                 {"apply_appearance_correction", settings.apply_appearance_correction},
                                 {"ppisp_mode", settings.ppisp_mode},
                                 {"ppisp", {
                                               {"exposure_offset", settings.ppisp.exposure_offset},
                                               {"vignette_enabled", settings.ppisp.vignette_enabled},
                                               {"vignette_strength", settings.ppisp.vignette_strength},
                                               {"wb_temperature", settings.ppisp.wb_temperature},
                                               {"wb_tint", settings.ppisp.wb_tint},
                                               {"color_red_x", settings.ppisp.color_red_x},
                                               {"color_red_y", settings.ppisp.color_red_y},
                                               {"color_green_x", settings.ppisp.color_green_x},
                                               {"color_green_y", settings.ppisp.color_green_y},
                                               {"color_blue_x", settings.ppisp.color_blue_x},
                                               {"color_blue_y", settings.ppisp.color_blue_y},
                                               {"gamma_multiplier", settings.ppisp.gamma_multiplier},
                                               {"gamma_red", settings.ppisp.gamma_red},
                                               {"gamma_green", settings.ppisp.gamma_green},
                                               {"gamma_blue", settings.ppisp.gamma_blue},
                                               {"crf_toe", settings.ppisp.crf_toe},
                                               {"crf_shoulder", settings.ppisp.crf_shoulder},
                                           }},
                                 {"background_color", json::array({settings.background_color[0], settings.background_color[1], settings.background_color[2]})},
                                 {"environment_mode", settings.environment_mode},
                                 {"environment_map_path", settings.environment_map_path},
                                 {"environment_exposure", settings.environment_exposure},
                                 {"environment_rotation_degrees", settings.environment_rotation_degrees},
                                 {"show_coord_axes", settings.show_coord_axes},
                                 {"axes_size", settings.axes_size},
                                 {"axes_visibility", json::array({settings.axes_visibility[0], settings.axes_visibility[1], settings.axes_visibility[2]})},
                                 {"show_grid", settings.show_grid},
                                 {"grid_plane", settings.grid_plane},
                                 {"grid_opacity", settings.grid_opacity},
                                 {"point_cloud_mode", settings.point_cloud_mode},
                                 {"voxel_size", settings.voxel_size},
                                 {"show_rings", settings.show_rings},
                                 {"ring_width", settings.ring_width},
                                 {"show_center_markers", settings.show_center_markers},
                                 {"show_camera_frustums", settings.show_camera_frustums},
                                 {"camera_frustum_scale", settings.camera_frustum_scale},
                                 {"hide_disabled_camera_frustums", settings.hide_disabled_camera_frustums},
                                 {"train_camera_color", json::array({settings.train_camera_color[0], settings.train_camera_color[1], settings.train_camera_color[2]})},
                                 {"eval_camera_color", json::array({settings.eval_camera_color[0], settings.eval_camera_color[1], settings.eval_camera_color[2]})},
                                 {"show_pivot", settings.show_pivot},
                                 {"split_view_mode", settings.split_view_mode},
                                 {"gt_comparison_actual_size", settings.gt_comparison_actual_size},
                                 {"split_position", settings.split_position},
                                 {"split_view_offset", settings.split_view_offset},
                                 {"raster_backend", std::string(lfs::rendering::gaussianRasterBackendId(static_cast<lfs::rendering::GaussianRasterBackend>(settings.raster_backend)))},
                                 {"transparency_mode", std::string(lfs::rendering::gaussianTransparencyModeId(static_cast<lfs::rendering::GaussianTransparencyMode>(settings.transparency_mode)))},
                                 {"stochastic_max_frames", settings.stochastic_max_frames},
                                 {"equirectangular", settings.equirectangular},
                                 {"orthographic", settings.orthographic},
                                 {"ortho_scale", settings.ortho_scale},
                                 {"depth_view", settings.depth_view},
                                 {"depth_view_min", settings.depth_view_min},
                                 {"depth_view_max", settings.depth_view_max},
                                 {"depth_visualization_mode", static_cast<int>(settings.depth_visualization_mode)},
                                 {"selection_color_preview", json::array({settings.selection_color_preview[0], settings.selection_color_preview[1], settings.selection_color_preview[2]})},
                                 {"selection_color_center_marker", json::array({settings.selection_color_center_marker[0], settings.selection_color_center_marker[1], settings.selection_color_center_marker[2]})},
                                 {"depth_clip_enabled", settings.depth_clip_enabled},
                                 {"depth_clip_far", settings.depth_clip_far},
                                 {"mesh_wireframe", settings.mesh_wireframe},
                                 {"mesh_wireframe_color", json::array({settings.mesh_wireframe_color[0], settings.mesh_wireframe_color[1], settings.mesh_wireframe_color[2]})},
                                 {"mesh_wireframe_width", settings.mesh_wireframe_width},
                                 {"mesh_light_dir", json::array({settings.mesh_light_dir[0], settings.mesh_light_dir[1], settings.mesh_light_dir[2]})},
                                 {"mesh_light_intensity", settings.mesh_light_intensity},
                                 {"mesh_ambient", settings.mesh_ambient},
                                 {"mesh_backface_culling", settings.mesh_backface_culling},
                                 {"mesh_shadow_enabled", settings.mesh_shadow_enabled},
                                 {"mesh_shadow_resolution", settings.mesh_shadow_resolution},
                                 {"depth_filter_enabled", settings.depth_filter_enabled},
                                 // The box lives in its own frame, which looks down -Z like a
                                 // camera: near and far are the range along that axis.
                                 {"depth_filter_near", depth_range.depth_near},
                                 {"depth_filter_far", depth_range.depth_far},
                                 // The screen window restricts it further, as fractions of the viewport.
                                 {"depth_filter_scale_x", settings.depth_filter_scale_x},
                                 {"depth_filter_scale_y", settings.depth_filter_scale_y},
                                 {"depth_filter_offset_x", settings.depth_filter_offset_x},
                                 {"depth_filter_offset_y", settings.depth_filter_offset_y},
                                 {"depth_filter_spans_viewport", settings.depth_filter_scale_x >= 1.0f && settings.depth_filter_scale_y >= 1.0f},
                                 {"depth_filter_min", json::array({settings.depth_filter_min[0], settings.depth_filter_min[1], settings.depth_filter_min[2]})},
                                 {"depth_filter_max", json::array({settings.depth_filter_max[0], settings.depth_filter_max[1], settings.depth_filter_max[2]})},
                                 {"depth_filter_rotation", json::array({settings.depth_filter_rotation[0], settings.depth_filter_rotation[1], settings.depth_filter_rotation[2], settings.depth_filter_rotation[3]})},
                                 {"depth_filter_translation", json::array({settings.depth_filter_translation[0], settings.depth_filter_translation[1], settings.depth_filter_translation[2]})},
                             }},
            };
        }

        json scene_reconstruction_status_json(vis::RenderingManager& rendering_manager,
                                              const vis::ViewId view = vis::kNoView) {
            const auto selection = rendering_manager.sceneUpscalerRuntimeSelection(view);
            const auto settings = vis::get_render_settings();
            return json{
                {"success", true},
                {"requested", std::string(vis::sceneUpscalerBackendId(selection.requested))},
                {"effective", std::string(vis::sceneUpscalerBackendId(selection.effective))},
                {"fallback", std::string(vis::sceneUpscalerFallbackId(selection.fallback))},
                {"fell_back", selection.fellBack()},
                {"preset", settings ? settings->scene_upscaler_preset : std::string{}},
                {"convergence_remaining", rendering_manager.temporalConvergenceRemaining()},
                {"scene_fps", rendering_manager.getAverageFPS()},
                {"presented_fps", rendering_manager.getPresentedAverageFPS()},
            };
        }

        constexpr std::array kDepthFilterRangeKeys{"depth_filter_near", "depth_filter_far", "depth_filter_min", "depth_filter_max"};
        constexpr std::array kDepthFilterWindowKeys{"depth_filter_scale_x", "depth_filter_scale_y", "depth_filter_offset_x", "depth_filter_offset_y"};

        [[nodiscard]] bool contains_any(const json& args, const auto& keys) {
            return std::ranges::any_of(keys, [&args](const char* const key) { return args.contains(key); });
        }

        [[nodiscard]] bool touches_depth_filter(const json& args) {
            return args.contains("depth_filter_enabled") || contains_any(args, kDepthFilterRangeKeys) ||
                   contains_any(args, kDepthFilterWindowKeys);
        }

        // Depth filter writes. depth_filter_near/far set the depth range along the view axis,
        // depth_filter_scale_x/y and depth_filter_offset_x/y the screen window it applies to.
        // depth_filter_min/max hold the same range as a box in the frame of the view.
        lfs::Status apply_depth_filter_patch(const json& args, vis::RenderSettingsProxy& settings) {
            const auto invalid = [](std::string message) {
                return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::InvalidArgument,
                    .domain = lfs::ErrorDomain::MCP,
                    .user_message = std::move(message),
                    .detection = LFS_SOURCE_SITE_CURRENT()}));
            };
            const auto read_number = [&args](const char* const key, float& target) {
                if (!args.contains(key))
                    return true;
                if (!args[key].is_number() || !std::isfinite(args[key].get<float>()))
                    return false;
                target = args[key].get<float>();
                return true;
            };
            for (const char* const key : {"depth_filter_rotation", "depth_filter_translation"}) {
                if (args.contains(key))
                    return invalid(std::format("Field '{}' cannot be set: the depth filter follows the camera of its view", key));
            }
            const bool has_range = args.contains("depth_filter_near") || args.contains("depth_filter_far");
            const bool has_box = args.contains("depth_filter_min") || args.contains("depth_filter_max");
            if (has_range && has_box) {
                return invalid("Set either the depth range (depth_filter_near, depth_filter_far) "
                               "or the raw box (depth_filter_min, depth_filter_max)");
            }

            if (has_range) {
                auto [depth_near, depth_far] = depth_filter_range(settings);
                for (const auto& [key, target] : {std::pair{"depth_filter_near", &depth_near},
                                                  std::pair{"depth_filter_far", &depth_far}}) {
                    if (!read_number(key, *target))
                        return invalid(std::format("Field '{}' must be a finite number", key));
                }
                if (!(depth_near < depth_far))
                    return invalid("depth_filter_near must be below depth_filter_far");
                const bool signed_near = settings.orthographic && !settings.equirectangular;
                if (depth_near < 0.0f && !signed_near)
                    return invalid("depth_filter_near must not be negative in a perspective view");
                const auto range = vis::clampDepthFilterRange(depth_near, depth_far, signed_near);
                settings.depth_filter_min[2] = -range.depth_far;
                settings.depth_filter_max[2] = -range.depth_near;
            } else if (has_box) {
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    if (!(settings.depth_filter_min[axis] < settings.depth_filter_max[axis]))
                        return invalid("depth_filter_min must be below depth_filter_max on every axis");
                }
            }

            struct WindowField {
                const char* key;
                float* target;
                float minimum;
            };
            for (const auto& field : {WindowField{"depth_filter_scale_x", &settings.depth_filter_scale_x, 0.05f},
                                      WindowField{"depth_filter_scale_y", &settings.depth_filter_scale_y, 0.05f},
                                      WindowField{"depth_filter_offset_x", &settings.depth_filter_offset_x, -1.0f},
                                      WindowField{"depth_filter_offset_y", &settings.depth_filter_offset_y, -1.0f}}) {
                if (!read_number(field.key, *field.target) || *field.target < field.minimum || *field.target > 1.0f)
                    return invalid(std::format("Field '{}' must be a number in [{}, 1]", field.key, field.minimum));
            }
            return {};
        }

        std::expected<void, std::string> apply_render_settings_patch(const json& args, vis::RenderSettingsProxy& settings) {
            bool touched = false;
            std::string field_error;

            const auto set_bool = [&args, &touched, &field_error](const char* key, bool& field) {
                if (!field_error.empty() || !args.contains(key))
                    return;
                if (!args[key].is_boolean()) {
                    field_error = std::format("Field '{}' must be a boolean", key);
                    return;
                }
                field = args[key].get<bool>();
                touched = true;
            };

            const auto set_int = [&args, &touched, &field_error](const char* key, int& field) {
                if (!field_error.empty() || !args.contains(key))
                    return;
                if (!args[key].is_number_integer()) {
                    field_error = std::format("Field '{}' must be an integer", key);
                    return;
                }
                field = args[key].get<int>();
                touched = true;
            };

            // Enum-backed fields reject values outside their declared range.
            std::string choice_error;
            const auto set_choice = [&args, &touched, &choice_error](const char* key, int& field, const int count) {
                if (!args.contains(key))
                    return true;
                if (!args[key].is_number_integer()) {
                    choice_error = std::format("Field '{}' must be an integer in [0, {}]", key, count - 1);
                    return false;
                }
                const int value = args[key].get<int>();
                if (value < 0 || value >= count) {
                    choice_error = std::format("{} must be in [0, {}] (got {})", key, count - 1, value);
                    return false;
                }
                field = value;
                touched = true;
                return true;
            };

            const auto set_float = [&args, &touched, &field_error](const char* key, float& field) {
                if (!field_error.empty() || !args.contains(key))
                    return;
                if (!args[key].is_number()) {
                    field_error = std::format("Field '{}' must be a number", key);
                    return;
                }
                const double value = args[key].get<double>();
                if (!std::isfinite(value)) {
                    field_error = std::format("Field '{}' must be a finite number", key);
                    return;
                }
                field = static_cast<float>(value);
                touched = true;
            };

            const auto set_string = [&args, &touched, &field_error](const char* key, std::string& field) {
                if (!field_error.empty() || !args.contains(key))
                    return;
                if (!args[key].is_string()) {
                    field_error = std::format("Field '{}' must be a string", key);
                    return;
                }
                field = args[key].get<std::string>();
                touched = true;
            };

            const auto set_raster_backend = [&args, &touched](vis::RenderSettingsProxy& settings)
                -> std::expected<void, std::string> {
                if (!args.contains("raster_backend"))
                    return {};
                const auto& value = args["raster_backend"];
                if (!value.is_string())
                    return std::unexpected("Field 'raster_backend' must be '3dgs' or '3dgut'");
                const std::string backend_id = value.get<std::string>();
                if (!lfs::rendering::isGaussianRasterBackendId(backend_id))
                    return std::unexpected("Field 'raster_backend' must be '3dgs' or '3dgut'");
                const auto backend = lfs::rendering::gaussianRasterBackendFromId(backend_id);
                settings.raster_backend = static_cast<int>(backend);
                settings.gut = lfs::rendering::isGutBackend(backend);
                touched = true;
                return {};
            };
            const auto set_scene_reconstruction = [&args, &touched](vis::RenderSettingsProxy& settings)
                -> std::expected<void, std::string> {
                const bool backend_explicit = args.contains("scene_upscaler");
                const bool preset_explicit = args.contains("scene_upscaler_preset");
                if (!backend_explicit && !preset_explicit)
                    return {};

                const std::string backend_id = args.value("scene_upscaler", settings.scene_upscaler);
                const auto backend = vis::sceneUpscalerBackendFromId(backend_id);
                if (!backend) {
                    return std::unexpected("Field 'scene_upscaler' must name a registered scene reconstruction backend");
                }
                if (!vis::sceneUpscalerBackendAvailable(*backend)) {
                    return std::unexpected(
                        "Field 'scene_upscaler' names a scene reconstruction backend "
                        "that is not available in this process");
                }
                if (backend_explicit)
                    settings.scene_upscaler = backend_id;
                if (preset_explicit) {
                    const std::string preset_id = args["scene_upscaler_preset"].get<std::string>();
                    if (!vis::sceneUpscalerPreset(*backend, preset_id)) {
                        return std::unexpected("Field 'scene_upscaler_preset' is not valid for the selected scene reconstruction backend");
                    }
                    settings.scene_upscaler_preset = preset_id;
                }
                touched = true;
                return {};
            };

            const auto set_vec3 = [&args, &touched](const char* key,
                                                    std::array<float, 3>& field) -> std::expected<void, std::string> {
                if (!args.contains(key))
                    return {};
                const auto vec = optional_vec3_arg(args, key);
                if (!vec)
                    return std::unexpected(vec.error());
                if (!vec->has_value())
                    return std::unexpected(std::string("Field '") + key + "' must be provided");
                field = {(**vec).x, (**vec).y, (**vec).z};
                touched = true;
                return {};
            };

            const auto set_bool3 = [&args, &touched](const char* key,
                                                     std::array<bool, 3>& field) -> std::expected<void, std::string> {
                if (!args.contains(key))
                    return {};
                const auto& value = args[key];
                if (!value.is_array() || value.size() != 3 ||
                    !value[0].is_boolean() || !value[1].is_boolean() || !value[2].is_boolean())
                    return std::unexpected(std::string("Field '") + key + "' must be a 3-element boolean array");
                field = {value[0].get<bool>(), value[1].get<bool>(), value[2].get<bool>()};
                touched = true;
                return {};
            };

            set_float("focal_length_mm", settings.focal_length_mm);
            set_bool("depth_of_field", settings.depth_of_field);
            set_float("focus_distance", settings.focus_distance);
            set_float("aperture_fstop", settings.aperture_fstop);
            set_float("lens_scene_units_per_meter", settings.lens_scene_units_per_meter);
            set_bool("show_focus_point", settings.show_focus_point);
            set_float("scaling_modifier", settings.scaling_modifier);
            set_bool("antialiasing", settings.antialiasing);
            set_bool("mip_filter", settings.mip_filter);
            set_int("sh_degree", settings.sh_degree);
            if (args.contains("render_scale")) {
                const auto& value = args["render_scale"];
                if (!value.is_number()) {
                    return std::unexpected(
                        "Field 'render_scale' must be a number between 0.25 and 1.0");
                }
                const double render_scale = value.get<double>();
                if (!std::isfinite(render_scale) || render_scale < 0.25 ||
                    render_scale > 1.0) {
                    return std::unexpected(
                        "Field 'render_scale' must be between 0.25 and 1.0");
                }
                settings.render_scale = static_cast<float>(render_scale);
                touched = true;
            }
            if (auto result = set_scene_reconstruction(settings); !result)
                return result;
            set_bool("show_crop_box", settings.show_crop_box);
            set_bool("use_crop_box", settings.use_crop_box);
            set_bool("show_ellipsoid", settings.show_ellipsoid);
            set_bool("use_ellipsoid", settings.use_ellipsoid);
            set_bool("selection_outline", settings.selection_outline);
            set_bool("selection_outline_holes", settings.selection_outline_holes);
            if (args.contains("selection_outline_opacity")) {
                const auto& value = args["selection_outline_opacity"];
                if (!value.is_number())
                    return std::unexpected("Invalid selection_outline_opacity");
                const double number = value.get<double>();
                if (!std::isfinite(number) || number < 0 || number > 1)
                    return std::unexpected("Invalid selection_outline_opacity");
                settings.selection_outline_opacity = static_cast<float>(number);
                touched = true;
            }
            if (args.contains("selection_outline_width")) {
                const auto& value = args["selection_outline_width"];
                if (!value.is_number())
                    return std::unexpected("Invalid selection_outline_width");
                const double number = value.get<double>();
                if (!std::isfinite(number) || number < 1 || number > 12)
                    return std::unexpected("Invalid selection_outline_width");
                settings.selection_outline_width = static_cast<float>(number);
                touched = true;
            }
            if (args.contains("selection_outline_threshold")) {
                const auto& value = args["selection_outline_threshold"];
                if (!value.is_number())
                    return std::unexpected("Invalid selection_outline_threshold");
                const double number = value.get<double>();
                if (!std::isfinite(number) || number < 0.05 || number > 0.95)
                    return std::unexpected("Invalid selection_outline_threshold");
                settings.selection_outline_threshold = static_cast<float>(number);
                touched = true;
            }
            if (args.contains("selection_outline_color")) {
                const auto& value = args["selection_outline_color"];
                if (!value.is_array() || value.size() != 3)
                    return std::unexpected("Invalid selection_outline_color");
                for (int i = 0; i < 3; ++i) {
                    if (!value[i].is_number())
                        return std::unexpected("Invalid selection_outline_color");
                    const double channel = value[i].get<double>();
                    if (!std::isfinite(channel) || channel < 0.0 || channel > 1.0)
                        return std::unexpected("Invalid selection_outline_color");
                    settings.selection_outline_color[i] = static_cast<float>(channel);
                }
                touched = true;
            }

            set_bool(vis::RenderSettingsProxy::ISOLATION_PROPERTY, settings.isolate_selected_gaussians);
            set_bool("desaturate_unselected", settings.desaturate_unselected);
            set_bool("desaturate_cropping", settings.desaturate_cropping);
            if (args.contains("hide_outside_depth_box") && !args.contains("depth_filter_viz_mode")) {
                settings.depth_filter_viz_mode = args["hide_outside_depth_box"].get<bool>() ? 2 : 0;
                touched = true;
            }
            if (!set_choice("depth_filter_viz_mode", settings.depth_filter_viz_mode, 3))
                return std::unexpected(choice_error);
            set_bool("crop_filter_for_selection", settings.crop_filter_for_selection);
            set_bool("apply_appearance_correction", settings.apply_appearance_correction);
            if (!set_choice("ppisp_mode", settings.ppisp_mode, 2))
                return std::unexpected(choice_error);
            if (!set_choice("environment_mode", settings.environment_mode, 2))
                return std::unexpected(choice_error);
            set_string("environment_map_path", settings.environment_map_path);
            set_float("environment_exposure", settings.environment_exposure);
            set_float("environment_rotation_degrees", settings.environment_rotation_degrees);
            set_bool("show_coord_axes", settings.show_coord_axes);
            set_float("axes_size", settings.axes_size);
            set_bool("show_grid", settings.show_grid);
            if (!set_choice("grid_plane", settings.grid_plane, 3))
                return std::unexpected(choice_error);
            set_float("grid_opacity", settings.grid_opacity);
            set_bool("point_cloud_mode", settings.point_cloud_mode);
            set_float("voxel_size", settings.voxel_size);
            set_bool("show_rings", settings.show_rings);
            set_float("ring_width", settings.ring_width);
            set_bool("show_center_markers", settings.show_center_markers);
            set_bool("show_camera_frustums", settings.show_camera_frustums);
            set_float("camera_frustum_scale", settings.camera_frustum_scale);
            set_bool("hide_disabled_camera_frustums", settings.hide_disabled_camera_frustums);
            set_bool("show_pivot", settings.show_pivot);
            if (!set_choice("split_view_mode", settings.split_view_mode, 3))
                return std::unexpected(choice_error);
            set_bool("gt_comparison_actual_size", settings.gt_comparison_actual_size);
            set_float("split_position", settings.split_position);
            if (args.contains("split_view_offset")) {
                settings.split_view_offset = args["split_view_offset"].get<size_t>();
                touched = true;
            }
            if (auto result = set_raster_backend(settings); !result)
                return std::unexpected(result.error());
            if (args.contains("transparency_mode")) {
                const auto& value = args["transparency_mode"];
                if (!value.is_string() || !lfs::rendering::isGaussianTransparencyModeId(value.get<std::string>()))
                    return std::unexpected("Field 'transparency_mode' must be 'alpha_blend', 'stochastic', or 'steady_splats'");
                settings.transparency_mode = static_cast<int>(
                    lfs::rendering::gaussianTransparencyModeFromId(value.get<std::string>()));
                touched = true;
            }
            if (args.contains("stochastic_max_frames")) {
                const auto& value = args["stochastic_max_frames"];
                if (!value.is_number_integer() || value < 1 || value > 1024)
                    return std::unexpected("Field 'stochastic_max_frames' must be an integer in [1, 1024]");
                settings.stochastic_max_frames = value.get<int>();
                touched = true;
            }
            set_bool("equirectangular", settings.equirectangular);
            set_bool("orthographic", settings.orthographic);
            set_float("ortho_scale", settings.ortho_scale);
            set_bool("depth_view", settings.depth_view);
            set_float("depth_view_min", settings.depth_view_min);
            set_float("depth_view_max", settings.depth_view_max);
            if (!set_choice("depth_visualization_mode", settings.depth_visualization_mode, 2))
                return std::unexpected(choice_error);
            set_bool("depth_clip_enabled", settings.depth_clip_enabled);
            set_float("depth_clip_far", settings.depth_clip_far);
            set_bool("mesh_wireframe", settings.mesh_wireframe);
            set_float("mesh_wireframe_width", settings.mesh_wireframe_width);
            set_float("mesh_light_intensity", settings.mesh_light_intensity);
            set_float("mesh_ambient", settings.mesh_ambient);
            set_bool("mesh_backface_culling", settings.mesh_backface_culling);
            set_bool("mesh_shadow_enabled", settings.mesh_shadow_enabled);
            if (args.contains("mesh_shadow_resolution")) {
                const auto& value = args["mesh_shadow_resolution"];
                if (!value.is_number_integer() || value.get<int>() < 256 || value.get<int>() > 8192)
                    return std::unexpected("Field 'mesh_shadow_resolution' must be an integer in [256, 8192]");
                settings.mesh_shadow_resolution = value.get<int>();
                touched = true;
            }
            set_bool("depth_filter_enabled", settings.depth_filter_enabled);
            if (auto result = set_vec3("background_color", settings.background_color); !result)
                return result;
            if (auto result = set_bool3("axes_visibility", settings.axes_visibility); !result)
                return result;
            if (auto result = set_vec3("train_camera_color", settings.train_camera_color); !result)
                return result;
            if (auto result = set_vec3("eval_camera_color", settings.eval_camera_color); !result)
                return result;
            if (auto result = set_vec3("selection_color_preview", settings.selection_color_preview); !result)
                return result;
            if (auto result = set_vec3("selection_color_center_marker", settings.selection_color_center_marker); !result)
                return result;
            if (auto result = set_vec3("mesh_wireframe_color", settings.mesh_wireframe_color); !result)
                return result;
            if (auto result = set_vec3("mesh_light_dir", settings.mesh_light_dir); !result)
                return result;
            if (auto result = set_vec3("depth_filter_min", settings.depth_filter_min); !result)
                return result;
            if (auto result = set_vec3("depth_filter_max", settings.depth_filter_max); !result)
                return result;
            if (const auto status = apply_depth_filter_patch(args, settings); !status)
                return std::unexpected(std::string(status.error().user_message()));
            touched = touched || touches_depth_filter(args);

            if (args.contains("ppisp_exposure")) {
                settings.ppisp.exposure_offset = args["ppisp_exposure"].get<float>();
                touched = true;
            }

            if (args.contains("ppisp")) {
                const auto& ppisp = args["ppisp"];
                if (!ppisp.is_object())
                    return std::unexpected("Field 'ppisp' must be an object");

                const auto set_ppisp_bool = [&ppisp, &touched](const char* key, bool& field) {
                    if (ppisp.contains(key)) {
                        field = ppisp[key].get<bool>();
                        touched = true;
                    }
                };
                const auto set_ppisp_float = [&ppisp, &touched](const char* key, float& field) {
                    if (ppisp.contains(key)) {
                        field = ppisp[key].get<float>();
                        touched = true;
                    }
                };

                set_ppisp_float("exposure_offset", settings.ppisp.exposure_offset);
                set_ppisp_bool("vignette_enabled", settings.ppisp.vignette_enabled);
                set_ppisp_float("vignette_strength", settings.ppisp.vignette_strength);
                set_ppisp_float("wb_temperature", settings.ppisp.wb_temperature);
                set_ppisp_float("wb_tint", settings.ppisp.wb_tint);
                set_ppisp_float("color_red_x", settings.ppisp.color_red_x);
                set_ppisp_float("color_red_y", settings.ppisp.color_red_y);
                set_ppisp_float("color_green_x", settings.ppisp.color_green_x);
                set_ppisp_float("color_green_y", settings.ppisp.color_green_y);
                set_ppisp_float("color_blue_x", settings.ppisp.color_blue_x);
                set_ppisp_float("color_blue_y", settings.ppisp.color_blue_y);
                set_ppisp_float("gamma_multiplier", settings.ppisp.gamma_multiplier);
                set_ppisp_float("gamma_red", settings.ppisp.gamma_red);
                set_ppisp_float("gamma_green", settings.ppisp.gamma_green);
                set_ppisp_float("gamma_blue", settings.ppisp.gamma_blue);
                set_ppisp_float("crf_toe", settings.ppisp.crf_toe);
                set_ppisp_float("crf_shoulder", settings.ppisp.crf_shoulder);
            }

            if (!field_error.empty())
                return std::unexpected(field_error);

            if (!touched)
                return std::unexpected("No render settings fields were provided");

            return {};
        }

        json history_json() {
            auto& history = vis::op::undoHistory();
            const auto item_json = [](const vis::op::UndoStackItem& item) {
                return json{
                    {"id", item.metadata.id},
                    {"label", item.metadata.label},
                    {"source", item.metadata.source},
                    {"scope", item.metadata.scope},
                    {"estimated_bytes", static_cast<int64_t>(item.estimated_bytes)},
                    {"cpu_bytes", static_cast<int64_t>(item.cpu_bytes)},
                    {"gpu_bytes", static_cast<int64_t>(item.gpu_bytes)},
                };
            };

            json undo_items = json::array();
            for (const auto& item : history.undoItems()) {
                undo_items.push_back(item_json(item));
            }

            json redo_items = json::array();
            for (const auto& item : history.redoItems()) {
                redo_items.push_back(item_json(item));
            }

            const auto undo_memory = history.undoMemory();
            const auto redo_memory = history.redoMemory();
            const auto transaction_memory = history.transactionMemory();
            const auto total_memory = history.totalMemory();

            return json{
                {"success", true},
                {"can_undo", history.canUndo()},
                {"can_redo", history.canRedo()},
                {"undo_count", static_cast<int64_t>(history.undoCount())},
                {"redo_count", static_cast<int64_t>(history.redoCount())},
                {"undo_name", history.undoName()},
                {"redo_name", history.redoName()},
                {"undo_names", history.undoNames()},
                {"redo_names", history.redoNames()},
                {"undo_items", std::move(undo_items)},
                {"redo_items", std::move(redo_items)},
                {"undo_bytes", static_cast<int64_t>(history.undoBytes())},
                {"redo_bytes", static_cast<int64_t>(history.redoBytes())},
                {"transaction_bytes", static_cast<int64_t>(history.transactionBytes())},
                {"total_bytes", static_cast<int64_t>(history.totalBytes())},
                {"undo_cpu_bytes", static_cast<int64_t>(undo_memory.cpu_bytes)},
                {"undo_gpu_bytes", static_cast<int64_t>(undo_memory.gpu_bytes)},
                {"redo_cpu_bytes", static_cast<int64_t>(redo_memory.cpu_bytes)},
                {"redo_gpu_bytes", static_cast<int64_t>(redo_memory.gpu_bytes)},
                {"transaction_cpu_bytes", static_cast<int64_t>(transaction_memory.cpu_bytes)},
                {"transaction_gpu_bytes", static_cast<int64_t>(transaction_memory.gpu_bytes)},
                {"total_cpu_bytes", static_cast<int64_t>(total_memory.cpu_bytes)},
                {"total_gpu_bytes", static_cast<int64_t>(total_memory.gpu_bytes)},
                {"max_entries", static_cast<int64_t>(vis::op::UndoHistory::MAX_ENTRIES)},
                {"max_bytes", static_cast<int64_t>(history.maxBytes())},
                {"transaction_active", history.hasActiveTransaction()},
                {"transaction_depth", static_cast<int64_t>(history.transactionDepth())},
                {"transaction_name", history.activeTransactionName()},
                {"transaction_age_ms", static_cast<int64_t>(history.transactionAgeMs())},
                {"generation", static_cast<int64_t>(history.generation())},
            };
        }

        void append_history_result(json& payload, const vis::op::HistoryResult& result) {
            payload["success"] = result.success;
            payload["changed"] = result.changed;
            payload["steps_performed"] = static_cast<int64_t>(result.steps_performed);
            payload["error"] = result.error;
        }

        std::expected<void, std::string> prepare_delete_operator(vis::Visualizer& viewer,
                                                                 const json& /*args*/,
                                                                 vis::op::OperatorProperties& props) {
            auto* const scene_manager = viewer.getSceneManager();
            if (!scene_manager)
                return std::unexpected("Scene manager not initialized");

            if (const auto name = props.get<std::string>("name"); name && !name->empty()) {
                if (!scene_manager->getScene().getNode(*name))
                    return std::unexpected("Node not found: " + *name);
                return {};
            }

            if (!scene_manager->hasSelectedNode())
                return std::unexpected("No node specified and no node selected");

            return {};
        }

        json delete_operator_result(vis::Visualizer& /*viewer*/,
                                    const json& args,
                                    const vis::op::OperatorProperties& props,
                                    const vis::op::OperatorReturnValue& /*result*/) {
            const auto removed_nodes = props.get<std::vector<std::string>>("resolved_node_names").value_or(std::vector<std::string>{});
            const bool keep_children = props.get_or<bool>("keep_children", false);

            json payload{
                {"success", true},
                {"removed_count", removed_nodes.size()},
                {"removed_nodes", removed_nodes},
                {"keep_children", keep_children},
            };
            if (args.contains("name") && args["name"].is_string())
                payload["removed"] = args["name"].get<std::string>();
            return payload;
        }

        std::expected<void, std::string> prepare_transform_operator(vis::Visualizer& viewer,
                                                                    const json& /*args*/,
                                                                    vis::op::OperatorProperties& props) {
            auto* const scene_manager = viewer.getSceneManager();
            if (!scene_manager)
                return std::unexpected("Scene manager not initialized");

            std::optional<std::string> requested_node;
            if (const auto node = props.get<std::string>("node"); node && !node->empty())
                requested_node = *node;

            auto targets = resolve_editable_transform_targets(*scene_manager, requested_node);
            if (!targets)
                return std::unexpected(targets.error());

            props.set("resolved_node_names", *targets);
            return {};
        }

        // Euler angles past a full turn in either direction are almost always a units
        // mistake (degrees passed as radians) and lose precision in float.
        json rotation_components_schema(const std::string& description) {
            constexpr double FULL_TURN = 2.0 * std::numbers::pi;
            return json{{"items", json{{"type", "number"}, {"minimum", -FULL_TURN}, {"maximum", FULL_TURN}}},
                        {"description", description + ", each within [-2*pi, 2*pi]"}};
        }

        // A zero or negative scale factor collapses or mirrors the node.
        json scale_components_schema(const std::string& description) {
            return json{{"items", json{{"type", "number"}, {"exclusiveMinimum", 0}}},
                        {"description", description + ", each > 0"}};
        }

        std::expected<void, std::string> prepare_transform_set_operator(vis::Visualizer& viewer,
                                                                        const json& args,
                                                                        vis::op::OperatorProperties& props) {
            if (!props.has("translation") && !props.has("rotation") && !props.has("scale")) {
                return std::unexpected("At least one of translation, rotation, or scale must be provided");
            }
            return prepare_transform_operator(viewer, args, props);
        }

        json transform_operator_result(vis::Visualizer& viewer,
                                       const json& /*args*/,
                                       const vis::op::OperatorProperties& props,
                                       const vis::op::OperatorReturnValue& /*result*/) {
            auto* const scene_manager = viewer.getSceneManager();
            if (!scene_manager)
                return json{{"error", "Scene manager not initialized"}};

            const auto resolved_nodes = props.get<std::vector<std::string>>("resolved_node_names").value_or(std::vector<std::string>{});

            json nodes = json::array();
            for (const auto& name : resolved_nodes) {
                if (const auto* const node = scene_manager->getScene().getNode(name))
                    nodes.push_back(transform_info_json(scene_manager->getScene(), *node));
            }

            return json{{"success", true}, {"count", nodes.size()}, {"nodes", nodes}};
        }

        json camera_node_json(const core::Scene& scene, const core::SceneNode& node) {
            assert(node.camera);

            std::vector<float> position = node.camera->cam_position().to(core::Device::CPU).to(core::DataType::Float32).contiguous().to_vector();
            if (position.size() < 3)
                position = {0.0f, 0.0f, 0.0f};

            const auto [focal_x, focal_y, center_x, center_y] = node.camera->get_intrinsics();

            json camera{
                {"name", node.name},
                {"uuid", node.uuid.to_string()},
                {"uid", node.camera_uid},
                {"camera_id", node.camera->camera_id()},
                {"image_name", node.camera->image_name()},
                {"image_path", core::path_to_utf8(node.camera->image_path())},
                {"mask_path", core::path_to_utf8(node.camera->mask_path())},
                {"depth_path", core::path_to_utf8(node.camera->depth_path())},
                {"camera_width", node.camera->camera_width()},
                {"camera_height", node.camera->camera_height()},
                {"image_width", node.camera->image_width()},
                {"image_height", node.camera->image_height()},
                {"focal_x", focal_x},
                {"focal_y", focal_y},
                {"center_x", center_x},
                {"center_y", center_y},
                {"fov_x_radians", node.camera->FoVx()},
                {"fov_y_radians", node.camera->FoVy()},
                {"position", json::array({position[0], position[1], position[2]})},
                {"training_enabled", node.training_enabled},
                {"visible", static_cast<bool>(node.visible)},
            };

            if (node.parent_id != core::NULL_NODE) {
                if (const auto* const parent = scene.getNodeById(node.parent_id))
                    camera["parent"] = parent->name;
            }

            return camera;
        }

        json dataset_info_json(const vis::SceneManager& scene_manager) {
            const auto info = scene_manager.getSceneInfo();
            const auto& scene = scene_manager.getScene();

            int64_t total_cameras = 0;
            int64_t active_cameras = 0;
            int64_t masked_cameras = 0;
            json camera_groups = json::array();
            for (const auto* const node : scene.getNodes()) {
                if (!node)
                    continue;
                if (node->type == core::NodeType::CAMERA && node->camera) {
                    ++total_cameras;
                    if (node->training_enabled)
                        ++active_cameras;
                    if (node->camera->has_mask())
                        ++masked_cameras;
                } else if (node->type == core::NodeType::CAMERA_GROUP) {
                    camera_groups.push_back(node_summary_json(scene, *node));
                }
            }

            return json{
                {"success", true},
                {"dataset", {
                                {"path", core::path_to_utf8(scene_manager.getDatasetPath())},
                                {"source_type", info.source_type},
                                {"source_path", core::path_to_utf8(info.source_path)},
                                {"has_model", info.has_model},
                                {"num_gaussians", static_cast<int64_t>(info.num_gaussians)},
                                {"num_nodes", static_cast<int64_t>(info.num_nodes)},
                                {"camera_count", total_cameras},
                                {"active_camera_count", active_cameras},
                                {"masked_camera_count", masked_cameras},
                                {"camera_groups", camera_groups},
                            }},
            };
        }

        json ellipsoid_info_json(const vis::SceneManager& scene_manager,
                                 const core::NodeId ellipsoid_id) {
            const auto& scene = scene_manager.getScene();
            const auto* const node = scene.getNodeById(ellipsoid_id);
            assert(node && node->ellipsoid);

            const auto components = decompose_transform(scene.getNodeTransform(node->name));
            json ellipsoid{
                {"node", node->name},
                {"type", node_type_to_string(node->type)},
                {"radii", vec3_to_json(node->ellipsoid->radii)},
                {"inverse", node->ellipsoid->inverse},
                {"enabled", node->ellipsoid->enabled},
                {"translation", vec3_to_json(components.translation)},
                {"rotation", vec3_to_json(components.rotation)},
                {"scale", vec3_to_json(components.scale)},
                {"local_matrix", mat4_to_json(scene.getNodeTransform(node->name))},
                {"world_matrix", mat4_to_json(vis::scene_coords::nodeVisualizerWorldTransform(scene, ellipsoid_id))},
            };

            if (node->parent_id != core::NULL_NODE) {
                if (const auto* const parent = scene.getNodeById(node->parent_id))
                    ellipsoid["parent"] = parent->name;
            }

            ellipsoid["show"] = node->visible.get();
            ellipsoid["use"] = node->ellipsoid->enabled;

            return json{{"success", true}, {"ellipsoid", ellipsoid}};
        }

        std::expected<core::NodeId, std::string> resolve_ellipsoid_parent_id(
            const vis::SceneManager& scene_manager,
            const std::optional<std::string>& requested_node) {
            return vis::cap::resolveEllipsoidParentId(scene_manager, requested_node);
        }

        std::expected<core::NodeId, std::string> resolve_ellipsoid_id(
            const vis::SceneManager& scene_manager,
            const std::optional<std::string>& requested_node) {
            return vis::cap::resolveEllipsoidId(scene_manager, requested_node);
        }
        std::expected<core::NodeId, std::string> resolve_legacy_render_ellipsoid_id(
            const vis::SceneManager& scene_manager) {
            if (auto selected = vis::cap::resolveEllipsoidId(scene_manager, std::nullopt))
                return selected;

            if (const core::NodeId active_id = scene_manager.getActiveSelectionEllipsoidId();
                active_id != core::NULL_NODE) {
                return active_id;
            }

            core::NodeId single_id = core::NULL_NODE;
            for (const auto* const node : scene_manager.getScene().getNodes()) {
                if (!node || node->type != core::NodeType::ELLIPSOID || !node->ellipsoid) {
                    continue;
                }
                if (single_id != core::NULL_NODE) {
                    return std::unexpected("Legacy ellipsoid render settings are ambiguous; select a target ellipsoid");
                }
                single_id = node->id;
            }

            if (single_id == core::NULL_NODE)
                return std::unexpected("Legacy ellipsoid render settings require an existing ellipsoid node");
            return single_id;
        }

        std::expected<core::NodeId, std::string> ensure_ellipsoid(
            vis::SceneManager& scene_manager,
            vis::RenderingManager* rendering_manager,
            const core::NodeId parent_id) {
            return vis::cap::ensureEllipsoid(scene_manager, rendering_manager, parent_id);
        }

        std::expected<void, std::string> fit_ellipsoid_to_parent(
            vis::SceneManager& scene_manager,
            vis::RenderingManager* rendering_manager,
            const core::NodeId ellipsoid_id,
            const bool use_percentile) {
            return vis::cap::fitEllipsoidToParent(scene_manager, rendering_manager, ellipsoid_id, use_percentile);
        }

        std::expected<void, std::string> reset_ellipsoid(
            vis::SceneManager& scene_manager,
            vis::RenderingManager* rendering_manager,
            const core::NodeId ellipsoid_id) {
            return vis::cap::resetEllipsoid(scene_manager, rendering_manager, ellipsoid_id);
        }

        void collect_exportable_splats(const core::Scene& scene,
                                       const core::SceneNode& node,
                                       std::vector<std::string>& out,
                                       std::unordered_set<std::string>& seen) {
            if (node.type == core::NodeType::SPLAT && node.model) {
                if (seen.insert(node.name).second)
                    out.push_back(node.name);
                return;
            }

            for (const auto child_id : node.children) {
                const auto* const child = scene.getNodeById(child_id);
                if (child)
                    collect_exportable_splats(scene, *child, out, seen);
            }
        }

        std::expected<std::vector<std::string>, std::string> resolve_export_nodes(
            const vis::SceneManager& scene_manager,
            const json& args) {
            const auto& scene = scene_manager.getScene();

            std::vector<std::string> requested;
            if (args.contains("uuids")) {
                const auto& uuids = args["uuids"];
                if (!uuids.is_array())
                    return std::unexpected("Field 'uuids' must be an array of UUID strings");
                requested.reserve(uuids.size());
                for (const auto& item : uuids) {
                    if (!item.is_string())
                        return std::unexpected("Field 'uuids' must contain only UUID strings");
                    const std::string uuid_text = item.get<std::string>();
                    const auto uuid = core::Uuid::from_string(uuid_text);
                    if (!uuid)
                        return std::unexpected("Invalid node UUID: " + uuid_text);
                    const auto* node = scene.getNodeByUuid(*uuid);
                    if (!node)
                        return std::unexpected("Node UUID does not resolve: " + uuid_text);
                    requested.push_back(node->name);
                }
            } else if (args.contains("uuid")) {
                const auto node = resolve_node_reference(scene, args, "node", "uuid");
                if (!node)
                    return std::unexpected(node.error().message);
                requested.push_back((*node)->name);
            } else if (args.contains("node_ids")) {
                const auto& ids = args["node_ids"];
                if (!ids.is_array())
                    return std::unexpected("Field 'node_ids' must be an array of node IDs");
                for (const auto& id : ids) {
                    if (!id.is_number_integer() || id.get<int64_t>() < 0 ||
                        id.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<core::NodeId>::max()))
                        return std::unexpected("Field 'node_ids' must contain valid non-negative node IDs");
                    const auto* node = scene.getNodeById(id.get<core::NodeId>());
                    if (!node)
                        return std::unexpected("Node ID does not resolve");
                    requested.push_back(node->name);
                }
            } else if (args.contains("nodes")) {
                const auto& nodes = args["nodes"];
                if (!nodes.is_array())
                    return std::unexpected("Field 'nodes' must be an array of node names");
                requested.reserve(nodes.size());
                for (const auto& item : nodes)
                    requested.push_back(item.get<std::string>());
            } else if (const auto node = optional_string_arg(args, "node")) {
                requested.push_back(*node);
            } else {
                requested = scene_manager.getSelectedNodeNames();
                if (requested.empty()) {
                    if (const auto* training_node = scene.getNodeByUuid(scene.getTrainingModelNodeUuid()))
                        requested.push_back(training_node->name);
                }
                if (requested.empty()) {
                    const auto* node = find_first_visible_splat_node(scene);
                    if (node)
                        requested.push_back(node->name);
                }
            }

            if (requested.empty())
                return std::unexpected("No exportable node specified and no suitable selection found");

            std::vector<std::string> export_nodes;
            std::unordered_set<std::string> seen;
            for (const auto& name : requested) {
                const auto* const node = scene.getNode(name);
                if (!node)
                    return std::unexpected("Node not found: " + name);
                collect_exportable_splats(scene, *node, export_nodes, seen);
            }

            if (export_nodes.empty())
                return std::unexpected("The requested node set does not contain any splat nodes");

            return export_nodes;
        }

        void truncate_sh_degree(core::SplatData& splat, const int target_degree) {
            if (target_degree < 0)
                return;
            splat.set_sh_degree(target_degree);
        }

        std::optional<int> requested_export_sh_degree(const json& args) {
            if (!args.contains("sh_degree"))
                return std::nullopt;
            return args.at("sh_degree").get<int>();
        }

        struct BorrowExportPlan {
            core::Scene::MergeStorageMode storage_mode = core::Scene::MergeStorageMode::Clone;
            std::optional<std::shared_lock<std::shared_mutex>> model_lock;
        };

        [[nodiscard]] core::ProvenanceStamp make_gui_export_stamp(const vis::SceneManager& scene_manager) {
            auto stamp = core::make_provenance_stamp();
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
                const auto strategy = core::param::canonical_strategy_name(
                    trainer->getParams().optimization.strategy);
                if (!strategy.empty())
                    stamp.strategy = std::string(strategy);
            }
#endif
            return stamp;
        }

        BorrowExportPlan make_borrow_single_identity_export_plan(const vis::SceneManager& scene_manager,
                                                                 const std::vector<std::string>& node_names,
                                                                 const core::ExportFormat format) {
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
            if (format != core::ExportFormat::RAD && node->model->lod_tree && node->model->lod_tree->has_tree())
                return plan;

#if LFS_BUILD_TRAINER
            if (node->uuid == scene.getTrainingModelNodeUuid()) {
                const auto* const trainer_manager = scene_manager.getTrainerManager();
                const auto* const trainer = trainer_manager ? trainer_manager->getTrainer() : nullptr;
                if (trainer && trainer->is_running() && !trainer->is_paused())
                    return plan;
                if (trainer)
                    plan.model_lock.emplace(trainer->getRenderMutex());
            }
#endif

            plan.storage_mode = core::Scene::MergeStorageMode::BorrowSingleIdentity;
            return plan;
        }

        json with_scene_export_warning(json result, const core::ExportFormat format,
                                       const std::filesystem::path& path,
                                       const std::optional<std::string>& sh_degree_warning = std::nullopt) {
            if (core::scene_export_path_status(format, path) == core::SceneExportPathStatus::Warn) {
                result["warning"] = LOCF(lichtfeld::Strings::Runtime::EXPORT_EXTENSION_WARNING,
                                         core::scene_export_format_name(format));
            }
            if (sh_degree_warning) {
                if (result.contains("warning"))
                    result["warning"] = result["warning"].get<std::string>() + " " + *sh_degree_warning;
                else
                    result["warning"] = *sh_degree_warning;
            }
            return result;
        }

        std::optional<std::string> export_sh_clamp_warning(const std::optional<int> requested, const int effective) {
            if (requested && effective != *requested)
                return LOCF(lichtfeld::Strings::Runtime::EXPORT_SH_DEGREE_CLAMPED, effective);
            return std::nullopt;
        }

        json perform_managed_scene_export(vis::VisualizerImpl* viewer_impl, const json& args,
                                          core::ExportFormat format, std::string_view format_name,
                                          vis::gui::SceneExportOptions options = {}) {
            const std::filesystem::path path = lfs::core::utf8_to_path(args["path"].get<std::string>());
            const auto sh_degree = requested_export_sh_degree(args);
            options.include_provenance = args.value("include_provenance", true);
            options.apply_modifiers = args.value("apply_modifiers", true);

            auto completion = std::make_shared<std::promise<std::string>>();
            auto finished = completion->get_future();
            auto admitted = post_and_wait(viewer_impl, [viewer_impl, args, path, sh_degree, format, format_name, options, completion = std::move(completion)]() -> json {
                auto* const scene_manager = viewer_impl->getSceneManager();
                auto* const gui = viewer_impl->getGuiManager();
                if (!scene_manager || !gui)
                    return json{{"error", "Scene manager not initialized"}};
                auto& exports = gui->asyncTasks();
                auto node_names = resolve_export_nodes(*scene_manager, args);
                if (!node_names)
                    return json{{"error", node_names.error()}};

                int max_sh_degree = 3;
                for (const auto& name : *node_names) {
                    const auto* node = scene_manager->getScene().getNode(name);
                    if (!node || node->type != core::NodeType::SPLAT || !node->model)
                        continue;
                    const auto& data = options.apply_modifiers && node->evaluated_model ? *node->evaluated_model : *node->model;
                    max_sh_degree = std::min(max_sh_degree, data.get_max_sh_degree());
                }
                const int degree = std::clamp(sh_degree.value_or(max_sh_degree), 0, max_sh_degree);
                auto on_complete = [completion](std::string error) { completion->set_value(std::move(error)); };
                if (auto admission = exports.performMcpExport(format, path, *node_names, degree, options, std::move(on_complete)); !admission)
                    return json{{"error", std::string(admission.error().user_message())}};
                return with_scene_export_warning(json{
                                                     {"success", true},
                                                     {"started", false},
                                                     {"completed", true},
                                                     {"format", format_name},
                                                     {"path", core::path_to_utf8(path)},
                                                     {"nodes", *node_names},
                                                 },
                                                 format, path, export_sh_clamp_warning(sh_degree, degree));
            });
            if (admitted.contains("error"))
                return admitted;
            try {
                if (auto error = finished.get(); !error.empty())
                    return json{{"error", std::move(error)}};
            } catch (const std::future_error& error) {
                return json{{"error", error.what()}};
            }
            return admitted;
        }

        std::expected<std::optional<std::string>, std::string> export_scene_nodes(const vis::SceneManager& scene_manager,
                                                                                  const std::vector<std::string>& node_names,
                                                                                  const core::ExportFormat format,
                                                                                  const std::filesystem::path& path,
                                                                                  const std::optional<int> sh_degree,
                                                                                  const bool include_provenance = true,
                                                                                  const bool apply_modifiers = true) {
            if (auto reason = scene_manager.temporalSplatExportError(format, node_names); !reason.empty())
                return std::unexpected(std::move(reason));
            if (core::scene_export_path_status(format, path) == core::SceneExportPathStatus::Conflict)
                return std::unexpected(LOCF(lichtfeld::Strings::Runtime::EXPORT_EXTENSION_REQUIRED,
                                            core::required_scene_export_extension(format)));

            const auto& scene = scene_manager.getScene();
            auto borrow_plan = make_borrow_single_identity_export_plan(scene_manager, node_names, format);
#if LFS_BUILD_TRAINER
            const auto* const trainer_manager = scene_manager.getTrainerManager();
            const auto export_crop = trainer_manager ? trainer_manager->exportCropBox() : std::nullopt;
#endif
            // Copies of the training model without its noise infill and cropped; the scene model stays whole so a stopped
            // run can resume.
            std::deque<core::SplatData> copies;
            std::vector<std::pair<const core::SplatData*, glm::mat4>> splats;
            std::vector<std::shared_ptr<const core::SplatData>> evaluated_owners;
            splats.reserve(node_names.size());
            for (const auto& name : node_names) {
                const auto* const node = scene.getNode(name);
                if (node && scene_manager.isTileStreamNode(node->uuid))
                    return std::unexpected(std::format(
                        "Node '{}' streams and holds only the parts drawn for the current view; "
                        "it cannot be exported",
                        name));
                if (node && node->type == core::NodeType::SPLAT && node->model) {
                    if (const auto& tree = node->model->lod_tree;
                        tree && tree->has_tree() && node->model->size() < tree->total_nodes()) {
                        return std::unexpected(std::format(
                            "Cannot export '{}': the model is too large to fit in memory and streams from disk", name));
                    }
                    const auto evaluated = apply_modifiers ? node->evaluated_model : nullptr;
                    const core::SplatData* data = evaluated ? evaluated.get() : node->model.get();
                    if (auto kept = core::without_noise_infill(*data))
                        data = &copies.emplace_back(std::move(*kept));
#if LFS_BUILD_TRAINER
                    if (export_crop && node->uuid == scene.getTrainingModelNodeUuid()) {
                        if (auto cropped = training::crop_copy_to_training_cropbox(*data, *export_crop)) {
                            if (cropped->size() == 0)
                                continue;
                            data = &copies.emplace_back(std::move(*cropped));
                        }
                    }
#endif
                    splats.emplace_back(data, vis::scene_coords::nodeDataWorldTransform(scene, node->id));
                    if (evaluated)
                        evaluated_owners.push_back(evaluated);
                }
            }

            if (splats.empty())
                return std::unexpected("The requested node set does not contain any splat nodes");

            int max_sh_degree = 3;
            if (!splats.empty()) {
                max_sh_degree = std::min_element(splats.begin(), splats.end(), [](const auto& left, const auto& right) {
                                    return left.first->get_max_sh_degree() < right.first->get_max_sh_degree();
                                })->first->get_max_sh_degree();
            }
            const int effective_sh_degree = std::clamp(sh_degree.value_or(max_sh_degree), 0, max_sh_degree);

            if (!evaluated_owners.empty()) {
                borrow_plan.storage_mode = core::Scene::MergeStorageMode::Clone;
                borrow_plan.model_lock.reset();
            }
            auto merged = core::Scene::mergeSplatsWithTransforms(splats, borrow_plan.storage_mode);
            if (!merged)
                return std::unexpected("Failed to merge scene nodes for export");

            struct ExportMemoryCleanup {
                std::unique_ptr<core::SplatData>& data;
                ~ExportMemoryCleanup() {
                    data.reset();
                    core::Tensor::trim_memory_pool();
                }
            } cleanup{merged};

            truncate_sh_degree(*merged, effective_sh_degree);
            borrow_plan.model_lock.reset();

            const auto stamp = include_provenance ? make_gui_export_stamp(scene_manager)
                                                  : core::make_minimal_provenance_stamp();

            switch (format) {
            case core::ExportFormat::PLY: {
                if (auto result = io::save_ply(
                        *merged, io::PlySaveOptions{.output_path = path, .binary = true, .async = false, .extra_attributes = {}, .provenance = stamp});
                    !result)
                    return std::unexpected(result.error().message);
                break;
            }
            case core::ExportFormat::NUREC_USDZ: {
                if (auto result = io::save_nurec_usdz(*merged, io::NurecUsdzSaveOptions{.output_path = path, .provenance = stamp}); !result)
                    return std::unexpected(result.error().message);
                break;
            }
            default:
                return std::unexpected("Unsupported synchronous scene export format");
            }

            return export_sh_clamp_warning(sh_degree, effective_sh_degree);
        }

        io::ColmapWriteFormat parse_colmap_write_format(const std::string& value) {
            if (value == "binary")
                return io::ColmapWriteFormat::Binary;
            if (value == "text")
                return io::ColmapWriteFormat::Text;
            return io::ColmapWriteFormat::Auto;
        }

        std::expected<void, std::string> export_colmap_reconstruction_from_scene(
            const vis::SceneManager& scene_manager,
            const std::filesystem::path& source_path,
            const std::filesystem::path& output_sparse_path,
            const io::ColmapWriteFormat format,
            const vis::SceneManager::ColmapExportSource* source) {
            const auto snapshot = scene_manager.captureColmapExportSnapshot(
                source ? source->original_points : nullptr);
            if (snapshot.cameras.empty())
                return std::unexpected("Scene has no COLMAP cameras to export");

            auto result = io::write_colmap_reconstruction(
                source_path,
                output_sparse_path,
                snapshot.cameras,
                snapshot.point_cloud.get(),
                snapshot.point_cloud_transform,
                io::ColmapWriteOptions{.format = format, .from_scene = source && source->from_scene});
            if (!result) {
                return std::unexpected(result.error().message);
            }
            return {};
        }

        std::expected<std::string, std::string> resolve_gaussian_node_name(
            const vis::SceneManager& scene_manager,
            const std::optional<std::string>& requested_node) {
            const auto& scene = scene_manager.getScene();
            if (requested_node) {
                const auto* const node = scene.getNode(*requested_node);
                if (!node)
                    return std::unexpected("Node not found: " + *requested_node);
                if (!node->model)
                    return std::unexpected("Node does not contain gaussian data: " + *requested_node);
                return *requested_node;
            }

            const auto selected_name = scene_manager.getSelectedNodeName();
            if (!selected_name.empty()) {
                const auto* const node = scene.getNode(selected_name);
                if (node && node->model)
                    return selected_name;
            }

            if (const auto* node = scene.getNodeByUuid(scene.getTrainingModelNodeUuid());
                node && node->model) {
                return node->name;
            }

            const auto* fallback = find_first_visible_splat_node(scene);
            if (fallback)
                return fallback->name;

            return std::unexpected("No gaussian node specified and no suitable selected/training node is available");
        }

        const core::Tensor* resolve_gaussian_field(const core::SplatData& splat_data, std::string_view field_name) {
            if (field_name == "means")
                return &splat_data.means_raw();
            if (field_name == "scales" || field_name == "scaling" || field_name == "scaling_raw")
                return &splat_data.scaling_raw();
            if (field_name == "rotations" || field_name == "rotation" || field_name == "rotation_raw")
                return &splat_data.rotation_raw();
            if (field_name == "opacities" || field_name == "opacity" || field_name == "opacity_raw")
                return &splat_data.opacity_raw();
            if (field_name == "sh0")
                return &splat_data.sh0_raw();
            if (field_name == "shN")
                return &splat_data.shN_raw();
            return nullptr;
        }

        json tensor_payload_json(const core::Tensor& tensor) {
            json shape = json::array();
            for (const auto dim : tensor.shape().dims())
                shape.push_back(static_cast<int64_t>(dim));

            const auto cpu_tensor = tensor.to(core::Device::CPU).to(core::DataType::Float32).contiguous();
            return json{
                {"shape", shape},
                {"values", cpu_tensor.to_vector()},
            };
        }

        std::expected<std::vector<int>, std::string> parse_int_array(const json& value,
                                                                     const char* field_name,
                                                                     const size_t max_items) {
            if (!value.is_array())
                return std::unexpected(std::string("Field '") + field_name + "' must be an array of integers");
            if (value.size() > max_items)
                return std::unexpected(std::string("Field '") + field_name + "' exceeds the limit of " +
                                       std::to_string(max_items) + " items");

            std::vector<int> result;
            result.reserve(value.size());
            for (const auto& item : value) {
                if (!item.is_number_integer())
                    return std::unexpected(std::string("Field '") + field_name + "' must contain only integers");
                const auto parsed = item.get<int64_t>();
                if (parsed < std::numeric_limits<int>::min() || parsed > std::numeric_limits<int>::max())
                    return std::unexpected(std::string("Field '") + field_name + "' contains an integer outside the supported range");
                result.push_back(static_cast<int>(parsed));
            }
            return result;
        }

        std::expected<std::vector<float>, std::string> parse_float_array(const json& value,
                                                                         const char* field_name,
                                                                         const size_t max_items) {
            if (!value.is_array())
                return std::unexpected(std::string("Field '") + field_name + "' must be an array of numbers");
            if (value.size() > max_items)
                return std::unexpected(std::string("Field '") + field_name + "' exceeds the limit of " +
                                       std::to_string(max_items) + " items");

            std::vector<float> result;
            result.reserve(value.size());
            for (const auto& item : value) {
                if (!item.is_number())
                    return std::unexpected(std::string("Field '") + field_name + "' must contain only numbers");
                const double parsed = item.get<double>();
                if (!std::isfinite(parsed) || std::abs(parsed) > std::numeric_limits<float>::max())
                    return std::unexpected(std::string("Field '") + field_name + "' contains a non-finite or out-of-range number");
                result.push_back(static_cast<float>(parsed));
            }
            return result;
        }

        class EventSubscriptionRegistry {
        public:
            static EventSubscriptionRegistry& instance() {
                static EventSubscriptionRegistry registry;
                return registry;
            }

            std::expected<int64_t, std::string> subscribe(const std::vector<std::string>& types, const int64_t max_queue) {
                if (types.size() > MAX_MCP_EVENT_TYPES_PER_SUBSCRIPTION)
                    return std::unexpected("Field 'types' exceeds the supported item limit");
                if (max_queue < 1 || max_queue > static_cast<int64_t>(MAX_MCP_EVENT_QUEUE))
                    return std::unexpected("max_queue must be between 1 and " +
                                           std::to_string(MAX_MCP_EVENT_QUEUE));

                std::unordered_set<std::string> supported;
                for (const auto type : kMcpSubscriptionEventTypes)
                    supported.insert(std::string(type));

                std::unordered_set<std::string> unique_types;
                for (const auto& type : types) {
                    if (type != "*" && !supported.contains(type))
                        return std::unexpected("Unsupported event type: " + type);
                    if (!unique_types.insert(type).second)
                        return std::unexpected("Duplicate event type: " + type);
                }

                const auto now = Clock::now();
                std::lock_guard lock(mutex_);
                prune_expired_locked(now);
                if (subscriptions_.size() >= MAX_MCP_EVENT_SUBSCRIPTIONS)
                    return std::unexpected("Event subscription limit reached");

                const int64_t id = next_id_++;
                Subscription sub;
                sub.max_queue = static_cast<size_t>(max_queue);
                sub.last_access = now;
                for (const auto& type : types)
                    sub.types.insert(type);
                subscriptions_.emplace(id, std::move(sub));
                return id;
            }

            json poll(const int64_t id, const int64_t max_events, const bool clear) {
                if (max_events < 1 || max_events > static_cast<int64_t>(MAX_MCP_EVENT_POLL))
                    return json{{"error", "max_events must be between 1 and " +
                                              std::to_string(MAX_MCP_EVENT_POLL)}};

                const auto now = Clock::now();
                std::lock_guard lock(mutex_);
                prune_expired_locked(now);
                const auto it = subscriptions_.find(id);
                if (it == subscriptions_.end())
                    return json{{"error", "Unknown subscription id"}};

                auto& sub = it->second;
                sub.last_access = now;
                const size_t count = std::min(static_cast<size_t>(max_events), sub.queue.size());
                json events = json::array();
                for (size_t i = 0; i < count; ++i)
                    events.push_back(*sub.queue[i].payload);
                if (clear) {
                    for (size_t i = 0; i < count; ++i)
                        pop_front_locked(sub);
                }

                return json{
                    {"success", true},
                    {"subscription_id", id},
                    {"available", static_cast<int64_t>(sub.queue.size())},
                    {"returned", static_cast<int64_t>(events.size())},
                    {"dropped", static_cast<int64_t>(sub.dropped)},
                    {"queued_bytes", static_cast<int64_t>(sub.queued_bytes)},
                    {"events", events},
                };
            }

            bool unsubscribe(const int64_t id) {
                std::lock_guard lock(mutex_);
                prune_expired_locked(Clock::now());
                const auto it = subscriptions_.find(id);
                if (it == subscriptions_.end())
                    return false;
                erase_subscription_locked(it);
                return true;
            }

            json list() {
                const auto now = Clock::now();
                std::lock_guard lock(mutex_);
                prune_expired_locked(now);
                json subscriptions = json::array();
                for (const auto& [id, sub] : subscriptions_) {
                    json types = json::array();
                    for (const auto& type : sub.types)
                        types.push_back(type);
                    subscriptions.push_back({
                        {"subscription_id", id},
                        {"types", types},
                        {"queued", static_cast<int64_t>(sub.queue.size())},
                        {"dropped", static_cast<int64_t>(sub.dropped)},
                        {"max_queue", static_cast<int64_t>(sub.max_queue)},
                        {"queued_bytes", static_cast<int64_t>(sub.queued_bytes)},
                        {"expires_in_ms", std::chrono::duration_cast<std::chrono::milliseconds>(
                                              MCP_EVENT_SUBSCRIPTION_TTL - (now - sub.last_access))
                                              .count()},
                    });
                }

                return json{
                    {"success", true},
                    {"supported_types", mcp_subscription_event_types_json()},
                    {"queued_bytes", static_cast<int64_t>(total_queued_bytes_)},
                    {"max_queued_bytes", static_cast<int64_t>(MAX_MCP_EVENT_TOTAL_QUEUE_BYTES)},
                    {"subscriptions", subscriptions},
                };
            }

        private:
            using Clock = std::chrono::steady_clock;

            struct QueuedEvent {
                std::shared_ptr<const json> payload;
                size_t estimated_bytes = 0;
            };

            struct Subscription {
                std::unordered_set<std::string> types;
                std::deque<QueuedEvent> queue;
                size_t dropped = 0;
                size_t max_queue = 256;
                size_t queued_bytes = 0;
                Clock::time_point last_access = Clock::now();
            };

            std::mutex mutex_;
            std::unordered_map<int64_t, Subscription> subscriptions_;
            size_t total_queued_bytes_ = 0;
            int64_t next_id_ = 1;
            event::ScopedHandler handlers_;

            EventSubscriptionRegistry() {
                register_mcp_event_handlers(
                    handlers_,
                    McpEventStreamKind::SubscriptionQueue,
                    [this](const std::string& type, json payload) {
                        publish(type, std::move(payload));
                    });
                register_mcp_shader_event_handlers(handlers_, [this](const std::string& type, json payload) {
                    publish(type, std::move(payload));
                });
            }

            ~EventSubscriptionRegistry() {
                handlers_ = event::ScopedHandler{};
            }

            void prune_expired_locked(const Clock::time_point now) {
                for (auto it = subscriptions_.begin(); it != subscriptions_.end();) {
                    if (now - it->second.last_access >= MCP_EVENT_SUBSCRIPTION_TTL) {
                        total_queued_bytes_ -= it->second.queued_bytes;
                        it = subscriptions_.erase(it);
                    } else {
                        ++it;
                    }
                }
            }

            void pop_front_locked(Subscription& sub) {
                const size_t bytes = sub.queue.front().estimated_bytes;
                sub.queue.pop_front();
                sub.queued_bytes -= bytes;
                total_queued_bytes_ -= bytes;
            }

            void erase_subscription_locked(
                const std::unordered_map<int64_t, Subscription>::iterator it) {
                total_queued_bytes_ -= it->second.queued_bytes;
                subscriptions_.erase(it);
            }

            void publish(const std::string& type, json payload) {
                const auto timestamp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                              std::chrono::system_clock::now().time_since_epoch())
                                              .count();

                const auto event_payload = std::make_shared<const json>(json{
                    {"type", type},
                    {"timestamp_ms", timestamp_ms},
                    {"data", std::move(payload)},
                });
                size_t estimated_bytes = 0;
                const bool payload_fits =
                    core::add_bounded_json_cost(*event_payload, estimated_bytes, MAX_MCP_EVENT_BYTES);

                std::lock_guard lock(mutex_);
                prune_expired_locked(Clock::now());
                for (auto& [_, sub] : subscriptions_) {
                    if (!sub.types.empty() && !sub.types.contains("*") && !sub.types.contains(type))
                        continue;

                    if (!payload_fits) {
                        ++sub.dropped;
                        continue;
                    }

                    while (!sub.queue.empty() &&
                           (sub.queue.size() >= sub.max_queue ||
                            estimated_bytes > MAX_MCP_EVENT_QUEUE_BYTES - sub.queued_bytes ||
                            estimated_bytes > MAX_MCP_EVENT_TOTAL_QUEUE_BYTES - total_queued_bytes_)) {
                        pop_front_locked(sub);
                        ++sub.dropped;
                    }

                    if (estimated_bytes > MAX_MCP_EVENT_TOTAL_QUEUE_BYTES - total_queued_bytes_) {
                        ++sub.dropped;
                        continue;
                    }

                    sub.queue.push_back(QueuedEvent{
                        .payload = event_payload,
                        .estimated_bytes = estimated_bytes,
                    });
                    sub.queued_bytes += estimated_bytes;
                    total_queued_bytes_ += estimated_bytes;
                }
            }
        };

        [[nodiscard]] lfs::Error crop_role_error(const lfs::ErrorCode code, std::string message) {
            return lfs::make_error({.code = code, .domain = lfs::ErrorDomain::Core, .user_message = message, .detail = std::move(message), .detection = LFS_SOURCE_SITE_CURRENT()});
        }

        [[nodiscard]] lfs::Result<core::NodeId> resolve_role_volume(
            const vis::SceneManager& manager, const json& args, const bool allow_training_roi = false) {
            const auto role_name = args.value("role", std::string{});
            if (role_name != "roi" && role_name != "crop")
                return crop_role_error(lfs::ErrorCode::InvalidArgument, "Crop role must be roi or crop");
            const auto& scene = manager.getScene();
            const core::SceneNode* owner = nullptr;
            if (args.contains("owner_uuid")) {
                const auto uuid = core::Uuid::from_string(args.at("owner_uuid").get<std::string>());
                owner = uuid ? scene.getNodeByUuid(*uuid) : nullptr;
            } else if (args.contains("owner")) {
                owner = scene.getNode(args.at("owner").get<std::string>());
            } else {
                const auto selected = manager.getSelectedNodeIds();
                owner = selected.size() == 1 ? scene.getNodeById(selected.front()) : nullptr;
                if (owner && owner->cropRole())
                    owner = scene.getNodeById(owner->parent_id);
            }
            const bool training_owner = allow_training_roi && role_name == "roi" && owner &&
                                        !scene.getTrainingModelNodeUuid().is_nil() &&
                                        owner->uuid == scene.getTrainingModelNodeUuid();
            if (!owner || (owner->type != core::NodeType::POINTCLOUD && !training_owner))
                return crop_role_error(lfs::ErrorCode::NotFound, "A point cloud owner is required");
            const auto role = role_name == "roi" ? core::CropRole::Primary : core::CropRole::Secondary;
            core::NodeId result = core::NULL_NODE;
            for (const auto child_id : owner->children) {
                const auto* child = scene.getNodeById(child_id);
                if (!child || child->cropRole() != role)
                    continue;
                if (result != core::NULL_NODE)
                    return crop_role_error(lfs::ErrorCode::InvalidArgument, "Crop role is ambiguous for this owner");
                result = child_id;
            }
            if (result == core::NULL_NODE)
                return crop_role_error(lfs::ErrorCode::NotFound, "The requested crop role does not exist");
            return result;
        }

        json role_volume_json(const vis::SceneManager& manager, const core::NodeId id) {
            const auto& scene = manager.getScene();
            const auto* node = scene.getNodeById(id);
            json volume = node_summary_json(scene, *node);
            volume["shape"] = node->cropbox ? "box" : node->ellipsoid ? "ellipsoid"
                                                                      : "polygon";
            const auto components = decompose_transform(vis::scene_coords::nodeVisualizerWorldTransform(scene, id));
            volume["translation"] = vec3_to_json(components.translation);
            volume["rotation"] = vec3_to_json(components.rotation);
            volume["scale"] = vec3_to_json(components.scale);
            if (node->cropbox) {
                volume["min"] = vec3_to_json(node->cropbox->min);
                volume["max"] = vec3_to_json(node->cropbox->max);
                volume["enabled"] = node->cropbox->enabled;
                volume["inverse"] = node->cropbox->inverse;
            } else if (node->ellipsoid) {
                volume["radii"] = vec3_to_json(node->ellipsoid->radii);
                volume["enabled"] = node->ellipsoid->enabled;
                volume["inverse"] = node->ellipsoid->inverse;
            } else if (node->crop_polygon) {
                volume["vertices"] = json::array();
                for (const auto& v : node->crop_polygon->vertices)
                    volume["vertices"].push_back(json::array({v.x, v.y}));
                volume["half_depth"] = node->crop_polygon->half_depth;
                volume["enabled"] = node->crop_polygon->enabled;
                volume["inverse"] = node->crop_polygon->inverse;
            }
            return json{{"success", true}, {"volume", std::move(volume)}};
        }

        [[nodiscard]] lfs::LegacyErrorContext crop_role_legacy_context() {
            return {.code = lfs::ErrorCode::InvalidArgument, .domain = lfs::ErrorDomain::Core, .operation = "Update crop volume", .source = LFS_SOURCE_SITE_CURRENT()};
        }

        [[nodiscard]] lfs::Error crop_role_failure(const lfs::ErrorCode code, std::string message) {
            return crop_role_error(code, std::move(message));
        }

        // Converts the role's volume to the requested shape in place of the old one. Box and ellipsoid
        // convert in place; a polygon replaces the volume, starting from its footprint when no outline is given.
        [[nodiscard]] lfs::Result<core::NodeId> convert_role_volume(
            vis::SceneManager& manager, vis::RenderingManager* rendering, const core::NodeId id,
            const core::NodeType target, std::vector<glm::vec2> vertices, const std::optional<float> half_depth) {
            auto& scene = manager.getScene();
            const auto* node = scene.getNodeById(id);
            if (!node)
                return crop_role_failure(lfs::ErrorCode::NotFound, "Crop volume not found");
            const core::NodeId owner_id = node->parent_id;
            const auto role = node->cropRole().value_or(core::CropRole::Primary);
            if (target == core::NodeType::CROPBOX || target == core::NodeType::ELLIPSOID) {
                auto converted = target == core::NodeType::CROPBOX
                                     ? vis::cap::ensureCropBox(manager, rendering, owner_id, role)
                                     : vis::cap::ensureEllipsoid(manager, rendering, owner_id, role);
                if (!converted)
                    return crop_role_failure(lfs::ErrorCode::InvalidArgument, converted.error());
                return *converted;
            }
            glm::mat4 local = node->local_transform.get();
            float depth = 0.5f;
            if (vertices.empty()) {
                glm::vec3 lo(-0.5f), hi(0.5f);
                if (node->cropbox) {
                    lo = node->cropbox->min;
                    hi = node->cropbox->max;
                } else if (node->ellipsoid) {
                    lo = -node->ellipsoid->radii;
                    hi = node->ellipsoid->radii;
                }
                vertices = {{lo.x, lo.y}, {hi.x, lo.y}, {hi.x, hi.y}, {lo.x, hi.y}};
                depth = 0.5f * (hi.z - lo.z);
                local = local * glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.0f, 0.5f * (lo.z + hi.z)));
            }
            core::CropPolygonData data;
            data.vertices = std::move(vertices);
            data.half_depth = half_depth.value_or(depth);
            data.role = role;
            return vis::cap::createCropPolygon(manager, rendering, owner_id, std::move(data), local);
        }

        // Edits one role's volume as one undo step; returns the volume, which a polygon conversion replaces.
        [[nodiscard]] lfs::Result<core::NodeId> update_role_volume(
            vis::SceneManager& manager, vis::RenderingManager* rendering, core::NodeId id, const json& args) {
            auto& scene = manager.getScene();
            const auto* node = scene.getNodeById(id);
            if (!node)
                return crop_role_failure(lfs::ErrorCode::NotFound, "Crop volume not found");
            const auto* editor = vis::services().editorOrNull();
            // Locks guard every edit, including same-shape updates and outlines.
            if (scene.isNodeEffectivelyLocked(id) || (editor && editor->isToolsDisabled()) || vis::op::operators().hasModalOperator())
                return crop_role_failure(lfs::ErrorCode::PermissionDenied, "Crop volume editing is unavailable");
            if (!args.contains("shape") && !args.contains("min") && !args.contains("max") &&
                !args.contains("radii") && !args.contains("translation") && !args.contains("rotation") &&
                !args.contains("scale") && !args.contains("vertices") && !args.contains("half_depth") &&
                !args.contains("enabled") && !args.contains("inverse"))
                return crop_role_failure(lfs::ErrorCode::InvalidArgument, "No crop volume fields were provided");
            const auto shape = args.value("shape", std::string{});
            if (!shape.empty() && shape != "box" && shape != "ellipsoid" && shape != "polygon")
                return crop_role_failure(lfs::ErrorCode::InvalidArgument, "Shape must be box, ellipsoid or polygon");
            if (shape == "ellipsoid" && node->cropRole() == core::CropRole::Primary)
                return crop_role_failure(lfs::ErrorCode::InvalidArgument, "Ellipsoid is not supported for a training ROI");
            const auto minimum = lfs::from_legacy_expected(optional_vec3_arg(args, "min"), crop_role_legacy_context());
            const auto maximum = lfs::from_legacy_expected(optional_vec3_arg(args, "max"), crop_role_legacy_context());
            const auto radii = lfs::from_legacy_expected(optional_vec3_arg(args, "radii"), crop_role_legacy_context());
            const auto translation = lfs::from_legacy_expected(optional_vec3_arg(args, "translation"), crop_role_legacy_context());
            const auto rotation = lfs::from_legacy_expected(optional_vec3_arg(args, "rotation"), crop_role_legacy_context());
            const auto scale = lfs::from_legacy_expected(optional_vec3_arg(args, "scale"), crop_role_legacy_context());
            for (const auto* value : {&minimum, &maximum, &radii, &translation, &rotation, &scale})
                if (!*value)
                    return (*value).error();
            const auto target = shape.empty()          ? node->type
                                : shape == "box"       ? core::NodeType::CROPBOX
                                : shape == "ellipsoid" ? core::NodeType::ELLIPSOID
                                                       : core::NodeType::CROP_POLYGON;
            if ((target != core::NodeType::CROPBOX && (minimum->has_value() || maximum->has_value())) ||
                (target != core::NodeType::ELLIPSOID && radii->has_value()) ||
                (target != core::NodeType::CROP_POLYGON && (args.contains("vertices") || args.contains("half_depth"))))
                return crop_role_failure(lfs::ErrorCode::InvalidArgument, "Fields do not match the crop shape");
            // Validate the resulting bounds before anything changes, including the side left as it is.
            if (target == core::NodeType::CROPBOX && (minimum->has_value() || maximum->has_value())) {
                if (node->type != core::NodeType::CROPBOX && !(minimum->has_value() && maximum->has_value()))
                    return crop_role_failure(lfs::ErrorCode::InvalidArgument,
                                             "Changing the shape to a box needs both min and max");
                const glm::vec3 proposed_min = minimum->value_or(node->cropbox ? node->cropbox->min : glm::vec3(0.0f));
                const glm::vec3 proposed_max = maximum->value_or(node->cropbox ? node->cropbox->max : glm::vec3(0.0f));
                if (glm::any(glm::lessThanEqual(proposed_max, proposed_min)))
                    return crop_role_failure(lfs::ErrorCode::InvalidArgument,
                                             "Each crop box minimum must be smaller than its maximum");
            }
            if (radii->has_value() && glm::any(glm::lessThanEqual(**radii, glm::vec3(0.0f))))
                return crop_role_failure(lfs::ErrorCode::InvalidArgument, "Ellipsoid radii must be positive");
            std::vector<glm::vec2> vertices;
            if (args.contains("vertices")) {
                if (!args.at("vertices").is_array())
                    return crop_role_failure(lfs::ErrorCode::InvalidArgument, "Vertices must be an array of [x, y]");
                for (const auto& vertex : args.at("vertices")) {
                    if (!vertex.is_array() || vertex.size() != 2 || !vertex.at(0).is_number() || !vertex.at(1).is_number())
                        return crop_role_failure(lfs::ErrorCode::InvalidArgument, "Vertices must be an array of [x, y]");
                    vertices.emplace_back(vertex.at(0).get<float>(), vertex.at(1).get<float>());
                }
                if (!core::crop_polygon::isValidOutline(vertices))
                    return crop_role_failure(lfs::ErrorCode::InvalidArgument, "Invalid crop polygon outline");
            }
            std::optional<float> half_depth;
            if (args.contains("half_depth")) {
                if (!args.at("half_depth").is_number())
                    return crop_role_failure(lfs::ErrorCode::InvalidArgument, "half_depth must be a number");
                half_depth = args.at("half_depth").get<float>();
                if (!core::crop_polygon::isValidHalfDepth(*half_depth))
                    return crop_role_failure(lfs::ErrorCode::InvalidArgument, "Invalid crop polygon half_depth");
            }

            vis::op::TransactionGuard transaction(LOC("tool_defs.crop"));
            if (target != node->type) {
                auto converted = convert_role_volume(manager, rendering, id, target, vertices, half_depth);
                if (!converted)
                    return converted.error();
                id = *converted;
                // The new polygon already has its outline and depth.
                if (target == core::NodeType::CROP_POLYGON) {
                    vertices.clear();
                    half_depth.reset();
                }
            }
            if (target == core::NodeType::CROPBOX) {
                vis::cap::CropBoxUpdate update;
                update.min_bounds = *minimum;
                update.max_bounds = *maximum;
                update.has_inverse = args.contains("inverse");
                update.inverse = args.value("inverse", false);
                update.has_enabled = args.contains("enabled");
                update.enabled = args.value("enabled", false);
                if (update.min_bounds || update.max_bounds || update.has_inverse || update.has_enabled) {
                    if (auto result = lfs::from_legacy_expected(vis::cap::updateCropBox(manager, rendering, id, update),
                                                                crop_role_legacy_context());
                        !result)
                        return result.error();
                }
            } else if (target == core::NodeType::ELLIPSOID) {
                vis::cap::EllipsoidUpdate update;
                update.radii = *radii;
                update.has_inverse = args.contains("inverse");
                update.inverse = args.value("inverse", false);
                update.has_enabled = args.contains("enabled");
                update.enabled = args.value("enabled", false);
                if (update.radii || update.has_inverse || update.has_enabled) {
                    if (auto result = lfs::from_legacy_expected(vis::cap::updateEllipsoid(manager, rendering, id, update),
                                                                crop_role_legacy_context());
                        !result)
                        return result.error();
                }
            } else {
                vis::cap::CropPolygonUpdate update;
                update.half_depth = half_depth;
                update.has_inverse = args.contains("inverse");
                update.inverse = args.value("inverse", false);
                update.has_enabled = args.contains("enabled");
                update.enabled = args.value("enabled", false);
                if (update.half_depth || update.has_inverse || update.has_enabled) {
                    if (auto result = vis::cap::updateCropPolygon(manager, rendering, id, update); !result)
                        return result.error();
                }
                if (!vertices.empty()) {
                    if (auto result = vis::cap::setCropPolygonOutline(manager, rendering, id, std::move(vertices)); !result)
                        return result.error();
                }
            }
            if (*translation || *rotation || *scale) {
                const auto* updated = scene.getNodeById(id);
                if (!updated)
                    return crop_role_failure(lfs::ErrorCode::Internal, "Crop volume not found after the edit");
                if (auto result = lfs::from_legacy_expected(
                        vis::cap::setTransform(manager, {updated->name}, *translation, *rotation, *scale),
                        crop_role_legacy_context());
                    !result)
                    return result.error();
            }
            transaction.commit();
            return id;
        }

    } // namespace

    void register_gui_scene_tools(vis::Visualizer* viewer) {
        assert(viewer);
        auto& registry = ToolRegistry::instance();

        register_generic_gui_operator_tools(registry, viewer);
        register_generic_gui_runtime_tools(registry, viewer);
        register_media_tools(registry);
        register_generic_gui_ui_tools(registry, viewer);
        register_gui_screen_tools(registry, viewer);
        register_gui_node_tools(registry, viewer);

        auto* const viewer_impl = dynamic_cast<vis::VisualizerImpl*>(viewer);
        assert(viewer_impl);
        if (!viewer_impl) {
            LOG_ERROR("GUI-native MCP scene tools require a GUI VisualizerImpl");
            return;
        }

        register_shader_tools(registry, viewer, [viewer_impl] { return viewer_impl->getShaderService(); });

        // --- Scene operations (posted to GUI thread) ---
        registry.register_tool(
            McpTool{
                .name = "camera_selection.start",
                .description = "Start a cancellable camera-group selection job. Blurry visually selects enabled cameras below the sharpness threshold; it does not change training flags.",
                .input_schema = camera_selection_start_input_schema(),
                .metadata = {.category = "scene", .kind = "mutation", .runtime = "gui", .thread_affinity = "gui_thread", .long_running = true, .user_visible = true}},
            [viewer_impl](const json& args) -> json {
                return post_and_wait(viewer_impl, [viewer_impl, args]() -> json {
                    auto* manager = viewer_impl->getSceneManager();
                    auto* gui = viewer_impl->getGuiManager();
                    if (!manager || !gui)
                        return json{{"error", "Scene manager not initialized"}};
                    auto& scene = manager->getScene();
                    const auto operation = args.at("operation").get<std::string>();
                    using Selection = vis::gui::AsyncTaskManager;
                    const auto type = operation == "enable_all"           ? Selection::CameraSelectionOperation::EnableAll
                                      : operation == "disable_all"        ? Selection::CameraSelectionOperation::DisableAll
                                      : operation == "invert"             ? Selection::CameraSelectionOperation::Invert
                                      : operation == "random"             ? Selection::CameraSelectionOperation::Random
                                      : operation == "every_n"            ? Selection::CameraSelectionOperation::EveryN
                                      : operation == "distinct"           ? Selection::CameraSelectionOperation::Distinct
                                      : operation == "blurry"             ? Selection::CameraSelectionOperation::Blurry
                                      : operation == "cropbox_visibility" ? Selection::CameraSelectionOperation::CropBoxVisibility
                                                                          : Selection::CameraSelectionOperation::Random;
                    if (operation != "enable_all" && operation != "disable_all" && operation != "invert" &&
                        operation != "random" && operation != "every_n" && operation != "distinct" && operation != "cropbox_visibility" && operation != "blurry")
                        return mcp::invalid_argument_result("Unsupported camera selection operation", "operation");
                    const auto group_id = scene.getNodeIdByName(args.value("camera_group", ""));
                    const auto* group = scene.getNodeById(group_id);
                    if (!group || group->type != core::NodeType::CAMERA_GROUP)
                        return mcp::invalid_argument_result(LOC("scene.camera_selection_group_required"), "camera_group");
                    int every_n = 2;
                    if (const auto it = args.find("every_n"); it != args.end()) {
                        if (!it->is_number_integer())
                            return mcp::invalid_argument_result(
                                LOC("scene.camera_every_n_invalid"), "every_n");
                        const auto value = it->get<std::int64_t>();
                        if (value < 1 || value > 1'000'000)
                            return mcp::invalid_argument_result(
                                LOC("scene.camera_every_n_invalid"), "every_n");
                        every_n = static_cast<int>(value);
                    }
                    core::NodeId cropbox_id = core::NULL_NODE;
                    if (type == Selection::CameraSelectionOperation::CropBoxVisibility) {
                        cropbox_id = scene.getNodeIdByName(args.value("cropbox", ""));
                        const auto* cropbox = scene.getNodeById(cropbox_id);
                        if (!cropbox || !cropbox->cropbox)
                            return mcp::invalid_argument_result("A valid crop box is required", "cropbox");
                    }
                    const auto handle = gui->asyncTasks().startCameraSelection({.operation = type,
                                                                                .percentage = args.value("percentage", 25.0F),
                                                                                .every_n = every_n,
                                                                                .overlap = args.value("overlap", 65.0F),
                                                                                .coverage = args.value("coverage", 40.0F),
                                                                                .sharpness_threshold = args.value("sharpness_threshold", 10.0),
                                                                                .camera_group_id = group_id,
                                                                                .cropbox_id = cropbox_id});
                    if (!handle)
                        return json{{"error", std::string(handle.error().user_message())}};
                    return json{{"job_id", "camera.selection"}, {"handle", handle->id}, {"operation", operation}};
                });
            });
        registry.register_tool(
            McpTool{
                .name = "camera_group.remove_disabled",
                .description = "Remove disabled direct cameras from a camera group in one undoable operation",
                .input_schema = {.type = "object", .properties = json{{"camera_group", {{"type", "string"}}}}, .required = {"camera_group"}},
                .metadata = {.category = "scene", .kind = "mutation", .runtime = "gui", .thread_affinity = "gui_thread", .destructive = true, .user_visible = true}},
            [viewer_impl](const json& args) -> json {
                return post_and_wait(viewer_impl, [viewer_impl, args]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    const auto group_id = scene_manager->getScene().getNodeIdByName(args.at("camera_group").get<std::string>());
                    const auto* const group = scene_manager->getScene().getNodeById(group_id);
                    if (!group || group->type != core::NodeType::CAMERA_GROUP)
                        return mcp::invalid_argument_result(LOC("scene.camera_selection_group_required"), "camera_group");
                    const auto removal = scene_manager->removeDisabledCamerasWithResult(group_id);
                    if (!removal)
                        return json{{"error", lfs::format_for_developer(removal.error())}};
                    return json{{"removed", *removal}};
                });
            });
        registry.register_tool(
            McpTool{.name = "scene.generate_collision",
                    .description = "Voxelize exactly one selected loaded splat into a new undoable collision node; observe collision.main",
                    .input_schema = {.type = "object", .properties = json{{"voxel_size", {{"type", "number"}}}, {"opacity", {{"type", "number"}}}, {"auto_resolution", {{"type", "boolean"}}}, {"cleanup", {{"type", "boolean"}}}, {"max_gaussian_area", {{"type", "number"}}}}, .required = {}},
                    .metadata = {.category = "scene", .kind = "mutation", .runtime = "gui", .thread_affinity = "gui_thread", .long_running = true, .user_visible = true}},
            [viewer, viewer_impl](const json& args) -> json {
                return post_and_wait(viewer, [viewer_impl, args]() -> json {
                    if (!viewer_impl->getGuiManager())
                        throw std::runtime_error("GUI manager is not initialized");
                    viewer_impl->getGuiManager()->asyncTasks().startCollision({.voxel_size = args.value("voxel_size", .05f), .opacity = args.value("opacity", .1f), .max_gaussian_area = args.value("max_gaussian_area", 0.f), .auto_resolution = args.value("auto_resolution", false), .cleanup = args.value("cleanup", true)});
                    return json{{"job_id", "collision.main"}};
                });
            });
        registry.register_tool(
            McpTool{.name = "scene.export_collision",
                    .description = "Export a collision node UUID to a .voxel.json/.voxel.bin pair or an .obj mesh, chosen by the path suffix; caller approves replacing existing files",
                    .input_schema = {.type = "object", .properties = json{{"uuid", {{"type", "string"}}}, {"path", {{"type", "string"}}}}, .required = {"uuid", "path"}},
                    .metadata = {.category = "scene", .kind = "mutation", .runtime = "gui", .thread_affinity = "gui_thread", .long_running = true, .user_visible = true}},
            [viewer, viewer_impl](const json& args) -> json {
                return post_and_wait(viewer, [viewer_impl, args]() -> json {
                    const auto uuid = core::Uuid::from_string(args.at("uuid").get<std::string>());
                    if (!uuid || !viewer_impl->getGuiManager())
                        throw std::invalid_argument("Invalid collision UUID or unavailable GUI");
                    viewer_impl->getGuiManager()->asyncTasks().startCollisionExport(*uuid, core::utf8_to_path(args.at("path").get<std::string>()));
                    return json{{"job_id", "collision.main"}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.load_ply",
                .description = "Load a splat file for viewing, including SSOG (.ssog, lod-meta.json)",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Path to a splat file or SSOG directory"}}}},
                    .required = {"path"}}},
            [viewer](const json& args) -> json {
                std::filesystem::path path = lfs::core::utf8_to_path(args["path"].get<std::string>());

                auto result = post_and_wait(viewer, [viewer, path]() {
                    return viewer->loadPLY(path);
                });

                if (!result)
                    return json{{"error", result.error()}};

                return json{{"success", true}, {"path", core::path_to_utf8(path)}};
            });

        registry.register_tool(
            McpTool{
                .name = "project_save",
                .description = "Append one explicit generation to the active .licht project",
                .input_schema = {
                    .type = "object",
                    .properties = json::object(),
                    .required = {}},
                .metadata = {
                    .category = "project",
                    .kind = "mutation",
                    .runtime = "gui",
                    .thread_affinity = "gui_thread",
                    .long_running = true,
                    .user_visible = true,
                }},
            [viewer, viewer_impl](const json&) -> json {
                auto before = post_and_wait(
                    viewer, [viewer] {
                        return viewer->projectGetInfo();
                    });
                if (!before) {
                    return project_error_json(
                        before.error());
                }
                if (!before->path) {
                    return project_error_json(
                        lfs::ErrorCode::
                            FailedPrecondition,
                        "The active project has no path.",
                        "Use project_save_as with a .licht destination.");
                }
                const auto expected_path =
                    before->path->lexically_normal();
                auto result = post_render_and_wait(
                    viewer_impl, [viewer] {
                        return viewer->projectSave(
                            true);
                    });
                if (!result) {
                    return project_error_json(
                        result.error());
                }
                auto info =
                    wait_for_project_generation(
                        viewer,
                        before->generation,
                        expected_path, true);
                return info
                           ? project_info_json(*info)
                           : project_error_json(
                                 info.error());
            });

        registry.register_tool(
            McpTool{
                .name = "project_save_as",
                .description = "Save the active project to a new .licht path and bind that path as the master",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{
                                     {"type", "string"},
                                     {"description", "Destination .licht path"}}}},
                    .required = {"path"}},
                .metadata = {
                    .category = "project",
                    .kind = "mutation",
                    .runtime = "gui",
                    .thread_affinity = "gui_thread",
                    .long_running = true,
                    .user_visible = true,
                }},
            [viewer, viewer_impl](const json& args) -> json {
                const bool explicit_destination =
                    !args.at("path").get<std::string>().empty();
                const auto path =
                    core::utf8_to_path(
                        args.at("path")
                            .get<std::string>());
                auto before = post_and_wait(
                    viewer, [viewer] {
                        return viewer->projectGetInfo();
                    });
                if (!before) {
                    return project_error_json(
                        before.error());
                }
                std::error_code path_error;
                const auto expected_path =
                    std::filesystem::absolute(
                        path, path_error)
                        .lexically_normal();
                if (path_error) {
                    return project_error_json(
                        lfs::ErrorCode::
                            InvalidArgument,
                        "The destination path could not be resolved.",
                        path_error.message());
                }
                auto result = post_render_and_wait(
                    viewer_impl, [viewer, viewer_impl, path,
                                  explicit_destination] {
                        return explicit_destination
                                   ? viewer_impl->projectSaveAsExplicit(path, true)
                                   : viewer->projectSaveAs(path, true);
                    });
                if (!result) {
                    return project_error_json(
                        result.error());
                }
                auto info =
                    wait_for_project_generation(
                        viewer,
                        before->generation,
                        expected_path,
                        before->path &&
                            before->path
                                    ->lexically_normal() ==
                                expected_path);
                return info
                           ? project_info_json(*info)
                           : project_error_json(
                                 info.error());
            });

        registry.register_tool(
            McpTool{
                .name = "project_open",
                .description = "Transactionally open a .licht project and return once its interactive shell is ready",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{
                                     {"type", "string"},
                                     {"description", "Existing .licht project path"}}},
                        {"discard_changes", json{{"type", "boolean"}, {"default", false}, {"description", "Explicitly authorize discarding unsaved changes only after the candidate passes Phase A"}}}},
                    .required = {"path"}},
                .metadata = {
                    .category = "project",
                    .kind = "mutation",
                    .runtime = "gui",
                    .thread_affinity = "gui_thread",
                    .long_running = true,
                    .user_visible = true,
                }},
            [viewer](const json& args) -> json {
                const auto path =
                    core::utf8_to_path(
                        args.at("path")
                            .get<std::string>());
                const auto disposition =
                    args.value(
                        "discard_changes", false)
                        ? vis::
                              ProjectSwitchDisposition::
                                  DiscardChanges
                        : vis::
                              ProjectSwitchDisposition::
                                  RequireClean;
                auto result = post_and_wait(
                    viewer,
                    [viewer, path, disposition] {
                        return viewer->projectOpen(
                            path, disposition);
                    });
                if (!result) {
                    return project_error_json(
                        result.error());
                }
                if (*result ==
                    vis::ProjectOpenOutcome::
                        RecoveryPromptPending) {
                    return json{
                        {"status",
                         "recovery_decision_pending"},
                        {"recovery_decision_pending",
                         true},
                    };
                }
                if (*result == vis::ProjectOpenOutcome::Deferred)
                    return json{{"status", "switch_pending"}};
                auto info = post_and_wait(
                    viewer, [viewer] {
                        return viewer->projectGetInfo();
                    });
                return info
                           ? project_info_json(*info)
                           : project_error_json(
                                 info.error());
            });

        registry.register_tool(
            McpTool{
                .name = "project_compact",
                .description = "Verify, compact, and atomically replace the active .licht master",
                .input_schema = {
                    .type = "object",
                    .properties = json::object(),
                    .required = {}},
                .metadata = {
                    .category = "project",
                    .kind = "mutation",
                    .runtime = "gui",
                    .thread_affinity = "gui_thread",
                    .long_running = true,
                    .user_visible = true,
                }},
            [viewer](const json&) -> json {
                auto started = post_and_wait(
                    viewer, [viewer] {
                        return viewer
                            ->projectCompact();
                    });
                if (!started) {
                    return project_error_json(
                        started.error());
                }
                auto info =
                    wait_for_project_write(
                        viewer,
                        "Project compaction");
                return info
                           ? project_info_json(*info)
                           : project_error_json(
                                 info.error());
            });

        registry.register_tool(
            McpTool{
                .name = "project_get_info",
                .description = "Read the active project path, identity, generation, dirty chapters, and hydration state",
                .input_schema = {
                    .type = "object",
                    .properties = json::object(),
                    .required = {}},
                .metadata = {
                    .category = "project",
                    .kind = "query",
                    .runtime = "gui",
                    .thread_affinity = "gui_thread",
                }},
            [viewer](const json&) -> json {
                auto info = post_and_wait(
                    viewer, [viewer] {
                        return viewer->projectGetInfo();
                    });
                return info
                           ? project_info_json(*info)
                           : project_error_json(
                                 info.error());
            });

        mcp::register_shared_scene_tools(mcp::SharedSceneToolBackend{
            .runtime = "gui",
            .thread_affinity = "gui_thread",
            .load_dataset =
                [viewer, viewer_impl](const std::filesystem::path& path,
                                      const core::param::TrainingParameters& params) {
                    auto immediate_params = params;
                    immediate_params.dataset.data_path.clear();
                    return post_and_wait(viewer, [viewer, viewer_impl, params = std::move(immediate_params), path]() -> mcp::SharedSceneToolBackend::LoadDatasetHandler::result_type {
                        // Admission must precede parameter changes and trainer teardown.
                        if (const auto* trainer = viewer_impl->getTrainerManager();
                            trainer && (trainer->hasLiveTrainingThread() || trainer->isTrainingActive() || trainer->isCompletionPending())) {
                            return std::unexpected("Cannot load a dataset while training is active or stopping. Stop training and wait for completion first.");
                        }
                        using DatasetLoad = mcp::SharedSceneToolBackend::DatasetLoad;
                        auto* gui = viewer_impl->getGuiManager();
                        if (gui && gui->asyncTasks().canCancelDatasetImport())
                            return std::unexpected("A synchronized dataset import is already pending.");
                        if (training::is_synchronized_colmap_capture_manifest(path)) {
                            if (!gui || !gui->asyncTasks().queueSynchronizedColmapImport(path, params))
                                return std::unexpected("Could not start synchronized dataset import.");
                            return DatasetLoad::Queued;
                        }
                        viewer->setParameters(params);
                        if (auto loaded = viewer->loadDataset(path); !loaded)
                            return std::unexpected(std::move(loaded).error());
                        return DatasetLoad::Completed;
                    });
                },
            .load_checkpoint =
                [viewer](const std::filesystem::path& path) {
                    return post_and_wait(viewer, [viewer, path]() {
                        return viewer->loadCheckpointForTraining(path);
                    });
                },
            .save_ply =
                [viewer](const std::filesystem::path& path, const bool include_provenance) {
                    return post_and_wait(viewer, [viewer, path, include_provenance]() -> std::expected<void, std::string> {
                        auto& scene = viewer->getScene();
                        auto* model = scene.getTrainingModel();
                        if (!model)
                            return std::unexpected("No model to save");

                        const auto stamp = include_provenance
                                               ? (viewer->getSceneManager()
                                                      ? make_gui_export_stamp(*viewer->getSceneManager())
                                                      : core::make_provenance_stamp())
                                               : core::make_minimal_provenance_stamp();

                        // Copies without the noise infill and cropped with "Crop to ROI at end" on; the model stays whole so
                        // a stopped run can resume.
                        const auto without_noise = core::without_noise_infill(*model);
                        const core::SplatData* exported = without_noise ? &*without_noise : model;
                        std::optional<core::SplatData> cropped;
#if LFS_BUILD_TRAINER
                        const auto* const trainer_manager =
                            viewer->getSceneManager() ? viewer->getSceneManager()->getTrainerManager() : nullptr;
                        if (const auto crop = trainer_manager ? trainer_manager->exportCropBox() : std::nullopt)
                            cropped = training::crop_copy_to_training_cropbox(*exported, *crop);
#endif
                        if (cropped && cropped->size() == 0)
                            return std::unexpected("No splat lies inside the crop box or polygon");

                        io::PlySaveOptions options{.output_path = path, .binary = true, .provenance = stamp};
                        auto result = io::save_ply(cropped ? *cropped : *exported, options);
                        if (!result)
                            return std::unexpected(result.error().message);
                        return {};
                    });
                },
            .start_training =
                [viewer, viewer_impl](const bool overwrite) {
                    // The GUI hop only acknowledges Starting. MCP keeps its
                    // historical start contract by waiting for worker-side
                    // initialization before returning to the caller.
                    auto result = post_and_wait(viewer, [viewer, viewer_impl, overwrite]() {
                        // Overwrite consent follows the training panel: a finished
                        // run is reset to its fresh dataset before Start.
                        if (const auto* const trainer_manager = viewer_impl->getTrainerManager();
                            overwrite && trainer_manager && trainer_manager->isFinished()) {
                            core::events::cmd::ResetTraining{}.emit();
                        }
                        return viewer->startTraining();
                    });
                    if (result) {
                        if (auto initialized = viewer_impl->getTrainerManager()->waitForInitialization();
                            !initialized) {
                            result = std::unexpected(lfs::format_for_developer(initialized.error()));
                        }
                    }
                    return result;
                },
            .render_capture =
                [viewer](std::optional<int> camera_index, int width, int height, bool presented) -> lfs::Result<std::string> {
                // Runs as render work, not plain posted work: the window-crop fallback
                // inside capture_live_viewport_to_base64 needs an active GUI frame.
                if (!camera_index)
                    return capture_after_gui_render(viewer, [viewer, width, height, presented]() -> lfs::Result<std::string> { return capture_live_viewport_to_base64(viewer, width, height, presented); }, true);
                const auto render = [viewer, camera_index, width, height]() -> lfs::Result<std::string> {
                    auto image = render_dataset_camera_to_base64(viewer, *camera_index, width, height);
                    if (!image)
                        return mcp::capture_error(lfs::ErrorCode::Unavailable, image.error());
                    return std::move(*image);
                };
                return draw_with_viewport_shaders(
                    viewer, [viewer](auto draw) { return capture_after_gui_render(viewer, std::move(draw)); }, render,
                    [viewer, camera_index] { return dataset_camera_frame(viewer, *camera_index); }, true);
            },
            .gaussian_count =
                [viewer]() -> std::expected<int64_t, std::string> {
                return post_and_wait(viewer, [viewer]() -> std::expected<int64_t, std::string> {
                    return count_visible_model_gaussians(viewer->getScene());
                });
            },
            .last_training_error =
                [viewer_impl]() -> std::optional<lfs::Error> {
                auto* trainer_manager = viewer_impl->getTrainerManager();
                return trainer_manager ? trainer_manager->lastTrainingError() : std::nullopt;
            }});

        // CommandCenter's generated session.pause/stop only set trainer flags. A
        // checkpoint-installed trainer has no worker yet, so route GUI MCP pause
        // and stop through TrainerManager. session.resume keeps the canResume()
        // guard (resume-only; training.start starts a fresh run) then goes through
        // VisualizerImpl::startTraining so a paused ungranted trainer shares the
        // training.start save-grant gate.
        registry.register_tool(
            McpTool{
                .name = "session.pause",
                .description = "Pause training in the current runtime",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}},
                .metadata = mcp::McpToolMetadata{
                    .category = "training",
                    .kind = "command",
                    .runtime = "gui",
                    .thread_affinity = "gui_thread",
                }},
            [viewer_impl](const json&) -> json {
                auto result = post_and_wait(viewer_impl, [viewer_impl]() -> std::expected<void, std::string> {
                    auto* const trainer_manager = viewer_impl->getTrainerManager();
                    if (!trainer_manager)
                        return std::unexpected("Trainer manager is not initialized");
                    if (!trainer_manager->canPause())
                        return std::unexpected(std::string(trainer_manager->getActionBlockedReason(
                            vis::TrainingAction::Pause)));
                    trainer_manager->pauseTraining();
                    return {};
                });
                if (!result)
                    return json{{"error", result.error()}};
                return json{{"success", true}, {"operation", "session.pause"}};
            });

        registry.register_tool(
            McpTool{
                .name = "session.resume",
                .description = "Resume training in the current runtime",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}},
                .metadata = mcp::McpToolMetadata{
                    .category = "training",
                    .kind = "command",
                    .runtime = "gui",
                    .thread_affinity = "gui_thread",
                }},
            [viewer_impl](const json&) -> json {
                auto result = post_and_wait(viewer_impl, [viewer_impl]() -> std::expected<void, std::string> {
                    auto* const trainer_manager = viewer_impl->getTrainerManager();
                    if (!trainer_manager)
                        return std::unexpected("Trainer manager is not initialized");
                    if (!trainer_manager->canResume())
                        return std::unexpected(std::string(trainer_manager->getActionBlockedReason(
                            vis::TrainingAction::Resume)));
                    return viewer_impl->startTraining();
                });
                if (!result)
                    return json{{"error", result.error()}};
                return json{{"success", true}, {"operation", "session.resume"}};
            });

        registry.register_tool(
            McpTool{
                .name = "session.request_stop",
                .description = "Stop training in the current runtime",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}},
                .metadata = mcp::McpToolMetadata{
                    .category = "training",
                    .kind = "command",
                    .runtime = "gui",
                    .thread_affinity = "gui_thread",
                }},
            [viewer_impl](const json&) -> json {
                auto result = post_and_wait(viewer_impl, [viewer_impl]() -> std::expected<void, std::string> {
                    auto* const trainer_manager = viewer_impl->getTrainerManager();
                    if (!trainer_manager)
                        return std::unexpected("Trainer manager is not initialized");
                    if (!trainer_manager->canStop())
                        return std::unexpected(std::string(trainer_manager->getActionBlockedReason(
                            vis::TrainingAction::Stop)));
                    trainer_manager->stopTraining();
                    return {};
                });
                if (!result)
                    return json{{"error", result.error()}};
                return json{{"success", true}, {"operation", "session.request_stop"}};
            });

        registry.register_tool(
            McpTool{
                .name = "render.view_states",
                .description = "Inspect each visible 3D area's camera, projection, rectangle, render target and published frame generation",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}},
                .metadata = {.category = "render", .kind = "query", .runtime = "gui", .thread_affinity = "gui_thread"}},
            [viewer_impl](const json&) -> json {
                auto result = post_and_wait(viewer_impl, [viewer_impl]() -> std::expected<json, std::string> {
                    auto* rendering = viewer_impl->getRenderingManager();
                    if (!rendering)
                        return std::unexpected("Rendering is not initialized");
                    json views = json::array();
                    for (const auto area : viewer_impl->screens().screen().views()) {
                        const auto target = viewer_impl->findView(area.value);
                        if (!target.valid() || target.size.x <= 0 || target.size.y <= 0 || !rendering->hasViewState(area.value))
                            continue;
                        const auto settings = rendering->settingsForView(area.value);
                        const auto& state = rendering->viewState(area.value);
                        const auto rotation = target.viewport->getRotationMatrix();
                        const auto position = target.viewport->getTranslation();
                        json orientation = json::array();
                        for (int col = 0; col < 3; ++col)
                            for (int row = 0; row < 3; ++row)
                                orientation.push_back(rotation[col][row]);
                        views.push_back({{"id", area.value}, {"active", area.value == rendering->activeViewId()}, {"rect", {target.pos.x, target.pos.y, target.size.x, target.size.y}}, {"position", {position.x, position.y, position.z}}, {"rotation", orientation}, {"orthographic", settings.orthographic}, {"point_cloud", settings.point_cloud_mode}, {"target", state.main_render_target_.value}, {"generation", state.presentedImageGeneration()}, {"image_size", {state.vulkan_viewport_image_size_.x, state.vulkan_viewport_image_size_.y}}});
                    }
                    return json{{"views", views}};
                });
                return result ? *result : json{{"error", result.error()}};
            });

        registry.register_tool(
            McpTool{
                .name = "render.capture_window",
                .description = "Capture the current composited app window, including panels, toolbars, and GUI overlays. Pass panel_id to capture an open native floating panel window instead.",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"width", mcp::capture_size_schema("Optional output width in pixels; preserves aspect ratio when height is omitted")},
                        {"height", mcp::capture_size_schema("Optional output height in pixels; preserves aspect ratio when width is omitted")},
                        {"panel_id", json{{"type", "string"}, {"description", "Optional native floating panel id; the panel must be open and not minimized"}}}},
                    .required = {}},
                .metadata = mcp::McpToolMetadata{
                    .category = "render",
                    .kind = "query",
                    .runtime = "gui",
                    .thread_affinity = "gui_thread",
                }},
            [viewer](const json& args) -> json {
                const int width = args.value("width", 0);
                const int height = args.value("height", 0);

                const auto panel_id = args.value("panel_id", std::string{});
                auto result = [&]() -> lfs::Result<std::string> {
                    if (panel_id.empty())
                        return capture_after_gui_render(viewer, [viewer, width, height]() { return capture_full_window_to_base64(viewer, width, height); }, true);
                    auto promise = std::make_shared<std::promise<lfs::Result<vis::WindowCapture>>>();
                    auto future = promise->get_future();
                    const auto accepted = capture_after_gui_render(viewer, [viewer, panel_id, promise]() -> lfs::Result<bool> {
                        auto* impl = dynamic_cast<vis::VisualizerImpl*>(viewer);
                        auto* gui = impl ? impl->getGuiManager() : nullptr;
                        return gui && gui->requestNativeWindowCapture(panel_id, [promise](auto capture) {
                            promise->set_value(std::move(capture));
                        });
                    });
                    if (!accepted)
                        return accepted.error();
                    if (!*accepted)
                        return mcp::capture_error(lfs::ErrorCode::FailedPrecondition, "Native panel window is unavailable, minimized, or already being captured");
                    if (future.wait_for(std::chrono::seconds(5)) != std::future_status::ready)
                        return mcp::capture_error(lfs::ErrorCode::Unavailable, "Native window capture timed out");
                    auto capture = future.get();
                    if (!capture)
                        return capture.error();
                    return mcp::encode_pixels_to_base64(capture->rgba.data(), capture->width, capture->height, 4, width, height);
                }();
                if (!result)
                    return json{{"error", lfs::core::to_wire_envelope(result.error())}};

                return json{
                    {"success", true},
                    {"mime_type", "image/png"},
                    {"data", *result},
                };
            });

        registry.register_tool(
            McpTool{
                .name = "camera.get",
                .description = "Get the current interactive viewport camera state. Optional `view` selects a 3D view; defaults to the active view.",
                .input_schema = {
                    .type = "object",
                    .properties = json{{"view", json{{"type", "integer"}, {"description", "3D view area id; defaults to the active view"}}}},
                    .required = {}},
                .metadata = mcp::McpToolMetadata{
                    .category = "camera",
                    .kind = "query",
                    .runtime = "gui",
                    .thread_affinity = "gui_thread",
                }},
            [viewer_impl](const json& args) -> json {
                return post_and_wait(viewer_impl, [viewer_impl, args]() -> json {
                    if (args.contains("view") && !args["view"].is_null()) {
                        const auto id = vis::screen::AreaId{args["view"].get<std::uint32_t>()};
                        const auto* space = viewer_impl->screens().view3D(id);
                        if (!space)
                            return json{{"error", "Not a 3D view"}};
                        vis::ViewInfo info;
                        const auto& cam = space->camera.camera;
                        for (int c = 0; c < 3; ++c)
                            for (int r = 0; r < 3; ++r)
                                info.rotation[static_cast<std::size_t>(c * 3 + r)] = cam.R[c][r];
                        info.translation = {cam.t.x, cam.t.y, cam.t.z};
                        info.pivot = {cam.pivot.x, cam.pivot.y, cam.pivot.z};
                        info.width = space->camera.windowSize.x;
                        info.height = space->camera.windowSize.y;
                        info.fov = lfs::rendering::focalLengthToVFov(space->settings.focal_length_mm);
                        info.orthographic = space->settings.orthographic;
                        info.ortho_scale = space->settings.ortho_scale;
                        auto result = view_info_json(info);
                        result["view"] = id.value;
                        return result;
                    }
                    const auto info = vis::get_current_view_info();
                    if (!info)
                        return json{{"error", "Viewport camera bridge is not available"}};
                    return view_info_json(*info);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "camera.set_view",
                .description = "Set the interactive viewport camera by eye/target/up, with optional FOV override. Optional `view` selects a 3D view.",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"view", json{{"type", "integer"}, {"description", "3D view area id; defaults to the active view"}}},
                        {"eye", number_array_schema(3, "Camera eye position [x,y,z]")},
                        {"target", number_array_schema(3, "Camera target/pivot position [x,y,z]")},
                        {"up", number_array_schema(3, "Optional up vector [x,y,z], defaults to [0,1,0]")},
                        {"fov_degrees", json{{"type", "number"}, {"description", "Optional vertical field of view in degrees"}}}},
                    .required = {"eye", "target"}},
                .metadata = mcp::McpToolMetadata{
                    .category = "camera",
                    .kind = "command",
                    .runtime = "gui",
                    .thread_affinity = "gui_thread",
                }},
            [viewer_impl](const json& args) -> json {
                auto view = parse_view_arguments(args);
                if (!view)
                    return mcp::invalid_argument_result(view.error().message, view.error().parameter);

                return post_and_wait(viewer_impl, [viewer_impl, args, view = *view]() -> json {
                    if (args.contains("view") && !args["view"].is_null()) {
                        const auto id = vis::screen::AreaId{args["view"].get<std::uint32_t>()};
                        auto* space = viewer_impl->screens().view3D(id);
                        if (!space)
                            return json{{"error", "Not a 3D view"}};
                        const auto rotation =
                            lfs::rendering::tryMakeVisualizerLookAtRotation(view.eye, view.target, view.up);
                        if (!rotation)
                            return json{{"error", "eye, target and up must form a valid look-at"}};
                        space->camera.setViewMatrix(*rotation, view.eye);
                        space->camera.camera.setPivot(view.target);
                        if (view.fov_degrees)
                            space->settings.focal_length_mm =
                                lfs::rendering::vFovToFocalLength(*view.fov_degrees);
                        if (auto* rendering = viewer_impl->getRenderingManager())
                            rendering->markCameraCut(id.value);
                    } else {
                        apply_view_arguments(view);
                    }

                    const auto info = vis::get_current_view_info();
                    json result = info ? view_info_json(*info) : json{{"success", true}};
                    if (view.fov_degrees) {
                        result["fov_degrees"] = *view.fov_degrees;
                        result["fov_clamped"] = view.fov_was_clamped;
                        if (view.fov_was_clamped)
                            result["warning"] = LOCF("runtime.camera_fov_clamped", *view.fov_degrees);
                    }
                    return result;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "camera.reset",
                .description = "Reset the interactive viewport camera to its saved home position. Optional `view` selects a 3D view.",
                .input_schema = {
                    .type = "object",
                    .properties = json{{"view", json{{"type", "integer"}, {"description", "3D view area id; defaults to the active view"}}}},
                    .required = {}},
                .metadata = mcp::McpToolMetadata{
                    .category = "camera",
                    .kind = "command",
                    .runtime = "gui",
                    .thread_affinity = "gui_thread",
                }},
            [viewer_impl](const json& args) -> json {
                return post_and_wait(viewer_impl, [viewer_impl, args]() -> json {
                    if (args.contains("view") && !args["view"].is_null()) {
                        const auto id = vis::screen::AreaId{args["view"].get<std::uint32_t>()};
                        auto* space = viewer_impl->screens().view3D(id);
                        if (!space)
                            return json{{"error", "Not a 3D view"}};
                        space->camera.camera.resetToHome();
                        if (auto* rendering = viewer_impl->getRenderingManager())
                            rendering->markDirty(vis::DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
                    } else {
                        core::events::cmd::ResetCamera{}.emit();
                    }
                    const auto info = vis::get_current_view_info();
                    if (!info)
                        return json{{"success", true}};
                    return view_info_json(*info);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "camera.list",
                .description = "List dataset camera nodes currently available in the shared GUI scene",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [viewer_impl](const json&) -> json {
                return post_and_wait(viewer_impl, [viewer_impl]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    const auto& scene = scene_manager->getScene();
                    json cameras = json::array();
                    for (const auto* const node : scene.getNodes()) {
                        if (node && node->type == core::NodeType::CAMERA && node->camera)
                            cameras.push_back(camera_node_json(scene, *node));
                    }

                    return json{{"success", true}, {"count", cameras.size()}, {"cameras", cameras}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "camera.go_to_dataset_camera",
                .description = "Move the interactive viewport to a dataset camera by UID or camera node name",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"uid", json{{"type", "integer"}, {"description", "Dataset camera UID"}}},
                        {"node", json{{"type", "string"}, {"description", "Dataset camera node name"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                const std::optional<int> uid = args.contains("uid")
                                                   ? std::optional<int>(args["uid"].get<int>())
                                                   : std::nullopt;
                const auto node_name = optional_string_arg(args, "node");
                if (!uid && !node_name)
                    return json{{"error", "Either 'uid' or 'node' must be provided"}};

                return post_and_wait(viewer_impl, [viewer_impl, uid, node_name]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    const auto& scene = scene_manager->getScene();
                    const core::SceneNode* target = nullptr;
                    if (node_name) {
                        target = scene.getNode(*node_name);
                        if (!target || target->type != core::NodeType::CAMERA || !target->camera)
                            return json{{"error", "Camera node not found: " + *node_name}};
                    } else {
                        for (const auto* const node : scene.getNodes()) {
                            if (node && node->type == core::NodeType::CAMERA && node->camera &&
                                node->camera_uid == *uid) {
                                target = node;
                                break;
                            }
                        }
                        if (!target)
                            return json{{"error", "Camera UID not found: " + std::to_string(*uid)}};
                    }

                    core::events::cmd::GoToCamView{.cam_id = target->camera_uid}.emit();
                    viewer_impl->projectMarkSessionChapterCommitted("VIEW");
                    return json{{"success", true}, {"camera", camera_node_json(scene, *target)}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "history.get",
                .description = "Inspect the shared undo/redo history state",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [viewer_impl](const json&) -> json {
                return post_and_wait(viewer_impl, [viewer_impl]() -> json {
                    return history_json();
                });
            });

        registry.register_tool(
            McpTool{
                .name = "history.list",
                .description = "List the full undo and redo stacks for the shared history service",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [viewer_impl](const json&) -> json {
                return post_and_wait(viewer_impl, [viewer_impl]() -> json {
                    auto payload = history_json();
                    payload["performed"] = "list";
                    return payload;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "history.begin_transaction",
                .description = "Begin a grouped transaction in the shared undo/redo history service",
                .input_schema =
                    {.type = "object",
                     .properties = {{"name", {{"type", "string"}}}},
                     .required = {}}},
            [viewer_impl](const json& args) -> json {
                const auto name = args.contains("name") && args["name"].is_string()
                                      ? args["name"].get<std::string>()
                                      : std::string("MCP Transaction");
                return post_and_wait(viewer_impl, [name]() -> json {
                    vis::op::undoHistory().beginTransaction(name);
                    auto payload = history_json();
                    payload["performed"] = "begin_transaction";
                    return payload;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "history.commit_transaction",
                .description = "Commit the current grouped transaction in the shared undo/redo history service",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [viewer_impl](const json&) -> json {
                return post_and_wait(viewer_impl, []() -> json {
                    if (!vis::op::undoHistory().hasActiveTransaction())
                        return json{{"error", "No active history transaction"}};
                    vis::op::undoHistory().commitTransaction();
                    auto payload = history_json();
                    payload["performed"] = "commit_transaction";
                    return payload;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "history.rollback_transaction",
                .description = "Rollback the current grouped transaction in the shared undo/redo history service",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [viewer_impl](const json&) -> json {
                return post_and_wait(viewer_impl, []() -> json {
                    if (!vis::op::undoHistory().hasActiveTransaction())
                        return json{{"error", "No active history transaction"}};
                    const auto result = vis::op::undoHistory().rollbackTransaction();
                    auto payload = history_json();
                    append_history_result(payload, result);
                    payload["performed"] = "rollback_transaction";
                    return payload;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "history.undo",
                .description = "Undo the most recent shared scene operation",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}},
                .metadata = {.category = "history", .kind = "mutation", .runtime = "gui", .thread_affinity = "gui_thread"}},
            [viewer_impl](const json&) -> json {
                return post_and_wait(viewer_impl, [viewer_impl]() -> json {
                    if (auto* const scene_manager = viewer_impl->getSceneManager())
                        scene_manager->completePendingSelectionCounts();
                    const auto result = vis::op::undoHistory().undo();
                    auto payload = history_json();
                    append_history_result(payload, result);
                    payload["performed"] = "undo";
                    return payload;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "history.redo",
                .description = "Redo the next shared scene operation",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}},
                .metadata = {.category = "history", .kind = "mutation", .runtime = "gui", .thread_affinity = "gui_thread"}},
            [viewer_impl](const json&) -> json {
                return post_and_wait(viewer_impl, [viewer_impl]() -> json {
                    if (auto* const scene_manager = viewer_impl->getSceneManager())
                        scene_manager->completePendingSelectionCounts();
                    const auto result = vis::op::undoHistory().redo();
                    auto payload = history_json();
                    append_history_result(payload, result);
                    payload["performed"] = "redo";
                    return payload;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "history.jump",
                .description = "Apply multiple undo or redo steps to navigate to a shared history state",
                .input_schema =
                    {.type = "object",
                     .properties = {
                         {"stack", {{"type", "string"}, {"enum", json::array({"undo", "redo"})}}},
                         {"count", {{"type", "integer"}, {"minimum", 1}}}},
                     .required = {"stack", "count"}},
                .metadata = {.category = "history", .kind = "mutation", .runtime = "gui", .thread_affinity = "gui_thread"}},
            [viewer_impl](const json& args) -> json {
                const auto stack = args.value("stack", std::string{});
                const auto count = static_cast<size_t>(std::max<int64_t>(1, args.value("count", 1)));
                return post_and_wait(viewer_impl, [viewer_impl, stack, count]() -> json {
                    if (auto* const scene_manager = viewer_impl->getSceneManager())
                        scene_manager->completePendingSelectionCounts();
                    vis::op::HistoryResult result;
                    if (stack == "undo") {
                        result = vis::op::undoHistory().undoMultiple(count);
                    } else if (stack == "redo") {
                        result = vis::op::undoHistory().redoMultiple(count);
                    } else {
                        return json{{"error", "stack must be 'undo' or 'redo'"}};
                    }
                    auto payload = history_json();
                    append_history_result(payload, result);
                    payload["performed"] = "jump";
                    payload["stack"] = stack;
                    payload["requested_count"] = static_cast<int64_t>(count);
                    return payload;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "history.shrink",
                .description = "Offload shared history to CPU and evict cold entries until GPU usage fits the requested budget",
                .input_schema =
                    {.type = "object",
                     .properties = {{"target_gpu_bytes", {{"type", "integer"}, {"minimum", 0}}}},
                     .required = {"target_gpu_bytes"}},
                .metadata = {.category = "history", .kind = "mutation", .runtime = "gui", .thread_affinity = "gui_thread"}},
            [viewer_impl](const json& args) -> json {
                const auto target_gpu_bytes =
                    static_cast<size_t>(std::max<int64_t>(0, args.value("target_gpu_bytes", 0)));
                return post_and_wait(viewer_impl, [target_gpu_bytes]() -> json {
                    vis::op::undoHistory().shrinkToFit(target_gpu_bytes);
                    auto payload = history_json();
                    payload["success"] = true;
                    payload["performed"] = "shrink";
                    payload["target_gpu_bytes"] = static_cast<int64_t>(target_gpu_bytes);
                    return payload;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "render.reconstruction.catalog",
                .description = "List registered viewport scene-reconstruction backends and their backend-specific presets",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [](const json&) -> json {
                json backends = json::array();
                for (const auto& descriptor : vis::sceneUpscalerDescriptors()) {
                    json presets = json::array();
                    for (const auto& preset : descriptor.presets) {
                        presets.push_back(json{
                            {"id", std::string(preset.id)},
                            {"input_scale", preset.input_scale},
                        });
                    }
                    backends.push_back(json{
                        {"id", std::string(descriptor.id)},
                        {"display_name", descriptor.display_name},
                        {"presets", std::move(presets)},
                    });
                }
                return json{{"success", true}, {"backends", std::move(backends)}};
            });

        registry.register_tool(
            McpTool{
                .name = "render.reconstruction.status",
                .description = "Read requested/effective viewport reconstruction, fallback, convergence, and live frame-rate state. Optional `view` selects a 3D view; defaults to the active view.",
                .input_schema = {
                    .type = "object",
                    .properties = json{{"view", json{{"type", "integer"}, {"description", "3D view area id; defaults to the active view"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                return post_and_wait(viewer_impl, [viewer_impl, args]() -> json {
                    auto* const rendering_manager = viewer_impl->getRenderingManager();
                    if (!rendering_manager)
                        return json{{"error", "Rendering manager is not available"}};
                    if (args.contains("view") && !args["view"].is_null()) {
                        const auto view = args["view"].get<std::uint32_t>();
                        if (!viewer_impl->screens().view3D(vis::screen::AreaId{view}) ||
                            !rendering_manager->hasViewState(view))
                            return json{{"error", "Not a 3D view"}};
                        auto result = scene_reconstruction_status_json(*rendering_manager, view);
                        result["view"] = view;
                        return result;
                    }
                    return scene_reconstruction_status_json(*rendering_manager);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "render.reconstruction.sample_frame",
                .description = "Set the interactive camera and wait for the ensuing production viewport frame without capture or readback",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"eye", number_array_schema(3, "Camera eye position [x,y,z]")},
                        {"target", number_array_schema(3, "Camera target/pivot position [x,y,z]")},
                        {"up", number_array_schema(3, "Optional up vector [x,y,z], defaults to [0,1,0]")},
                        {"fov_degrees", json{{"type", "number"}, {"description", "Optional vertical field of view in degrees"}}}},
                    .required = {"eye", "target"}},
                .metadata = mcp::McpToolMetadata{
                    .category = "render",
                    .kind = "mutation",
                    .runtime = "gui",
                    .thread_affinity = "gui_thread",
                    .user_visible = false,
                }},
            [viewer_impl](const json& args) -> json {
                auto view = parse_view_arguments(args);
                if (!view)
                    return mcp::invalid_argument_result(view.error().message, view.error().parameter);

                const auto started_at = std::chrono::steady_clock::now();
                auto applied = post_and_wait(viewer_impl, [view = *view]() -> json {
                    apply_view_arguments(view);
                    return json{{"success", true}};
                });
                if (applied.contains("error"))
                    return applied;

                return post_render_and_wait(viewer_impl, [viewer_impl, started_at]() -> json {
                    auto* const rendering_manager = viewer_impl->getRenderingManager();
                    if (!rendering_manager)
                        return json{{"error", "Rendering manager is not available"}};

                    auto result = scene_reconstruction_status_json(*rendering_manager);
                    result["frame_latency_ms"] = std::chrono::duration<double, std::milli>(
                                                     std::chrono::steady_clock::now() - started_at)
                                                     .count();
                    result["timing_scope"] = "camera_mutation_to_post_render_without_readback";
                    return result;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "render.settings.get",
                .description = "Read the current viewport render settings",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [viewer_impl](const json&) -> json {
                return post_and_wait(viewer_impl, []() -> json {
                    const auto settings = vis::get_render_settings();
                    if (!settings)
                        return json{{"error", "Render settings bridge is not available"}};
                    return render_settings_json(*settings);
                });
            });

        json scene_upscaler_backend_enum = json::array();
        json scene_upscaler_preset_enum = json::array();
        for (const auto& descriptor : vis::sceneUpscalerDescriptors()) {
            scene_upscaler_backend_enum.push_back(std::string(descriptor.id));
            for (const auto& preset : descriptor.presets) {
                const std::string preset_id(preset.id);
                if (std::find(scene_upscaler_preset_enum.begin(),
                              scene_upscaler_preset_enum.end(),
                              preset_id) == scene_upscaler_preset_enum.end()) {
                    scene_upscaler_preset_enum.push_back(preset_id);
                }
            }
        }

        registry.register_tool(
            McpTool{
                .name = "render.settings.set",
                .description = "Update one or more viewport render settings",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"focal_length_mm", json{{"type", "number"}}},
                        {"depth_of_field", json{{"type", "boolean"}}},
                        {"focus_distance", json{{"type", "number"}}},
                        {"aperture_fstop", json{{"type", "number"}}},
                        {"lens_scene_units_per_meter", json{{"type", "number"}}},
                        {"show_focus_point", json{{"type", "boolean"}}},
                        {"render_scale", json{{"type", "number"}}},
                        {"scene_upscaler", json{{"type", "string"}, {"enum", scene_upscaler_backend_enum}}},
                        {"scene_upscaler_preset", json{{"type", "string"}, {"enum", scene_upscaler_preset_enum}}},
                        {"background_color", number_array_schema(3, "Background RGB color [r,g,b]")},
                        {"environment_mode", json{{"type", "integer"}}},
                        {"environment_map_path", json{{"type", "string"}}},
                        {"environment_exposure", json{{"type", "number"}}},
                        {"environment_rotation_degrees", json{{"type", "number"}}},
                        {"raster_backend", json{{"type", "string"}, {"enum", json::array({"3dgs", "3dgut"})}}},
                        {"transparency_mode", json{{"type", "string"}, {"enum", json::array({"alpha_blend", "stochastic", "steady_splats"})}}},
                        {"stochastic_max_frames", json{{"type", "integer"}, {"minimum", 1}, {"maximum", 1024}}},
                        {"antialiasing", json{{"type", "boolean"}}},
                        {"show_grid", json{{"type", "boolean"}}},
                        {"show_camera_frustums", json{{"type", "boolean"}}},
                        {"hide_disabled_camera_frustums", json{{"type", "boolean"}}},
                        {"point_cloud_mode", json{{"type", "boolean"}}},
                        {vis::RenderSettingsProxy::ISOLATION_PROPERTY, json{{"type", "boolean"}}},
                        {"selection_outline", json{{"type", "boolean"}}},
                        {"selection_outline_holes", json{{"type", "boolean"}}},
                        {"selection_outline_color", json{{"type", "array"}, {"items", json{{"type", "number"}, {"minimum", 0}, {"maximum", 1}}}, {"minItems", 3}, {"maxItems", 3}}},
                        {"selection_outline_opacity", json{{"type", "number"}, {"minimum", 0}, {"maximum", 1}}},
                        {"selection_outline_width", json{{"type", "number"}, {"minimum", 1}, {"maximum", 12}}},
                        {"selection_outline_threshold", json{{"type", "number"}, {"minimum", 0.05}, {"maximum", 0.95}}},
                        {"show_crop_box", json{{"type", "boolean"}}},
                        {"use_crop_box", json{{"type", "boolean"}}},
                        {"show_ellipsoid", json{{"type", "boolean"}}},
                        {"use_ellipsoid", json{{"type", "boolean"}}},
                        {"depth_filter_enabled", json{{"type", "boolean"}, {"description", "Restrict selection to the depth range inside the screen window"}}},
                        {"depth_filter_near", json{{"type", "number"}, {"description", "Near distance of the depth range along the view axis. May be negative in an orthographic view. The filter follows the camera of the active 3D view; selection commands through a dataset camera measure it from that camera"}}},
                        {"depth_filter_far", json{{"type", "number"}, {"description", "Far distance of the depth range along the view axis"}}},
                        {"depth_filter_scale_x", json{{"type", "number"}, {"minimum", 0.05}, {"maximum", 1}, {"description", "Width of the screen window as a fraction of the viewport; 1 for both scales covers the whole viewport"}}},
                        {"depth_filter_scale_y", json{{"type", "number"}, {"minimum", 0.05}, {"maximum", 1}, {"description", "Height of the screen window as a fraction of the viewport"}}},
                        {"depth_filter_offset_x", json{{"type", "number"}, {"minimum", -1}, {"maximum", 1}, {"description", "Horizontal window offset as a fraction of the available travel"}}},
                        {"depth_filter_offset_y", json{{"type", "number"}, {"minimum", -1}, {"maximum", 1}, {"description", "Vertical window offset as a fraction of the available travel"}}},
                        {"hide_outside_depth_box", json{{"type", "boolean"}}},
                        {"depth_filter_viz_mode", json{{"type", "integer"}, {"minimum", 0}, {"maximum", 2}}},
                        {"gt_comparison_actual_size", json{{"type", "boolean"}}},
                        {"mesh_wireframe", json{{"type", "boolean"}}},
                        {"mesh_wireframe_width", json{{"type", "number"}}},
                        {"mesh_wireframe_color", number_array_schema(3, "Mesh wireframe RGB color [r,g,b]")},
                        {"mesh_light_intensity", json{{"type", "number"}, {"description", "Directional light intensity for PBR meshes"}}},
                        {"mesh_ambient", json{{"type", "number"}, {"description", "Ambient light factor for PBR meshes"}}},
                        {"mesh_light_dir", number_array_schema(3, "Directional light direction vector [x,y,z] for PBR meshes")},
                        {"mesh_backface_culling", json{{"type", "boolean"}}},
                        {"mesh_shadow_enabled", json{{"type", "boolean"}}},
                        {"mesh_shadow_resolution", json{{"type", "integer"}, {"minimum", 256}, {"maximum", 8192}}},
                        {"ppisp_exposure", json{{"type", "number"}}},
                        {"ppisp", json{{"type", "object"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                return post_and_wait(viewer_impl, [viewer_impl, args]() -> json {
                    auto settings = vis::get_render_settings();
                    if (!settings)
                        return json{{"error", "Render settings bridge is not available"}};

                    if (auto result = apply_render_settings_patch(args, *settings); !result)
                        return json{{"error", result.error()}};

                    try {
                        vis::update_render_settings(
                            *settings,
                            {.scene_upscaler_explicit = args.contains("scene_upscaler"),
                             .scene_upscaler_preset_explicit = args.contains("scene_upscaler_preset")});
                    } catch (const std::invalid_argument& error) {
                        return mcp::invalid_argument_result(error.what(), "environment_map_path");
                    }
                    // The selection tool keeps the depth range and writes it back on its next
                    // update, so it takes the new state here.
                    if (touches_depth_filter(args)) {
                        if (auto* const selection_tool = viewer_impl->getSelectionTool()) {
                            const bool enabled = settings->depth_filter_enabled;
                            if (contains_any(args, kDepthFilterRangeKeys)) {
                                const auto range = depth_filter_range(*settings);
                                selection_tool->setDepthFilterRange(enabled, range.depth_near, range.depth_far);
                            } else if (args.contains("depth_filter_enabled")) {
                                selection_tool->setDepthFilterEnabled(enabled);
                            }
                            // An inactive tool keeps its state to itself. Selection commands read the view.
                            if (!selection_tool->isEnabled() && selection_tool->isDepthFilterEnabled() == enabled)
                                selection_tool->syncDepthFilterToRenderSettings();
                        }
                    }
                    if (args.size() != 1 || !vis::RenderSettingsProxy::isViewportOnly(args.begin().key()))
                        viewer_impl->projectMarkSessionChapterCommitted("VIEW");

                    auto* const scene_manager = viewer_impl->getSceneManager();
                    auto* const rendering_manager = viewer_impl->getRenderingManager();
                    if (args.contains("show_crop_box") || args.contains("use_crop_box")) {
                        if (!scene_manager)
                            return json{{"error", "Legacy crop box render settings require a scene"}};
                        auto cropbox_id = resolve_legacy_render_cropbox_id(*scene_manager);
                        if (!cropbox_id)
                            return json{{"error", cropbox_id.error()}};

                        vis::cap::CropBoxUpdate update;
                        update.has_show = args.contains("show_crop_box");
                        update.show = update.has_show ? args["show_crop_box"].get<bool>() : false;
                        update.has_use = args.contains("use_crop_box");
                        update.use = update.has_use ? args["use_crop_box"].get<bool>() : false;
                        if (auto result = vis::cap::updateCropBox(*scene_manager, rendering_manager, *cropbox_id, update);
                            !result) {
                            return json{{"error", result.error()}};
                        }
                    }
                    if (args.contains("show_ellipsoid") || args.contains("use_ellipsoid")) {
                        if (!scene_manager)
                            return json{{"error", "Legacy ellipsoid render settings require a scene"}};
                        auto ellipsoid_id = resolve_legacy_render_ellipsoid_id(*scene_manager);
                        if (!ellipsoid_id)
                            return json{{"error", ellipsoid_id.error()}};

                        vis::cap::EllipsoidUpdate update;
                        update.has_show = args.contains("show_ellipsoid");
                        update.show = update.has_show ? args["show_ellipsoid"].get<bool>() : false;
                        update.has_use = args.contains("use_ellipsoid");
                        update.use = update.has_use ? args["use_ellipsoid"].get<bool>() : false;
                        if (auto result = vis::cap::updateEllipsoid(*scene_manager, rendering_manager, *ellipsoid_id, update);
                            !result) {
                            return json{{"error", result.error()}};
                        }
                    }

                    const auto updated = vis::get_render_settings();
                    if (!updated)
                        return json{{"success", true}};
                    return render_settings_json(*updated);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "training.params.get",
                .description = "Read the training parameters for the next run, with type, range, options and whether each is advanced or applies live",
                .input_schema = {
                    .type = "object",
                    .properties = json{{"advanced_only", json{{"type", "boolean"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                const bool advanced_only = args.value("advanced_only", false);
                return post_and_wait(viewer_impl, [viewer_impl, advanced_only]() -> json {
                    auto* const params = viewer_impl->getParameterManager();
                    if (!params)
                        return json{{"error", "Training parameters are not available"}};
                    return optimization_params_json(params->copyActiveParams(), advanced_only, viewer_impl->getTrainerManager());
                });
            });

        registry.register_tool(
            McpTool{
                .name = "training.params.set",
                .description = "Set training parameters by id, e.g. {\"values\": {\"thin_structure_weight\": 1.0}}. Options are passed by name. Live-update parameters also change a running training",
                .input_schema = {
                    .type = "object",
                    .properties = json{{"values", json{{"type", "object"}}}},
                    .required = {"values"}}},
            [viewer_impl](const json& args) -> json {
                if (!args.contains("values") || !args["values"].is_object() || args["values"].empty())
                    return json{{"error", "values must be a non-empty object of parameter ids"}};
                const json values = args["values"];
                return post_and_wait(viewer_impl, [viewer_impl, values]() -> json {
                    auto* const params = viewer_impl->getParameterManager();
                    if (!params)
                        return json{{"error", "Training parameters are not available"}};
                    auto& registry = core::prop::PropertyRegistry::instance();

                    struct Change {
                        core::prop::PropertyMeta meta;
                        std::any value;
                    };
                    std::vector<Change> changes;
                    std::optional<std::string> strategy;
                    for (const auto& [id, value] : values.items()) {
                        auto meta = registry.get_property("optimization", id);
                        if (!meta || !meta->setter)
                            return json{{"error", "Unknown training parameter: " + id}};
                        if (meta->is_readonly())
                            return json{{"error", "Training parameter is read-only: " + id}};
                        if (id == "strategy") {
                            if (!value.is_string() || core::param::canonical_strategy_name(value.get<std::string>()).empty())
                                return json{{"error", "strategy must be 'mcmc', 'mrnf', or 'igs+'"}};
                            strategy = std::string(core::param::canonical_strategy_name(value.get<std::string>()));
                            continue;
                        }
                        auto converted = optimization_value_from_json(*meta, value);
                        if (!converted)
                            return json{{"error", converted.error().user_message()}};
                        if (auto* trainer = viewer_impl->getTrainerManager(); trainer && trainer->isFixedTemporalProperty(id)) {
                            if (std::any_cast<bool>(*converted))
                                return json{{"error", std::string(LOC("training.parameters_rejected")) + " " + core::prop::property_display_name(*meta)}};
                            continue;
                        }
                        changes.push_back({std::move(*meta), std::move(*converted)});
                    }

                    if (strategy) {
                        const auto* trainer = viewer_impl->getTrainerManager();
                        if (trainer && !trainer->canChangeStrategy(*strategy))
                            return json{{"error", LOC("training.reset_before_strategy_change")}};
                    }
                    if (const auto* trainer = viewer_impl->getTrainerManager(); trainer) {
                        auto ref = core::prop::PropertyObjectRef::cpp(&params->getActiveParams());
                        for (const auto& change : changes) {
                            if (change.meta.id == "iterations" &&
                                trainer->rejectsIterationLimit(std::any_cast<size_t>(change.value))) {
                                return json{{"error", LOC("training.iterations_must_exceed_current")}};
                            }
                            if (change.meta.needs_restart()) {
                                auto current_val = change.meta.getter(ref);
                                if (!trainer->canChangeProperty(change.meta, current_val, change.value)) {
                                    return json{{"error", LOCF("training.reset_before_param_change", core::prop::property_display_name(change.meta))}};
                                }
                            }
                        }
                    }
                    const auto before = params->copyActiveParams();
                    const auto* const trainer = viewer_impl->getTrainerManager();
                    const bool manual_temporal_edit = trainer && trainer->isTemporalTraining() &&
                                                      std::ranges::any_of(changes, [](const Change& change) { return change.meta.id == "iterations"; });
                    const std::string_view manual_temporal_strategy =
                        strategy ? std::string_view(*strategy) : std::string_view(params->getActiveStrategy());
                    std::vector<std::any> previous;
                    previous.reserve(changes.size());
                    try {
                        params->modifyActiveParams([&](auto& active) {
                            auto candidate = strategy ? params->getCurrentParams(*strategy) : active;
                            if (strategy && *strategy == core::param::kStrategyIGSPlus)
                                candidate.gut = false;
                            auto ref = core::prop::PropertyObjectRef::cpp(&candidate);
                            for (const auto& change : changes) {
                                previous.push_back(change.meta.getter(ref));
                                change.meta.setter(ref, change.value);
                            }
                            if (auto error = candidate.validate(); !error.empty())
                                throw std::invalid_argument(error);
                            if (const auto* trainer = viewer_impl->getTrainerManager()) {
                                if (auto error = trainer->validateTemporalOptimizationEdit(candidate); !error.empty())
                                    throw std::invalid_argument(error);
                            }
                            if (strategy)
                                params->setActiveStrategy(*strategy);
                            params->getActiveParams() = std::move(candidate);
                        },
                                                   manual_temporal_edit ? std::optional<std::string_view>{manual_temporal_strategy} : std::nullopt);
                    } catch (const std::invalid_argument& rejection) {
                        return json{{"error", rejection.what()}};
                    }
                    if (strategy)
                        registry.notify("optimization", "strategy", before.strategy, *strategy);
                    for (size_t i = 0; i < changes.size(); ++i)
                        registry.notify("optimization", changes[i].meta.id, previous[i], changes[i].value);

                    auto result = optimization_params_json(params->copyActiveParams(), false, viewer_impl->getTrainerManager());
                    result["success"] = true;
                    return result;
                });
            });

        registry.register_tool(
            McpTool{
                .name = "dataset.get_info",
                .description = "Inspect the current dataset/training scene metadata",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [viewer_impl](const json&) -> json {
                return post_and_wait(viewer_impl, [viewer_impl]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    return dataset_info_json(*scene_manager);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.set_node_visibility",
                .description = "Show or hide a scene node using the same command path as the UI",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"name", json{{"type", "string"}, {"description", "Node name"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Durable node UUID; wins over name"}}},
                        {"visible", json{{"type", "boolean"}, {"description", "Whether the node should be visible"}}}},
                    .required = {"visible"}}},
            [viewer_impl](const json& args) -> json {
                const bool visible = args["visible"].get<bool>();

                return post_and_wait(viewer_impl, [viewer_impl, args, visible]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    const auto& scene = scene_manager->getScene();
                    const auto resolved = resolve_node_reference(scene, args);
                    if (!resolved)
                        return json{{"error", resolved.error().message}};
                    const auto* const node = *resolved;

                    core::events::cmd::SetNodeVisibilityById{
                        .node_id = node->id,
                        .visible = visible}
                        .emit();
                    if (const auto* const updated = scene.getNodeById(node->id))
                        return json{{"success", true}, {"node", node_summary_json(scene, *updated)}};
                    return json{{"success", true}, {"name", node->name}, {"visible", visible}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.set_node_locked",
                .description = "Lock or unlock a scene node for editing",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"name", json{{"type", "string"}, {"description", "Node name"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Durable node UUID; wins over name"}}},
                        {"locked", json{{"type", "boolean"}, {"description", "Whether the node should be locked"}}}},
                    .required = {"locked"}}},
            [viewer_impl](const json& args) -> json {
                const bool locked = args["locked"].get<bool>();

                return post_and_wait(viewer_impl, [viewer_impl, args, locked]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    const auto& scene = scene_manager->getScene();
                    const auto resolved = resolve_node_reference(scene, args);
                    if (!resolved)
                        return json{{"error", resolved.error().message}};
                    const std::string name = (*resolved)->name;

                    core::events::cmd::SetNodeLocked{.name = name, .locked = locked}.emit();
                    if (const auto* const node = scene.getNode(name))
                        return json{{"success", true}, {"node", node_summary_json(scene, *node)}};
                    return json{{"success", true}, {"name", name}, {"locked", locked}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.rename_node",
                .description = "Rename a scene node",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"old_name", json{{"type", "string"}, {"description", "Current node name"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Durable node UUID; wins over old_name"}}},
                        {"new_name", json{{"type", "string"}, {"description", "New node name"}}}},
                    .required = {"new_name"}}},
            [viewer_impl](const json& args) -> json {
                const std::string new_name = args["new_name"].get<std::string>();

                return post_and_wait(viewer_impl, [viewer_impl, args, new_name]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    const auto& scene = scene_manager->getScene();
                    const auto resolved = resolve_node_reference(scene, args, "old_name", "uuid");
                    if (!resolved)
                        return json{{"error", resolved.error().message}};
                    const auto* const node = *resolved;

                    core::events::cmd::RenameNodeById{.node_id = node->id, .new_name = new_name}.emit();
                    if (const auto* const updated = scene.getNodeById(node->id);
                        updated && updated->name == new_name)
                        return json{{"success", true}, {"node", node_summary_json(scene, *updated)}};
                    return json{{"error", "Rename did not produce a node named: " + new_name}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.reparent_node",
                .description = "Reparent a scene node under another node or move it to the root",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"name", json{{"type", "string"}, {"description", "Node to move"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Durable node UUID; wins over name"}}},
                        {"parent", json{{"type", "string"}, {"description", "New parent node; omit or null for root"}}},
                        {"parent_uuid", json{{"type", "string"}, {"description", "Durable parent UUID; wins over parent"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                return post_and_wait(viewer_impl, [viewer_impl, args]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    const auto& scene = scene_manager->getScene();
                    const auto resolved = resolve_node_reference(scene, args);
                    if (!resolved)
                        return json{{"error", resolved.error().message}};
                    const auto* const node = *resolved;
                    const std::string name = node->name;
                    core::NodeId parent_id = core::NULL_NODE;
                    if ((args.contains("parent_uuid") && !args["parent_uuid"].is_null()) ||
                        (args.contains("parent") && !args["parent"].is_null())) {
                        const auto parent = resolve_node_reference(scene, args, "parent", "parent_uuid");
                        if (!parent)
                            return json{{"error", parent.error().message}};
                        parent_id = (*parent)->id;
                    }

                    core::events::cmd::ReparentNodeById{
                        .node_id = node->id,
                        .new_parent_id = parent_id}
                        .emit();
                    if (const auto* const updated = scene.getNodeById(node->id);
                        updated && updated->parent_id == parent_id)
                        return json{{"success", true}, {"node", node_summary_json(scene, *updated)}};
                    if (scene.getNodeById(node->id))
                        return json{{"error", "Reparent did not move node: " + name}};
                    return json{{"error", "Node disappeared after reparent: " + name}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.add_group",
                .description = "Create a new empty group node",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"name", json{{"type", "string"}, {"description", "Requested group name"}}},
                        {"parent", json{{"type", "string"}, {"description", "Optional parent node name"}}},
                        {"parent_uuid", json{{"type", "string"}, {"description", "Optional durable parent UUID; wins over parent"}}}},
                    .required = {"name"}}},
            [viewer_impl](const json& args) -> json {
                const std::string name = args["name"].get<std::string>();

                return post_and_wait(viewer_impl, [viewer_impl, args, name]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    const auto& scene = scene_manager->getScene();
                    core::NodeId parent_id = core::NULL_NODE;
                    if ((args.contains("parent_uuid") && !args["parent_uuid"].is_null()) ||
                        (args.contains("parent") && !args["parent"].is_null())) {
                        const auto parent = resolve_node_reference(scene, args, "parent", "parent_uuid");
                        if (!parent)
                            return json{{"error", parent.error().message}};
                        parent_id = (*parent)->id;
                    }

                    std::unordered_set<std::string> before;
                    for (const auto* const node : scene.getNodes()) {
                        if (node)
                            before.insert(node->name);
                    }

                    core::events::cmd::AddGroupByParentId{.name = name, .parent_id = parent_id}.emit();

                    for (const auto* const node : scene.getNodes()) {
                        if (node && node->type == core::NodeType::GROUP && !before.contains(node->name))
                            return json{{"success", true}, {"node", node_summary_json(scene, *node)}};
                    }

                    return json{{"error", "Group creation did not add a new group node"}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.duplicate_node",
                .description = "Duplicate a scene node and its descendants",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"name", json{{"type", "string"}, {"description", "Node to duplicate"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Durable node UUID; wins over name"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                return post_and_wait(viewer_impl, [viewer_impl, args]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    const auto& scene = scene_manager->getScene();
                    const auto resolved = resolve_node_reference(scene, args);
                    if (!resolved)
                        return json{{"error", resolved.error().message}};
                    const auto* const node = *resolved;

                    std::unordered_set<std::string> before;
                    for (const auto* const node : scene.getNodes()) {
                        if (node)
                            before.insert(node->name);
                    }

                    core::events::cmd::DuplicateNodeById{.node_id = node->id}.emit();

                    SceneNodeCounts counts(scene);
                    json nodes = json::array();
                    for (const auto* const node : scene.getNodes()) {
                        if (node && !before.contains(node->name))
                            nodes.push_back(node_summary_json(scene, *node, &counts));
                    }

                    if (nodes.empty())
                        return json{{"error", "Node duplication did not add any nodes"}};
                    return json{{"success", true}, {"count", nodes.size()}, {"nodes", nodes}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.merge_group",
                .description = "Merge the splat children of a group into a single splat node",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"name", json{{"type", "string"}, {"description", "Group node to merge"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Durable group UUID; wins over name"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                return post_and_wait(viewer_impl, [viewer_impl, args]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    const auto& scene = scene_manager->getScene();
                    const auto resolved = resolve_node_reference(scene, args);
                    if (!resolved)
                        return json{{"error", resolved.error().message}};
                    const auto* const group = *resolved;
                    const std::string name = group->name;
                    if (group->type != core::NodeType::GROUP)
                        return json{{"error", "Node is not a group: " + name}};

                    core::events::cmd::MergeGroupById{.node_id = group->id}.emit();

                    if (const auto* const merged = scene.getNode(name);
                        merged && merged->type == core::NodeType::SPLAT)
                        return json{{"success", true}, {"node", node_summary_json(scene, *merged)}};

                    return json{{"error", "Group merge did not create a merged node"}};
                });
            });

        register_gui_operator_tool(
            registry, viewer_impl,
            GuiOperatorToolBinding{
                .tool_name = "scene.delete_node",
                .operator_id = vis::op::BuiltinOp::Delete,
                .category = "scene",
                .description = "Delete a scene node, optionally keeping its children attached to the parent",
                .destructive = true,
                .prepare = prepare_delete_operator,
                .on_success = delete_operator_result,
            });

        registry.register_tool(
            McpTool{
                .name = "scene.export_ply",
                .description = "Start an asynchronous export of one or more scene nodes to PLY",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Destination file path"}}},
                        {"node", json{{"type", "string"}, {"description", "Optional node name"}}},
                        {"nodes", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional list of node names"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Optional durable node UUID; wins over node"}}},
                        {"uuids", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional durable node UUIDs; win over nodes"}}},
                        {"sh_degree", json{{"type", "integer"}, {"description", "Optional SH degree to keep in the export"}}},
                        {"include_provenance", json{{"type", "boolean"}, {"description", "When true (default), write a full provenance stamp; when false, write a minimal build stamp (app version + build commit)"}}},
                        {"apply_modifiers", json{{"type", "boolean"}, {"default", true}, {"description", "Export the evaluated Node Editor payload; false exports the stored payload"}}}},
                    .required = {"path"}}},
            [viewer_impl](const json& args) -> json {
                const std::filesystem::path path = lfs::core::utf8_to_path(args["path"].get<std::string>());
                const auto sh_degree = requested_export_sh_degree(args);
                const bool include_provenance = args.value("include_provenance", true);
                const bool apply_modifiers = args.value("apply_modifiers", true);

                return post_and_wait(viewer_impl, [viewer_impl, args, path, sh_degree, include_provenance, apply_modifiers]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto node_names = resolve_export_nodes(*scene_manager, args);
                    if (!node_names)
                        return json{{"error", node_names.error()}};

                    auto export_result = export_scene_nodes(*scene_manager, *node_names, core::ExportFormat::PLY, path, sh_degree, include_provenance, apply_modifiers);
                    if (!export_result)
                        return json{{"error", export_result.error()}};

                    return with_scene_export_warning(json{
                                                         {"success", true},
                                                         {"started", false},
                                                         {"completed", true},
                                                         {"format", "ply"},
                                                         {"path", core::path_to_utf8(path)},
                                                         {"nodes", *node_names},
                                                     },
                                                     core::ExportFormat::PLY, path, *export_result);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.export_sog",
                .description = "Export scene nodes to SOG and return when the file is written",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Destination file path"}}},
                        {"node", json{{"type", "string"}, {"description", "Optional node name"}}},
                        {"nodes", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional list of node names"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Optional durable node UUID; wins over node"}}},
                        {"uuids", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional durable node UUIDs; win over nodes"}}},
                        {"sh_degree", json{{"type", "integer"}, {"description", "Optional SH degree to keep in the export"}}},
                        {"version", json{{"type", "integer"}, {"default", 3}, {"enum", json::array({2, 3})}, {"description", "SOG format version: 3 (default) or 2 (legacy)"}}},
                        {"include_provenance", json{{"type", "boolean"}, {"description", "When true (default), write a full provenance stamp; when false, write a minimal build stamp (app version + build commit)"}}},
                        {"apply_modifiers", json{{"type", "boolean"}, {"default", true}, {"description", "Export the evaluated Node Editor payload; false exports the stored payload"}}}},
                    .required = {"path"}}},
            [viewer_impl](const json& args) -> json {
                vis::gui::SceneExportOptions options;
                options.sog_version = args.value("version", options.sog_version);
                if (options.sog_version != 2 && options.sog_version != 3)
                    return json{{"error", "SOG version must be 2 or 3"}};
                return perform_managed_scene_export(viewer_impl, args, core::ExportFormat::SOG, "sog", options);
            });

        registry.register_tool(
            McpTool{
                .name = "scene.export_ssog",
                .description = "Export scene nodes to a PlayCanvas multi-LOD SSOG bundle or directory and return when published",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Destination .ssog file or directory (contains lod-meta.json)"}}},
                        {"node", json{{"type", "string"}, {"description", "Optional node name"}}},
                        {"nodes", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional list of node names"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Optional durable node UUID; wins over node"}}},
                        {"uuids", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional durable node UUIDs; win over nodes"}}},
                        {"node_ids", json{{"type", "array"}, {"items", json{{"type", "integer"}}}, {"description", "Optional session-local node IDs"}}},
                        {"lod_levels", json{{"type", "integer"}, {"default", 4}, {"minimum", 1}, {"maximum", 8}}},
                        {"lod_ratio", json{{"type", "number"}, {"default", 0.5}, {"exclusiveMinimum", 0}, {"exclusiveMaximum", 1}}},
                        {"chunk_count_k", json{{"type", "integer"}, {"default", 512}, {"minimum", 1}}},
                        {"chunk_extent", json{{"type", "number"}, {"default", 16.0}, {"minimum", 0.01}}},
                        {"chunk_min_k", json{{"type", "integer"}, {"default", 8}, {"minimum", 0}}},
                        {"kmeans_iterations", json{{"type", "integer"}, {"default", 10}, {"minimum", 1}}},
                        {"version", json{{"type", "integer"}, {"default", 3}, {"enum", json::array({2, 3})}, {"description", "SOG unit format version: 3 (default) or 2 (legacy)"}}},
                        {"sh_degree", json{{"type", "integer"}, {"description", "Optional SH degree to keep in the export"}}},
                        {"include_provenance", json{{"type", "boolean"}, {"description", "When true (default), write a full provenance stamp; when false, write a minimal build stamp (app version + build commit)"}}},
                        {"apply_modifiers", json{{"type", "boolean"}, {"default", true}, {"description", "Export the evaluated Node Editor payload; false exports the stored payload"}}}},
                    .required = {"path"}}},
            [viewer_impl](const json& args) -> json {
                vis::gui::SceneExportOptions options;
                options.sog_version = args.value("version", options.sog_version);
                if (options.sog_version != 2 && options.sog_version != 3)
                    return json{{"error", "SSOG unit version must be 2 or 3"}};
                options.lod_levels = args.value("lod_levels", options.lod_levels);
                options.lod_ratio = args.value("lod_ratio", options.lod_ratio);
                options.chunk_count_k = args.value("chunk_count_k", options.chunk_count_k);
                options.chunk_extent = args.value("chunk_extent", options.chunk_extent);
                options.chunk_min_k = args.value("chunk_min_k", options.chunk_min_k);
                options.kmeans_iterations = args.value("kmeans_iterations", options.kmeans_iterations);
                return perform_managed_scene_export(viewer_impl, args, core::ExportFormat::SSOG, "ssog", options);
            });

        registry.register_tool(
            McpTool{
                .name = "scene.export_spz",
                .description = "Export scene nodes to SPZ and return when the file is written",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Destination file path"}}},
                        {"node", json{{"type", "string"}, {"description", "Optional node name"}}},
                        {"nodes", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional list of node names"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Optional durable node UUID; wins over node"}}},
                        {"uuids", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional durable node UUIDs; win over nodes"}}},
                        {"sh_degree", json{{"type", "integer"}, {"description", "Optional SH degree to keep in the export"}}},
                        {"include_provenance", json{{"type", "boolean"}, {"description", "When true (default), write a full provenance stamp; when false, write a minimal build stamp (app version + build commit)"}}},
                        {"apply_modifiers", json{{"type", "boolean"}, {"default", true}, {"description", "Export the evaluated Node Editor payload; false exports the stored payload"}}}},
                    .required = {"path"}}},
            [viewer_impl](const json& args) -> json {
                return perform_managed_scene_export(viewer_impl, args, core::ExportFormat::SPZ, "spz");
            });

        registry.register_tool(
            McpTool{
                .name = "scene.export_usd",
                .description = "Export scene nodes to USD and return when the file is written",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Destination file path"}}},
                        {"node", json{{"type", "string"}, {"description", "Optional node name"}}},
                        {"nodes", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional list of node names"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Optional durable node UUID; wins over node"}}},
                        {"uuids", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional durable node UUIDs; win over nodes"}}},
                        {"sh_degree", json{{"type", "integer"}, {"description", "Optional SH degree to keep in the export"}}},
                        {"include_provenance", json{{"type", "boolean"}, {"description", "When true (default), write a full provenance stamp; when false, write a minimal build stamp (app version + build commit)"}}},
                        {"apply_modifiers", json{{"type", "boolean"}, {"default", true}, {"description", "Export the evaluated Node Editor payload; false exports the stored payload"}}}},
                    .required = {"path"}}},
            [viewer_impl](const json& args) -> json {
                return perform_managed_scene_export(viewer_impl, args, core::ExportFormat::USD, "usd");
            });

        registry.register_tool(
            McpTool{
                .name = "scene.export_usdz_nurec",
                .description = "Export one or more scene nodes to NuRec USDZ compatible with PLY_to_USD / Omniverse",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Destination .usdz file path"}}},
                        {"node", json{{"type", "string"}, {"description", "Optional node name"}}},
                        {"nodes", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional list of node names"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Optional durable node UUID; wins over node"}}},
                        {"uuids", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional durable node UUIDs; win over nodes"}}},
                        {"sh_degree", json{{"type", "integer"}, {"description", "Optional SH degree to keep in the export"}}},
                        {"include_provenance", json{{"type", "boolean"}, {"description", "When true (default), write a full provenance stamp; when false, write a minimal build stamp (app version + build commit)"}}},
                        {"apply_modifiers", json{{"type", "boolean"}, {"default", true}, {"description", "Export the evaluated Node Editor payload; false exports the stored payload"}}}},
                    .required = {"path"}}},
            [viewer_impl](const json& args) -> json {
                const std::filesystem::path path = lfs::core::utf8_to_path(args["path"].get<std::string>());
                const auto sh_degree = requested_export_sh_degree(args);
                const bool include_provenance = args.value("include_provenance", true);
                const bool apply_modifiers = args.value("apply_modifiers", true);

                return post_and_wait(viewer_impl, [viewer_impl, args, path, sh_degree, include_provenance, apply_modifiers]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto node_names = resolve_export_nodes(*scene_manager, args);
                    if (!node_names)
                        return json{{"error", node_names.error()}};

                    auto export_result = export_scene_nodes(*scene_manager, *node_names, core::ExportFormat::NUREC_USDZ, path, sh_degree, include_provenance, apply_modifiers);

                    if (!export_result)

                        return json{{"error", export_result.error()}};

                    return with_scene_export_warning(json{
                                                         {"success", true},
                                                         {"started", false},
                                                         {"completed", true},
                                                         {"format", "usdz_nurec"},
                                                         {"path", core::path_to_utf8(path)},
                                                         {"nodes", *node_names},
                                                     },
                                                     core::ExportFormat::NUREC_USDZ, path, *export_result);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.export_html",
                .description = "Export scene nodes to a standalone HTML viewer and return when the file is written",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Destination file path"}}},
                        {"node", json{{"type", "string"}, {"description", "Optional node name"}}},
                        {"nodes", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional list of node names"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Optional durable node UUID; wins over node"}}},
                        {"uuids", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional durable node UUIDs; win over nodes"}}},
                        {"sh_degree", json{{"type", "integer"}, {"description", "Optional SH degree to keep in the export"}}},
                        {"include_provenance", json{{"type", "boolean"}, {"description", "When true (default), write a full provenance stamp; when false, write a minimal build stamp (app version + build commit)"}}},
                        {"apply_modifiers", json{{"type", "boolean"}, {"default", true}, {"description", "Export the evaluated Node Editor payload; false exports the stored payload"}}}},
                    .required = {"path"}}},
            [viewer_impl](const json& args) -> json {
                return perform_managed_scene_export(viewer_impl, args, core::ExportFormat::HTML_VIEWER, "html");
            });

        registry.register_tool(
            McpTool{
                .name = "scene.export_rad",
                .description = "Export scene nodes to RAD and return when the file is written",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Destination file path"}}},
                        {"node", json{{"type", "string"}, {"description", "Optional node name"}}},
                        {"nodes", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional list of node names"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Optional durable node UUID; wins over node"}}},
                        {"uuids", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Optional durable node UUIDs; win over nodes"}}},
                        {"sh_degree", json{{"type", "integer"}, {"description", "Optional SH degree to keep in the export"}}},
                        {"include_provenance", json{{"type", "boolean"}, {"description", "When true (default), write a full provenance stamp; when false, write a minimal build stamp (app version + build commit)"}}},
                        {"apply_modifiers", json{{"type", "boolean"}, {"default", true}, {"description", "Export the evaluated Node Editor payload; false exports the stored payload"}}}},
                    .required = {"path"}}},
            [viewer_impl](const json& args) -> json {
                return perform_managed_scene_export(viewer_impl, args, core::ExportFormat::RAD, "rad");
            });

        registry.register_tool(
            McpTool{
                .name = "scene.export_colmap",
                .description = "Write the current scene camera and sparse point cloud transforms to COLMAP sparse files",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"path", json{{"type", "string"}, {"description", "Destination COLMAP sparse directory"}}},
                        {"source_path", json{{"type", "string"}, {"description", "Optional source COLMAP dataset or sparse directory; defaults to the loaded dataset path"}}},
                        {"format", json{{"type", "string"}, {"description", "Output format: auto, binary, or text"}}}},
                    .required = {"path"}}},
            [viewer_impl](const json& args) -> json {
                const std::filesystem::path path = lfs::core::utf8_to_path(args["path"].get<std::string>());
                const auto source_arg = optional_string_arg(args, "source_path");
                const auto format = parse_colmap_write_format(args.value("format", "auto"));

                return post_and_wait(viewer_impl, [viewer_impl, path, source_arg, format]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    std::filesystem::path source_path;
                    std::optional<vis::SceneManager::ColmapExportSource> source;
                    if (source_arg && !source_arg->empty()) {
                        source_path = *source_arg;
                    } else {
                        source = scene_manager->getColmapExportSource();
                        if (!source)
                            return json{{"error", "Loaded scene has no COLMAP export source"}};
                        source_path = scene_manager->getDatasetPath();
                    }
                    if (source_path.empty()) {
                        return json{{"error", "No source COLMAP path provided and no dataset path is loaded"}};
                    }

                    if (auto result = export_colmap_reconstruction_from_scene(
                            *scene_manager, source_path, path, format, source ? &*source : nullptr);
                        !result) {
                        return json{{"error", result.error()}};
                    }

                    return json{
                        {"success", true},
                        {"started", false},
                        {"completed", true},
                        {"format", "colmap"},
                        {"path", core::path_to_utf8(path)},
                        {"source_path", core::path_to_utf8(source_path)},
                    };
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.export_status",
                .description = "Report the status of the managed scene export worker",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [viewer_impl](const json&) -> json {
                return post_and_wait(viewer_impl, [viewer_impl]() -> json {
                    const auto* gui = viewer_impl->getGuiManager();
                    if (!gui || !gui->asyncTasks().isExporting()) {
                        return json{{"success", true}, {"active", false}, {"mode", "synchronous"}, {"stage", "idle"}};
                    }
                    const auto& exports = gui->asyncTasks();
                    return json{{"success", true}, {"active", true}, {"mode", "asynchronous"}, {"stage", exports.getExportStage()}, {"progress", exports.getExportProgress()}, {"path", core::path_to_utf8(exports.getExportPath())}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.export_cancel",
                .description = "Request cancellation of the managed scene export",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [viewer_impl](const json&) -> json {
                return post_and_wait(viewer_impl, [viewer_impl]() -> json {
                    auto* gui = viewer_impl->getGuiManager();
                    if (!gui || !gui->asyncTasks().isExporting())
                        return json{{"error", "Scene export is not running"}};
                    gui->asyncTasks().cancelExport();
                    return json{{"success", true}};
                });
            });

        // --- Selection tools ---

        registry.register_tool(
            McpTool{
                .name = "selection.rect",
                .description = "Select Gaussians inside a screen rectangle",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"x0", json{{"type", "number"}, {"description", "Left edge X coordinate"}}},
                        {"y0", json{{"type", "number"}, {"description", "Top edge Y coordinate"}}},
                        {"x1", json{{"type", "number"}, {"description", "Right edge X coordinate"}}},
                        {"y1", json{{"type", "number"}, {"description", "Bottom edge Y coordinate"}}},
                        {"camera_index", json{{"type", "integer"}, {"minimum", SELECTION_VIEWER_CAMERA_INDEX}, {"description", "-1 = project through the current viewer (default); >= 0 = project through that dataset camera, with x/y in its image pixels; an index past the last camera fails with an error"}}},
                        {"mode", json{{"type", "string"}, {"enum", json::array({"replace", "add", "remove", "intersect"})}, {"description", "Selection mode (default: replace)"}}}},
                    .required = {"x0", "y0", "x1", "y1"}}},
            [viewer_impl](const json& args) -> json {
                const float x0 = args["x0"].get<float>();
                const float y0 = args["y0"].get<float>();
                const float x1 = args["x1"].get<float>();
                const float y1 = args["y1"].get<float>();
                const std::string mode = args.value("mode", "replace");
                const int camera_index = selection_camera_index_from_args(args);

                return post_and_wait(viewer_impl, [viewer_impl, x0, y0, x1, y1, mode, camera_index]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    return selection_command_json(*scene_manager, [&] {
                        return scene_manager->selectRect(x0, y0, x1, y1, mode, camera_index);
                    });
                });
            });

        registry.register_tool(
            McpTool{
                .name = "selection.polygon",
                .description = "Select Gaussians inside a screen polygon",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"points", point_list_schema(3, "Polygon vertices [[x0,y0], [x1,y1], ...]")},
                        {"camera_index", json{{"type", "integer"}, {"minimum", SELECTION_VIEWER_CAMERA_INDEX}, {"description", "-1 = project through the current viewer (default); >= 0 = project through that dataset camera, with x/y in its image pixels; an index past the last camera fails with an error"}}},
                        {"mode", json{{"type", "string"}, {"enum", json::array({"replace", "add", "remove", "intersect"})}, {"description", "Selection mode (default: replace)"}}}},
                    .required = {"points"}}},
            [viewer_impl](const json& args) -> json {
                const auto& points = args["points"];
                const size_t num_vertices = points.size();
                if (num_vertices < 3)
                    return json{{"error", "Polygon requires at least 3 vertices"}};

                std::vector<glm::vec2> vertex_data;
                vertex_data.reserve(num_vertices);
                for (const auto& pt : points) {
                    vertex_data.emplace_back(pt[0].get<float>(), pt[1].get<float>());
                }

                const std::string mode = args.value("mode", "replace");
                const int camera_index = selection_camera_index_from_args(args);

                return post_and_wait(viewer_impl, [viewer_impl, vertex_data = std::move(vertex_data), mode, camera_index]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    return selection_command_json(*scene_manager, [&] {
                        return scene_manager->selectPolygon(vertex_data, mode, camera_index);
                    });
                });
            });

        registry.register_tool(
            McpTool{
                .name = "selection.lasso",
                .description = "Select Gaussians inside a screen-space lasso path",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"points", point_list_schema(3, "Lasso points [[x0,y0], [x1,y1], ...]")},
                        {"camera_index", json{{"type", "integer"}, {"minimum", SELECTION_VIEWER_CAMERA_INDEX}, {"description", "-1 = project through the current viewer (default); >= 0 = project through that dataset camera, with x/y in its image pixels; an index past the last camera fails with an error"}}},
                        {"mode", json{{"type", "string"}, {"enum", json::array({"replace", "add", "remove", "intersect"})}, {"description", "Selection mode (default: replace)"}}}},
                    .required = {"points"}}},
            [viewer_impl](const json& args) -> json {
                const auto& points = args["points"];
                const size_t num_vertices = points.size();
                if (num_vertices < 3)
                    return json{{"error", "Lasso requires at least 3 points"}};

                std::vector<glm::vec2> vertex_data;
                vertex_data.reserve(num_vertices);
                for (const auto& pt : points) {
                    vertex_data.emplace_back(pt[0].get<float>(), pt[1].get<float>());
                }

                const std::string mode = args.value("mode", "replace");
                const int camera_index = selection_camera_index_from_args(args);

                return post_and_wait(viewer_impl, [viewer_impl, vertex_data = std::move(vertex_data), mode, camera_index]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    return selection_command_json(*scene_manager, [&] {
                        return scene_manager->selectLasso(vertex_data, mode, camera_index);
                    });
                });
            });

        registry.register_tool(
            McpTool{
                .name = "selection.ring",
                .description = "Select the front-most Gaussian under a screen point using ring-mode picking",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"x", json{{"type", "number"}, {"description", "X coordinate"}}},
                        {"y", json{{"type", "number"}, {"description", "Y coordinate"}}},
                        {"camera_index", json{{"type", "integer"}, {"minimum", SELECTION_VIEWER_CAMERA_INDEX}, {"description", "-1 = project through the current viewer (default); >= 0 = project through that dataset camera, with x/y in its image pixels; an index past the last camera fails with an error"}}},
                        {"mode", json{{"type", "string"}, {"enum", json::array({"replace", "add", "remove", "intersect"})}, {"description", "Selection mode (default: replace)"}}}},
                    .required = {"x", "y"}}},
            [viewer_impl](const json& args) -> json {
                const float x = args["x"].get<float>();
                const float y = args["y"].get<float>();
                const std::string mode = args.value("mode", "replace");
                const int camera_index = selection_camera_index_from_args(args);

                return post_and_wait(viewer_impl, [viewer_impl, x, y, mode, camera_index]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    return selection_command_json(*scene_manager, [&] {
                        return scene_manager->selectRing(x, y, mode, camera_index);
                    });
                });
            });

        registry.register_tool(
            McpTool{
                .name = "selection.brush",
                .description = "Select Gaussians near a screen point using a brush radius",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"x", json{{"type", "number"}, {"description", "X coordinate"}}},
                        {"y", json{{"type", "number"}, {"description", "Y coordinate"}}},
                        {"radius", json{{"type", "number"}, {"description", "Selection radius in pixels (default: 20)"}}},
                        {"camera_index", json{{"type", "integer"}, {"minimum", SELECTION_VIEWER_CAMERA_INDEX}, {"description", "-1 = project through the current viewer (default); >= 0 = project through that dataset camera, with x/y in its image pixels; an index past the last camera fails with an error"}}},
                        {"mode", json{{"type", "string"}, {"enum", json::array({"replace", "add", "remove", "intersect"})}, {"description", "Selection mode (default: replace)"}}}},
                    .required = {"x", "y"}}},
            [viewer_impl](const json& args) -> json {
                const float x = args["x"].get<float>();
                const float y = args["y"].get<float>();
                const float radius = args.value("radius", 20.0f);
                const std::string mode = args.value("mode", "replace");
                const int camera_index = selection_camera_index_from_args(args);

                return post_and_wait(viewer_impl, [viewer_impl, x, y, radius, mode, camera_index]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    return selection_command_json(*scene_manager, [&] {
                        return scene_manager->selectBrush(x, y, radius, mode, camera_index);
                    });
                });
            });

        registry.register_tool(
            McpTool{
                .name = "selection.click",
                .description = "Alias for selection_brush",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"x", json{{"type", "number"}, {"description", "X coordinate"}}},
                        {"y", json{{"type", "number"}, {"description", "Y coordinate"}}},
                        {"radius", json{{"type", "number"}, {"description", "Selection radius in pixels (default: 20)"}}},
                        {"camera_index", json{{"type", "integer"}, {"minimum", SELECTION_VIEWER_CAMERA_INDEX}, {"description", "-1 = project through the current viewer (default); >= 0 = project through that dataset camera, with x/y in its image pixels; an index past the last camera fails with an error"}}},
                        {"mode", json{{"type", "string"}, {"enum", json::array({"replace", "add", "remove", "intersect"})}, {"description", "Selection mode (default: replace)"}}}},
                    .required = {"x", "y"}}},
            [viewer_impl](const json& args) -> json {
                const float x = args["x"].get<float>();
                const float y = args["y"].get<float>();
                const float radius = args.value("radius", 20.0f);
                const std::string mode = args.value("mode", "replace");
                const int camera_index = selection_camera_index_from_args(args);

                return post_and_wait(viewer_impl, [viewer_impl, x, y, radius, mode, camera_index]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    return selection_command_json(*scene_manager, [&] {
                        return scene_manager->selectBrush(x, y, radius, mode, camera_index);
                    });
                });
            });

        registry.register_tool(
            McpTool{
                .name = "selection.get",
                .description = "Get current selection (returns selected Gaussian indices)",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"max_indices", json{{"type", "integer"}, {"description", "Maximum indices to return (default: 100000)"}}}},
                    .required = {}}},
            [viewer](const json& args) -> json {
                const int max_indices = args.value("max_indices", 100000);

                return post_and_wait(viewer, [viewer, max_indices]() -> json {
                    if (auto* const scene_manager = viewer->getSceneManager())
                        scene_manager->completePendingSelectionCounts();
                    const auto selection = vis::cap::getSelectionSnapshot(viewer->getScene(), max_indices);
                    return json{
                        {"success", true},
                        {"selected_count", selection.selected_count},
                        {"indices", selection.indices},
                        {"truncated", selection.truncated},
                    };
                });
            });

        registry.register_tool(
            McpTool{
                .name = "selection.clear",
                .description = "Clear all selection",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [viewer_impl](const json&) -> json {
                return post_and_wait(viewer_impl, [viewer_impl]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};
                    if (auto result = vis::cap::clearGaussianSelection(*scene_manager); !result)
                        return json{{"error", result.error()}};
                    return json{{"success", true}, {"selected_count", 0}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.list_nodes",
                .description = "List scene nodes visible to the shared GUI scene",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"include_hidden", json{{"type", "boolean"}, {"description", "Include hidden nodes (default: true)"}}},
                        {"include_auxiliary", json{{"type", "boolean"}, {"description", "Include helper nodes like crop boxes, ellipsoids, cameras, and keyframes (default: true)"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                const bool include_hidden = args.value("include_hidden", true);
                const bool include_auxiliary = args.value("include_auxiliary", true);

                return post_and_wait(viewer_impl, [viewer_impl, include_hidden, include_auxiliary]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    const auto& scene = scene_manager->getScene();
                    SceneNodeCounts counts(scene);
                    json nodes = json::array();
                    for (const auto* const node : scene.getNodes()) {
                        if (!node)
                            continue;
                        if (!include_hidden && !scene.isNodeEffectivelyVisible(node->id))
                            continue;
                        if (!include_auxiliary) {
                            switch (node->type) {
                            case core::NodeType::CROPBOX:
                            case core::NodeType::ELLIPSOID:
                            case core::NodeType::CAMERA_GROUP:
                            case core::NodeType::CAMERA:
                            case core::NodeType::IMAGE_GROUP:
                            case core::NodeType::IMAGE:
                            case core::NodeType::KEYFRAME_GROUP:
                            case core::NodeType::KEYFRAME:
                                continue;
                            default:
                                break;
                            }
                        }
                        nodes.push_back(node_summary_json(scene, *node, &counts));
                    }

                    return json{{"success", true}, {"count", nodes.size()}, {"nodes", nodes}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.get_selected_nodes",
                .description = "Get the current shared node selection from the GUI scene",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [viewer_impl](const json&) -> json {
                return post_and_wait(viewer_impl, [viewer_impl]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    const auto& scene = scene_manager->getScene();
                    SceneNodeCounts counts(scene);
                    json nodes = json::array();
                    for (const auto& name : scene_manager->getSelectedNodeNames()) {
                        if (const auto* const node = scene.getNode(name))
                            nodes.push_back(node_summary_json(scene, *node, &counts));
                    }

                    return json{{"success", true}, {"count", nodes.size()}, {"nodes", nodes}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "scene.select_node",
                .description = "Change the shared GUI node selection",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"name", json{{"type", "string"}, {"description", "Node name to select"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Durable node UUID; wins over name"}}},
                        {"mode", json{{"type", "string"}, {"enum", json::array({"replace", "add"})}, {"description", "Selection update mode (default: replace)"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                const std::string mode = args.value("mode", "replace");

                return post_and_wait(viewer_impl, [viewer_impl, args, mode]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    const auto resolved = resolve_node_reference(scene_manager->getScene(), args);
                    if (!resolved)
                        return json{{"error", resolved.error().message}};
                    const std::string name = (*resolved)->name;

                    if (auto result = vis::cap::selectNode(*scene_manager, name, mode); !result)
                        return json{{"error", result.error()}};

                    SceneNodeCounts counts(scene_manager->getScene());
                    json nodes = json::array();
                    for (const auto& selected_name : scene_manager->getSelectedNodeNames()) {
                        if (const auto* const node = scene_manager->getScene().getNode(selected_name))
                            nodes.push_back(node_summary_json(scene_manager->getScene(), *node, &counts));
                    }

                    return json{{"success", true}, {"count", nodes.size()}, {"nodes", nodes}};
                });
            });

        registry.register_tool(
            McpTool{
                .name = "transform.get",
                .description = "Inspect local and world transforms for a node or the current shared node selection",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"node", json{{"type", "string"}, {"description", "Optional node name; defaults to the current selected node(s)"}}},
                        {"uuid", json{{"type", "string"}, {"description", "Optional durable node UUID; wins over node"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                return post_and_wait(viewer_impl, [viewer_impl, args]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    std::optional<std::string> requested_node;
                    if (args.contains("uuid")) {
                        const auto resolved = resolve_node_reference(scene_manager->getScene(), args, "node", "uuid");
                        if (!resolved)
                            return json{{"error", resolved.error().message}};
                        requested_node = (*resolved)->name;
                    } else {
                        requested_node = optional_string_arg(args, "node");
                    }
                    auto targets = resolve_transform_targets(*scene_manager, requested_node);
                    if (!targets)
                        return json{{"error", targets.error()}};

                    json nodes = json::array();
                    for (const auto& name : *targets) {
                        if (const auto* const node = scene_manager->getScene().getNode(name))
                            nodes.push_back(transform_info_json(scene_manager->getScene(), *node));
                    }

                    return json{{"success", true}, {"count", nodes.size()}, {"nodes", nodes}};
                });
            });

        register_gui_operator_tool(
            registry, viewer_impl,
            GuiOperatorToolBinding{
                .tool_name = "transform.set",
                .operator_id = vis::op::BuiltinOp::TransformSet,
                .category = "transform",
                .description = "Set absolute visualizer-world transform components for a node or the current shared node selection",
                .property_overrides = json{
                    {"rotation", rotation_components_schema("Optional visualizer-world XYZ Euler rotation in radians")},
                    {"scale", scale_components_schema("Optional visualizer-world XYZ scale")}},
                .prepare = prepare_transform_set_operator,
                .on_success = transform_operator_result,
            });

        register_gui_operator_tool(
            registry, viewer_impl,
            GuiOperatorToolBinding{
                .tool_name = "transform.translate",
                .operator_id = vis::op::BuiltinOp::TransformTranslate,
                .category = "transform",
                .description = "Translate a node or the current shared node selection in visualizer-world coordinates",
                .required = {"value"},
                .prepare = prepare_transform_operator,
                .on_success = transform_operator_result,
            });

        register_gui_operator_tool(
            registry, viewer_impl,
            GuiOperatorToolBinding{
                .tool_name = "transform.rotate",
                .operator_id = vis::op::BuiltinOp::TransformRotate,
                .category = "transform",
                .description = "Rotate a node or the current shared node selection by visualizer-world XYZ Euler deltas in radians",
                .required = {"value"},
                .property_overrides = json{
                    {"value", rotation_components_schema("Visualizer-world XYZ Euler delta in radians")}},
                .prepare = prepare_transform_operator,
                .on_success = transform_operator_result,
            });

        register_gui_operator_tool(
            registry, viewer_impl,
            GuiOperatorToolBinding{
                .tool_name = "transform.scale",
                .operator_id = vis::op::BuiltinOp::TransformScale,
                .category = "transform",
                .description = "Scale a node or the current shared node selection by visualizer-world XYZ factors",
                .required = {"value"},
                .property_overrides = json{
                    {"value", scale_components_schema("Visualizer-world XYZ scale multiplier")}},
                .prepare = prepare_transform_operator,
                .on_success = transform_operator_result,
            });

        for (const bool solve_scale : {false, true}) {
            json properties{
                {"family", {{"type", "string"}, {"description", "AprilTag family name (default: tag36h11)"}}},
                {"min_views", {{"type", "integer"}, {"description", "Minimum number of camera views per tag (default: 2)"}}},
                {"min_parallax_deg", {{"type", "number"}, {"description", "Minimum ray parallax angle in degrees (default: 1.5)"}}},
                {"max_reprojection_error_px", {{"type", "number"}, {"description", "Maximum reprojection error in pixels (default: 3.0)"}}},
                {"max_hamming", {{"type", "integer"}, {"description", "Maximum corrected bit errors (default: 1)"}}},
                {"min_decision_margin", {{"type", "number"}, {"description", "Minimum detector decision margin (default: 25.0)"}}},
                {"active_cameras_only", {{"type", "boolean"}, {"description", "Scan only training-enabled cameras (default: false)"}}},
                {"max_image_width", {{"type", "integer"}, {"description", "Optional maximum decoded image width in pixels (default: 0)"}}},
            };
            if (solve_scale) {
                properties.update(json{
                    {"constraints", {{"type", "array"}, {"description", "Array of {tag_a, tag_b, distance} constraints in real-world units"}}},
                    {"inlier_relative_threshold", {{"type", "number"}, {"description", "RANSAC relative error threshold (default: 0.02)"}}},
                    {"inlier_absolute_threshold", {{"type", "number"}, {"description", "Optional RANSAC absolute error floor (default: 0.0)"}}},
                    {"min_inliers", {{"type", "integer"}, {"description", "Minimum required inlier constraints (default: 1)"}}},
                    {"min_inlier_ratio", {{"type", "number"}, {"description", "Minimum required inlier ratio (default: 0.5)"}}},
                    {"manifest_path", {{"type", "string"}, {"description", "Optional output file path for calibration manifest JSON"}}},
                    {"apply_to_scene", {{"type", "boolean"}, {"description", "Apply computed scale transform to scene nodes (default: true)"}}},
                    {"targets", {{"type", "array"}, {"items", {{"type", "string"}}}, {"description", "Explicit partial targets; omitted targets scale the complete scene"}}},
                });
            }
            registry.register_tool(
                McpTool{
                    .name = solve_scale ? "transform.scale_by_apriltags" : "transform.detect_apriltags",
                    .description = solve_scale
                                       ? "Start an AprilTag scene calibration job; read results with runtime.job_describe for apriltag.scan"
                                       : "Start an AprilTag detection job; read results with runtime.job_describe for apriltag.scan",
                    .input_schema = {
                        .type = "object",
                        .properties = std::move(properties),
                        .required = solve_scale ? std::vector<std::string>{"constraints"} : std::vector<std::string>{}},
                    .metadata = {
                        .category = "transform",
                        .kind = "mutation",
                        .runtime = "gui",
                        .thread_affinity = "gui_thread",
                        .long_running = true,
                        .user_visible = true,
                    }},
                [viewer_impl, solve_scale](const json& args) -> json {
                    return post_and_wait(viewer_impl, [viewer_impl, solve_scale, args]() -> json {
                        if (!viewer_impl->getSceneManager())
                            return {{"error", "Scene manager not initialized"}};
                        auto* gui = viewer_impl->getGuiManager();
                        if (!gui)
                            return {{"error", "GUI manager not initialized"}};
                        std::vector<geometry::apriltag::TagDistanceConstraint> constraints;
                        if (solve_scale) {
                            if (!args.contains("constraints") || !args["constraints"].is_array())
                                return {{"error", "'constraints' must be an array of {tag_a, tag_b, distance} objects"}};
                            for (const auto& item : args["constraints"]) {
                                if (!item.is_object() || !item.contains("tag_a") || !item.contains("tag_b"))
                                    return {{"error", "Each constraint must contain 'tag_a', 'tag_b', and 'distance'"}};
                                constraints.push_back({item["tag_a"].get<int>(), item["tag_b"].get<int>(),
                                                       item.contains("distance") ? item["distance"].get<double>() : item.value("target_distance", 0.0)});
                            }
                        }
                        std::vector<std::string> targets;
                        if (solve_scale && args.contains("targets") && args["targets"].is_array()) {
                            for (const auto& target : args["targets"]) {
                                if (target.is_string())
                                    targets.push_back(target.get<std::string>());
                            }
                        }
                        try {
                            const auto request = gui->asyncTasks().startAprilTagScan(vis::aprilTagSceneScaleOptions(args),
                                                                                     std::move(constraints), std::move(targets), solve_scale, solve_scale && args.value("apply_to_scene", true));
                            if (!request)
                                return {{"error", request.error()}};
                        } catch (const std::invalid_argument& e) {
                            return {{"error", e.what()}};
                        }
                        return {{"success", true}, {"started", true}, {"job_id", "apriltag.scan"}, {"resource_uri", "lichtfeld://runtime/jobs/apriltag.scan"}};
                    });
                });
        }

        registry.register_tool(
            McpTool{
                .name = "crop_volume.get",
                .description = "Inspect the pre-training ROI or Crop, or the ROI on the active training model, by owner and role",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"owner", json{{"type", "string"}, {"description", "Point cloud or active training model node name"}}},
                        {"owner_uuid", json{{"type", "string"}, {"description", "Point cloud or active training model UUID; takes precedence over owner"}}},
                        {"role", json{{"type", "string"}, {"enum", json::array({"roi", "crop"})}}}},
                    .required = {"role"}},
                .metadata = {.category = "scene", .kind = "query", .runtime = "gui", .thread_affinity = "gui_thread"}},
            [viewer_impl](const json& args) -> json {
                return post_and_wait(viewer_impl, [viewer_impl, args]() -> json {
                    auto* manager = viewer_impl->getSceneManager();
                    if (!manager)
                        return json{{"error", "Scene manager not initialized"}};
                    const auto id = resolve_role_volume(*manager, args, true);
                    if (!id)
                        return json{{"error", std::string(id.error().user_message())}};
                    return role_volume_json(*manager, *id);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "crop_volume.set",
                .description = "Edit the pre-training ROI or Crop volume without changing the other role",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"owner", json{{"type", "string"}, {"description", "Point cloud node name"}}},
                        {"owner_uuid", json{{"type", "string"}, {"description", "Point cloud UUID; takes precedence over owner"}}},
                        {"role", json{{"type", "string"}, {"enum", json::array({"roi", "crop"})}}},
                        {"shape", json{{"type", "string"}, {"enum", json::array({"box", "ellipsoid", "polygon"})}}},
                        {"min", number_array_schema(3, "Box local minimum bounds")},
                        {"max", number_array_schema(3, "Box local maximum bounds")},
                        {"radii", number_array_schema(3, "Ellipsoid local radii")},
                        {"translation", number_array_schema(3, "Visualizer-world translation")},
                        {"rotation", number_array_schema(3, "Visualizer-world XYZ rotation in radians")},
                        {"scale", number_array_schema(3, "Visualizer-world scale")},
                        {"vertices", json{{"type", "array"}, {"items", number_array_schema(2, "Polygon local XY vertex")}}},
                        {"half_depth", json{{"type", "number"}, {"description", "Polygon half extrusion depth"}}},
                        {"inverse", json{{"type", "boolean"}}},
                        {"enabled", json{{"type", "boolean"}}}},
                    .required = {"role"}},
                .metadata = {.category = "scene", .kind = "command", .runtime = "gui", .thread_affinity = "gui_thread"}},
            [viewer_impl](const json& args) -> json {
                return post_and_wait(viewer_impl, [viewer_impl, args]() -> json {
                    auto* manager = viewer_impl->getSceneManager();
                    if (!manager)
                        return json{{"error", "Scene manager not initialized"}};
                    const auto id = resolve_role_volume(*manager, args);
                    if (!id)
                        return json{{"error", std::string(id.error().user_message())}};
                    const auto result = update_role_volume(*manager, viewer_impl->getRenderingManager(), *id, args);
                    if (!result)
                        return json{{"error", std::string(result.error().user_message())}};
                    return role_volume_json(*manager, *result);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "crop_volume.action",
                .description = "Fit, reset, delete or apply a pre-training ROI or Crop volume by role",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"owner", json{{"type", "string"}, {"description", "Point cloud node name"}}},
                        {"owner_uuid", json{{"type", "string"}, {"description", "Point cloud UUID; takes precedence over owner"}}},
                        {"role", json{{"type", "string"}, {"enum", json::array({"roi", "crop"})}}},
                        {"action", json{{"type", "string"}, {"enum", json::array({"fit", "reset", "delete", "apply"})}}},
                        {"use_percentile", json{{"type", "boolean"}, {"description", "Fit to trimmed bounds"}}}},
                    .required = {"role", "action"}},
                .metadata = {.category = "scene", .kind = "command", .runtime = "gui", .thread_affinity = "gui_thread", .destructive = true}},
            [viewer_impl](const json& args) -> json {
                return post_and_wait(viewer_impl, [viewer_impl, args]() -> json {
                    auto* manager = viewer_impl->getSceneManager();
                    if (!manager)
                        return json{{"error", "Scene manager not initialized"}};
                    const auto id = resolve_role_volume(*manager, args);
                    if (!id)
                        return json{{"error", std::string(id.error().user_message())}};
                    auto& scene = manager->getScene();
                    const auto* node = scene.getNodeById(*id);
                    const auto uuid = node->uuid;
                    const auto action = args.at("action").get<std::string>();
                    auto* rendering = viewer_impl->getRenderingManager();
                    const auto* editor = vis::services().editorOrNull();
                    if (scene.isNodeEffectivelyLocked(*id) || (editor && editor->isToolsDisabled()) ||
                        vis::op::operators().hasModalOperator())
                        return json{{"error", "Crop volume editing is unavailable"}};
                    if (action == "delete") {
                        const auto result = lfs::from_legacy_expected(manager->removeNodeWithResult(*id), crop_role_legacy_context());
                        if (!result)
                            return json{{"error", std::string(result.error().user_message())}};
                        return json{{"success", true}, {"uuid", uuid.to_string()}};
                    }
                    if (action == "apply") {
                        if (node->cropRole() != core::CropRole::Secondary)
                            return json{{"error", "The training ROI cannot be applied as a crop"}};
                        auto* gui = viewer_impl->getGuiManager();
                        if (!gui)
                            return json{{"error", "GUI manager not initialized"}};
                        // The Crop tool edits this volume whichever tool was active; applying crops the points
                        // and removes only the Crop.
                        manager->selectNode(*id);
                        if (!gui->gizmo().activateCropTool(vis::cropToolIdForRole(core::CropRole::Secondary)) ||
                            gui->gizmo().cropToolVolumeNodeId() != *id)
                            return json{{"error", "The requested crop could not be activated"}};
                        gui->gizmo().applyActiveCropTool();
                        if (scene.getNodeByUuid(uuid))
                            return json{{"error", "Crop could not be applied"}};
                        return json{{"success", true}, {"uuid", uuid.to_string()}};
                    }
                    if (action != "fit" && action != "reset")
                        return json{{"error", "Unknown crop volume action"}};
                    const bool trimmed = args.value("use_percentile", false);
                    lfs::Status result;
                    if (node->cropbox) {
                        result = lfs::from_legacy_expected(action == "fit"
                                                               ? vis::cap::fitCropBoxToParent(*manager, rendering, *id, trimmed)
                                                               : vis::cap::resetCropBox(*manager, rendering, *id),
                                                           crop_role_legacy_context());
                    } else if (node->ellipsoid) {
                        result = lfs::from_legacy_expected(action == "fit"
                                                               ? vis::cap::fitEllipsoidToParent(*manager, rendering, *id, trimmed)
                                                               : vis::cap::resetEllipsoid(*manager, rendering, *id),
                                                           crop_role_legacy_context());
                    } else {
                        result = action == "fit" ? vis::cap::fitCropPolygonToParent(*manager, rendering, *id, trimmed)
                                                 : vis::cap::resetCropPolygon(*manager, rendering, *id);
                    }
                    if (!result)
                        return json{{"error", std::string(result.error().user_message())}};
                    return role_volume_json(*manager, *id);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "crop_box.add",
                .description = "Add or reuse a crop box for a node in the shared GUI scene",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"node", json{{"type", "string"}, {"description", "Optional splat or pointcloud node name; defaults to the current selected node"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                const auto requested_node = optional_string_arg(args, "node");

                return post_and_wait(viewer_impl, [viewer_impl, requested_node]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    auto* const rendering_manager = viewer_impl->getRenderingManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto parent_id = resolve_cropbox_parent_id(*scene_manager, requested_node);
                    if (!parent_id)
                        return json{{"error", parent_id.error()}};

                    auto cropbox_id = ensure_cropbox(*scene_manager, rendering_manager, *parent_id);
                    if (!cropbox_id)
                        return json{{"error", cropbox_id.error()}};

                    // Select the box as the GUI's add does, so crop_box_set/get without a
                    // node address it whatever was selected before.
                    scene_manager->selectNode(*cropbox_id);
                    return crop_box_info_json(*scene_manager, *cropbox_id);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "crop_box.get",
                .description = "Inspect a crop box in the shared GUI scene",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"node", json{{"type", "string"}, {"description", "Optional crop box node or parent node name; defaults to the current selected crop box"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                const auto requested_node = optional_string_arg(args, "node");

                return post_and_wait(viewer_impl, [viewer_impl, requested_node]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto cropbox_id = resolve_cropbox_id(*scene_manager, requested_node);
                    if (!cropbox_id)
                        return json{{"error", cropbox_id.error()}};

                    return crop_box_info_json(*scene_manager, *cropbox_id);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "crop_box.set",
                .description = "Update crop box bounds, transform, or render toggles in the shared GUI scene",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"node", json{{"type", "string"}, {"description", "Optional crop box node or parent node name; defaults to the current selected crop box"}}},
                        {"min", number_array_schema(3, "Optional local minimum bounds")},
                        {"max", number_array_schema(3, "Optional local maximum bounds")},
                        {"translation", number_array_schema(3, "Optional local XYZ translation")},
                        {"rotation", number_array_schema(3, "Optional local XYZ Euler rotation in radians")},
                        {"scale", number_array_schema(3, "Optional local XYZ scale")},
                        {"inverse", json{{"type", "boolean"}, {"description", "Invert the crop volume"}}},
                        {"enabled", json{{"type", "boolean"}, {"description", "Enable crop filtering for this crop box"}}},
                        {"show", json{{"type", "boolean"}, {"description", "Show crop boxes in the viewport"}}},
                        {"use", json{{"type", "boolean"}, {"description", "Use crop box filtering in rendering"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                const auto requested_node = optional_string_arg(args, "node");
                auto min_bounds = optional_vec3_arg(args, "min");
                if (!min_bounds)
                    return json{{"error", min_bounds.error()}};
                auto max_bounds = optional_vec3_arg(args, "max");
                if (!max_bounds)
                    return json{{"error", max_bounds.error()}};
                auto translation = optional_vec3_arg(args, "translation");
                if (!translation)
                    return json{{"error", translation.error()}};
                auto rotation = optional_vec3_arg(args, "rotation");
                if (!rotation)
                    return json{{"error", rotation.error()}};
                auto scale = optional_vec3_arg(args, "scale");
                if (!scale)
                    return json{{"error", scale.error()}};

                const bool has_inverse = args.contains("inverse");
                const bool has_enabled = args.contains("enabled");
                const bool has_show = args.contains("show");
                const bool has_use = args.contains("use");

                if (!min_bounds->has_value() && !max_bounds->has_value() &&
                    !translation->has_value() && !rotation->has_value() && !scale->has_value() &&
                    !has_inverse && !has_enabled && !has_show && !has_use) {
                    return json{{"error", "No crop box fields were provided"}};
                }

                const bool inverse = has_inverse ? args["inverse"].get<bool>() : false;
                const bool enabled = has_enabled ? args["enabled"].get<bool>() : false;
                const bool show = has_show ? args["show"].get<bool>() : false;
                const bool use = has_use ? args["use"].get<bool>() : false;

                return post_and_wait(viewer_impl, [viewer_impl, requested_node, min_bounds = *min_bounds, max_bounds = *max_bounds, translation = *translation, rotation = *rotation, scale = *scale, has_inverse, inverse, has_enabled, enabled, has_show, show, has_use, use]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    auto* const rendering_manager = viewer_impl->getRenderingManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto cropbox_id = resolve_cropbox_id(*scene_manager, requested_node);
                    if (!cropbox_id)
                        return json{{"error", cropbox_id.error()}};

                    vis::cap::CropBoxUpdate update;
                    update.min_bounds = min_bounds;
                    update.max_bounds = max_bounds;
                    update.translation = translation;
                    update.rotation = rotation;
                    update.scale = scale;
                    update.has_inverse = has_inverse;
                    update.inverse = inverse;
                    update.has_enabled = has_enabled;
                    update.enabled = enabled;
                    update.has_show = has_show;
                    update.show = show;
                    update.has_use = has_use;
                    update.use = use;

                    if (auto result = vis::cap::updateCropBox(
                            *scene_manager, rendering_manager, *cropbox_id, update);
                        !result) {
                        return json{{"error", result.error()}};
                    }

                    return crop_box_info_json(*scene_manager, *cropbox_id);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "crop_box.fit",
                .description = "Fit a crop box to its parent node bounds",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"node", json{{"type", "string"}, {"description", "Optional crop box node or parent node name; defaults to the current selected crop box"}}},
                        {"use_percentile", json{{"type", "boolean"}, {"description", "Use percentile bounds instead of strict min/max (default: true)"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                const auto requested_node = optional_string_arg(args, "node");
                const bool use_percentile = args.value("use_percentile", true);

                return post_and_wait(viewer_impl, [viewer_impl, requested_node, use_percentile]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    auto* const rendering_manager = viewer_impl->getRenderingManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto cropbox_id = resolve_cropbox_id(*scene_manager, requested_node);
                    if (!cropbox_id)
                        return json{{"error", cropbox_id.error()}};

                    auto result = fit_cropbox_to_parent(*scene_manager, rendering_manager, *cropbox_id, use_percentile);
                    if (!result)
                        return json{{"error", result.error()}};

                    return crop_box_info_json(*scene_manager, *cropbox_id);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "crop_box.reset",
                .description = "Reset a crop box to default bounds and identity transform",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"node", json{{"type", "string"}, {"description", "Optional crop box node or parent node name; defaults to the current selected crop box"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                const auto requested_node = optional_string_arg(args, "node");

                return post_and_wait(viewer_impl, [viewer_impl, requested_node]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    auto* const rendering_manager = viewer_impl->getRenderingManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto cropbox_id = resolve_cropbox_id(*scene_manager, requested_node);
                    if (!cropbox_id)
                        return json{{"error", cropbox_id.error()}};

                    auto result = reset_cropbox(*scene_manager, rendering_manager, *cropbox_id);
                    if (!result)
                        return json{{"error", result.error()}};

                    return crop_box_info_json(*scene_manager, *cropbox_id);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "ellipsoid.add",
                .description = "Add or reuse an ellipsoid helper for a node in the shared GUI scene",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"node", json{{"type", "string"}, {"description", "Optional splat or pointcloud node name; defaults to the current selected node"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                const auto requested_node = optional_string_arg(args, "node");

                return post_and_wait(viewer_impl, [viewer_impl, requested_node]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    auto* const rendering_manager = viewer_impl->getRenderingManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto parent_id = resolve_ellipsoid_parent_id(*scene_manager, requested_node);
                    if (!parent_id)
                        return json{{"error", parent_id.error()}};

                    auto ellipsoid_id = ensure_ellipsoid(*scene_manager, rendering_manager, *parent_id);
                    if (!ellipsoid_id)
                        return json{{"error", ellipsoid_id.error()}};

                    // Select the ellipsoid as the GUI's add does, so ellipsoid_set/get without
                    // a node address it whatever was selected before.
                    scene_manager->selectNode(*ellipsoid_id);
                    return ellipsoid_info_json(*scene_manager, *ellipsoid_id);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "ellipsoid.get",
                .description = "Inspect an ellipsoid helper in the shared GUI scene",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"node", json{{"type", "string"}, {"description", "Optional ellipsoid node or parent node name; defaults to the current selected ellipsoid"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                const auto requested_node = optional_string_arg(args, "node");

                return post_and_wait(viewer_impl, [viewer_impl, requested_node]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto ellipsoid_id = resolve_ellipsoid_id(*scene_manager, requested_node);
                    if (!ellipsoid_id)
                        return json{{"error", ellipsoid_id.error()}};

                    return ellipsoid_info_json(*scene_manager, *ellipsoid_id);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "ellipsoid.set",
                .description = "Update ellipsoid radii, transform, or render toggles in the shared GUI scene",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"node", json{{"type", "string"}, {"description", "Optional ellipsoid node or parent node name; defaults to the current selected ellipsoid"}}},
                        {"radii", number_array_schema(3, "Optional ellipsoid radii")},
                        {"translation", number_array_schema(3, "Optional local XYZ translation")},
                        {"rotation", number_array_schema(3, "Optional local XYZ Euler rotation in radians")},
                        {"scale", number_array_schema(3, "Optional local XYZ scale")},
                        {"inverse", json{{"type", "boolean"}, {"description", "Invert the ellipsoid selection volume"}}},
                        {"enabled", json{{"type", "boolean"}, {"description", "Enable ellipsoid filtering for this helper"}}},
                        {"show", json{{"type", "boolean"}, {"description", "Show ellipsoids in the viewport"}}},
                        {"use", json{{"type", "boolean"}, {"description", "Use ellipsoid filtering in rendering"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                const auto requested_node = optional_string_arg(args, "node");
                auto radii = optional_vec3_arg(args, "radii");
                if (!radii)
                    return json{{"error", radii.error()}};
                auto translation = optional_vec3_arg(args, "translation");
                if (!translation)
                    return json{{"error", translation.error()}};
                auto rotation = optional_vec3_arg(args, "rotation");
                if (!rotation)
                    return json{{"error", rotation.error()}};
                auto scale = optional_vec3_arg(args, "scale");
                if (!scale)
                    return json{{"error", scale.error()}};

                const bool has_inverse = args.contains("inverse");
                const bool has_enabled = args.contains("enabled");
                const bool has_show = args.contains("show");
                const bool has_use = args.contains("use");

                if (!radii->has_value() && !translation->has_value() && !rotation->has_value() &&
                    !scale->has_value() && !has_inverse && !has_enabled && !has_show && !has_use) {
                    return json{{"error", "No ellipsoid fields were provided"}};
                }

                const bool inverse = has_inverse ? args["inverse"].get<bool>() : false;
                const bool enabled = has_enabled ? args["enabled"].get<bool>() : false;
                const bool show = has_show ? args["show"].get<bool>() : false;
                const bool use = has_use ? args["use"].get<bool>() : false;

                return post_and_wait(viewer_impl, [viewer_impl, requested_node, radii = *radii, translation = *translation, rotation = *rotation, scale = *scale, has_inverse, inverse, has_enabled, enabled, has_show, show, has_use, use]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    auto* const rendering_manager = viewer_impl->getRenderingManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto ellipsoid_id = resolve_ellipsoid_id(*scene_manager, requested_node);
                    if (!ellipsoid_id)
                        return json{{"error", ellipsoid_id.error()}};

                    vis::cap::EllipsoidUpdate update;
                    update.radii = radii;
                    update.translation = translation;
                    update.rotation = rotation;
                    update.scale = scale;
                    update.has_inverse = has_inverse;
                    update.inverse = inverse;
                    update.has_enabled = has_enabled;
                    update.enabled = enabled;
                    update.has_show = has_show;
                    update.show = show;
                    update.has_use = has_use;
                    update.use = use;

                    if (auto result = vis::cap::updateEllipsoid(
                            *scene_manager, rendering_manager, *ellipsoid_id, update);
                        !result) {
                        return json{{"error", result.error()}};
                    }

                    return ellipsoid_info_json(*scene_manager, *ellipsoid_id);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "ellipsoid.fit",
                .description = "Fit an ellipsoid helper to its parent node bounds",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"node", json{{"type", "string"}, {"description", "Optional ellipsoid node or parent node name; defaults to the current selected ellipsoid"}}},
                        {"use_percentile", json{{"type", "boolean"}, {"description", "Use percentile bounds instead of strict min/max (default: true)"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                const auto requested_node = optional_string_arg(args, "node");
                const bool use_percentile = args.value("use_percentile", true);

                return post_and_wait(viewer_impl, [viewer_impl, requested_node, use_percentile]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    auto* const rendering_manager = viewer_impl->getRenderingManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto ellipsoid_id = resolve_ellipsoid_id(*scene_manager, requested_node);
                    if (!ellipsoid_id)
                        return json{{"error", ellipsoid_id.error()}};

                    if (auto result = fit_ellipsoid_to_parent(*scene_manager, rendering_manager, *ellipsoid_id, use_percentile); !result)
                        return json{{"error", result.error()}};

                    return ellipsoid_info_json(*scene_manager, *ellipsoid_id);
                });
            });

        registry.register_tool(
            McpTool{
                .name = "ellipsoid.reset",
                .description = "Reset an ellipsoid helper to default radii and identity transform",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"node", json{{"type", "string"}, {"description", "Optional ellipsoid node or parent node name; defaults to the current selected ellipsoid"}}}},
                    .required = {}}},
            [viewer_impl](const json& args) -> json {
                const auto requested_node = optional_string_arg(args, "node");

                return post_and_wait(viewer_impl, [viewer_impl, requested_node]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    auto* const rendering_manager = viewer_impl->getRenderingManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto ellipsoid_id = resolve_ellipsoid_id(*scene_manager, requested_node);
                    if (!ellipsoid_id)
                        return json{{"error", ellipsoid_id.error()}};

                    if (auto result = reset_ellipsoid(*scene_manager, rendering_manager, *ellipsoid_id); !result)
                        return json{{"error", result.error()}};

                    return ellipsoid_info_json(*scene_manager, *ellipsoid_id);
                });
            });

        register_editor_tools(registry, viewer_impl);

        // --- Event, Tensor, and Sequencer tools ---

        registry.register_tool(
            McpTool{
                .name = "events.subscribe",
                .description = "Create a polling subscription for shared scene/training/render events",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"types", json{{"type", "array"}, {"items", json{{"type", "string"}}}, {"description", "Event types to receive; omit or use ['*'] for all supported types"}}},
                        {"max_queue", json{{"type", "integer"}, {"minimum", 1}, {"maximum", MAX_MCP_EVENT_QUEUE}, {"description", "Maximum queued events to retain before dropping oldest events (default: 256)"}}}},
                    .required = {}}},
            [](const json& args) -> json {
                std::vector<std::string> types;
                if (args.contains("types")) {
                    const auto& value = args["types"];
                    if (!value.is_array())
                        return json{{"error", "Field 'types' must be an array of strings"}};
                    types.reserve(value.size());
                    for (const auto& item : value) {
                        if (!item.is_string())
                            return json{{"error", "Field 'types' must contain only strings"}};
                        types.push_back(item.get<std::string>());
                    }
                }
                if (types.empty())
                    types.push_back("*");

                const int64_t requested_max_queue = args.value("max_queue", int64_t{256});
                auto subscription_id = EventSubscriptionRegistry::instance().subscribe(types, requested_max_queue);
                if (!subscription_id)
                    return json{{"error", subscription_id.error()}};

                return json{
                    {"success", true},
                    {"subscription_id", *subscription_id},
                    {"types", types},
                    {"max_queue", requested_max_queue},
                    {"supported_types", mcp_subscription_event_types_json()},
                };
            });

        registry.register_tool(
            McpTool{
                .name = "events.poll",
                .description = "Poll queued events for a subscription created with events_subscribe",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"subscription_id", json{{"type", "integer"}, {"description", "Subscription identifier"}}},
                        {"max_events", json{{"type", "integer"}, {"minimum", 1}, {"maximum", MAX_MCP_EVENT_POLL}, {"description", "Maximum queued events to return (default: 100)"}}},
                        {"clear", json{{"type", "boolean"}, {"description", "Remove returned events from the queue (default: true)"}}}},
                    .required = {"subscription_id"}}},
            [](const json& args) -> json {
                const int64_t subscription_id = args["subscription_id"].get<int64_t>();
                const int64_t requested_max_events = args.value("max_events", int64_t{100});
                const bool clear = args.value("clear", true);
                return EventSubscriptionRegistry::instance().poll(subscription_id, requested_max_events, clear);
            });

        registry.register_tool(
            McpTool{
                .name = "events.unsubscribe",
                .description = "Remove an events polling subscription",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"subscription_id", json{{"type", "integer"}, {"description", "Subscription identifier"}}}},
                    .required = {"subscription_id"}}},
            [](const json& args) -> json {
                const int64_t subscription_id = args["subscription_id"].get<int64_t>();
                return json{
                    {"success", EventSubscriptionRegistry::instance().unsubscribe(subscription_id)},
                    {"subscription_id", subscription_id},
                };
            });

        registry.register_tool(
            McpTool{
                .name = "events.list",
                .description = "List active event subscriptions and supported event types",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [](const json&) -> json {
                return EventSubscriptionRegistry::instance().list();
            });

        registry.register_tool(
            McpTool{
                .name = "gaussians.read",
                .description = "Read raw gaussian parameter tensors for a node and index set",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"node", json{{"type", "string"}, {"description", "Optional gaussian node name; defaults to the selected or training node"}}},
                        {"fields", json{{"type", "array"}, {"minItems", 1}, {"maxItems", MAX_MCP_GAUSSIAN_FIELDS}, {"uniqueItems", true}, {"items", json{{"type", "string"}}}, {"description", "Field names to read (means, scales/scaling_raw, rotations/rotation_raw, opacities/opacity_raw, sh0, shN)"}}},
                        {"indices", json{{"type", "array"}, {"maxItems", MAX_MCP_GAUSSIAN_ROWS}, {"items", json{{"type", "integer"}}}, {"description", "Optional gaussian indices to read"}}},
                        {"limit", json{{"type", "integer"}, {"minimum", 1}, {"maximum", MAX_MCP_GAUSSIAN_ROWS}, {"description", "When indices are omitted, read the first N rows (default: 256)"}}}},
                    .required = {"fields"}}},
            [viewer_impl](const json& args) -> json {
                const auto requested_node = optional_string_arg(args, "node");
                if (!args.contains("fields") || !args["fields"].is_array())
                    return json{{"error", "Field 'fields' must be an array of field names"}};
                if (args["fields"].empty() || args["fields"].size() > MAX_MCP_GAUSSIAN_FIELDS)
                    return json{{"error", "Field 'fields' must contain between 1 and " +
                                              std::to_string(MAX_MCP_GAUSSIAN_FIELDS) + " items"}};

                std::vector<std::string> fields;
                fields.reserve(args["fields"].size());
                std::unordered_set<std::string> unique_fields;
                for (const auto& item : args["fields"]) {
                    if (!item.is_string())
                        return json{{"error", "Field 'fields' must contain only strings"}};
                    auto field = item.get<std::string>();
                    if (!unique_fields.insert(field).second)
                        return json{{"error", "Field 'fields' must not contain duplicates"}};
                    fields.push_back(std::move(field));
                }

                std::optional<std::vector<int>> indices;
                if (args.contains("indices")) {
                    auto parsed = parse_int_array(args["indices"], "indices", MAX_MCP_GAUSSIAN_ROWS);
                    if (!parsed)
                        return json{{"error", parsed.error()}};
                    indices = std::move(*parsed);
                }
                const int64_t requested_limit = args.value("limit", int64_t{256});
                if (requested_limit < 1 || requested_limit > static_cast<int64_t>(MAX_MCP_GAUSSIAN_ROWS))
                    return json{{"error", "limit must be between 1 and " +
                                              std::to_string(MAX_MCP_GAUSSIAN_ROWS)}};
                const int limit = static_cast<int>(requested_limit);

                return post_and_wait(viewer_impl, [viewer_impl, requested_node, fields = std::move(fields), indices = std::move(indices), limit]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto node_name = resolve_gaussian_node_name(*scene_manager, requested_node);
                    if (!node_name)
                        return json{{"error", node_name.error()}};

                    const auto& scene = scene_manager->getScene();
                    const auto* const node = scene.getNode(*node_name);
                    if (!node || !node->model)
                        return json{{"error", "Gaussian node not found: " + *node_name}};

                    std::vector<int> resolved_indices = indices.value_or(std::vector<int>{});
                    if (!indices) {
                        const int max_count = std::max(0, std::min(limit, static_cast<int>(node->model->size())));
                        resolved_indices.reserve(static_cast<size_t>(max_count));
                        for (int i = 0; i < max_count; ++i)
                            resolved_indices.push_back(i);
                    }

                    for (const int index : resolved_indices) {
                        if (index < 0 || static_cast<size_t>(index) >= node->model->size())
                            return json{{"error", "Gaussian index out of range: " + std::to_string(index)}};
                    }

                    const core::GpuBackendScope backend_scope(core::gpu_backend_of(node->model->means_raw()).value_or(core::default_gpu_backend()));
                    const auto index_tensor = core::Tensor::from_vector(
                        resolved_indices,
                        {resolved_indices.size()},
                        node->model->means_raw().device());

                    json field_payloads = json::object();
                    for (const auto& field_name : fields) {
                        // shN is stored swizzled; expose canonical [N, K, 3] view here.
                        if (field_name == "shN") {
                            if (!node->model->shN_raw().is_valid() ||
                                node->model->shN_raw().numel() == 0 ||
                                node->model->max_sh_coeffs_rest() == 0) {
                                field_payloads[field_name] = tensor_payload_json(
                                    core::Tensor::zeros({static_cast<size_t>(resolved_indices.size()), 0, 3},
                                                        core::Device::GPU));
                                continue;
                            }
                            const auto rest_coefficients =
                                static_cast<uint32_t>(node->model->max_sh_coeffs_rest());
                            core::Tensor selected_sh = core::Tensor::empty(
                                {resolved_indices.size(), size_t(rest_coefficients), size_t{3}},
                                node->model->shN_raw().device(), core::DataType::Float32);
                            core::sh_codec(node->model->shN_raw(), selected_sh,
                                           {.source_format = core::sh_storage_format(node->model->shN_raw(), node->model->shN_value_bounds()),
                                            .destination_format = core::ShFormat::Canonical,
                                            .source_rows = size_t(node->model->size()),
                                            .destination_rows = resolved_indices.size(),
                                            .count = resolved_indices.size(),
                                            .source_rest = rest_coefficients,
                                            .destination_rest = rest_coefficients},
                                           &index_tensor, node->model->shN_value_quantized() ? &node->model->shN_value_bounds() : nullptr);
                            field_payloads[field_name] = tensor_payload_json(selected_sh);
                            continue;
                        }
                        const auto* const field = resolve_gaussian_field(*node->model, field_name);
                        if (!field)
                            return json{{"error", "Unsupported gaussian field: " + field_name}};

                        field_payloads[field_name] = tensor_payload_json(field->index_select(0, index_tensor));
                    }

                    return json{
                        {"success", true},
                        {"node", *node_name},
                        {"count", static_cast<int64_t>(resolved_indices.size())},
                        {"indices", resolved_indices},
                        {"fields", field_payloads},
                    };
                });
            });

        registry.register_tool(
            McpTool{
                .name = "gaussians.write",
                .description = "Write raw gaussian parameter tensor rows for a node and index set",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"node", json{{"type", "string"}, {"description", "Optional gaussian node name; defaults to the selected or training node"}}},
                        {"field", json{{"type", "string"}, {"description", "Field name to update (means, scales/scaling_raw, rotations/rotation_raw, opacities/opacity_raw, sh0, shN)"}}},
                        {"indices", json{{"type", "array"}, {"minItems", 1}, {"maxItems", MAX_MCP_GAUSSIAN_ROWS}, {"uniqueItems", true}, {"items", json{{"type", "integer"}}}, {"description", "Gaussian row indices to update"}}},
                        {"values", json{{"type", "array"}, {"maxItems", MAX_MCP_GAUSSIAN_VALUES}, {"items", json{{"type", "number"}}}, {"description", "Flat row-major values for the selected tensor slice"}}}},
                    .required = {"field", "indices", "values"}}},
            [viewer_impl](const json& args) -> json {
                const auto requested_node = optional_string_arg(args, "node");
                const std::string field_name = args["field"].get<std::string>();
                auto indices = parse_int_array(args["indices"], "indices", MAX_MCP_GAUSSIAN_ROWS);
                if (!indices)
                    return json{{"error", indices.error()}};
                auto values = parse_float_array(args["values"], "values", MAX_MCP_GAUSSIAN_VALUES);
                if (!values)
                    return json{{"error", values.error()}};

                return post_and_wait(viewer_impl, [viewer_impl, requested_node, field_name, indices = std::move(*indices), values = std::move(*values)]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    auto* const rendering_manager = viewer_impl->getRenderingManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto node_name = resolve_gaussian_node_name(*scene_manager, requested_node);
                    if (!node_name)
                        return json{{"error", node_name.error()}};

                    auto& scene = scene_manager->getScene();
                    auto* const node = scene.getMutableNode(*node_name);
                    if (!node || !node->model)
                        return json{{"error", "Gaussian node not found: " + *node_name}};
                    if (auto result = vis::cap::writeGaussianField(
                            *scene_manager,
                            rendering_manager,
                            *node_name,
                            field_name,
                            indices,
                            values);
                        !result) {
                        return json{{"error", result.error()}};
                    }

                    return json{
                        {"success", true},
                        {"node", *node_name},
                        {"field", field_name},
                        {"updated_count", static_cast<int64_t>(indices.size())},
                    };
                });
            });

        register_gui_sequencer_tools(
            registry,
            viewer,
            SequencerToolBackend{
                .ensure_ready =
                    [viewer_impl]() -> std::expected<void, std::string> {
                    if (!viewer_impl)
                        return std::unexpected("Sequencer tools require a GUI visualizer");
                    if (!viewer_impl->getSceneManager())
                        return std::unexpected("Scene manager not initialized");
                    if (!viewer_impl->getGuiManager())
                        return std::unexpected("GUI manager not initialized");
                    return {};
                },
                .controller =
                    [viewer_impl]() -> vis::SequencerController* {
                    if (!viewer_impl)
                        return nullptr;
                    auto* const gui_manager = viewer_impl->getGuiManager();
                    return gui_manager ? &gui_manager->sequencer() : nullptr;
                },
                .is_visible = []() { return python::is_sequencer_visible(); },
                .set_visible = [](const bool visible) { python::set_sequencer_visible(visible); },
                .ui_state = []() { return python::get_sequencer_ui_state(); },
                .add_keyframe = [](const std::optional<float> time) { core::events::cmd::SequencerAddKeyframe{.time = time}.emit(); },
                .update_selected_keyframe = []() { core::events::cmd::SequencerUpdateKeyframe{}.emit(); },
                .select_keyframe = [](const size_t index) { core::events::cmd::SequencerSelectKeyframe{.keyframe_index = index}.emit(); },
                .go_to_keyframe = [](const size_t index) { core::events::cmd::SequencerGoToKeyframe{.keyframe_index = index}.emit(); },
                .delete_keyframe = [](const size_t index) { core::events::cmd::SequencerDeleteKeyframe{.keyframe_index = index}.emit(); },
                .set_keyframe_easing =
                    [](const size_t index, const int easing) {
                        core::events::cmd::SequencerSetKeyframeEasing{.keyframe_index = index, .easing_type = easing}.emit();
                    },
                .play_pause = []() { core::events::cmd::SequencerPlayPause{}.emit(); },
                .clear = []() { python::clear_keyframes(); },
                .save_path = [](const std::string& path) { return python::save_camera_path(path); },
                .load_path = [](const std::string& path) { return python::load_camera_path(path); },
                .set_playback_speed = [](const float speed) { python::set_playback_speed(speed); },
                .load_ply_sequence =
                    [viewer_impl](const std::string& directory, const float fps, const bool numbered_order, const bool append) -> lfs::Result<void> {
                    auto* const gui_manager = viewer_impl ? viewer_impl->getGuiManager() : nullptr;
                    if (!gui_manager)
                        return lfs::Result<void>::failure(lfs::make_error(lfs::ErrorInit{
                            .code = lfs::ErrorCode::Unavailable,
                            .domain = lfs::ErrorDomain::MCP,
                            .user_message = "Sequencer unavailable",
                            .detection = LFS_SOURCE_SITE_CURRENT()}));
                    return gui_manager->sequencerUI().loadPlySequenceFromDirectory(core::utf8_to_path(directory), fps, numbered_order, append);
                },
                .set_ply_source_playback =
                    [viewer_impl](const std::string& value, const std::optional<size_t> frame, const std::optional<bool> playing) {
                        auto* const gui = viewer_impl ? viewer_impl->getGuiManager() : nullptr;
                        const auto uuid = core::Uuid::from_string(value);
                        return gui && uuid && !uuid->is_nil() &&
                               gui->sequencerUI().applyPlySourceTransport(*uuid, {.frame = frame, .playing = playing}).has_value();
                    },
                .scrub_to_time =
                    [viewer_impl](const float time, const bool update_camera) {
                        auto* const gui_manager = viewer_impl ? viewer_impl->getGuiManager() : nullptr;
                        return gui_manager &&
                               gui_manager->sequencerUI().scrubToTime(time, update_camera);
                    },
                .ply_sequence_status =
                    [viewer_impl]() -> std::string {
                    auto* const gui_manager = viewer_impl ? viewer_impl->getGuiManager() : nullptr;
                    return gui_manager ? gui_manager->sequencerUI().plyPlayerStatusJson() : std::string{};
                },
            });

        // --- Plugin tools ---

        registry.register_tool(
            McpTool{
                .name = "plugin.invoke",
                .description = "Invoke a plugin capability by name. Use plugin_list to see available capabilities.",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"capability", json{{"type", "string"}, {"description", "Capability name (e.g., 'selection.by_text')"}}},
                        {"args", json{{"type", "object"}, {"description", "Arguments to pass to the capability"}}}},
                    .required = {"capability"}}},
            [viewer](const json& args) -> json {
                const auto capability = args.value("capability", "");
                if (capability.empty())
                    return json{{"error", "Missing capability name"}};

                const std::string args_json = args.contains("args") ? args["args"].dump() : "{}";

                if (!python::ensure_plugins_loaded())
                    return json{{"success", false}, {"error", "Plugins are still loading"}};
                return post_and_wait(viewer, [viewer, capability, args_json]() -> json {
                    python::SceneContextGuard ctx(&viewer->getScene());
                    auto result = python::invoke_capability(capability, args_json);
                    if (!result.success)
                        return json{{"success", false}, {"error", result.error}};

                    if (auto* const rendering_manager = viewer->getRenderingManager())
                        rendering_manager->markDirty(vis::DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);

                    try {
                        return json::parse(result.result_json);
                    } catch (const std::exception& e) {
                        LOG_WARN("Failed to parse capability result: {}", e.what());
                        return json{{"success", true}, {"raw_result", result.result_json}};
                    }
                });
            });

        registry.register_tool(
            McpTool{
                .name = "plugin.list",
                .description = "List all registered plugin capabilities",
                .input_schema = {.type = "object", .properties = json::object(), .required = {}}},
            [](const json&) -> json {
                auto capabilities = python::list_capabilities();
                json result = json::array();
                for (const auto& cap : capabilities) {
                    result.push_back({{"name", cap.name}, {"description", cap.description}, {"plugin", cap.plugin_name}});
                }
                return json{{"success", true}, {"capabilities", result}};
            });

        // --- LLM-powered tools ---

        registry.register_tool(
            McpTool{
                .name = "training.ask_advisor",
                .description = "Ask an LLM for training advice based on current state and render",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"problem", json{{"type", "string"}, {"description", "Description of the problem or question"}}},
                        {"include_render", json{{"type", "boolean"}, {"description", "Include a render from a dataset camera in the request (default: true)"}}},
                        {"camera_index", json{{"type", "integer"}, {"minimum", 0}, {"description", "Index into the dataset camera list to render from (default: 0)"}}}},
                    .required = {}}},
            [viewer](const json& args) -> json {
                auto api_key = mcp::LLMClient::load_api_key_from_env();
                if (!api_key)
                    return json{{"error", api_key.error()}};

                mcp::LLMClient client;
                client.set_api_key(*api_key);

                auto* cc = event::command_center();
                if (!cc)
                    return json{{"error", "Training system not initialized"}};

                auto snapshot = cc->snapshot();

                std::string base64_render;
                bool include_render = args.value("include_render", true);
                if (include_render) {
                    const int camera_index = args.value("camera_index", 0);
                    auto render_result = render_dataset_camera_with_shaders(viewer, camera_index, false);
                    if (!render_result)
                        return json{{"error", render_result.error() + "; pass include_render=false to ask without a render"}};
                    base64_render = std::move(*render_result);
                }

                std::string problem = args.value("problem", "");

                auto result = mcp::ask_training_advisor(
                    client,
                    snapshot.iteration,
                    snapshot.loss,
                    snapshot.num_gaussians,
                    base64_render,
                    problem);

                if (!result)
                    return json{{"error", result.error()}};

                json response;
                response["success"] = result->success;
                response["advice"] = result->content;
                response["model"] = result->model;
                response["input_tokens"] = result->input_tokens;
                response["output_tokens"] = result->output_tokens;
                if (!result->success)
                    response["error"] = result->error;
                return response;
            });

        registry.register_tool(
            McpTool{
                .name = "selection.by_description",
                .description = "Select Gaussians by natural language description using LLM vision",
                .input_schema = {
                    .type = "object",
                    .properties = json{
                        {"description", json{{"type", "string"}, {"description", "Natural language description of what to select (e.g., 'the bicycle wheel')"}}},
                        {"camera_index", json{{"type", "integer"}, {"minimum", 0}, {"description", "Index into the dataset camera list to render and select from (default: 0)"}}}},
                    .required = {"description"}}},
            [viewer_impl](const json& args) -> json {
                auto api_key = mcp::LLMClient::load_api_key_from_env();
                if (!api_key)
                    return json{{"error", api_key.error()}};

                const int camera_index = args.value("camera_index", 0);
                const std::string description = args["description"].get<std::string>();

                auto render_result = render_dataset_camera_with_shaders(viewer_impl, camera_index, false);
                if (!render_result)
                    return json{{"error", render_result.error()}};

                mcp::LLMClient client;
                client.set_api_key(*api_key);

                mcp::LLMRequest request;
                request.prompt = "Look at this 3D scene render. I need you to identify the bounding box for: \"" + description + "\"\n\n"
                                                                                                                                 "Return ONLY a JSON object with the bounding box coordinates in pixel space:\n"
                                                                                                                                 "{\"x0\": <left>, \"y0\": <top>, \"x1\": <right>, \"y1\": <bottom>}\n\n"
                                                                                                                                 "The coordinates should be integers representing pixel positions. "
                                                                                                                                 "If you cannot identify the object, return: {\"error\": \"Object not found\"}";
                request.attachments.push_back(mcp::ImageAttachment{.base64_data = *render_result, .media_type = "image/png"});
                request.temperature = 0.0f;
                request.max_tokens = 256;

                auto response = client.complete(request);
                if (!response)
                    return json{{"error", response.error()}};

                if (!response->success)
                    return json{{"error", response->error}};

                json bbox;
                try {
                    auto content = response->content;
                    auto json_start = content.find('{');
                    auto json_end = content.rfind('}');
                    if (json_start == std::string::npos || json_end == std::string::npos)
                        return json{{"error", "LLM response did not contain valid JSON"}};
                    bbox = json::parse(content.substr(json_start, json_end - json_start + 1));
                } catch (const std::exception& e) {
                    return json{{"error", std::string("Failed to parse LLM response: ") + e.what()}};
                }

                if (bbox.contains("error"))
                    return json{{"error", bbox["error"].get<std::string>()}};

                if (!bbox.contains("x0") || !bbox.contains("y0") || !bbox.contains("x1") || !bbox.contains("y1"))
                    return json{{"error", "LLM response missing bounding box coordinates"}};

                const float x0 = bbox["x0"].get<float>();
                const float y0 = bbox["y0"].get<float>();
                const float x1 = bbox["x1"].get<float>();
                const float y1 = bbox["y1"].get<float>();

                return post_and_wait(viewer_impl, [viewer_impl, x0, y0, x1, y1, camera_index, bbox, description]() -> json {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return json{{"error", "Scene manager not initialized"}};

                    auto result = selection_command_json(*scene_manager, [&] {
                        return scene_manager->selectRect(x0, y0, x1, y1, "replace", camera_index);
                    });
                    if (!result.value("success", false))
                        return result;
                    result["bounding_box"] = bbox;
                    result["description"] = description;
                    return result;
                });
            });
    }

    void register_gui_scene_resources(vis::Visualizer* viewer) {
        assert(viewer);
        auto* const viewer_impl = viewer;
        auto& registry = ResourceRegistry::instance();

        register_generic_gui_operator_resources(registry, viewer);
        register_generic_gui_runtime_resources(registry, viewer);
        register_shader_resources(registry, viewer, [viewer] {
            auto* impl = dynamic_cast<vis::VisualizerImpl*>(viewer);
            return impl ? impl->getShaderService() : nullptr;
        });
        register_generic_gui_ui_resources(registry, viewer);
        register_gui_screen_resources(registry, viewer);
        register_gui_node_resources(registry, viewer);

        registry.register_resource(
            McpResource{
                .uri = "lichtfeld://editor/code",
                .name = "Editor Code",
                .description = "Current contents of the integrated Python editor",
                .mime_type = "text/x-python"},
            [viewer_impl](const std::string& uri) -> std::expected<std::vector<McpResourceContent>, std::string> {
                return post_and_wait(viewer_impl, [uri]() -> std::expected<std::vector<McpResourceContent>, std::string> {
                    auto& console = vis::gui::panels::PythonConsoleState::getInstance();
                    auto* const editor = console.getEditor();
                    if (!editor)
                        return std::unexpected("Python editor not initialized");

                    return std::vector<McpResourceContent>{
                        McpResourceContent{
                            .uri = uri,
                            .mime_type = "text/x-python",
                            .content = console.getEditorText()}};
                });
            });

        registry.register_resource(
            McpResource{
                .uri = "lichtfeld://editor/output",
                .name = "Editor Output",
                .description = "Captured output from the integrated Python editor console",
                .mime_type = "text/plain"},
            [viewer_impl](const std::string& uri) -> std::expected<std::vector<McpResourceContent>, std::string> {
                return post_and_wait(viewer_impl, [uri]() -> std::expected<std::vector<McpResourceContent>, std::string> {
                    auto& console = vis::gui::panels::PythonConsoleState::getInstance();
                    auto* const output = console.getOutputTerminal();
                    if (!output)
                        return std::unexpected("Python output terminal not initialized");

                    return std::vector<McpResourceContent>{
                        McpResourceContent{
                            .uri = uri,
                            .mime_type = "text/plain",
                            .content = console.getOutputText()}};
                });
            });

        registry.register_resource(
            McpResource{
                .uri = "lichtfeld://editor/state",
                .name = "Editor State",
                .description = "Current state of the integrated Python editor and console",
                .mime_type = "application/json"},
            [viewer_impl](const std::string& uri) -> std::expected<std::vector<McpResourceContent>, std::string> {
                return post_and_wait(viewer_impl, [uri]() -> std::expected<std::vector<McpResourceContent>, std::string> {
                    auto& console = vis::gui::panels::PythonConsoleState::getInstance();
                    auto* const editor = console.getEditor();
                    auto* const output = console.getOutputTerminal();
                    if (!editor || !output)
                        return std::unexpected("Python editor resources are not initialized");

                    json payload{
                        {"running", console.isScriptRunning()},
                        {"modified", console.isModified()},
                        {"output_total_chars", static_cast<int64_t>(console.getOutputText().size())},
                    };
                    if (!console.getScriptPath().empty())
                        payload["path"] = core::path_to_utf8(console.getScriptPath());

                    return single_json_resource(uri, std::move(payload));
                });
            });

        registry.register_resource(
            McpResource{
                .uri = "lichtfeld://render/current",
                .name = "Current Render",
                .description = "Base64-encoded PNG capture of the live viewport region only; excludes panels, toolbars, and other window UI",
                .mime_type = "image/png"},
            [viewer](const std::string& uri) -> std::expected<std::vector<McpResourceContent>, std::string> {
                auto result = capture_after_gui_render(viewer, [viewer]() { return capture_live_viewport_to_base64(viewer); }, true);
                if (!result)
                    return std::unexpected(std::string(result.error().user_message()));

                return single_blob_resource(uri, "image/png", *result);
            });

        registry.register_resource(
            McpResource{
                .uri = "lichtfeld://render/window",
                .name = "Current Window",
                .description = "Base64-encoded PNG capture of the full composited app window, including the live viewport, panels, toolbars, and GUI overlays",
                .mime_type = "image/png"},
            [viewer](const std::string& uri) -> std::expected<std::vector<McpResourceContent>, std::string> {
                auto result = capture_after_gui_render(viewer, [viewer]() { return capture_full_window_to_base64(viewer); }, true);
                if (!result)
                    return std::unexpected(std::string(result.error().user_message()));

                return single_blob_resource(uri, "image/png", *result);
            });

        registry.register_resource_prefix(
            "lichtfeld://render/",
            [viewer](const std::string& uri) -> std::expected<std::vector<McpResourceContent>, std::string> {
                lfs::Result<std::string> result =
                    mcp::capture_error(lfs::ErrorCode::NotFound, "Unknown resource URI: " + uri);
                if (uri == "lichtfeld://render/current") {
                    result = capture_after_gui_render(viewer, [viewer]() { return capture_live_viewport_to_base64(viewer); }, true);
                } else if (uri == "lichtfeld://render/window") {
                    result = capture_after_gui_render(viewer, [viewer]() { return capture_full_window_to_base64(viewer); }, true);
                }
                if (!result)
                    return std::unexpected(std::string(result.error().user_message()));

                return single_blob_resource(uri, "image/png", *result);
            });

        registry.register_resource_prefix(
            "lichtfeld://render/camera/",
            [viewer](const std::string& uri) -> std::expected<std::vector<McpResourceContent>, std::string> {
                constexpr std::string_view camera_prefix = "lichtfeld://render/camera/";
                const std::string_view idx_str = std::string_view(uri).substr(camera_prefix.size());
                int camera_index = -1;
                const auto [last, ec] = std::from_chars(idx_str.data(), idx_str.data() + idx_str.size(), camera_index);
                if (idx_str.empty() || ec != std::errc{} || last != idx_str.data() + idx_str.size() || camera_index < 0)
                    return std::unexpected("Invalid camera resource URI '" + uri +
                                           "'; expected lichtfeld://render/camera/<dataset camera index>");

                auto result = render_dataset_camera_with_shaders(viewer, camera_index, false);
                if (!result)
                    return std::unexpected(result.error());

                return single_blob_resource(uri, "image/png", *result);
            });

        registry.register_resource(
            McpResource{
                .uri = "lichtfeld://gaussians/stats",
                .name = "Gaussian Statistics",
                .description = "Statistics about the current GUI scene Gaussian model",
                .mime_type = "application/json"},
            [viewer](const std::string& uri) -> std::expected<std::vector<McpResourceContent>, std::string> {
                return post_and_wait(viewer, [viewer, uri]() -> std::expected<std::vector<McpResourceContent>, std::string> {
                    json payload;
                    if (auto* const scene_manager = viewer->getSceneManager())
                        scene_manager->completePendingSelectionCounts();
                    auto& scene = viewer->getScene();
                    payload["count"] = scene.getTotalGaussianCount();

                    const auto selection = selection_state_json(scene, 0);
                    payload["selected_count"] = selection.value("selected_count", 0);

                    if (auto* cc = event::command_center()) {
                        auto snapshot = cc->snapshot();
                        payload["is_refining"] = snapshot.is_refining;
                    }

                    return single_json_resource(uri, std::move(payload));
                });
            });

        registry.register_resource(
            McpResource{
                .uri = "lichtfeld://selection/current",
                .name = "Current Selection",
                .description = "Current Gaussian selection from the shared GUI scene",
                .mime_type = "application/json"},
            [viewer](const std::string& uri) -> std::expected<std::vector<McpResourceContent>, std::string> {
                return post_and_wait(viewer, [viewer, uri]() -> std::expected<std::vector<McpResourceContent>, std::string> {
                    if (auto* const scene_manager = viewer->getSceneManager())
                        scene_manager->completePendingSelectionCounts();
                    auto payload = selection_state_json(viewer->getScene());
                    payload["success"] = true;
                    return single_json_resource(uri, std::move(payload));
                });
            });

        registry.register_resource(
            McpResource{
                .uri = "lichtfeld://history/state",
                .name = "History State",
                .description = "Current undo/redo state for the shared GUI history service",
                .mime_type = "application/json"},
            [viewer_impl](const std::string& uri) -> std::expected<std::vector<McpResourceContent>, std::string> {
                return post_and_wait(viewer_impl, [uri]() -> std::expected<std::vector<McpResourceContent>, std::string> {
                    return single_json_resource(uri, history_json());
                });
            });

        registry.register_resource(
            McpResource{
                .uri = "lichtfeld://history/stack",
                .name = "History Stack",
                .description = "Full undo and redo stacks for the shared GUI history service",
                .mime_type = "application/json"},
            [viewer_impl](const std::string& uri) -> std::expected<std::vector<McpResourceContent>, std::string> {
                return post_and_wait(viewer_impl, [uri]() -> std::expected<std::vector<McpResourceContent>, std::string> {
                    auto payload = history_json();
                    payload["performed"] = "stack";
                    return single_json_resource(uri, std::move(payload));
                });
            });

        registry.register_resource(
            McpResource{
                .uri = "lichtfeld://scene/nodes",
                .name = "Scene Nodes",
                .description = "All nodes from the shared GUI scene",
                .mime_type = "application/json"},
            [viewer_impl](const std::string& uri) -> std::expected<std::vector<McpResourceContent>, std::string> {
                return post_and_wait(viewer_impl, [viewer_impl, uri]() -> std::expected<std::vector<McpResourceContent>, std::string> {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return std::unexpected("Scene manager not initialized");

                    const auto& scene = scene_manager->getScene();
                    SceneNodeCounts counts(scene);
                    json nodes = json::array();
                    for (const auto* const node : scene.getNodes()) {
                        if (!node)
                            continue;
                        nodes.push_back(node_summary_json(scene, *node, &counts));
                    }

                    return single_json_resource(uri, json{{"count", nodes.size()}, {"nodes", std::move(nodes)}});
                });
            });

        registry.register_resource(
            McpResource{
                .uri = "lichtfeld://scene/selected_nodes",
                .name = "Selected Scene Nodes",
                .description = "Currently selected nodes from the shared GUI scene",
                .mime_type = "application/json"},
            [viewer_impl](const std::string& uri) -> std::expected<std::vector<McpResourceContent>, std::string> {
                return post_and_wait(viewer_impl, [viewer_impl, uri]() -> std::expected<std::vector<McpResourceContent>, std::string> {
                    auto* const scene_manager = viewer_impl->getSceneManager();
                    if (!scene_manager)
                        return std::unexpected("Scene manager not initialized");

                    const auto& scene = scene_manager->getScene();
                    SceneNodeCounts counts(scene);
                    json nodes = json::array();
                    for (const auto& name : scene_manager->getSelectedNodeNames()) {
                        if (const auto* const node = scene.getNode(name))
                            nodes.push_back(node_summary_json(scene, *node, &counts));
                    }

                    return single_json_resource(uri, json{{"count", nodes.size()}, {"nodes", std::move(nodes)}});
                });
            });

        LOG_INFO("Registered GUI-native MCP scene resources");
    }

} // namespace lfs::app
