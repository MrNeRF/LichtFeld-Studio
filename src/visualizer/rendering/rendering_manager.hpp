/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "camera_interaction_service.hpp"
#include "core/cuda/undistort/undistort.hpp"
#include "core/error.hpp"
#include "core/event_bridge/scoped_handler.hpp"
#include "core/export.hpp"
#include "core/temporal_playback.hpp"
#include "core/tensor.hpp"
#include "core/uuid.hpp"
#include "dirty_flags.hpp"
#include "frame_demand.hpp"
#include "framerate_controller.hpp"
#include "internal/viewport.hpp"
#include "io/loader.hpp"
#include "passes/vulkan_depth_blit_pass.hpp"
#include "passes/vulkan_environment_pass.hpp"
#include "passes/vulkan_mesh_pass.hpp"
#include "passes/vulkan_split_view_pass.hpp"
#include "render_animation_state.hpp"
#include "rendering/rendering.hpp"
#include "rendering/scene_upscaler_registry.hpp"
#include "rendering/screen_overlay_renderer.hpp"
#include "rendering_types.hpp"
#include "shaders/shader_service.hpp"
#include "spark_lod_controller.hpp"
#include "split_view_service.hpp"
#include "stale_frame_guard.hpp"
#include "viewport_appearance_correction.hpp"
#include "viewport_artifact_service.hpp"
#include "viewport_frame_lifecycle_service.hpp"
#include "viewport_interaction_context.hpp"
#include "viewport_interop_service.hpp"
#include "viewport_overlay_service.hpp"
#include "visualizer/app_store.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>

namespace lfs::core {
    class Camera;
    class Scene;
    class SceneNode;
    class SplatData;
    struct SplatLodTree;
    class Tensor;
} // namespace lfs::core

namespace lfs::io::video {
    class CubeLut;
}

namespace lfs::io {
    class PipelinedImageLoader;
}

namespace lfs::core::events::ui {
    struct GridSettingsChanged;
    struct PointCloudModeChanged;
    struct RenderSettingsChanged;
} // namespace lfs::core::events::ui

namespace lfs::core::events::cmd {
    struct ToggleIndependentSplitView;
} // namespace lfs::core::events::cmd

namespace lfs::vis {
    class VulkanContext;
    class VksplatViewportRenderer;
    class PointCloudVulkanRenderer;
    struct VulkanViewportPassParams;

    class SceneManager;
    struct SceneRenderState;
    struct FrameContext;
    class TrainerManager;

    struct ExportImageRequest {
        glm::mat3 rotation{1.0f};
        glm::vec3 translation{0.0f};
        float focal_length_mm = 0.0f;
        int width = 0;
        int height = 0;
        // Positive for viewport exports: ortho_scale_override is the source
        // viewport scale. Zero keeps native-resolution rasterization and scale.
        int reference_height = 0;
        std::optional<bool> orthographic_override;
        std::optional<float> ortho_scale_override;
        ExportPostProcessMode mode = ExportPostProcessMode::Opaque;
    };

    class LFS_VIS_API RenderingManager {
    public:
        struct VulkanMeshFrame;

        struct RenderContext {
            const Viewport& viewport;
            const RenderSettings& settings;
            glm::ivec2 screen_size_px{0, 0};
            const ViewportRegion* viewport_region = nullptr;
            SceneManager* scene_manager = nullptr;
            VulkanContext* vulkan_context = nullptr;
            bool deterministic_export = false;
            bool offscreen_capture = false;
            VulkanMeshFrame* offscreen_mesh_frame = nullptr;
            int offscreen_reference_height = 0;
            float offscreen_render_scale = 1.0f;
            std::optional<lfs::rendering::CameraIntrinsics> intrinsics_override = std::nullopt; // Off-axis camera, in offscreen pixels.
            glm::vec2 ortho_shear{0.0f};
            float ortho_focus_distance = 0.0f;
            bool preparing_import = false;
            core::Uuid provisional_import_node;
            bool on_screen = false; // the viewer shows the frame, so its custom effects count as displayed
        };

        struct VulkanFrameResult {
            std::shared_ptr<const lfs::core::Tensor> image = {};
            VkImage external_image = VK_NULL_HANDLE;
            VkImageView external_image_view = VK_NULL_HANDLE;
            VkImageLayout external_image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            std::uint64_t external_image_generation = 0;
            VkSemaphore completion_semaphore = VK_NULL_HANDLE;
            std::uint64_t completion_value = 0;
            // Bumps only when the underlying image content changes (fresh render).
            // Cache-HIT frames keep the previous value so downstream consumers
            // (e.g. CUDA→Vulkan interop upload) can skip work by generation.
            std::uint64_t image_generation = 0;
            std::uint64_t split_left_image_generation = 0;
            glm::ivec2 size{0, 0};       // valid/logical viewport extent
            glm::ivec2 alloc_size{0, 0}; // bucketed image extent (0 = treat as size)
            bool flip_y = false;
            // True only when this output was rendered for the logical viewport
            // extent in the current request. Internal reconstruction resolution
            // may differ from that extent.
            bool matches_viewport_extent = false;
            bool rendered = false; // Fresh output; cached and deferred results stay false.
            bool deferred = false; // Contended, throttled, or parked retry; cached output may be stale.
            bool offscreen_unsupported = false;

            // Split-view right panel. The left panel reuses the `image` slot above
            // (rideshares the existing scene-image interop). When this is set, the
            // gui-side split interop slot uploads it in parallel to the left panel.
            std::shared_ptr<const lfs::core::Tensor> split_right_image{};
            std::uint64_t split_right_image_generation = 0;
            glm::ivec2 split_right_size{0, 0};
            bool split_right_flip_y = false;
        };

        RenderingManager();
        ~RenderingManager();
        void setWakeCallback(std::function<void()> callback);
        [[nodiscard]] FrameDemandLedger& frameDemandLedger() { return frame_demand_ledger_; }
        [[nodiscard]] const FrameDemandLedger& frameDemandLedger() const { return frame_demand_ledger_; }

        // Initialize rendering resources
        void initialize();
        bool isInitialized() const { return initialized_; }
        void releaseSceneModelResources();
        void stopCameraMetricsWorker();
        void beginImportRenderCheck(uint64_t scene_generation);
        bool importUsesCombinedModel() const;
        std::optional<std::string> pollImportRenderCheck(const RenderContext& context, const std::function<void()>& prepare_viewport = {});
        void cancelImportRenderCheck();

        // Main render function
        VulkanFrameResult renderVulkanFrame(const RenderContext& context);
        // Pure-Vulkan re-render of already uploaded point-cloud geometry for
        // interactive camera motion during training initialization / PTX JIT.
        [[nodiscard]] bool canRenderCachedPointCloudPreview() const;
        VulkanFrameResult renderCachedPointCloudPreview(const RenderContext& context);
        // Stereo eyes at the given poses, one output slot per eye.
        [[nodiscard]] lfs::Result<std::array<VulkanFrameResult, 2>> renderVrEyes(
            VulkanContext& context, SceneManager& scene,
            const std::array<lfs::rendering::FrameView, 2>& views);
        void releaseVrResources();
        // Turns off the view modes and overlays a headset view cannot show.
        [[nodiscard]] static RenderSettings vrRenderSettings(RenderSettings settings);
        [[nodiscard]] std::expected<void, std::string> ensureVksplatTrainingSharedScratchReady(
            VulkanContext& context,
            const lfs::core::SplatData& model,
            glm::ivec2 viewport_size);
        // Called by the viewer loop at idle cadence. Releases private viewer
        // scratch after a hysteresis window, or immediately under pressure.
        void releaseIdleVksplatScratch(bool training_active);

        enum class VksplatSelectionMaskShape : std::uint32_t {
            Brush = 0,
            Rectangle = 1,
            Polygon = 2,
            Ring = 3,
        };
        enum class MaskEligibility : std::uint8_t {
            Unfiltered,
            Eligible,
        };
        enum class ExactRingStatus : std::uint8_t {
            NotRequested,
            Unavailable,
            Hit,
            Miss,
        };
        struct SelectionCandidateMask {
            lfs::core::Tensor mask;
            MaskEligibility eligibility = MaskEligibility::Unfiltered;
            ExactRingStatus exact_ring = ExactRingStatus::NotRequested;
        };
        [[nodiscard]] std::expected<SelectionCandidateMask, std::string> buildVksplatSelectionMask(
            SceneManager& scene_manager,
            const lfs::rendering::FrameView& frame_view,
            bool equirectangular,
            VksplatSelectionMaskShape shape,
            const std::vector<glm::vec4>& primitives,
            const std::vector<glm::vec2>& polygon_vertices = {},
            std::uint32_t* picked_ring_id_out = nullptr,
            const std::optional<lfs::rendering::BoundingBox>& view_volume = std::nullopt,
            const lfs::core::Tensor* eligibility_mask = nullptr,
            std::optional<SplitViewPanelId> panel = std::nullopt);

        // Render preview image without touching the shared viewport presentation textures.
        // Custom effects see `scene_time`, the scene time by default.
        std::shared_ptr<lfs::core::Tensor> renderPreviewImage(SceneManager* scene_manager,
                                                              const glm::mat3& camera_rotation,
                                                              const glm::vec3& camera_position,
                                                              float focal_length_mm,
                                                              int width, int height,
                                                              std::optional<glm::vec3> background_color_override = std::nullopt,
                                                              std::optional<bool> orthographic_override = std::nullopt,
                                                              std::optional<float> ortho_scale_override = std::nullopt,
                                                              bool equirectangular = false,
                                                              bool deterministic_export = true,
                                                              std::optional<float> scene_time = std::nullopt,
                                                              int reference_height = 0);
        std::shared_ptr<lfs::core::Tensor> renderPreviewImageRgb8(SceneManager* scene_manager,
                                                                  const glm::mat3& camera_rotation,
                                                                  const glm::vec3& camera_position,
                                                                  float focal_length_mm,
                                                                  int width, int height,
                                                                  std::optional<glm::vec3> background_color_override = std::nullopt,
                                                                  std::optional<bool> orthographic_override = std::nullopt,
                                                                  std::optional<float> ortho_scale_override = std::nullopt,
                                                                  int reference_height = 0,
                                                                  bool equirectangular = false);

        std::shared_ptr<lfs::core::Tensor> renderLightFieldViewRgb8(
            SceneManager* scene_manager, const glm::mat3& rotation, const glm::vec3& position,
            int width, int height, float fov_degrees, float principal_shift_x,
            float near_distance, float far_distance);

        // Image + per-pixel linear depth from the same viewport render. When
        // expected_depth is true, depth is alpha-weighted expected depth instead
        // of median depth. image is [H,W,3] and depth is [H,W], both CPU float32.
        struct PreviewRgbd {
            std::shared_ptr<lfs::core::Tensor> image;
            std::shared_ptr<lfs::core::Tensor> depth;
        };
        PreviewRgbd renderPreviewImageAndDepth(SceneManager* scene_manager,
                                               const glm::mat3& camera_rotation,
                                               const glm::vec3& camera_position,
                                               float focal_length_mm,
                                               int width, int height,
                                               bool expected_depth = false,
                                               std::optional<glm::vec3> background_color_override = std::nullopt,
                                               std::optional<bool> orthographic_override = std::nullopt,
                                               std::optional<float> ortho_scale_override = std::nullopt,
                                               int reference_height = 0);
        std::shared_ptr<lfs::core::Tensor> renderPreviewImageRgba8(SceneManager* scene_manager,
                                                                   const glm::mat3& camera_rotation,
                                                                   const glm::vec3& camera_position,
                                                                   float focal_length_mm,
                                                                   int width, int height,
                                                                   std::optional<bool> orthographic_override = std::nullopt,
                                                                   std::optional<float> ortho_scale_override = std::nullopt,
                                                                   int reference_height = 0,
                                                                   bool equirectangular = false);
        std::shared_ptr<lfs::core::Tensor> renderPreviewImage(const lfs::core::SplatData& model,
                                                              SceneRenderState scene_state,
                                                              const glm::mat3& camera_rotation,
                                                              const glm::vec3& camera_position,
                                                              float focal_length_mm,
                                                              int width, int height,
                                                              std::optional<glm::vec3> background_color_override = std::nullopt,
                                                              std::optional<bool> orthographic_override = std::nullopt,
                                                              std::optional<float> ortho_scale_override = std::nullopt,
                                                              bool equirectangular = false,
                                                              bool deterministic_export = true);
        std::shared_ptr<lfs::core::Tensor> renderPreviewImageRgb8(const lfs::core::SplatData& model,
                                                                  SceneRenderState scene_state,
                                                                  const glm::mat3& camera_rotation,
                                                                  const glm::vec3& camera_position,
                                                                  float focal_length_mm,
                                                                  int width, int height,
                                                                  std::optional<glm::vec3> background_color_override = std::nullopt,
                                                                  std::optional<bool> orthographic_override = std::nullopt,
                                                                  std::optional<float> ortho_scale_override = std::nullopt,
                                                                  bool equirectangular = false);
        std::shared_ptr<lfs::core::Tensor> renderPreviewImageRgba8(const lfs::core::SplatData& model,
                                                                   SceneRenderState scene_state,
                                                                   const glm::mat3& camera_rotation,
                                                                   const glm::vec3& camera_position,
                                                                   float focal_length_mm,
                                                                   int width, int height,
                                                                   std::optional<bool> orthographic_override = std::nullopt,
                                                                   std::optional<float> ortho_scale_override = std::nullopt,
                                                                   bool equirectangular = false);
        void releasePreviewImageResources();

        // One-shot export: (tiled) preview render followed by the streamed GPU
        // post-process (PPISP correction and, for EnvironmentComposite, HDRI
        // background compositing). Returns the final CPU u8 HWC image. Must run
        // on the viewer thread.
        using ExportImageRequest = vis::ExportImageRequest;
        [[nodiscard]] std::expected<lfs::core::Tensor, std::string> renderExportImage(
            SceneManager* scene_manager, const ExportImageRequest& request);

        // Direct GPU transparent RGBA export fallback, inside the same exporting draw as renderExportImage.
        [[nodiscard]] Result<core::Tensor> renderTransparentExportFallback(
            SceneManager* scene_manager, const ExportImageRequest& request);

        [[nodiscard]] lfs::io::SplatTensorAllocator makeSplatTensorAllocator() const;

        void markDirty(DirtyMask flags, FrameReason reason, std::string detail = {});
        void markCameraPoseChanged();

        [[nodiscard]] bool pollDirtyState();
        [[nodiscard]] DirtyMask pendingDirtyMask() const { return dirty_mask_.load(std::memory_order_relaxed); }
        // The training preview refreshes on its own cadence, not only when an
        // unrelated redraw happens to notice it is due.
        void pollTrainingRefresh(bool is_training, int current_iteration);
        void commitTrainingPreview(int current_iteration, bool restart_clock = false);
        [[nodiscard]] double secondsUntilTrainingRefresh() const;
        // Seconds until an over-budget navigation render may run (camera at
        // rest); +inf when no settle is pending.
        [[nodiscard]] double secondsUntilCameraSettle() const;
        // Re-arms a parked passive training refresh once its render can claim the arena.
        void pollParkedArenaRetry(const SceneManager* scene_manager = nullptr);
        [[nodiscard]] bool hasParkedArenaRetry() const { return parked_arena_retry_ != 0; }
        // Re-arms a parked render once trainer model/render locks are uncontended.
        void pollParkedLockRetry(const SceneManager* scene_manager);
        [[nodiscard]] bool hasParkedLockRetry() const { return parked_lock_retry_ != 0; }
        [[nodiscard]] bool hasParkedTrainingRetry() const {
            return parked_arena_retry_ != 0 || parked_lock_retry_ != 0;
        }
        void retainVksplatScratch();
        [[nodiscard]] double secondsUntilVksplatScratchRelease() const;

        void setPivotAnimationEndTime(const std::chrono::steady_clock::time_point end_time) {
            animation_state_.setPivotAnimationEndTime(end_time);
        }

        void setOverlayAnimationActive(const bool active) { animation_state_.setOverlayAnimationActive(active); }
        void setSequencerReveal(std::optional<lfs::rendering::GaussianRevealState> reveal,
                                std::optional<shaders::CustomRevealContext> custom = {}) {
            if (sequencer_reveal_ == reveal && sequencer_custom_reveal_ == custom)
                return;
            sequencer_reveal_ = reveal;
            sequencer_custom_reveal_ = custom;
            markDirty(DirtyFlag::SPLATS, FrameReason::SettingsChange);
        }

        void setShaderService(shaders::ShaderService* service) { shader_service_ = service; }
        void syncCustomPrograms();
        [[nodiscard]] std::uint64_t customEffectGeneration() const { return custom_effect_generation_; }
        void setSceneTime(float seconds);
        using TemporalSplatPreviewTimes = std::unordered_map<core::Uuid, double>;
        void setTemporalSplatTime(std::optional<double> seconds, const TemporalSplatPreviewTimes& previews = {});
        using ExportLease = shaders::ShaderService::ExportLease;
        template <class T>
        static T shaderPreparationValue() {
            if constexpr (std::is_default_constructible_v<T>)
                return T{};
            else
                return T(shaderPreparationValue<typename T::value_type>());
        }
        using ExportFrame = shaders::ShaderService::ExportFrame;
        // A lease plans the hosts its `frame` draws. Without a frame its draws link what they find missing.
        [[nodiscard]] ExportLease prepareShaderExport(ExportFrame frame, const core::SplatData* model = nullptr, const RenderSettings* settings = nullptr, bool dynamic = false);
        [[nodiscard]] Result<bool> prepareShaderExport(const ExportLease& lease, const core::SplatData* model = nullptr, const RenderSettings* settings = nullptr);
        // The frame of renderExportImage: its size, and banded splat depth when meshes are on screen.
        [[nodiscard]] ExportFrame exportImageFrame(SceneManager* scene_manager, const ExportImageRequest& request);
        // Live inputs of an offscreen frame that its copied settings do not freeze.
        struct OffscreenRevision {
            std::uint64_t render_generation = 0;
            std::uint64_t selection_generation = 0;
            std::uint64_t replacement_epoch = 0;
            std::uint64_t custom_effect_generation = 0;
            float scene_time = 0.0f;
            std::optional<double> temporal_seconds;
            TemporalSplatPreviewTimes temporal_previews;
            std::optional<lfs::rendering::GaussianRevealState> reveal;
            std::optional<shaders::CustomRevealContext> custom_reveal;
            std::shared_ptr<const std::filesystem::path> environment_map;
            std::shared_ptr<const lfs::core::SkyboxSHSnapshot> skybox;
            float rasterization_scale = 1.0f; // Follows the height of the live view.
            bool orthographic = false;
            float ortho_scale = 0.0f;
            bool operator==(const OffscreenRevision&) const = default;
        };
        [[nodiscard]] OffscreenRevision offscreenRevision(const SceneManager& scene_manager, int target_height, int reference_height) const;
        Status selectExportPrograms(std::string_view host);
        template <class Post, class Draw>
        auto drawWithShaders(const ExportLease* lease, Post&& post, Draw&& draw, std::stop_token stop = {}, const std::function<Result<bool>()>& prepare = {}) -> std::invoke_result_t<Draw&>;
        // `frame` describes what `draw` renders; it runs on the viewer thread, only when shaders are bound.
        template <class Post, class Draw>
        auto drawWithShaders(bool exporting, Post&& post, Draw&& draw, const std::function<ExportFrame()>& frame) -> std::invoke_result_t<Draw&> {
            using Image = std::invoke_result_t<Draw&>;
            ExportLease lease;
            bool use_lease = exporting;
            const auto caller = std::this_thread::get_id();
            auto captured = post([&]() -> Image {
                use_lease |= caller != std::this_thread::get_id();
                if (use_lease) {
                    lease = prepareShaderExport(shader_service_ && shader_service_->hasBindings() ? frame() : ExportFrame{});
                    lease.live_request = !exporting;
                }
                return shaderPreparationValue<typename Image::value_type>();
            });
            if (!captured)
                return captured;
            return drawWithShaders(use_lease ? &lease : nullptr, std::forward<Post>(post), std::forward<Draw>(draw));
        }

        // Why displayed splats may stand elsewhere than their stored positions.
        enum class SplatMotion : std::uint8_t {
            None,
            Reveal,       // a reveal effect moves them
            CustomEffect, // the frame on screen ran a custom program, which may move them
        };
        [[nodiscard]] SplatMotion displayedSplatMotion() const;
        [[nodiscard]] SceneRenderState buildSelectionRenderState(
            SceneManager& scene_manager,
            bool match_isolation = false,
            std::optional<SplitViewPanelId> panel = std::nullopt);
        [[nodiscard]] bool selectionIsolationEnabled() const;
        [[nodiscard]] core::Tensor selectionVisibility(SceneManager& scene_manager, bool match_isolation);
        struct SelectionVisibilityRevision {
            bool isolation_enabled = false;
            SplitViewMode split_view_mode = SplitViewMode::Disabled;
            std::uint64_t isolation_revision = 0;
            bool temporal_active = false;
            double temporal_seconds = 0.0;
            std::uint64_t temporal_revision = 0;
        };
        [[nodiscard]] SelectionVisibilityRevision selectionVisibilityRevision() const;
        [[nodiscard]] std::optional<int32_t> resolveComparisonPanelNodeId(
            const core::Scene& scene, SplitViewPanelId panel) const;
        [[nodiscard]] std::optional<RayPickScope> resolvePanelRayPickScope(
            const core::Scene& scene, SplitViewPanelId panel) const;
        [[nodiscard]] std::optional<std::vector<bool>> panelSelectionNodeMask(
            const SceneManager& scene_manager,
            std::optional<SplitViewPanelId> panel) const;
        void applyPanelSelectionScope(
            const SceneManager& scene_manager,
            SceneRenderState& scene_state,
            std::optional<SplitViewPanelId> panel) const;
        [[nodiscard]] static bool validateSelectionTransformMapping(const SceneRenderState& scene_state);

        // Interactive edits validate changed environment maps before committing settings.
        [[nodiscard]] lfs::Result<void> updateSettingsFromUser(const RenderSettings& settings);

        // Settings management (also used for restoring saved state).
        void restoreSettingsFromProject(const RenderSettings& settings,
                                        bool explicit_environment_mode = true);
        [[nodiscard]] bool isEnvironmentModeExplicit() const;
        struct TrainingPanorama {
            std::filesystem::path path;
            float rotation_degrees = 0.0f;
        };
        // Shows the equirectangular training background in the viewport (nullopt: training uses none). A panorama
        // that just became the training background always takes over the environment; a later user edit keeps
        // priority until the training panorama changes. The environment it replaced returns when it goes away.
        void syncTrainingPanorama(const std::optional<TrainingPanorama>& panorama);
        // The map the viewport draws, kept in step with RenderSettings::environment_map_path.
        [[nodiscard]] std::filesystem::path environmentMapPath() const;
        void updateSettings(const RenderSettings& settings);
        void setLearnedSkybox(std::shared_ptr<const lfs::core::SkyboxSHSnapshot> snapshot,
                              bool auto_enable_from_solid = false,
                              bool force_from_solid = false);
        void deactivateAutoSkyboxMode();
        void clearLearnedSkybox();
        [[nodiscard]] bool hasLearnedSkybox() const;
        [[nodiscard]] std::shared_ptr<const lfs::core::SkyboxSHSnapshot> learnedSkyboxSnapshot() const;
        bool setViewportRenderMode(std::string_view mode);
        void updateSettings(const RenderSettings& settings, DirtyMask dirty_flags);
        RenderSettings getSettings() const;
        struct CameraProjectionSettings {
            bool orthographic;
            float focal_length_mm;
            float ortho_scale;
        };
        CameraProjectionSettings getCameraProjectionSettings() const;
        void setOrthographicScale(float scale);
        // The presentation pass reports its actual runtime choice after pipeline
        // preparation. Rendering uses this feedback on the next frame so a failed
        // reconstruction pipeline never receives a reduced-resolution image.
        void reportSceneUpscalerRuntimeSelection(SceneUpscalerSelection selection);
        [[nodiscard]] SceneUpscalerSelection sceneUpscalerRuntimeSelection() const;

        // Entering computes ortho_scale so the view at the pivot matches the current
        // lens. Leaving ortho keeps the focal length the user set.
        void setOrthographic(bool enabled, float viewport_height, float distance_to_pivot,
                             bool preserve_camera_view_projection = false);
        // Projection switch for the live viewport. Entering derives each panel's scale from
        // the axial depth of its pivot; leaving moves each eye along its view axis so the
        // pivot plane keeps its on-screen size. Clears the primary panel's scale override.
        void setOrthographic(bool enabled, Viewport& primary_viewport,
                             bool preserve_camera_view_projection = false);
        // Saves the current viewport projection/focal settings before a training-camera jump
        // temporarily overrides them, and restores them once normal navigation resumes.
        void capturePreCameraViewProjection();
        void restorePreCameraViewProjection();
        // Orthographic scale (raster pixels per world unit) at which a target of
        // target_height pixels shows the world extent of the live panel (focused panel
        // in independent split by default, or primary panel otherwise).
        [[nodiscard]] float liveOrthoScaleForHeight(
            int target_height,
            std::optional<SplitViewPanelId> panel = std::nullopt) const;

        float getFovDegrees() const;
        float getFocalLengthMm() const;
        void setFocalLength(float focal_mm);

        void advanceSplitOffset();
        SplitViewInfo getSplitViewInfo() const;
        [[nodiscard]] std::optional<SplitViewInfo> getSplitViewInfoIfChanged(std::uint64_t& generation) const;
        [[nodiscard]] bool isSplitViewActive() const;
        [[nodiscard]] bool isGTComparisonActive() const;
        [[nodiscard]] bool hasGTComparisonAvailable() const;
        [[nodiscard]] bool isNodeComparisonActive() const;
        // True when the split panels have separate camera viewports.
        [[nodiscard]] bool isIndependentSplitViewActive() const;
        [[nodiscard]] GTComparisonMode getGTComparisonMode() const;
        [[nodiscard]] SplitViewMode getSplitViewMode() const;
        bool setSplitViewMode(SplitViewMode mode, const Viewport* primary_viewport = nullptr);
        bool setSplitViewNode(SplitViewPanelId panel, std::optional<int32_t> node_id, bool enter_comparison = true);
        bool setSplitViewNodes(std::optional<int32_t> left_node_id,
                               std::optional<int32_t> right_node_id,
                               bool enter_comparison = true);
        [[nodiscard]] std::pair<std::optional<int32_t>, std::optional<int32_t>> getSplitViewNodes() const;
        // Project restore may only enter/leave split modes through the service
        // transition path; it must never assign RenderSettings::split_view_mode.
        void restoreSplitViewMode(SplitViewMode mode,
                                  Viewport& primary_viewport,
                                  std::optional<float> position = std::nullopt,
                                  std::optional<size_t> offset = std::nullopt,
                                  std::optional<std::optional<int32_t>> left_node_id = std::nullopt,
                                  std::optional<std::optional<int32_t>> right_node_id = std::nullopt);
        struct IndependentPanelOverride {
            std::vector<core::Uuid> visible_nodes;
            std::vector<std::pair<core::Uuid, glm::mat4>> transforms;
        };
        struct IndependentSplitOverrides {
            std::array<IndependentPanelOverride, 2> panels;
            bool exact_surface_picking = false;
            bool wipe = false;
        };
        // Viewer-thread rendering inputs, borrowed from the active workflow's state.
        void setIndependentPanelOverrides(std::optional<IndependentSplitOverrides> overrides);
        const auto& independentPanelOverrides() const { return independent_panel_overrides_; }
        [[nodiscard]] bool isSplitWipeActive() const {
            return independent_panel_overrides_ && independent_panel_overrides_->wipe;
        }
        [[nodiscard]] float getSplitPosition() const;
        [[nodiscard]] std::optional<float> getSplitDividerScreenX(const glm::vec2& viewport_pos,
                                                                  const glm::vec2& viewport_size) const;
        void setFocusedSplitPanel(SplitViewPanelId panel);
        [[nodiscard]] SplitViewPanelId getFocusedSplitPanel() const { return split_view_service_.focusedPanel(); }
        [[nodiscard]] int getGridPlaneForPanel(SplitViewPanelId panel) const;
        void setGridPlaneForPanel(SplitViewPanelId panel, int plane);
        [[nodiscard]] Viewport& resolvePanelViewport(Viewport& primary_viewport,
                                                     SplitViewPanelId panel = SplitViewPanelId::Left);
        [[nodiscard]] const Viewport& resolvePanelViewport(const Viewport& primary_viewport,
                                                           SplitViewPanelId panel = SplitViewPanelId::Left) const;
        // Project VIEW owns both panel cameras even while split view is
        // disabled; unlike resolvePanelViewport this never aliases primary.
        [[nodiscard]] Viewport& projectSecondaryViewport() {
            return split_view_service_.secondaryViewport();
        }
        [[nodiscard]] const Viewport& projectSecondaryViewport() const {
            return split_view_service_.secondaryViewport();
        }
        [[nodiscard]] Viewport& resolveFocusedViewport(Viewport& primary_viewport);
        [[nodiscard]] const Viewport& resolveFocusedViewport(const Viewport& primary_viewport) const;

        enum class ViewerArtifactSlot : std::uint8_t {
            None,
            Main,
            SplitLeft,
            SplitRight,
        };

        struct ViewerPanelInfo {
            // `panel` is the content panel under the point. The camera may be shared.
            SplitViewPanelId panel = SplitViewPanelId::Left;
            SplitViewPanelId camera_panel = SplitViewPanelId::Left;
            const Viewport* viewport = nullptr;
            float x = 0.0f;
            float y = 0.0f;
            float width = 0.0f;
            float height = 0.0f;
            int render_width = 0;
            int render_height = 0;
            float raster_ortho_scale = 0.0f;
            ViewerArtifactSlot depth_slot = ViewerArtifactSlot::Main;
            std::optional<int32_t> content_node_id;
            bool equirectangular = false;
            std::optional<lfs::rendering::FrameView> sampling_frame;

            [[nodiscard]] bool valid() const {
                return viewport != nullptr &&
                       width > 0.0f &&
                       height > 0.0f &&
                       render_width > 0 &&
                       render_height > 0;
            }

            // Orthographic zoom of this panel for a projection sized to its render target.
            // A projection in on-screen pixels uses viewport->effectiveOrthoScale() as it is.
            [[nodiscard]] float renderOrthoScale(const float settings_ortho_scale) const {
                if (std::isfinite(raster_ortho_scale) && raster_ortho_scale > 0.0f)
                    return raster_ortho_scale;
                return viewport->rasterOrthoScale(settings_ortho_scale, render_height, height);
            }
        };
        struct MutableViewerPanelInfo {
            SplitViewPanelId panel = SplitViewPanelId::Left;
            SplitViewPanelId camera_panel = SplitViewPanelId::Left;
            Viewport* viewport = nullptr;
            float x = 0.0f;
            float y = 0.0f;
            float width = 0.0f;
            float height = 0.0f;
            int render_width = 0;
            int render_height = 0;
            float raster_ortho_scale = 0.0f;
            ViewerArtifactSlot depth_slot = ViewerArtifactSlot::Main;
            std::optional<int32_t> content_node_id;
            bool equirectangular = false;
            std::optional<lfs::rendering::FrameView> sampling_frame;

            [[nodiscard]] bool valid() const {
                return viewport != nullptr &&
                       width > 0.0f &&
                       height > 0.0f &&
                       render_width > 0 &&
                       render_height > 0;
            }

            // Orthographic zoom of this panel for a projection sized to its render target.
            // A projection in on-screen pixels uses viewport->effectiveOrthoScale() as it is.
            [[nodiscard]] float renderOrthoScale(const float settings_ortho_scale) const {
                if (std::isfinite(raster_ortho_scale) && raster_ortho_scale > 0.0f)
                    return raster_ortho_scale;
                return viewport->rasterOrthoScale(settings_ortho_scale, render_height, height);
            }
        };
        [[nodiscard]] std::optional<MutableViewerPanelInfo> resolveViewerPanel(
            Viewport& primary_viewport,
            const glm::vec2& viewport_pos,
            const glm::vec2& viewport_size,
            std::optional<glm::vec2> screen_point = std::nullopt,
            std::optional<SplitViewPanelId> panel_override = std::nullopt);
        [[nodiscard]] std::optional<ViewerPanelInfo> resolveViewerPanel(
            const Viewport& primary_viewport,
            const glm::vec2& viewport_pos,
            const glm::vec2& viewport_size,
            std::optional<glm::vec2> screen_point = std::nullopt,
            std::optional<SplitViewPanelId> panel_override = std::nullopt) const;
        // Aspect ratio and split-panel width fraction used to size finite depth-filter boxes.
        [[nodiscard]] std::pair<float, float> resolveDepthFilterBoxLayout(
            const Viewport& primary_viewport,
            const glm::vec2& viewport_pos,
            const glm::vec2& viewport_size,
            SplitViewPanelId panel) const;

        struct ContentBounds {
            float x, y, width, height;
            bool letterboxed = false;
        };
        ContentBounds getContentBounds(const glm::ivec2& viewport_size) const;

        struct GTComparisonGuideCamera {
            GTRenderCamera camera;
            glm::ivec2 render_size;
            glm::ivec2 content_size{0, 0};
            glm::ivec2 coordinate_extent{0, 0};
            int camera_uid = -1;
            int requested_view_index = -1;
            int active_view_index = -1;
            GTComparisonMode gt_mode = GTComparisonMode::RGB;
            bool undistort_enabled = false;
            bool content_size_provisional = false;
            const lfs::core::Scene* scene = nullptr;
            std::uint64_t camera_list_generation = 0;
            std::uint64_t render_generation = 0;
            std::uint64_t gt_image_cache_generation = 0;
            std::shared_ptr<const lfs::core::Camera> active_camera;
        };
        [[nodiscard]] std::optional<GTComparisonGuideCamera> getGTComparisonGuideCamera() const {
            std::lock_guard lock(vulkan_mesh_frame_mutex_);
            return vulkan_mesh_frame_.gt_camera;
        }
        [[nodiscard]] std::optional<GTComparisonGuideCamera> resolveGTComparisonGuideCamera(
            glm::ivec2 viewport_size = {0, 0}) const;
        [[nodiscard]] ContentBounds resolveGTComparisonContentBounds(
            const GTComparisonGuideCamera& gt_camera,
            const glm::ivec2& viewport_size) const;

        // Current camera tracking for GT comparison
        void setCurrentCameraId(int cam_id) {
            const bool changed = camera_interaction_service_.currentCameraId() != cam_id;
            camera_interaction_service_.setCurrentCameraId(cam_id);
            if (changed) {
                camera_interaction_service_.setCurrentCameraViewIndex(-1);
                invalidateCameraMetricsRequests(true);
            }
            markDirty(DirtyFlag::SPLIT_VIEW | DirtyFlag::PPISP, lfs::vis::FrameReason::SettingsChange);
        }
        void setCurrentCameraViewIndex(int view_index) {
            const bool changed = camera_interaction_service_.currentCameraViewIndex() != view_index;
            camera_interaction_service_.setCurrentCameraViewIndex(view_index);
            if (changed) {
                invalidateCameraMetricsRequests(true);
                markDirty(DirtyFlag::SPLIT_VIEW | DirtyFlag::PPISP | DirtyFlag::OVERLAY,
                          lfs::vis::FrameReason::SettingsChange);
            }
        }
        int getCurrentCameraId() const { return camera_interaction_service_.currentCameraId(); }
        int getCurrentCameraViewIndex() const { return camera_interaction_service_.currentCameraViewIndex(); }
        int getHoveredCameraId() const { return camera_interaction_service_.hoveredCameraId(); }

        struct CameraMetricsOverlayState {
            int camera_id = -1;
            int iteration = -1;
            float psnr = 0.0f;
            std::optional<float> ssim;
            bool used_mask = false;
            AppStore::CameraMetricsStatus status = AppStore::CameraMetricsStatus::Available;
        };

        void clearLatestCameraMetrics();

        // FPS monitoring (scene renders vs. swapchain-presented GUI frames)
        FrameRates getFrameRates() const { return frame_rates_.sample(); }
        float getAverageFPS() const { return getFrameRates().view; }
        float getPresentedAverageFPS() const { return getFrameRates().ui; }
        void sampleFrameRates(const FramePlan& plan) {
            gui_frame_rates_ = getFrameRates();
            auto activity = plan.reasons;
            activity.reset(static_cast<std::size_t>(FrameReason::FpsIdle));
            fps_idle_frame_ = activity.none();
        }
        FrameRates guiFrameRates() const { return gui_frame_rates_; }
        bool isFpsIdleFrame() const { return fps_idle_frame_; }
        void countPresentedFrame(const FramePlan& plan) {
            frame_rates_.countPresented(plan);
            frame_demand_ledger_.countPresented(plan);
        }
        void countViewRendered(const FramePlan& plan) {
            frame_rates_.countView();
            frame_demand_ledger_.countViewRendered(plan.render_views, plan);
        }
        std::optional<FrameClock::time_point> fpsIdleDeadline() const { return frame_rates_.idleDeadline(); }
        void refreshIdleFps(const FrameClock::time_point now) {
            if (frame_rates_.idleDue(now)) {
                frame_demand_ledger_.request({.reason = FrameReason::FpsIdle,
                                              .scope = FrameScope::Gui,
                                              .views = 0,
                                              .detail = "fps_window_expired"});
            }
        }

        // Access to the auxiliary rendering engine used by point-cloud, mesh, and readback paths.
        lfs::rendering::RenderingEngine* getRenderingEngine();
        [[nodiscard]] lfs::rendering::ScreenOverlayRenderer* getScreenOverlayRenderer() {
            return &screen_overlay_renderer_;
        }

        // Camera frustum picking
        int pickCameraFrustum(const glm::vec2& mouse_pos, bool bypass_throttle = false);

        // Depth access for tools: camera-space depth along the view axis at a pixel. The
        // sample carries its own validity, so a signed orthographic depth (the eye setback
        // draws geometry at and behind the eye plane, including depths of -2, -1 and 0)
        // never reads as a failed or pending query.
        [[nodiscard]] lfs::rendering::DepthSample sampleDepthAt(
            glm::ivec2 pixel,
            glm::ivec2 source_size,
            std::optional<SplitViewPanelId> panel = std::nullopt,
            bool nonblocking = false) const;
        // GUI-thread surface tools require exact published coverage or a pending retry.
        [[nodiscard]] lfs::rendering::DepthSample sampleSurfaceDepthAt(
            glm::ivec2 pixel,
            glm::ivec2 source_size,
            std::optional<SplitViewPanelId> panel = std::nullopt);
        struct ExpectedDepthSampleRequest {
            ExpectedDepthSampleRequest(const glm::ivec2 sample_pixel,
                                       const glm::ivec2 sample_source_size,
                                       lfs::rendering::FrameView sample_frame)
                : pixel(sample_pixel), source_size(sample_source_size), frame_view(std::move(sample_frame)) {}

            SceneManager* scene_manager = nullptr;
            glm::ivec2 pixel{0, 0};
            glm::ivec2 source_size;
            lfs::rendering::FrameView frame_view;
            bool equirectangular = false;
            std::optional<SplitViewPanelId> panel;
        };
        // Renders a fresh expected-depth preview for precise picking on sparse or low-opacity splats.
        [[nodiscard]] lfs::rendering::DepthSample renderExpectedDepthSampleAt(const ExpectedDepthSampleRequest& request);
        glm::ivec2 getRenderedSize() const { return viewport_artifact_service_.renderedSize(); }
        std::shared_ptr<lfs::core::Tensor> getViewportImageIfAvailable() const;
        std::shared_ptr<lfs::core::Tensor> captureViewportImage();
        [[nodiscard]] static std::shared_ptr<lfs::core::Tensor> composeSplitViewCpu(
            const VulkanSplitViewParams& params, const glm::ivec2& output_size);
        [[nodiscard]] static std::shared_ptr<lfs::core::Tensor> unpremultiplyRgbaToStraight(
            const std::shared_ptr<lfs::core::Tensor>& premul_rgba);
        [[nodiscard]] static std::shared_ptr<lfs::core::Tensor> premultiplyRgba(
            const std::shared_ptr<lfs::core::Tensor>& straight_rgba);

        // Where the 3D viewport sat inside the window framebuffer on the last frame,
        // top-left origin. Lets callers crop a full-window readback down to the viewport
        // when no render path published an offscreen image to capture.
        struct FramebufferViewportRect {
            glm::ivec2 top_left{0, 0};
            glm::ivec2 size{0, 0};

            [[nodiscard]] bool valid() const { return size.x > 0 && size.y > 0; }
        };
        [[nodiscard]] FramebufferViewportRect framebufferViewportRect() const {
            return framebuffer_viewport_rect_;
        }
        [[nodiscard]] uint64_t getViewportProjectionGeneration() const {
            return viewport_projection_generation_;
        }

        void setCursorPreviewState(bool active, float x, float y, float radius, bool add_mode = true,
                                   lfs::core::Tensor* selection_tensor = nullptr,
                                   bool saturation_mode = false, float saturation_amount = 0.0f,
                                   std::optional<SplitViewPanelId> panel = std::nullopt,
                                   int focused_gaussian_id = -1, bool highlight_splats = true);
        void clearCursorPreviewState();
        [[nodiscard]] bool isCursorPreviewActive() const { return viewport_overlay_service_.isCursorPreviewActive(); }
        [[nodiscard]] std::optional<SplitViewPanelId> getCursorPreviewPanel() const {
            return viewport_overlay_service_.cursorPreview().panel;
        }
        // True when the active cursor preview already highlights this splat with this preview selection.
        [[nodiscard]] bool cursorPreviewShows(const int focused_gaussian_id, const bool add_mode,
                                              const std::optional<SplitViewPanelId> panel,
                                              const lfs::core::Tensor* const preview_selection) const {
            const auto& cursor = viewport_overlay_service_.cursorPreview();
            return cursor.active && cursor.focused_gaussian_id == focused_gaussian_id &&
                   cursor.add_mode == add_mode && cursor.panel == panel &&
                   cursor.preview_selection == preview_selection;
        }
        void getCursorPreviewState(float& x, float& y, float& radius, bool& add_mode) const {
            const auto& cursor = viewport_overlay_service_.cursorPreview();
            x = cursor.x;
            y = cursor.y;
            radius = cursor.radius;
            add_mode = cursor.add_mode;
        }

        // Rectangle preview
        void setRectPreview(float x0, float y0, float x1, float y1, bool add_mode = true,
                            std::optional<SplitViewPanelId> panel = std::nullopt,
                            bool track_cursor = false);
        void clearRectPreview();
        [[nodiscard]] bool isRectPreviewActive() const { return viewport_overlay_service_.isRectPreviewActive(); }
        [[nodiscard]] std::optional<SplitViewPanelId> getRectPreviewPanel() const {
            return viewport_overlay_service_.rectPanel();
        }
        void getRectPreview(float& x0, float& y0, float& x1, float& y1, bool& add_mode) const {
            x0 = viewport_overlay_service_.rectX0();
            y0 = viewport_overlay_service_.rectY0();
            x1 = viewport_overlay_service_.rectX1();
            y1 = viewport_overlay_service_.rectY1();
            add_mode = viewport_overlay_service_.rectAddMode();
        }
        [[nodiscard]] bool rectPreviewTracksCursor() const {
            return viewport_overlay_service_.rectTracksCursor();
        }

        // Polygon preview (render-space points, same coordinate system as screen_positions output)
        void setPolygonPreview(const std::vector<std::pair<float, float>>& points, bool closed,
                               bool add_mode = true, std::optional<SplitViewPanelId> panel = std::nullopt);
        // Interactive polygon preview in world-space coordinates.
        void setPolygonPreviewWorldSpace(const std::vector<glm::vec3>& world_points, bool closed,
                                         bool add_mode = true,
                                         std::optional<SplitViewPanelId> panel = std::nullopt);
        void clearPolygonPreview();
        [[nodiscard]] bool isPolygonPreviewActive() const { return viewport_overlay_service_.isPolygonPreviewActive(); }
        [[nodiscard]] std::optional<SplitViewPanelId> getPolygonPreviewPanel() const {
            return viewport_overlay_service_.polygonPanel();
        }
        [[nodiscard]] const std::vector<std::pair<float, float>>& getPolygonPoints() const {
            return viewport_overlay_service_.polygonPoints();
        }
        [[nodiscard]] const std::vector<glm::vec3>& getPolygonWorldPoints() const {
            return viewport_overlay_service_.polygonWorldPoints();
        }
        [[nodiscard]] bool isPolygonClosed() const { return viewport_overlay_service_.polygonClosed(); }
        [[nodiscard]] bool isPolygonAddMode() const { return viewport_overlay_service_.polygonAddMode(); }
        [[nodiscard]] bool isPolygonPreviewWorldSpace() const {
            return viewport_overlay_service_.polygonWorldSpace();
        }

        // Lasso preview
        void setLassoPreview(const std::vector<std::pair<float, float>>& points, bool add_mode = true,
                             std::optional<SplitViewPanelId> panel = std::nullopt,
                             bool track_cursor = false);
        void clearLassoPreview();
        [[nodiscard]] bool isLassoPreviewActive() const { return viewport_overlay_service_.isLassoPreviewActive(); }
        [[nodiscard]] std::optional<SplitViewPanelId> getLassoPreviewPanel() const {
            return viewport_overlay_service_.lassoPanel();
        }
        [[nodiscard]] const std::vector<std::pair<float, float>>& getLassoPoints() const {
            return viewport_overlay_service_.lassoPoints();
        }
        [[nodiscard]] bool isLassoAddMode() const { return viewport_overlay_service_.lassoAddMode(); }
        [[nodiscard]] bool lassoPreviewTracksCursor() const {
            return viewport_overlay_service_.lassoTracksCursor();
        }

        // Vulkan mesh frame — populated by `renderVulkanFrame` when there are meshes in
        // the scene, consumed by gui_manager to feed `vulkan_viewport_pass.mesh_items`.
        struct VulkanMeshFrame {
            glm::mat4 view_projection{1.0f};
            glm::vec3 camera_position{0.0f};
            glm::vec3 camera_backward{0.0f, 0.0f, 1.0f};
            // view_projection is orthographic: meshes shade along camera_backward.
            bool orthographic = false;
            bool depth_view = false;
            float depth_view_min = 0.0f;
            float depth_view_max = 1.0f;
            bool depth_grayscale = false;
            std::vector<lfs::vis::VulkanMeshDrawItem> items;
            std::vector<lfs::vis::VulkanMeshViewportPanel> panels;
            lfs::vis::VulkanEnvironmentParams environment;
            lfs::vis::VulkanDepthBlitParams depth_blit;
            lfs::vis::VulkanSplitViewParams split_view;
            std::optional<GTComparisonGuideCamera> gt_camera;
            // Color source published with this frame's linear splat depth.
            VkImageView dof_color_view = VK_NULL_HANDLE;
            std::uint64_t dof_color_generation = 0;
        };
        void setVulkanMeshFrame(VulkanMeshFrame frame);
        [[nodiscard]] VulkanMeshFrame getVulkanMeshFrame() const {
            std::lock_guard lock(vulkan_mesh_frame_mutex_);
            return vulkan_mesh_frame_;
        }
        [[nodiscard]] bool hasVulkanMeshItems() const {
            std::lock_guard lock(vulkan_mesh_frame_mutex_);
            return !vulkan_mesh_frame_.items.empty();
        }
        [[nodiscard]] bool hasViewportDepthOfFieldSource() const {
            std::lock_guard lock(vulkan_mesh_frame_mutex_);
            return vulkan_mesh_frame_.dof_color_generation != 0;
        }
        [[nodiscard]] static bool viewportDepthOfFieldTrainingBlocked(const SceneManager*);
        [[nodiscard]] static bool viewportDepthOfFieldEligible(const RenderSettings&, const SceneManager*);
        [[nodiscard]] static bool viewportDepthOfFieldActive(const RenderSettings&, const SceneManager*);
        [[nodiscard]] static bool viewportCameraEffectsActive(const RenderSettings&, const SceneManager*);
        void advanceCameraAtmosphere(double seconds);
        void clearVulkanMeshFrame();

        // Preview selection
        void setPreviewSelection(lfs::core::Tensor* preview, bool add_mode = true) {
            viewport_overlay_service_.setPreviewSelection(preview, add_mode);
            markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        }
        void clearPreviewSelection() {
            viewport_overlay_service_.clearPreviewSelection();
            markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        }
        void clearSelectionPreviews();

        // Selection preview mode for viewport interaction overlays
        void setSelectionPreviewMode(SelectionPreviewMode mode) {
            viewport_overlay_service_.setSelectionPreviewMode(mode);
        }
        [[nodiscard]] SelectionPreviewMode getSelectionPreviewMode() const {
            return viewport_overlay_service_.selectionPreviewMode();
        }
        void setExactSurfacePicking(const bool enabled) {
            if (exact_surface_picking_ == enabled)
                return;
            exact_surface_picking_ = enabled;
            markDirty(DirtyFlag::VIEWPORT, FrameReason::SettingsChange);
        }
        [[nodiscard]] bool exactSurfacePicking() const {
            return independent_panel_overrides_ ? independent_panel_overrides_->exact_surface_picking : exact_surface_picking_;
        }
        void configureSurfacePicking(FrameContext& frame) const;

        void setGaussianSelectionVisible(const bool visible) {
            if (gaussian_selection_visible_ == visible)
                return;
            gaussian_selection_visible_ = visible;
            markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        }
        [[nodiscard]] int getHoveredGaussianId() const { return viewport_overlay_service_.hoveredGaussianId(); }

        // Gizmo state for wireframe sync during manipulation
        void setCropboxGizmoState(bool active, const glm::vec3& min, const glm::vec3& max,
                                  const glm::mat4& world_transform, bool affects_render,
                                  int parent_node_index, core::NodeId node_id) {
            viewport_overlay_service_.setCropbox(active, min, max, world_transform, affects_render, parent_node_index,
                                                 node_id);
        }
        void setEllipsoidGizmoState(bool active, const glm::vec3& radii,
                                    const glm::mat4& world_transform, bool affects_render,
                                    int parent_node_index, core::NodeId node_id) {
            viewport_overlay_service_.setEllipsoid(active, radii, world_transform, affects_render, parent_node_index,
                                                   node_id);
        }
        void setCropPolygonGizmoState(bool active, const std::vector<glm::vec2>& vertices, float half_depth,
                                      const glm::mat4& world_transform, bool affects_render,
                                      int parent_node_index, core::NodeId node_id) {
            viewport_overlay_service_.setCropPolygon(active, vertices, half_depth, world_transform, affects_render,
                                                     parent_node_index, node_id);
        }
        void setCropPolygonGizmoActive(bool active) { viewport_overlay_service_.setCropPolygonActive(active); }
        // Polygon outline being drawn (visualizer world); empty clears the preview.
        void setCropPolygonDraft(std::vector<glm::vec3> points, std::optional<glm::vec3> cursor) {
            viewport_overlay_service_.setCropPolygonDraft(std::move(points), cursor);
        }
        void setCropboxGizmoActive(bool active) { viewport_overlay_service_.setCropboxActive(active); }
        void setEllipsoidGizmoActive(bool active) { viewport_overlay_service_.setEllipsoidActive(active); }
        [[nodiscard]] GizmoState getGizmoState() const { return viewport_overlay_service_.makeFrameGizmoState(); }

        void setViewportResizeActive(
            bool active,
            ViewportResizeRenderPolicy render_policy = ViewportResizeRenderPolicy::InteractivePreview);
        [[nodiscard]] bool isViewportResizeDeferring() const {
            return frame_lifecycle_service_.isResizeDeferring();
        }

        [[nodiscard]] ViewportInteropService& viewportInterop();
        [[nodiscard]] const ViewportInteropService& viewportInterop() const;
        void prepareViewportInterop(VulkanContext& context);
        void bindViewportInteropParams(VulkanViewportPassParams& params,
                                       std::size_t frame_slot,
                                       bool export_locked);
        void shutdownViewportInterop(VulkanContext* context = nullptr);
        [[nodiscard]] bool hasPendingViewportResizeSettle() const {
            return frame_lifecycle_service_.hasPendingResizeSettle();
        }
        [[nodiscard]] bool viewportResizeSettleReady() const {
            return frame_lifecycle_service_.resizeSettleReady();
        }
        [[nodiscard]] double secondsUntilViewportResizeSettleReady() const {
            return frame_lifecycle_service_.secondsUntilResizeSettleReady();
        }
        // LOD management
        void setLodAvailable(bool available);
        void setLodEnabled(bool enabled);
        [[nodiscard]] SparkLodController::Stats getLodStats() const;

    private:
        enum class PreviewImageReadback {
            FloatRgb,
            UInt8Rgb,
            UInt8Rgba,
        };

        struct PreviewImageReadbackConfig {
            lfs::core::DataType dtype = lfs::core::DataType::Float32;
            int channels = 3;
            std::optional<bool> transparent_background_override;
        };

        [[nodiscard]] static PreviewImageReadbackConfig previewImageReadbackConfig(
            PreviewImageReadback readback,
            bool has_background_color_override);
        void clearVulkanViewportImageState(glm::ivec2 size = {0, 0},
                                           bool flip_y = false,
                                           glm::ivec2 alloc_size = {0, 0});
        void unbindViewportSceneImage();
        void retireViewportOutput();
        [[nodiscard]] float exportRasterizationScale(int target_height, int reference_height) const;
        [[nodiscard]] std::optional<float> exportOrthoScale(std::optional<float> scale, int target_height, int reference_height) const;
        // Draws the visible meshes over a finished export image, depth-tested against the splats.
        [[nodiscard]] lfs::Status compositeExportMeshes(
            SceneManager* scene_manager,
            const ExportImageRequest& request,
            lfs::core::Tensor& image);

        std::shared_ptr<lfs::core::Tensor> renderPreviewImageWithState(
            SceneManager* scene_manager,
            const lfs::core::SplatData& model,
            SceneRenderState scene_state,
            const glm::mat3& camera_rotation,
            const glm::vec3& camera_position,
            float focal_length_mm,
            int width,
            int height,
            bool render_lock_held,
            std::optional<lfs::rendering::CameraIntrinsics> intrinsics_override,
            std::optional<bool> orthographic_override,
            std::optional<float> ortho_scale_override,
            std::optional<glm::vec3> background_color_override,
            PreviewImageReadback readback,
            float rasterization_scale = 1.0f,
            bool equirectangular = false,
            const RenderSettings* settings_override = nullptr,
            bool gaussian_selection_visible = true,
            bool deterministic_export = true);
        [[nodiscard]] std::expected<void, std::string> renderPreviewImageToPreviewSlotWithState(
            SceneManager* scene_manager,
            const lfs::core::SplatData& model,
            SceneRenderState scene_state,
            const glm::mat3& camera_rotation,
            const glm::vec3& camera_position,
            float focal_length_mm,
            int width,
            int height,
            bool render_lock_held,
            std::optional<lfs::rendering::CameraIntrinsics> intrinsics_override,
            glm::ivec2 subregion_origin,
            glm::ivec2 subregion_full_size,
            std::optional<bool> orthographic_override,
            std::optional<float> ortho_scale_override,
            std::optional<glm::vec3> background_color_override,
            std::optional<bool> transparent_background_override,
            float rasterization_scale = 1.0f,
            bool deterministic_export = false,
            bool equirectangular = false,
            const RenderSettings* settings_override = nullptr,
            bool gaussian_selection_visible = true,
            bool require_exact_depth = false);
        [[nodiscard]] std::expected<void, std::string> renderDepthCaptureToPreviewSlotWithState(
            SceneManager* scene_manager,
            const lfs::core::SplatData& model,
            SceneRenderState scene_state,
            const glm::mat3& camera_rotation,
            const glm::vec3& camera_position,
            float focal_length_mm,
            int width,
            int height,
            bool render_lock_held,
            bool expected_depth,
            std::optional<lfs::rendering::CameraIntrinsics> intrinsics_override,
            std::optional<glm::vec3> background_color_override,
            std::optional<bool> orthographic_override,
            std::optional<float> ortho_scale_override,
            bool equirectangular);
        std::shared_ptr<lfs::core::Tensor> renderPreviewImageTiledWithState(
            SceneManager* scene_manager,
            const lfs::core::SplatData& model,
            SceneRenderState scene_state,
            const glm::mat3& camera_rotation,
            const glm::vec3& camera_position,
            float focal_length_mm,
            int width,
            int height,
            bool render_lock_held,
            std::optional<glm::vec3> background_color_override,
            std::optional<bool> orthographic_override,
            std::optional<float> ortho_scale_override,
            PreviewImageReadback readback,
            float rasterization_scale = 1.0f,
            bool equirectangular = false,
            bool deterministic_export = true);

        struct CameraMetricsJobRequest {
            uint64_t generation = 0;
            TrainerManager* trainer_manager = nullptr;
            int camera_id = -1;
            int iteration = -1;
            RenderSettings settings{};
        };

        struct GTComparisonImageJobRequest {
            uint64_t generation = 0;
            int camera_uid = -1;
            int camera_view_index = -1;
            GTComparisonMode mode = GTComparisonMode::RGB;
            std::filesystem::path image_path;
            int preview_max_dimension = 0;
            glm::ivec2 image_size{0, 0};
            bool undistort_requested = false;
            lfs::core::UndistortParams undistort_params{};
            lfs::rendering::DepthVisualizationMode depth_visualization_mode =
                lfs::rendering::DepthVisualizationMode::Palette;
            glm::vec3 background_color{0.0f};
            std::shared_ptr<lfs::core::Camera> camera;
            std::shared_ptr<lfs::io::PipelinedImageLoader> image_loader;
            std::shared_ptr<const lfs::io::video::CubeLut> input_lut; // color conversion of the photos; RGB only
            std::chrono::steady_clock::time_point queued_at{};
        };

        enum class GTComparisonImageStatus {
            Loading,
            Ready,
            Failed,
        };

        struct GTComparisonImageLookup {
            GTComparisonImageStatus status = GTComparisonImageStatus::Loading;
            std::shared_ptr<lfs::core::Tensor> image;
            std::string error;
            std::shared_ptr<lfs::core::Tensor> stale_image;
            bool grace_elapsed = true;
        };

        static constexpr auto CAMERA_METRICS_REFRESH_INTERVAL = std::chrono::milliseconds(500);
        // Each refresh runs a full trainer forward and SSIM pass, which competes with running training.
        static constexpr auto CAMERA_METRICS_TRAINING_REFRESH_INTERVAL = std::chrono::milliseconds(2000);
        static constexpr auto GT_COMPARISON_IMAGE_GRACE_PERIOD = std::chrono::milliseconds(300);
        static constexpr auto GT_COMPARISON_IMAGE_RETRY_COOLDOWN = std::chrono::seconds(2);

        void applySplitModeChange(const SplitViewService::ModeChangeResult& result);
        void syncPreCameraViewProjectionFlagLocked() noexcept {
            has_pre_camera_view_projection_.store(
                split_view_service_.hasPreCameraViewProjection(), std::memory_order_release);
        }
        void queueCameraMetricsRefreshIfStale(SceneManager* scene_manager);
        void invalidateCameraMetricsRequests(bool clear_latest = false);
        void requestRenderFollowUp();
        // The frame renderVulkanFrame draws; that notes the custom effects it ran.
        VulkanFrameResult drawVulkanFrame(const RenderContext& context);
        VulkanFrameResult renderCachedPointCloudPreviewImpl(
            const RenderContext& context,
            std::optional<DirtyMask> explicit_dirty = std::nullopt);
        // Execution facts only; host demand is resolved before submission.
        // Gives `state` the custom effect of the displayed bindings, or of an
        // export's, at timeline `time`, if one applies.
        void attachCustomEffect(SceneRenderState& state, const SceneManager& scene_manager, float time) const;
        // The image error of a failed wait for an export's shaders; `stop` is the export's own.
        [[nodiscard]] static Error shaderWaitError(const Error& error, const std::stop_token& stop);
        [[nodiscard]] static Error shadersNotReady();
        void queueSharedScratchRetry(DirtyMask retry_dirty);
        void queueLockRetry(DirtyMask retry_dirty);
        void noteTrainingPreviewDeferred(DirtyMask frame_dirty);
        void notifyAsyncLodResultsReady();
        void requestResizeTrainingPause(TrainerManager* trainer_manager);
        void releaseResizeTrainingPause();
        void cameraMetricsWorkerLoop(std::stop_token stop_token);
        template <bool Mutate, typename Self>
        [[nodiscard]] static GTComparisonImageLookup evaluateGTComparisonImageLookup(
            Self& self,
            GTComparisonImageJobRequest request,
            std::chrono::steady_clock::time_point now,
            bool& queued);
        [[nodiscard]] static std::optional<GTComparisonImageJobRequest> buildGTComparisonImageRequest(
            int camera_uid,
            int active_view_index,
            const lfs::core::Camera& active_camera,
            glm::ivec2 preview_gt_size,
            const RenderSettings& settings,
            std::shared_ptr<lfs::core::Camera> camera_ref = {},
            std::shared_ptr<lfs::io::PipelinedImageLoader> image_loader = {},
            std::shared_ptr<const lfs::io::video::CubeLut> input_lut = {});
        // The color conversion of the photos the GT comparison shows.
        struct ShownInputLut {
            std::shared_ptr<const lfs::io::video::CubeLut> lut;
            std::string error; // why the setting is unusable
        };
        [[nodiscard]] ShownInputLut shownInputLut() const;
        [[nodiscard]] GTComparisonImageLookup getOrQueueGTComparisonImage(
            GTComparisonImageJobRequest request);
        [[nodiscard]] GTComparisonImageLookup peekGTComparisonImage(
            const GTComparisonImageJobRequest& request) const;
        [[nodiscard]] std::pair<glm::ivec2, bool> resolveGTComparisonDisplayContentSize(
            int camera_uid,
            int active_view_index,
            const lfs::core::Camera& active_camera,
            glm::ivec2 gt_output_size) const;
        void queueGTComparisonImagePrefetch(GTComparisonImageJobRequest request);
        void invalidateGTComparisonImageCache();
        void insertGTComparisonImageCacheEntry(
            const GTComparisonImageJobRequest& request,
            std::shared_ptr<lfs::core::Tensor> image,
            std::string error,
            std::chrono::steady_clock::time_point now);
        void gtComparisonImageWorkerLoop(std::stop_token stop_token);
        void releaseSceneRenderResources();
        void setupEventHandlers();
        void handleToggleSplitView();
        void handleToggleIndependentSplitView(const lfs::core::events::cmd::ToggleIndependentSplitView& event);
        void handleToggleGTComparison();
        void handleGoToCamView(int cam_id);
        void handleSplitPositionChanged(float position);
        void handleRenderSettingsChanged(const lfs::core::events::ui::RenderSettingsChanged& event);
        void handleWindowResized();
        void handleGridSettingsChanged(const lfs::core::events::ui::GridSettingsChanged& event);
        void handleTrainingStarted();
        void handleTrainingCompleted();
        void handleSceneLoaded();
        void handleSceneChanged(uint32_t mutation_flags);
        void handleSceneCleared();
        void handleNodeVisibilityChanged();
        void handlePLYAdded();
        void handlePLYRemoved();
        void handleCropBoxChanged(bool enabled);
        void handleEllipsoidChanged(bool enabled);
        void handlePointCloudModeChanged(const lfs::core::events::ui::PointCloudModeChanged& event);
        [[nodiscard]] static int clampGridPlane(int plane);
        void syncGridPlanesLocked(int plane);
        [[nodiscard]] SplitViewPanelId focusedGridPanelLocked() const;

        // Core components
        std::unique_ptr<lfs::rendering::RenderingEngine> engine_;
        lfs::rendering::ScreenOverlayRenderer screen_overlay_renderer_;
        FrameRateTracker frame_rates_;
        FrameRates gui_frame_rates_;
        bool fps_idle_frame_ = false;

        std::shared_ptr<const lfs::core::Tensor> vulkan_viewport_image_;
        std::uint64_t vulkan_viewport_image_generation_ = 0;
        std::string last_logged_vksplat_render_error_;
        bool last_vksplat_object_outline_ = false;
        std::uint64_t last_vksplat_isolation_revision_ = 0;
        std::optional<std::string> prepareImportRenderCheck(const RenderContext& context, const std::function<void()>& prepare_viewport);
        void noteImportRenderFrame(uint64_t scene_generation, std::string error = {});
        glm::ivec2 last_nonzero_viewport_size_{0, 0};
        bool import_render_check_ = false;
        bool import_render_preparing_ = false;
        uint64_t import_render_generation_ = 0;
        unsigned import_render_frames_ = 0;
        std::optional<std::string> import_render_result_;
        StaleFrameGuard vksplat_stale_frame_guard_;
        DirtyMask parked_arena_retry_ = 0;
        DirtyMask parked_lock_retry_ = 0;
        bool last_trainer_actively_running_ = false;
        // Over-budget navigation: render when the camera has rested.
        bool camera_settle_pending_ = false;
        glm::mat3 last_navigation_rotation_{1.0f};
        glm::vec3 last_navigation_translation_{0.0f};
        bool navigation_pose_valid_ = false;
        std::chrono::steady_clock::time_point camera_settle_deadline_{};
        std::chrono::steady_clock::time_point last_private_nav_render_time_{};
        [[nodiscard]] float trainingRefreshIntervalSec() const;
        std::uint64_t viewport_projection_generation_ = 1;
        std::unique_ptr<VksplatViewportRenderer> vksplat_viewport_renderer_;
        std::unique_ptr<PointCloudVulkanRenderer> point_cloud_vulkan_renderer_;
        std::unique_ptr<SparkLodController> lod_controller_;
        const lfs::core::SplatData* lod_controller_model_ = nullptr;
        // Offscreen renders have no LOD cut, so an LOD-tree model draws through its leaf view.
        [[nodiscard]] std::shared_ptr<const lfs::core::SplatData> lodLeafRenderView(const lfs::core::SplatData& model);
        // The view shares its source's tensors; keep it only while that model is still rendered.
        void releaseLodLeafRenderViewUnlessFor(const lfs::core::SplatData* model);
        std::mutex lod_leaf_view_mutex_;
        const lfs::core::SplatData* lod_leaf_view_source_ = nullptr;
        const lfs::core::SplatLodTree* lod_leaf_view_tree_ = nullptr;
        std::size_t lod_leaf_view_rows_ = 0;
        std::uint64_t lod_leaf_view_deleted_version_ = 0;
        std::shared_ptr<const lfs::core::SplatData> lod_leaf_view_;
        bool lod_controller_needs_sync_traversal_ = false;
        std::uint64_t lod_controller_page_map_generation_ = 0;
        // Cached SH0→RGB derivation for the point-cloud Vulkan path. Refreshed
        // only when the source sh0_raw() pointer/size or the data revision changes
        // so the Vulkan renderer's per-tensor upload cache stays warm across frames.
        lfs::core::Tensor point_cloud_colors_cache_;
        const void* point_cloud_colors_cache_key_ = nullptr;
        std::size_t point_cloud_colors_cache_size_ = 0;
        std::uint64_t point_cloud_colors_cache_revision_ = 0;
        // Submit serial of the last frame that drew the point cloud; its buffers
        // are released only after that frame has retired on the GPU.
        std::uint64_t point_cloud_last_frame_serial_ = 0;
        struct CachedPointCloudFilters {
            struct CropBox {
                glm::mat4 to_local{1.0f};
                glm::vec3 min{0.0f};
                glm::vec3 max{0.0f};
                bool inverse = false;
                bool desaturate = false;
            };
            struct CropEllipsoid {
                glm::mat4 to_local{1.0f};
                glm::vec3 radii{1.0f};
                bool inverse = false;
                bool desaturate = false;
            };
            struct ViewVolume {
                glm::mat4 to_local{1.0f};
                glm::vec3 min{0.0f};
                glm::vec3 max{0.0f};
                bool cull_outside = false;
            };
            std::optional<CropBox> crop;
            std::optional<CropEllipsoid> crop_ellipsoid;
            std::vector<glm::vec2> crop_polygon_vertices;
            bool has_crop_polygon = false;
            glm::mat4 crop_polygon_to_local{1.0f};
            float crop_polygon_half_depth = 1.0f;
            bool crop_polygon_inverse = false;
            bool crop_polygon_desaturate = false;
            std::optional<ViewVolume> view_volume;
        };
        CachedPointCloudFilters cached_point_cloud_filters_;
        bool cached_point_cloud_preview_active_ = false;
        // Advanced by every markDirty carrying SPLATS (SELECTION for the selection
        // revision) for a reason other than SettingsChange, from any thread: the
        // data may have changed in place, so the point cloud uploads it again.
        std::atomic<std::uint64_t> point_cloud_data_revision_{0};
        std::atomic<std::uint64_t> point_cloud_preview_selection_revision_{0};
        // One texel keeps mesh-only independent panels renderable without
        // allocating or uploading a full-size background each frame.
        std::shared_ptr<lfs::core::Tensor> mesh_only_split_background_;
        glm::vec4 mesh_only_split_background_color_{-1.0f};
        VulkanContext* last_vulkan_context_ = nullptr;
        std::atomic<bool> vksplat_terminal_release_pending_{false};
        std::chrono::steady_clock::time_point vksplat_idle_since_{};
        bool vksplat_scratch_released_ = false;
        // The arena pressure query takes the CUDA driver lock, so idle passes reuse its result.
        static constexpr auto ARENA_PRESSURE_CHECK_INTERVAL = std::chrono::milliseconds(250);
        std::chrono::steady_clock::time_point last_arena_pressure_check_{};
        bool last_arena_under_pressure_ = false;
        VkImage vulkan_external_viewport_image_ = VK_NULL_HANDLE;
        VkImageView vulkan_external_viewport_image_view_ = VK_NULL_HANDLE;
        VkImageLayout vulkan_external_viewport_image_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
        std::uint64_t vulkan_external_viewport_image_generation_ = 0;
        static constexpr std::uint64_t SPLIT_LEFT_GENERATION_BIT = 1ULL << 63;
        std::uint64_t split_view_image_generation_ = 0;
        std::uint64_t split_left_image_generation_ = 0;
        std::uint64_t split_right_image_generation_ = 0;
        const lfs::core::Tensor* split_left_source_ = nullptr;
        glm::ivec2 split_left_source_size_{0, 0};
        int split_left_source_camera_uid_ = -1;
        bool split_left_source_undistorted_ = false;
        glm::ivec2 split_right_source_size_{0, 0};
        cudaStream_t gt_comparison_worker_stream_ = nullptr;
        const lfs::core::Scene* gt_camera_index_scene_ = nullptr;
        std::uint64_t gt_camera_index_generation_ = 0;
        std::vector<std::shared_ptr<lfs::core::Camera>> gt_camera_index_cameras_;
        std::unordered_map<int, std::size_t> gt_camera_index_by_uid_;
        std::shared_ptr<lfs::core::Tensor> gt_comparison_cuda_image_;
        const lfs::core::Tensor* gt_comparison_cuda_source_ = nullptr;
        std::uint64_t gt_comparison_cuda_generation_ = 0;
        int gt_comparison_cuda_camera_uid_ = -1;
        glm::ivec2 gt_comparison_cuda_size_{0, 0};
        bool gt_comparison_cuda_undistorted_ = false;
        std::shared_ptr<lfs::core::Tensor> gt_comparison_loading_placeholder_;
        glm::ivec2 gt_comparison_loading_placeholder_size_{0, 0};
        std::shared_ptr<lfs::core::Tensor> gt_comparison_failed_placeholder_;
        glm::ivec2 gt_comparison_failed_placeholder_size_{0, 0};
        std::mutex wake_callback_mutex_;
        std::function<void()> wake_callback_;
        FrameDemandLedger frame_demand_ledger_;
        glm::ivec2 vulkan_viewport_image_size_{0, 0};
        // On-screen height and per-panel scale overrides at the last live frame.
        // A zero override means that panel follows settings_.ortho_scale.
        std::atomic<int> live_ortho_reference_height_{0};
        std::array<std::atomic<float>, 2> live_ortho_scale_overrides_{{0.0f, 0.0f}};
        glm::ivec2 vulkan_viewport_image_alloc_size_{0, 0};
        glm::ivec2 vulkan_viewport_coordinate_size_{0, 0};
        bool vulkan_viewport_image_flip_y_ = false;
        struct GTComparisonImageCacheEntry {
            int camera_uid = -1;
            int camera_view_index = -1;
            GTComparisonMode mode = GTComparisonMode::RGB;
            bool undistort_requested = false;
            std::filesystem::path image_path;
            std::uint64_t input_lut_hash = 0; // CubeLut::contentHash(), 0 without a LUT
            glm::ivec2 image_size{0, 0};
            lfs::rendering::DepthVisualizationMode depth_visualization_mode =
                lfs::rendering::DepthVisualizationMode::Palette;
            glm::vec3 background_color{0.0f};
            std::shared_ptr<lfs::core::Tensor> image;
            std::string error;
            std::chrono::steady_clock::time_point failure_time{};
            std::chrono::steady_clock::time_point last_used{};
        };
        static bool gtRequestMatches(const GTComparisonImageJobRequest& lhs,
                                     const GTComparisonImageJobRequest& rhs);
        static bool gtCacheEntryMatches(const GTComparisonImageCacheEntry& entry,
                                        const GTComparisonImageJobRequest& request);
        static constexpr std::size_t GT_COMPARISON_IMAGE_CACHE_MAX_ENTRIES = 6;
        static constexpr std::size_t GT_COMPARISON_IMAGE_CACHE_MAX_BYTES = 128ULL * 1024ULL * 1024ULL;
        static constexpr std::size_t GT_COMPARISON_IMAGE_PREFETCH_MAX_ENTRIES = 4;
        // The LUT of a dataset that is not loaded for training yet, kept so that frames do not reread its file.
        struct UntrainedInputLut {
            std::string spec;
            ShownInputLut shown;
            std::chrono::steady_clock::time_point resolved_at{};
        };
        mutable std::mutex untrained_input_lut_mutex_;
        mutable UntrainedInputLut untrained_input_lut_;
        std::list<GTComparisonImageCacheEntry> gt_comparison_image_cache_;
        std::size_t gt_comparison_image_cache_bytes_ = 0;
        mutable std::mutex gt_comparison_image_mutex_;
        std::optional<GTComparisonImageJobRequest> pending_gt_comparison_image_request_;
        std::optional<GTComparisonImageJobRequest> active_gt_comparison_image_request_;
        bool active_gt_comparison_image_is_prefetch_ = false;
        std::deque<GTComparisonImageJobRequest> prefetch_gt_comparison_image_requests_;
        uint64_t gt_comparison_image_request_generation_ = 0;
        std::atomic<uint64_t> gt_comparison_image_cache_generation_{0};
        std::condition_variable_any gt_comparison_image_cv_;
        std::jthread gt_comparison_image_worker_;
        // #1574 GT depth/normal async hold-then-swap: at most one outstanding ticket.
        // Panel keeps gt_async_held_display_ until the next ticket delivers (never blank).
        std::uint64_t gt_async_depth_ticket_ = 0;
        bool gt_async_refresh_pending_ = false;
        lfs::core::Tensor gt_async_depth_dest_{};
        GTComparisonMode gt_async_ticket_mode_ = GTComparisonMode::RGB;
        std::optional<lfs::rendering::CameraIntrinsics> gt_async_ticket_intrinsics_;
        bool gt_async_ticket_flip_y_ = false;
        lfs::rendering::FrameMetadata gt_async_ticket_metadata_{};
        std::shared_ptr<lfs::core::Tensor> gt_async_held_display_;
        bool gt_async_held_flip_y_ = false;
        lfs::rendering::FrameMetadata gt_async_held_metadata_{};
        TrainerManager* resize_training_pause_trainer_ = nullptr;
        bool resize_training_pause_active_ = false;

        // Granular dirty tracking
        std::atomic<uint32_t> dirty_mask_{DirtyFlag::ALL};
        int last_training_preview_iteration_ = -1;
        bool has_training_preview_iteration_ = false;
        int pending_training_preview_iteration_ = -1;
        bool has_pending_training_preview_iteration_ = false;
        bool training_preview_deferred_ = false;

        RenderAnimationState animation_state_;
        std::optional<lfs::rendering::GaussianRevealState> sequencer_reveal_;
        std::optional<shaders::CustomRevealContext> sequencer_custom_reveal_;
        shaders::ShaderService* shader_service_ = nullptr;
        std::uint64_t shader_sync_generation_ = 0;
        std::shared_ptr<const shaders::ShaderFrameSnapshot> custom_effect_snapshot_;
        const ExportLease* export_draw_ = nullptr;
        shaders::SnapshotPtr last_complete_;
        std::uint64_t shader_device_generation_ = 0;
        rendering::ProgramSetHandle live_programs_;
        std::shared_ptr<const shaders::DisplayRecord> display_record_;
        std::vector<std::string> custom_hosts_planned_;
        bool custom_frame_complete_ = true;
        std::uint64_t custom_effect_generation_ = 0;
        bool custom_frame_drawing_ = false; // the frame being drawn ran a custom effect
        float scene_time_ = 0.0f;
        std::optional<double> temporal_splat_seconds_;
        TemporalSplatPreviewTimes temporal_preview_times_;
        struct TemporalMotionSlotKey {
            core::Uuid uuid{};
            const core::SplatData* model = nullptr;
            size_t count = 0;
            const void* rows = nullptr;
            const void* timeline = nullptr;
            bool operator==(const TemporalMotionSlotKey&) const = default;
        };
        std::vector<TemporalMotionSlotKey> temporal_motion_slots_;
        std::vector<std::tuple<core::Uuid, size_t, std::shared_ptr<const core::TemporalPlaybackTimeline>>> temporal_motion_ranges_;
        const core::SplatData* temporal_source_ = nullptr;
        uint64_t temporal_source_generation_ = 0;
        core::Tensor temporal_motion_gpu_;
        std::optional<double> temporal_sample_seconds_;
        std::optional<std::uint64_t> temporal_sample_live_revision_;
        std::shared_ptr<const core::SplatData> temporal_sample_;
        std::uint64_t temporal_sample_revision_ = 0;
        struct IsolationViewKey {
            const core::SplatData* source = nullptr;
            std::shared_ptr<const core::Tensor> selection;
            std::uint64_t selection_generation = 0;
            std::uint64_t scene_generation = 0;
            std::uint64_t deleted_version = 0;
            std::uint64_t temporal_revision = 0;
            bool operator==(const IsolationViewKey&) const = default;
        };
        mutable std::mutex isolation_mutex_;
        IsolationViewKey isolation_view_key_;
        std::shared_ptr<const core::SplatData> isolation_view_;
        // Use a disjoint range from the canonical model's deletion revisions.
        std::uint64_t isolation_revision_ = std::uint64_t{1} << 63;
        void clearSelectionIsolationView();
        void disableSelectionIsolation();
        [[nodiscard]] std::pair<bool, SplitViewMode> selectionIsolationSettings() const;
        [[nodiscard]] bool applySelectionIsolation(SceneManager& scene_manager, SceneRenderState& state,
                                                   bool enabled, SplitViewMode split_mode);
        void applyTemporalPoseToSceneState(SceneManager* scene_manager, SceneRenderState& scene_state);
        FramebufferViewportRect framebuffer_viewport_rect_;
        ViewportArtifactService viewport_artifact_service_;
        std::unique_ptr<ViewportInteropService> viewport_interop_;

        CameraInteractionService camera_interaction_service_;
        SplitViewService split_view_service_;
        std::atomic<bool> has_pre_camera_view_projection_{false};
        std::optional<IndependentSplitOverrides> independent_panel_overrides_;
        ViewportFrameLifecycleService frame_lifecycle_service_;

        // Settings
        void applySettings(const RenderSettings& settings, DirtyMask dirty_flags, bool preserve_atmosphere_phase);
        RenderSettings settings_;
        std::shared_ptr<const std::filesystem::path> environment_map_path_ =
            std::make_shared<const std::filesystem::path>(settings_.environment_map_path);
        std::shared_ptr<const lfs::core::SkyboxSHSnapshot> learned_skybox_;
        bool learned_skybox_visible_ = true;
        const void* learned_skybox_trainer_ = nullptr;
        const void* auto_enabled_skybox_trainer_ = nullptr;
        struct EnvironmentChoice {
            EnvironmentBackgroundMode mode = EnvironmentBackgroundMode::SolidColor;
            std::string map_path;
            float rotation_degrees = 0.0f;
        };
        std::string training_panorama_path_;         // Current equirectangular training background, or empty
        bool training_panorama_shown_ = false;       // The environment is the training panorama, not a user edit
        EnvironmentChoice before_training_panorama_; // Returns when the panorama goes away
        void setEnvironmentMapPathLocked(const std::string& path);
        [[nodiscard]] bool releaseTrainingPanoramaLocked();
        bool skybox_auto_enabled_on_open_ = false;
        bool project_environment_mode_explicit_ = false;
        SceneUpscalerSelection scene_upscaler_runtime_selection_{};
        std::array<int, 2> panel_grid_planes_{{1, 1}};
        mutable std::mutex settings_mutex_;
        mutable std::mutex camera_metrics_mutex_;
        mutable std::mutex vulkan_mesh_frame_mutex_;
        VulkanMeshFrame vulkan_mesh_frame_;
        std::optional<CameraMetricsOverlayState> latest_camera_metrics_;
        std::optional<CameraMetricsJobRequest> pending_camera_metrics_request_;
        std::optional<CameraMetricsJobRequest> active_camera_metrics_request_;
        struct CameraMetricsCacheEntry {
            CameraMetricsJobRequest request;
            CameraMetricsOverlayState metrics;
        };
        std::list<CameraMetricsCacheEntry> camera_metrics_cache_;
        std::condition_variable_any camera_metrics_cv_;
        std::jthread camera_metrics_worker_;
        uint64_t camera_metrics_request_generation_ = 0;
        std::chrono::steady_clock::time_point last_camera_metrics_refresh_time_{};
        bool initialized_ = false;
        bool lod_available_ = false;

        ViewportInteractionContext viewport_interaction_context_;

        ViewportOverlayService viewport_overlay_service_;
        bool gaussian_selection_visible_ = true;
        bool exact_surface_picking_ = false;
        [[nodiscard]] std::optional<ViewerPanelInfo> resolveViewerPanelCore(
            const Viewport& primary_viewport,
            const glm::vec2& viewport_pos,
            const glm::vec2& viewport_size,
            std::optional<glm::vec2> screen_point,
            std::optional<SplitViewPanelId> panel_override) const;
        [[nodiscard]] lfs::rendering::DepthSample sampleDepthAtPixel(
            glm::ivec2 pixel,
            glm::ivec2 source_size,
            std::optional<SplitViewPanelId> panel,
            bool nonblocking,
            bool require_exact_depth) const;

        lfs::event::ScopedHandler event_handlers_;

        friend class DepthFilterContract_BoxUsesTheDatasetCameraOnScreenInAGTComparison_Test;
        friend class DepthFilterContract_GTComparisonDisplaySizingMatchesVulkanStateMachine_Test;
        friend class DepthFilterContract_GTCameraTransitionTracksRetainedPreviewAndTransformChanges_Test;
        friend class RenderingManagerEventsTest_SceneClearedResetsFrustumLoaderSyncCache_Test;
        friend class SequencerFrameDemandTest_ObjectTransportKeepsTemporalSourcesIndependent_Test;
        friend class SceneManager;
        friend class AlignDepthIntegrationTest;
        friend struct SplitOutputLifetimeTestAccess;
        friend struct HiGSExportTestAccess;
        friend struct UserShaderTestAccess;
    };

    template <class Post, class Draw>
    auto RenderingManager::drawWithShaders(const ExportLease* lease, Post&& post, Draw&& draw, std::stop_token stop, const std::function<Result<bool>()>& prepare) -> std::invoke_result_t<Draw&> {
        using Image = std::invoke_result_t<Draw&>;
        const auto fail = [](Error error) -> Image {
            if constexpr (std::is_same_v<typename Image::error_type, Error>)
                return error;
            else
                return std::unexpected(std::string(error.user_message()));
        };
        const auto caller = std::this_thread::get_id();
        for (;;) {
            const auto generation = lease && lease->changes ? lease->changes->generation.load() : 0;
            bool ready = true, inline_wait = false;
            auto result = post([&]() -> Image {
                if (stop.stop_requested())
                    return fail(shaderWaitError(make_error(ErrorInit{.code = ErrorCode::Cancelled, .domain = ErrorDomain::Rendering, .user_message = "The export was cancelled.", .detection = LFS_SOURCE_SITE_CURRENT()}), stop));
                const ExportLease* submission = lease;
                if (lease) {
                    auto prepared = prepare ? prepare() : prepareShaderExport(*lease);
                    if (!prepared && (!lease->live_request || prepared.error().code() == ErrorCode::Cancelled))
                        return fail(shaderWaitError(prepared.error(), stop));
                    if (!prepared)
                        submission = nullptr;
                    ready = !prepared || *prepared;
                    if (!ready) {
                        inline_wait = shader_service_ && shader_service_->onOwnerThread() && caller == std::this_thread::get_id();
                        return shaderPreparationValue<typename Image::value_type>();
                    }
                }
                struct Scope {
                    RenderingManager& manager;
                    const ExportLease* outer;
                    ~Scope() { manager.export_draw_ = outer; }
                } scope{*this, std::exchange(export_draw_, submission)};
                return draw();
            });
            if (lease && !lease->missing.empty())
                continue; // the draw lacked a host: the next preflight links it
            if (!result || ready)
                return result;
            if (inline_wait || !lease->changes)
                return fail(shadersNotReady());
            if (stop.stop_requested() || lease->ended())
                return fail(shaderWaitError(make_error(ErrorInit{.code = ErrorCode::Cancelled, .domain = ErrorDomain::Rendering, .user_message = "The export was cancelled.", .detection = LFS_SOURCE_SITE_CURRENT()}), stop));
            lease->changes->wait(generation, std::chrono::steady_clock::time_point::max(), stop);
        }
    }

} // namespace lfs::vis
