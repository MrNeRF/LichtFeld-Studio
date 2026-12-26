/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "render_target_id.hpp"

#include "view_render_state.hpp"
#include "view_source.hpp"

#include "camera_interaction_service.hpp"
#include "core/error.hpp"
#include "core/event_bridge/scoped_handler.hpp"
#include "core/export.hpp"
#include "core/temporal_playback.hpp"
#include "core/tensor.hpp"
#include "core/tensor_image.hpp"
#include "core/uuid.hpp"
#include "depth_window_state.hpp"
#include "dirty_flags.hpp"
#include "frame_demand.hpp"
#include "framerate_controller.hpp"
#include "gt_comparison_geometry.hpp"
#include "internal/viewport.hpp"
#include "io/loader.hpp"
#include "render_animation_state.hpp"
#include "rendering/rendering.hpp"
#include "rendering/scene_temporal_resolve.hpp"
#include "rendering/scene_upscaler_registry.hpp"
#include "rendering/screen_overlay_renderer.hpp"
#include "rendering/temporal_frame_tracker.hpp"
#include "rendering_types.hpp"
#include "shaders/shader_service.hpp"
#include "spark_lod_controller.hpp"
#include "split_view_cpu_desc.hpp"
#include "split_view_service.hpp"
#include "stale_frame_guard.hpp"
#include "viewport_appearance_correction.hpp"
#include "viewport_artifact_service.hpp"
#include "viewport_frame_lifecycle_service.hpp"
#include "viewport_frame_result.hpp"
#include "viewport_interaction_context.hpp"
#include "viewport_overlay_service.hpp"
#include "visualizer/app_store.hpp"
#include "vr/vr_eye_frame.hpp"
#include <algorithm>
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
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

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

namespace lfs::core::events::ui {
    struct GridSettingsChanged;
    struct PointCloudModeChanged;
    struct RenderSettingsChanged;
} // namespace lfs::core::events::ui

namespace lfs::vis::op {
    struct DepthWindowModeSnapshot;
}

namespace lfs::vis {
    class GraphicsContext;
    class SceneRenderer;
    class SceneCustomEffects;
    class PointSceneRenderer;

    class SceneManager;
    struct SceneRenderState;
    struct FrameContext;
    class TrainerManager;

    enum class SceneUpscalerPresetUpdate : std::uint8_t {
        UseRequested,
        RestoreRememberedForBackend,
    };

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
        bool equirectangular = false;
    };

    class LFS_VIS_API RenderingManager {
    public:
        struct RenderContext {
            ViewId view;
            const Viewport& viewport;
            const RenderSettings& settings;
            glm::ivec2 screen_size_px{0, 0};
            const ViewportRegion* viewport_region = nullptr;
            SceneManager* scene_manager = nullptr;
            GraphicsContext* graphics_context = nullptr;
            bool deterministic_export = false;
            // Set for a capture outside the window: the detached state it renders into.
            ViewRenderState* offscreen_view = nullptr;
            int offscreen_reference_height = 0;
            float offscreen_render_scale = 1.0f;
            std::optional<lfs::rendering::CameraIntrinsics> intrinsics_override = std::nullopt; // Off-axis camera, in offscreen pixels.
            glm::vec2 ortho_shear{0.0f};
            float ortho_focus_distance = 0.0f;
            bool preparing_import = false;
            core::Uuid provisional_import_node;
            bool on_screen = false; // the viewer shows the frame, so its custom effects count as displayed

            [[nodiscard]] bool offscreenCapture() const { return offscreen_view != nullptr; }
        };

        explicit RenderingManager(ViewSource& views);
        ~RenderingManager();
        void setWakeCallback(std::function<void()> callback);
        [[nodiscard]] FrameDemandLedger& frameDemandLedger() { return frame_demand_ledger_; }
        [[nodiscard]] const FrameDemandLedger& frameDemandLedger() const { return frame_demand_ledger_; }

        // Initialize rendering resources
        void initialize();
        bool isInitialized() const { return initialized_; }
        void releaseSceneModelResources();
        void clearVulkanMeshFrames();
        void beginImportRenderCheck(uint64_t scene_generation);
        bool importUsesCombinedModel() const;
        std::optional<std::string> pollImportRenderCheck(const RenderContext& context, const std::function<void()>& prepare_viewport = {});
        void cancelImportRenderCheck();

        // Main render function
        ViewportFrameResult renderFrame(const RenderContext& context);
        void publishFrameToInterop(ViewId view, const ViewportFrameResult& frame);
        // Stereo eyes at the given poses into the two VR render targets.
        [[nodiscard]] lfs::Result<std::array<vr::EyeFrame, 2>> renderVrEyes(
            GraphicsContext& context, SceneManager& scene,
            const std::array<lfs::rendering::FrameView, 2>& views);
        // Publishes a rendered eye as `view`'s scene image, for the desktop mirror; an eye
        // not rendered clears that image.
        ViewportFrameResult presentVrMirror(ViewId view, const vr::EyeFrame& eye);
        void releaseVrResources();
        // Turns off the view modes and overlays a headset view cannot show.
        [[nodiscard]] static RenderSettings vrRenderSettings(RenderSettings settings);
        [[nodiscard]] std::expected<void, std::string> ensureVksplatTrainingSharedScratchReady(
            GraphicsContext& context,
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
            std::optional<SplitViewPanelId> panel = std::nullopt,
            ViewId view = kNoView);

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
        // Renders the scene from a dataset camera's pose and intrinsics, as the GT comparison
        // view does, at max(image, camera) size: the size selection projects that camera at.
        // Returns a CPU float [H,W,3] image without touching the viewport presentation, or
        // null for an equirectangular camera or a failed render. Viewer thread only.
        std::shared_ptr<lfs::core::Tensor> renderDatasetCameraImage(SceneManager* scene_manager,
                                                                    const lfs::core::Camera& camera);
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
        // Raw raster/tone output before UInt8, PPISP and environment post-process.
        // CPU Float32 HWC linear BT709/straight RGBA; must run on the viewer thread.
        [[nodiscard]] Result<core::Tensor> renderLinearImage(SceneManager*, const ExportImageRequest&);
        [[nodiscard]] Result<core::Tensor> renderLinearImage(const core::SplatData&, SceneRenderState, const ExportImageRequest&);
        [[nodiscard]] std::expected<lfs::core::Tensor, std::string> renderExportImage(
            SceneManager* scene_manager, const ExportImageRequest& request);

        // Direct GPU transparent RGBA export fallback, inside the same exporting draw as renderExportImage.
        [[nodiscard]] Result<core::Tensor> renderTransparentExportFallback(
            SceneManager* scene_manager, const ExportImageRequest& request);

        [[nodiscard]] lfs::io::SplatTensorAllocator makeSplatTensorAllocator() const;

        void markDirty(DirtyMask flags, FrameReason reason, std::string detail = {});
        void markViewDirty(ViewId view, DirtyMask flags, FrameReason reason, std::string detail = {});
        void markCameraPoseChanged(ViewId view);
        [[nodiscard]] ViewMask viewMask(ViewId view) const;
        [[nodiscard]] ViewMask visibleViewMask() const;
        [[nodiscard]] std::vector<ViewId> ledgerViews() const {
            std::lock_guard lock(views_mutex_);
            return ledger_views_;
        }
        // Marks a discontinuous camera jump. Unlike interactive camera motion,
        // the next successfully published temporal frame must not reproject
        // history across this boundary.
        void markCameraCut(ViewId view);

        [[nodiscard]] bool pollDirtyState();
        [[nodiscard]] DirtyMask pendingDirtyMask() const;
        // The training preview refreshes on its own cadence, not only when an
        // unrelated redraw happens to notice it is due.
        void pollTrainingRefresh(bool is_training, int current_iteration);
        void requestViewportResize(ViewId view, glm::ivec2 size);
        [[nodiscard]] std::uint64_t viewInputFingerprint(const Viewport& viewport,
                                                         const SceneManager* scene_manager, ViewId view) const;
        [[nodiscard]] double secondsUntilTrainingRefresh() const;
        // Seconds until an over-budget navigation render may run (camera at
        // rest); +inf when no settle is pending.
        [[nodiscard]] double secondsUntilCameraSettle() const;
        // Re-arms a parked passive training refresh once its render can claim the arena.
        void pollParkedArenaRetry();
        [[nodiscard]] bool hasParkedArenaRetry() const {
            std::lock_guard lock(views_mutex_);
            for (const auto& [id, view] : view_states_)
                if (view->parked_arena_retry_ != 0)
                    return true;
            return false;
        }
        void retainVksplatScratch();
        [[nodiscard]] double secondsUntilVksplatScratchRelease() const;

        void setPivotAnimationEndTime(ViewId view, const std::chrono::steady_clock::time_point end_time) {
            viewState(view).animation_state_.setPivotAnimationEndTime(end_time);
        }

        void setOverlayAnimationActive(const bool active) {
            this->state().animation_state_.setOverlayAnimationActive(active);
        }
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
            std::optional<SplitViewPanelId> panel = std::nullopt,
            ViewId view = kNoView);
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
            const core::Scene& scene, SplitViewPanelId panel, ViewId view = kNoView) const;
        [[nodiscard]] std::optional<RayPickScope> resolvePanelRayPickScope(
            const core::Scene& scene, SplitViewPanelId panel, ViewId view = kNoView) const;
        [[nodiscard]] std::optional<std::vector<bool>> panelSelectionNodeMask(
            const SceneManager& scene_manager,
            std::optional<SplitViewPanelId> panel,
            ViewId view = kNoView) const;
        void applyPanelSelectionScope(
            const SceneManager& scene_manager,
            SceneRenderState& scene_state,
            std::optional<SplitViewPanelId> panel,
            ViewId view = kNoView) const;
        [[nodiscard]] static bool validateSelectionTransformMapping(const SceneRenderState& scene_state);

        // Interactive edits validate changed environment maps before committing settings.
        [[nodiscard]] lfs::Result<void> updateSettingsFromUser(const RenderSettings& settings,
                                                               SceneUpscalerPresetUpdate preset_update = SceneUpscalerPresetUpdate::UseRequested);
        [[nodiscard]] lfs::Result<void> validateSettingsFromUser(const RenderSettings& settings) const;

        // Settings management (also used for restoring saved state).
        void restoreSettingsFromProject(const RenderSettings& settings,
                                        bool explicit_environment_mode = true);
        [[nodiscard]] bool isEnvironmentModeExplicit() const;
        void updateSettings(const RenderSettings& settings);
        void setLearnedSkybox(std::shared_ptr<const lfs::core::SkyboxSHSnapshot> snapshot,
                              bool auto_enable_from_solid = false,
                              bool force_from_solid = false);
        void deactivateAutoSkyboxMode();
        void clearLearnedSkybox();
        [[nodiscard]] bool hasLearnedSkybox() const;
        [[nodiscard]] std::shared_ptr<const lfs::core::SkyboxSHSnapshot> learnedSkyboxSnapshot() const;
        bool setViewportRenderMode(std::string_view mode);
        void updateSettings(
            const RenderSettings& settings,
            DirtyMask dirty_flags,
            SceneUpscalerPresetUpdate preset_update = SceneUpscalerPresetUpdate::UseRequested);
        RenderSettings getSettings() const;
        RenderSettings settingsForView(ViewId view) const;
        [[nodiscard]] std::optional<RenderSettings> trySettingsForView(ViewId view) const;
        [[nodiscard]] bool updateSettingsForView(
            ViewId view, const RenderSettings& settings, DirtyMask dirty_flags = DirtyFlag::ALL,
            SceneUpscalerPresetUpdate preset_update = SceneUpscalerPresetUpdate::UseRequested);
        void editViewSettings(ViewId view, const std::function<void(ViewSettings&)>& edit);
        [[nodiscard]] ViewId activeViewId() const { return view_source_.activeView(); }
        // The presentation pass reports its actual runtime choice after pipeline
        // preparation. Rendering uses this feedback on the next frame so a failed
        // reconstruction pipeline never receives a reduced-resolution image.
        void reportSceneUpscalerRuntimeSelection(ViewId view, SceneUpscalerSelection selection);
        static void logSceneUpscalerRequest(ViewRenderState&, const RenderSettings&);
        [[nodiscard]] SceneUpscalerSelection sceneUpscalerRuntimeSelection(ViewId view = kNoView) const;
        [[nodiscard]] bool sceneUpscalerModeUnsupported(ViewId view) const;

        // Projection switch for a view. Entering derives each panel's scale from
        // the axial depth of its pivot; leaving moves each eye along its view axis so the
        // pivot plane keeps its on-screen size. Clears the primary panel's scale override.
        void setOrthographic(bool enabled, Viewport& primary_viewport, ViewId view = kNoView);
        // Orthographic scale (raster pixels per world unit) at which a target of
        // target_height pixels shows the world extent of the live panel (focused panel
        // in independent split by default, or primary panel otherwise).
        [[nodiscard]] float liveOrthoScaleForHeight(
            int target_height,
            std::optional<SplitViewPanelId> panel = std::nullopt,
            ViewId view = kNoView) const;

        float getFocalLengthMm() const;
        void setFocalLength(float focal_mm);

        void advanceSplitOffset();
        SplitViewInfo getSplitViewInfo() const;
        [[nodiscard]] std::optional<SplitViewInfo> getSplitViewInfoIfChanged(std::uint64_t& generation) const;
        [[nodiscard]] bool isGTComparisonActive() const;
        [[nodiscard]] bool hasGTComparisonAvailable() const;
        [[nodiscard]] bool isNodeComparisonActive(ViewId view = kNoView) const;
        // True when the split panels have separate camera viewports.
        [[nodiscard]] bool isIndependentSplitViewActive(ViewId view = kNoView) const;
        [[nodiscard]] bool depthWindowDragPreview(ViewId view = kNoView) const;
        void beginDepthWindowDrag(ViewId view, uint64_t& out_drag_token);
        void endDepthWindowDrag(ViewId view, uint64_t drag_token);
        void beginDepthWindowPreview(ViewId view);
        void endDepthWindowPreview(ViewId view);
        [[nodiscard]] GTComparisonMode getGTComparisonMode() const;
        [[nodiscard]] SplitViewMode getSplitViewMode() const;
        bool setSplitViewMode(SplitViewMode mode, const Viewport* primary_viewport = nullptr, ViewId view = kNoView);
        bool setSplitViewNode(SplitViewPanelId panel, std::optional<int32_t> node_id, bool enter_comparison = true,
                              ViewId view = kNoView);
        bool setSplitViewNodes(std::optional<int32_t> left_node_id,
                               std::optional<int32_t> right_node_id,
                               bool enter_comparison = true,
                               ViewId view = kNoView);
        [[nodiscard]] std::pair<std::optional<int32_t>, std::optional<int32_t>> getSplitViewNodes(ViewId view = kNoView) const;
        // Project restore may only enter/leave split modes through the service
        // transition path; it must never assign RenderSettings::split_view_mode.
        void restoreSplitViewMode(SplitViewMode mode,
                                  Viewport& primary_viewport,
                                  std::optional<float> position = std::nullopt,
                                  std::optional<size_t> offset = std::nullopt,
                                  std::optional<std::optional<int32_t>> left_node_id = std::nullopt,
                                  std::optional<std::optional<int32_t>> right_node_id = std::nullopt,
                                  ViewId view = kNoView);
        using IndependentPanelOverride = vis::IndependentPanelOverride;
        using IndependentSplitOverrides = vis::IndependentSplitOverrides;
        // Viewer-thread rendering inputs, borrowed from the active workflow's state.
        void setIndependentPanelOverrides(std::optional<IndependentSplitOverrides> overrides, ViewId view = kNoView);
        [[nodiscard]] const std::optional<IndependentSplitOverrides>& independentPanelOverrides(ViewId view = kNoView) const {
            return viewState(view == kNoView ? activeViewId() : view).independent_panel_overrides_;
        }
        [[nodiscard]] bool isSplitWipeActive(const ViewId view = kNoView) const {
            const auto& overrides = independentPanelOverrides(view);
            return overrides && overrides->wipe;
        }
        // The second camera of a split with separate viewports.
        [[nodiscard]] const Viewport& projectSecondaryViewport(ViewId view = kNoView) const;
        [[nodiscard]] Viewport& projectSecondaryViewport(ViewId view = kNoView);
        void setFocusedSplitPanel(SplitViewPanelId panel, ViewId view = kNoView);
        [[nodiscard]] SplitViewPanelId getFocusedSplitPanel(ViewId view = kNoView) const;
        [[nodiscard]] float getSplitPosition() const;
        [[nodiscard]] std::optional<float> getSplitDividerScreenX(ViewId view, const glm::vec2& viewport_pos,
                                                                  const glm::vec2& viewport_size) const;
        [[nodiscard]] DepthWindowState getDepthWindow() const;
        void setDepthWindow(const DepthWindowState& state);
        bool applyDepthWindowIfEpoch(ViewId view, const DepthWindowState& state,
                                     uint64_t expected_epoch,
                                     uint64_t drag_token);
        bool restorePinnedDepthWindow(ViewId view, const DepthWindowState& state,
                                      uint64_t expected_epoch,
                                      uint64_t drag_token);
        bool commitDepthWindowIfEpoch(ViewId view, const DepthWindowState& state,
                                      uint64_t expected_epoch,
                                      uint64_t drag_token,
                                      op::DepthWindowModeSnapshot& out_snapshot);
        [[nodiscard]] std::unique_lock<std::mutex> acquireDepthWindowTransitionLock(ViewId view) {
            return std::unique_lock<std::mutex>(viewState(view).depth_window_transition_mutex_);
        }
        [[nodiscard]] op::DepthWindowModeSnapshot depthWindowSnapshot(ViewId view) const;
        [[nodiscard]] op::DepthWindowModeSnapshot
        depthWindowBaselineSnapshotForDrag(ViewId view, uint64_t drag_token) const;
        void restoreDepthWindowStateFromProject();
        bool restoreDepthWindowSnapshotIfEpoch(const op::DepthWindowModeSnapshot& snapshot,
                                               uint64_t expected_epoch);
        [[nodiscard]] uint64_t depthWindowProjectionGeneration() const;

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
            ViewId view, Viewport& viewport,
            const glm::vec2& viewport_pos,
            const glm::vec2& viewport_size,
            std::optional<glm::vec2> screen_point = std::nullopt,
            std::optional<SplitViewPanelId> panel_override = std::nullopt);
        [[nodiscard]] std::optional<ViewerPanelInfo> resolveViewerPanel(
            ViewId view, const Viewport& viewport,
            const glm::vec2& viewport_pos,
            const glm::vec2& viewport_size,
            std::optional<glm::vec2> screen_point = std::nullopt,
            std::optional<SplitViewPanelId> panel_override = std::nullopt) const;

        struct ContentBounds {
            float x, y, width, height;
        };
        ContentBounds getContentBounds(ViewId view, const glm::ivec2& viewport_size) const;

        struct GTSelectionContext {
            GTRenderCamera camera;
            glm::ivec2 size{0, 0};
        };
        [[nodiscard]] std::optional<GTSelectionContext> gtComparisonSelectionContext(ViewId view = kNoView) const;

        [[nodiscard]] std::optional<GTPresentedView> getGTComparisonGuideCamera(ViewId view) const {
            std::lock_guard lock(settings_mutex_);
            return viewState(view).gt_guide_camera;
        }

        // Current camera tracking for GT comparison
        void setCurrentCameraId(int cam_id);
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
        [[nodiscard]] bool isGTComparisonActualSizeAvailable(
            const SceneManager* scene_manager, ViewId view = kNoView) const;
        [[nodiscard]] bool isGTComparisonActualSizeActive(ViewId view = kNoView) const {
            return viewState(view == kNoView ? activeViewId() : view).gt_comparison_published_actual_frame_.has_value();
        }
        [[nodiscard]] bool isGTComparisonActualSizeRequested(ViewId view = kNoView) const;
        [[nodiscard]] const std::string& getGTComparisonActualSizeError(ViewId view = kNoView) const {
            return viewState(view == kNoView ? activeViewId() : view).gt_comparison_actual_size_state_.error;
        }
        void retryGTComparisonActualSize();
        [[nodiscard]] glm::ivec2 getGTComparisonCropOrigin(ViewId view = kNoView) const {
            return viewState(view == kNoView ? activeViewId() : view).gt_comparison_published_actual_frame_
                       ? viewState(view == kNoView ? activeViewId() : view).gt_comparison_published_actual_frame_->crop.origin
                       : glm::ivec2{0, 0};
        }
        void setGTComparisonCropOrigin(glm::ivec2 origin, ViewId view = kNoView);
        void setGTComparisonCropOffsetFromCenter(glm::ivec2 offset, ViewId view = kNoView);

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
        [[nodiscard]] std::optional<lfs::rendering::ViewerBackend> activeViewerBackend() const {
            return this->state().viewport_artifact_service_.viewerBackend();
        }
        FrameRates getFrameRates() const { return frame_rates_.sample(); }
        float getAverageFPS() const { return getFrameRates().view; }
        float getPresentedAverageFPS() const { return getFrameRates().ui; }
        void sampleFrameRates(const FramePlan& plan) {
            gui_frame_rates_ = getFrameRates();
            auto activity = plan.reasons;
            activity.reset(static_cast<std::size_t>(FrameReason::FpsIdle));
            fps_idle_frame_ = activity.none();
        }
        [[nodiscard]] std::uint32_t temporalConvergenceRemaining() const {
            return this->state().temporal_convergence_.remaining();
        }
        // Measurement only — does not affect scene render pacing/limiting.
        FrameRates guiFrameRates() const { return gui_frame_rates_; }
        bool isFpsIdleFrame() const { return fps_idle_frame_; }
        void countPresentedFrame(const FramePlan& plan) {
            frame_rates_.countPresented(plan);
            frame_demand_ledger_.countPresented(plan);
        }
        // One viewport frame for the FPS readout; each view that rendered for the ledger.
        void countViewsRendered(const ViewMask views, const FramePlan& plan) {
            if (!views)
                return;
            frame_rates_.countView();
            for (std::size_t v = 0; v < kMaxViews; ++v)
                if (views & (ViewMask{1} << v))
                    frame_demand_ledger_.countViewRendered(ViewMask{1} << v, plan);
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
            return &this->state().screen_overlay_renderer_;
        }

        // Camera frustum picking
        int pickCameraFrustum(ViewId view, const glm::vec2& mouse_pos);

        // Depth access for tools: camera-space depth along the view axis at a pixel. The
        // sample carries its own validity, so a signed orthographic depth (the eye setback
        // draws geometry at and behind the eye plane, including depths of -2, -1 and 0)
        // never reads as a failed or pending query.
        [[nodiscard]] lfs::rendering::DepthSample sampleDepthAt(
            ViewId view,
            glm::ivec2 pixel,
            glm::ivec2 source_size,
            std::optional<SplitViewPanelId> panel = std::nullopt,
            bool nonblocking = false) const;
        // GUI-thread surface tools require exact published coverage or a pending retry.
        [[nodiscard]] lfs::rendering::DepthSample sampleSurfaceDepthAt(
            ViewId view,
            glm::ivec2 pixel,
            glm::ivec2 source_size,
            std::optional<SplitViewPanelId> panel = std::nullopt);
        struct ExpectedDepthSampleRequest {
            ExpectedDepthSampleRequest(const glm::ivec2 sample_pixel,
                                       const glm::ivec2 sample_source_size,
                                       lfs::rendering::FrameView sample_frame)
                : pixel(sample_pixel), source_size(sample_source_size), frame_view(std::move(sample_frame)) {}

            ViewId view = kNoView;
            SceneManager* scene_manager = nullptr;
            glm::ivec2 pixel{0, 0};
            glm::ivec2 source_size;
            lfs::rendering::FrameView frame_view;
            bool equirectangular = false;
            std::optional<SplitViewPanelId> panel;
        };
        // Renders a fresh expected-depth preview for precise picking on sparse or low-opacity splats.
        [[nodiscard]] lfs::rendering::DepthSample renderExpectedDepthSampleAt(const ExpectedDepthSampleRequest& request);
        glm::ivec2 getRenderedSize() const { return this->state().viewport_artifact_service_.renderedSize(); }
        std::shared_ptr<lfs::core::Tensor> getViewportImageIfAvailable() const;
        std::shared_ptr<lfs::core::Tensor> captureViewportImage();
        [[nodiscard]] static std::shared_ptr<lfs::core::Tensor> composeSplitViewCpu(
            const SplitViewCpuDesc& params, const glm::ivec2& output_size);
        [[nodiscard]] static std::shared_ptr<lfs::core::Tensor> unpremultiplyRgbaToStraight(
            const std::shared_ptr<lfs::core::Tensor>& premul_rgba);
        [[nodiscard]] static std::shared_ptr<lfs::core::Tensor> premultiplyRgba(
            const std::shared_ptr<lfs::core::Tensor>& straight_rgba);

        // Where the 3D viewport sat inside the window framebuffer on the last frame,
        // top-left origin. Lets callers crop a full-window readback down to the viewport
        // when no render path published an offscreen image to capture.

        [[nodiscard]] FramebufferViewportRect framebufferViewportRect() const {
            return this->state().framebuffer_viewport_rect_;
        }
        [[nodiscard]] uint64_t getViewportProjectionGeneration() const {
            return this->state().viewport_projection_generation_;
        }

        void setCursorPreviewState(bool active, float x, float y, float radius, bool add_mode = true,
                                   lfs::core::Tensor* selection_tensor = nullptr,
                                   bool saturation_mode = false, float saturation_amount = 0.0f,
                                   std::optional<SplitViewPanelId> panel = std::nullopt,
                                   int focused_gaussian_id = -1, bool highlight_splats = true);
        void clearCursorPreviewState();
        [[nodiscard]] bool isCursorPreviewActive() const { return this->state().viewport_overlay_service_.isCursorPreviewActive(); }
        [[nodiscard]] std::optional<SplitViewPanelId> getCursorPreviewPanel() const {
            return this->state().viewport_overlay_service_.cursorPreview().panel;
        }
        // True when the active cursor preview already highlights this splat with this preview selection.
        [[nodiscard]] bool cursorPreviewShows(const int focused_gaussian_id, const bool add_mode,
                                              const std::optional<SplitViewPanelId> panel,
                                              const lfs::core::Tensor* const preview_selection) const {
            const auto& cursor = this->state().viewport_overlay_service_.cursorPreview();
            return cursor.active && cursor.focused_gaussian_id == focused_gaussian_id &&
                   cursor.add_mode == add_mode && cursor.panel == panel &&
                   cursor.preview_selection == preview_selection;
        }
        void getCursorPreviewState(float& x, float& y, float& radius, bool& add_mode) const {
            const auto& cursor = this->state().viewport_overlay_service_.cursorPreview();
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
        [[nodiscard]] bool isRectPreviewActive() const { return this->state().viewport_overlay_service_.isRectPreviewActive(); }
        void getRectPreview(float& x0, float& y0, float& x1, float& y1, bool& add_mode) const {
            x0 = this->state().viewport_overlay_service_.rectX0();
            y0 = this->state().viewport_overlay_service_.rectY0();
            x1 = this->state().viewport_overlay_service_.rectX1();
            y1 = this->state().viewport_overlay_service_.rectY1();
            add_mode = this->state().viewport_overlay_service_.rectAddMode();
        }
        [[nodiscard]] bool rectPreviewTracksCursor() const {
            return this->state().viewport_overlay_service_.rectTracksCursor();
        }

        // Polygon preview (render-space points, same coordinate system as screen_positions output)
        void setPolygonPreview(const std::vector<std::pair<float, float>>& points, bool closed,
                               bool add_mode = true, std::optional<SplitViewPanelId> panel = std::nullopt);
        // Interactive polygon preview in world-space coordinates.
        void setPolygonPreviewWorldSpace(const std::vector<glm::vec3>& world_points, bool closed,
                                         bool add_mode = true,
                                         std::optional<SplitViewPanelId> panel = std::nullopt);
        void clearPolygonPreview();
        [[nodiscard]] bool isPolygonPreviewActive() const { return this->state().viewport_overlay_service_.isPolygonPreviewActive(); }
        [[nodiscard]] const std::vector<std::pair<float, float>>& getPolygonPoints() const {
            return this->state().viewport_overlay_service_.polygonPoints();
        }
        [[nodiscard]] const std::vector<glm::vec3>& getPolygonWorldPoints() const {
            return this->state().viewport_overlay_service_.polygonWorldPoints();
        }
        [[nodiscard]] bool isPolygonClosed() const { return this->state().viewport_overlay_service_.polygonClosed(); }
        [[nodiscard]] bool isPolygonAddMode() const { return this->state().viewport_overlay_service_.polygonAddMode(); }
        [[nodiscard]] bool isPolygonPreviewWorldSpace() const {
            return this->state().viewport_overlay_service_.polygonWorldSpace();
        }

        // Lasso preview
        void setLassoPreview(const std::vector<std::pair<float, float>>& points, bool add_mode = true,
                             std::optional<SplitViewPanelId> panel = std::nullopt,
                             bool track_cursor = false);
        void clearLassoPreview();
        [[nodiscard]] bool isLassoPreviewActive() const { return this->state().viewport_overlay_service_.isLassoPreviewActive(); }
        [[nodiscard]] const std::vector<std::pair<float, float>>& getLassoPoints() const {
            return this->state().viewport_overlay_service_.lassoPoints();
        }
        [[nodiscard]] bool isLassoAddMode() const { return this->state().viewport_overlay_service_.lassoAddMode(); }
        [[nodiscard]] bool lassoPreviewTracksCursor() const {
            return this->state().viewport_overlay_service_.lassoTracksCursor();
        }

        // The active view's last frame contains meshes.
        [[nodiscard]] bool hasVulkanMeshItems() const;
        // The active view's last frame published depth that matches its colour.
        [[nodiscard]] bool hasViewportDepthOfFieldSource() const;
        [[nodiscard]] static bool viewportDepthOfFieldTrainingBlocked(const SceneManager*);
        [[nodiscard]] static bool viewportDepthOfFieldEligible(const RenderSettings&, const SceneManager*);
        [[nodiscard]] static bool viewportDepthOfFieldActive(const RenderSettings&, const SceneManager*);
        [[nodiscard]] static bool viewportCameraEffectsActive(const RenderSettings&, const SceneManager*);
        void advanceCameraAtmosphere(double seconds);

        // Preview selection
        void setPreviewSelection(lfs::core::Tensor* preview, bool add_mode = true) {
            this->state().viewport_overlay_service_.setPreviewSelection(preview, add_mode);
            markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        }
        void clearPreviewSelection() {
            this->state().viewport_overlay_service_.clearPreviewSelection();
            markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        }
        void clearSelectionPreviews();

        // Selection preview mode for viewport interaction overlays
        void setSelectionPreviewMode(SelectionPreviewMode mode) {
            this->state().viewport_overlay_service_.setSelectionPreviewMode(mode);
        }
        [[nodiscard]] SelectionPreviewMode getSelectionPreviewMode() const {
            return this->state().viewport_overlay_service_.selectionPreviewMode();
        }
        void setExactSurfacePicking(const bool enabled) {
            if (exact_surface_picking_ == enabled)
                return;
            exact_surface_picking_ = enabled;
            markDirty(DirtyFlag::VIEWPORT, FrameReason::SettingsChange);
        }
        [[nodiscard]] bool exactSurfacePicking(const ViewId view = kNoView) const {
            const auto& overrides = independentPanelOverrides(view);
            return overrides ? overrides->exact_surface_picking : exact_surface_picking_;
        }
        void configureSurfacePicking(FrameContext& frame, ViewId view = kNoView) const;

        void setGaussianSelectionVisible(const bool visible) {
            if (gaussian_selection_visible_ == visible)
                return;
            gaussian_selection_visible_ = visible;
            markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        }
        [[nodiscard]] int getHoveredGaussianId() const { return this->state().viewport_overlay_service_.hoveredGaussianId(); }

        void setCropboxGizmoState(bool active, const glm::vec3& min, const glm::vec3& max,
                                  const glm::mat4& transform, bool affects_render, int parent_node_index,
                                  core::NodeId node_id) {
            gizmo_state_.cropbox_active = active;
            gizmo_state_.cropbox_min = min;
            gizmo_state_.cropbox_max = max;
            gizmo_state_.cropbox_transform = transform;
            gizmo_state_.cropbox_affects_render = affects_render;
            gizmo_state_.cropbox_parent_node_index = parent_node_index;
            gizmo_state_.cropbox_node_id = node_id;
        }
        void setEllipsoidGizmoState(bool active, const glm::vec3& radii,
                                    const glm::mat4& transform, bool affects_render, int parent_node_index,
                                    core::NodeId node_id) {
            gizmo_state_.ellipsoid_active = active;
            gizmo_state_.ellipsoid_radii = radii;
            gizmo_state_.ellipsoid_transform = transform;
            gizmo_state_.ellipsoid_affects_render = affects_render;
            gizmo_state_.ellipsoid_parent_node_index = parent_node_index;
            gizmo_state_.ellipsoid_node_id = node_id;
        }
        void setCropPolygonGizmoState(bool active, const std::vector<glm::vec2>& vertices, float half_depth,
                                      const glm::mat4& world_transform, bool affects_render,
                                      int parent_node_index, core::NodeId node_id) {
            gizmo_state_.crop_polygon_active = active;
            gizmo_state_.crop_polygon_affects_render = affects_render;
            gizmo_state_.crop_polygon_parent_node_index = parent_node_index;
            gizmo_state_.crop_polygon_node_id = node_id;
            if (active) {
                gizmo_state_.crop_polygon_vertices = vertices;
                gizmo_state_.crop_polygon_half_depth = half_depth;
                gizmo_state_.crop_polygon_transform = world_transform;
            } else {
                gizmo_state_.crop_polygon_vertices.clear();
            }
        }
        void setCropPolygonGizmoActive(bool active) {
            gizmo_state_.crop_polygon_active = active;
            if (!active) {
                gizmo_state_.crop_polygon_vertices.clear();
                gizmo_state_.crop_polygon_affects_render = true;
                gizmo_state_.crop_polygon_parent_node_index = -1;
                gizmo_state_.crop_polygon_node_id = core::NULL_NODE;
            }
        }
        // Polygon outline being drawn (visualizer world); empty clears the preview.
        void setCropPolygonDraft(std::vector<glm::vec3> points, std::optional<glm::vec3> cursor) {
            gizmo_state_.crop_polygon_draft = std::move(points);
            gizmo_state_.crop_polygon_draft_cursor = cursor;
        }
        void setCropboxGizmoActive(bool active) {
            gizmo_state_.cropbox_active = active;
            if (!active) {
                gizmo_state_.cropbox_affects_render = true;
                gizmo_state_.cropbox_parent_node_index = -1;
                gizmo_state_.cropbox_node_id = core::NULL_NODE;
            }
        }
        void setEllipsoidGizmoActive(bool active) {
            gizmo_state_.ellipsoid_active = active;
            if (!active) {
                gizmo_state_.ellipsoid_affects_render = true;
                gizmo_state_.ellipsoid_parent_node_index = -1;
                gizmo_state_.ellipsoid_node_id = core::NULL_NODE;
            }
        }
        // Return whether the drawn state changed, so callers redraw only then.
        bool setNodeBoxGizmoState(bool active, const glm::mat4& transform,
                                  const glm::mat4& falloff_transform, bool has_falloff) {
            const bool changed = gizmo_state_.node_box_active != active ||
                                 (active && (gizmo_state_.node_box_transform != transform ||
                                             gizmo_state_.node_box_falloff_transform != falloff_transform ||
                                             gizmo_state_.node_box_has_falloff != has_falloff));
            gizmo_state_.node_box_active = active;
            gizmo_state_.node_box_transform = transform;
            gizmo_state_.node_box_falloff_transform = falloff_transform;
            gizmo_state_.node_box_has_falloff = has_falloff;
            return changed;
        }
        bool setNodeEllipsoidGizmoState(bool active, const glm::mat4& transform,
                                        const glm::mat4& falloff_transform, bool has_falloff) {
            const bool changed = gizmo_state_.node_ellipsoid_active != active ||
                                 (active && (gizmo_state_.node_ellipsoid_transform != transform ||
                                             gizmo_state_.node_ellipsoid_falloff_transform != falloff_transform ||
                                             gizmo_state_.node_ellipsoid_has_falloff != has_falloff));
            gizmo_state_.node_ellipsoid_active = active;
            gizmo_state_.node_ellipsoid_transform = transform;
            gizmo_state_.node_ellipsoid_falloff_transform = falloff_transform;
            gizmo_state_.node_ellipsoid_has_falloff = has_falloff;
            return changed;
        }
        [[nodiscard]] GizmoState getGizmoState() const { return gizmo_state_; }

        void setViewportResizeActive(
            bool active,
            ViewportResizeRenderPolicy render_policy = ViewportResizeRenderPolicy::InteractivePreview);
        [[nodiscard]] bool isViewportResizeDeferring() const {
            std::lock_guard lock(views_mutex_);
            for (const auto& [id, view] : view_states_)
                if (view->frame_lifecycle_service_.isResizeDeferring())
                    return true;
            return false;
        }

        void clearViewportSceneImage();
        void shutdownViewportInterop(GraphicsContext* context = nullptr);
        [[nodiscard]] bool hasPendingViewportResizeSettle() const {
            std::lock_guard lock(views_mutex_);
            for (const auto& [id, view] : view_states_)
                if (view->frame_lifecycle_service_.hasPendingResizeSettle())
                    return true;
            return false;
        }
        [[nodiscard]] bool viewportResizeSettleReady() const {
            std::lock_guard lock(views_mutex_);
            for (const auto& [id, view] : view_states_)
                if (view->frame_lifecycle_service_.resizeSettleReady())
                    return true;
            return false;
        }
        [[nodiscard]] double secondsUntilViewportResizeSettleReady() const {
            std::lock_guard lock(views_mutex_);
            double wait = 1.0;
            for (const auto& [id, view] : view_states_)
                if (view->frame_lifecycle_service_.hasPendingResizeSettle())
                    wait = std::min(wait, view->frame_lifecycle_service_.secondsUntilResizeSettleReady());
            return wait;
        }
        // LOD management
        void setLodAvailable(bool available);
        void setLodEnabled(bool enabled);
        [[nodiscard]] SparkLodController::Stats getLodStats() const;

        ViewRenderState& viewState(ViewId view) const;
        void retainVisibleViews(const std::vector<ViewId>& views);
        void dropViewStates();
        bool depthWindowSnapshotCurrent(const op::DepthWindowModeSnapshot& snapshot) const;
        bool hasViewState(ViewId view) const {
            std::lock_guard lock(views_mutex_);
            return view_states_.contains(view);
        }

    private:
        ViewRenderState& state() const;
        // Every view with a state, visible or not.
        [[nodiscard]] std::vector<ViewId> knownViews() const;
        bool releaseViewTargets(ViewRenderState& view);
        mutable std::recursive_mutex views_mutex_;
        mutable std::unordered_map<ViewId, std::unique_ptr<ViewRenderState>> view_states_;
        std::vector<std::unique_ptr<ViewRenderState>> retired_view_states_;
        std::uint64_t screen_epoch_ = 0;
        std::uint64_t view_lifetime_epoch_ = 0;
        // Image generations never restart: a view that is dropped and created again
        // counts on from here, so no cache takes a new image for one it has seen.
        std::uint64_t image_generation_floor_ = 0;
        void noteImageGenerations(const ViewRenderState& view);
        mutable std::unordered_map<ViewId, std::pair<uint64_t, uint64_t>> depth_window_epochs_;
        std::shared_ptr<lfs::core::Tensor> mesh_only_split_background_;
        glm::vec4 mesh_only_split_background_color_{-1.0f};
        enum class PreviewImageReadback {
            FloatRgb,
            LinearRgba,
            LinearOpaqueRgba,
            UInt8Rgb,
            UInt8Rgba,
        };

        struct PreviewImageReadbackConfig {
            lfs::core::DataType dtype = lfs::core::DataType::Float32;
            int channels = 3;
            bool capture_float_color = false;
            std::optional<bool> transparent_background_override;
        };

        [[nodiscard]] static PreviewImageReadbackConfig previewImageReadbackConfig(
            PreviewImageReadback readback,
            bool has_background_color_override);
        [[nodiscard]] Result<core::Tensor> renderLinearImageImpl(SceneManager*, const core::SplatData*, SceneRenderState, const ExportImageRequest&);
        void clearViewportImageState(ViewRenderState& view, glm::ivec2 size = {0, 0},
                                     bool flip_y = false,
                                     glm::ivec2 alloc_size = {0, 0});
        // Drops every reference to the scene renderer's output images, in every view and
        // interop slot. Must run before a renderer that owns such images is destroyed.
        void retireViewportOutput();
        void retireViewOutput(ViewRenderState& view);
        [[nodiscard]] float exportRasterizationScale(int target_height, int reference_height) const;
        [[nodiscard]] std::optional<float> exportOrthoScale(std::optional<float> scale, int target_height, int reference_height) const;
        // Draws the visible meshes over a finished export image, depth-tested against the splats.
        [[nodiscard]] lfs::Status compositeExportMeshes(
            SceneManager* scene_manager,
            const ExportImageRequest& request,
            lfs::core::Tensor& image);

        Result<std::shared_ptr<core::Tensor>> renderPreviewImageWithState(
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
            const RenderSettings& settings,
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
            bool deterministic_export = false, bool capture_float_color = false, bool equirectangular = false,
            bool gaussian_selection_visible = true, bool require_exact_depth = false);
        [[nodiscard]] std::expected<void, std::string> renderDepthCaptureToPreviewSlotWithState(
            const RenderSettings& settings,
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
        Result<std::shared_ptr<core::Tensor>> renderPreviewImageTiledWithState(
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

        struct GTComparisonPreviewRequest {
            ViewId owner = kNoView;
            uint64_t cache_epoch = 0;
            uint64_t calibration_revision = 0;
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
            std::shared_ptr<const lfs::io::video::CubeLut> input_lut; // color conversion of the photos; RGB only
            std::chrono::steady_clock::time_point queued_at{};
        };

        struct GTComparisonFullSourceRequest {
            ViewId owner = kNoView;
            detail::GTComparisonSourceKey source_key;
            uint64_t generation = 0;
            std::chrono::steady_clock::time_point queued_at{};
        };

        using GTComparisonWorkerRequest =
            std::variant<GTComparisonPreviewRequest, GTComparisonFullSourceRequest>;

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

        struct GTComparisonFullSourceLookup {
            GTComparisonImageStatus status = GTComparisonImageStatus::Loading;
            uint64_t generation = 0;
            std::shared_ptr<lfs::core::Tensor> source;
            std::string error;
        };

        struct GTComparisonActualFrame {
            using Snapshot = GTComparisonActualFrameSnapshot;

            GTComparisonImageStatus status = GTComparisonImageStatus::Loading;
            std::shared_ptr<lfs::core::Tensor> tile;
            std::shared_ptr<lfs::core::Tensor> fallback;
            std::optional<detail::GTComparisonPixelRegion> pixel_region;
            std::optional<Snapshot> snapshot;
            glm::ivec4 content_rect{0, 0, 0, 0};
            std::string error;
        };

        static constexpr auto CAMERA_METRICS_REFRESH_INTERVAL = std::chrono::milliseconds(500);
        // Each refresh runs a full trainer forward and SSIM pass, which competes with running training.
        static constexpr auto CAMERA_METRICS_TRAINING_REFRESH_INTERVAL = std::chrono::milliseconds(2000);
        static constexpr auto GT_COMPARISON_IMAGE_GRACE_PERIOD = std::chrono::milliseconds(300);
        static constexpr auto GT_COMPARISON_IMAGE_RETRY_COOLDOWN = std::chrono::seconds(2);

        using SplitModeChange = std::function<SplitViewService::ModeChangeResult(SplitViewService&, RenderSettings&)>;
        // Runs `change` on a view's settings and applies what follows from it. With a target
        // mode, a depth-window drag ends first if the change enters or leaves the GT comparison.
        SplitViewService::ModeChangeResult changeSplitMode(ViewId view, std::optional<SplitViewMode> target_mode,
                                                           const SplitModeChange& change);
        void applySplitModeChange(ViewRenderState& view, const SplitViewService::ModeChangeResult& result);
        void queueCameraMetricsRefreshIfStale(ViewId view, SceneManager* scene_manager);
        void invalidateCameraMetricsRequests(bool clear_latest = false);
        void requestViewFollowUp(ViewRenderState& view, DirtyMask flags, FrameReason reason = FrameReason::AsyncCompletion);
        void queueSharedScratchRetry(ViewRenderState& view, DirtyMask retry_dirty);
        // The frame renderFrame draws; that notes the custom effects it ran.
        ViewportFrameResult drawFrame(const RenderContext& context);
        // The custom-effect programs of the scene renderer, null when it has none.
        [[nodiscard]] SceneCustomEffects* customEffects() const;
        // Gives `state` the custom effect of the displayed bindings, or of an
        // export's, at timeline `time`, if one applies.
        void attachCustomEffect(SceneRenderState& state, const SceneManager& scene_manager, float time) const;
        // The image error of a failed wait for an export's shaders; `stop` is the export's own.
        [[nodiscard]] static Error shaderWaitError(const Error& error, const std::stop_token& stop);
        [[nodiscard]] static Error shadersNotReady();
        void notifyAsyncLodResultsReady();
        // Fills the request's level-of-detail cut for `model` (rendering_manager_lod.cpp).
        void prepareLodRequest(const RenderSettings& settings, const lfs::core::SplatData* model,
                               lfs::rendering::ViewportRenderRequest& request,
                               std::vector<std::uint32_t>& lod_touched_chunks);
        void noteLodPageGeneration(std::uint64_t generation);
        void cameraMetricsWorkerLoop(std::stop_token stop_token);
        // Null when the camera has no reference image for the mode.
        [[nodiscard]] static std::optional<GTComparisonPreviewRequest> buildGTComparisonImageRequest(
            ViewId owner,
            int camera_uid,
            int active_view_index,
            const std::shared_ptr<lfs::core::Camera>& active_camera,
            glm::ivec2 preview_gt_size,
            const RenderSettings& settings,
            std::shared_ptr<const lfs::io::video::CubeLut> input_lut = {});
        // The color conversion of the photos the GT comparison shows.
        struct ShownInputLut {
            std::shared_ptr<const lfs::io::video::CubeLut> lut;
            std::string error; // why the setting is unusable
        };
        [[nodiscard]] ShownInputLut shownInputLut() const;
        // The camera whose photo the GT comparison shows: `camera` or one of its pinhole views.
        [[nodiscard]] static detail::ResolvedGTCameraView shownGTCameraView(
            const std::shared_ptr<lfs::core::Camera>& camera, int requested_view_index);
        // Training blended this camera's transparent photo onto a solid color, so no sky belongs behind it.
        [[nodiscard]] static bool gtReferenceHasSolidBackground(const SceneManager& scene_manager,
                                                                const lfs::core::Camera& camera);
        // The selected pinhole view, while `view` shows the camera it belongs to.
        [[nodiscard]] int shownCameraViewIndex(const ViewRenderState& view) const;
        [[nodiscard]] GTComparisonImageLookup getOrQueueGTComparisonImage(
            GTComparisonPreviewRequest request);
        [[nodiscard]] GTComparisonFullSourceLookup getOrQueueGTComparisonFullSource(
            GTComparisonFullSourceRequest request);
        [[nodiscard]] GTComparisonActualFrame prepareGTActualFrame(ViewRenderState& view,
                                                                   const lfs::core::Camera& camera,
                                                                   glm::ivec2 physical_viewport,
                                                                   int camera_view_index = -1,
                                                                   const std::shared_ptr<const lfs::io::video::CubeLut>& input_lut = {});
        void queueGTComparisonImagePrefetch(GTComparisonPreviewRequest request);
        [[nodiscard]] std::shared_ptr<lfs::core::Tensor> ensureCudaGTViewportImage(ViewRenderState& view,
                                                                                   std::shared_ptr<lfs::core::Tensor> image,
                                                                                   int camera_uid,
                                                                                   glm::ivec2 size,
                                                                                   bool undistorted,
                                                                                   std::string_view label);
        void updateSplitLeftCpuSourceIdentity(ViewRenderState& view,
                                              const lfs::core::Tensor* source,
                                              glm::ivec2 size,
                                              int camera_uid,
                                              bool undistorted);
        void invalidateGTComparisonImageCache(ViewRenderState& view);
        void syncGTComparisonViewSettings(ViewRenderState& view, const RenderSettings& settings);
        void invalidateGTComparisonActualSizeTile(ViewRenderState& view);
        void invalidateGTComparisonActualSizeResources(ViewRenderState& view, bool preserve_ready_source = false);
        void setGTComparisonActualSizeError(ViewRenderState& view, std::string error);
        void publishGTComparisonActualFrame(ViewRenderState& view,
                                            const GTComparisonActualFrame::Snapshot& snapshot);
        void clearPublishedGTComparisonActualFrame(ViewRenderState& view);
        void insertGTComparisonImageCacheEntry(
            const GTComparisonPreviewRequest& request,
            std::shared_ptr<lfs::core::Tensor> image,
            std::string error,
            std::chrono::steady_clock::time_point now);
        // Called under the image mutex: immutable decode validity never follows promotion.
        [[nodiscard]] bool gtPreviewDecodeValid(const GTComparisonPreviewRequest& request) const;
        [[nodiscard]] bool gtPrefetchFits(const GTComparisonPreviewRequest& request,
                                          std::size_t bytes, bool completing = false) const;
        [[nodiscard]] ViewId completeGTComparisonImage(
            const GTComparisonWorkerRequest& request, std::shared_ptr<lfs::core::Tensor> image,
            std::string error, bool stopped);
        void gtComparisonImageWorkerLoop(std::stop_token stop_token);
        void releaseSceneRenderResources();
        void setupEventHandlers();
        void handleToggleSplitView();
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
        // Drops compared nodes that are gone or hidden, in every view. True if a view left the comparison.
        bool updateNodeComparisons();
        void handleSceneCleared();
        void handleNodeVisibilityChanged();
        void handlePLYAdded();
        void handlePLYRemoved();
        void handleCropBoxChanged(bool enabled);
        void handleEllipsoidChanged(bool enabled);
        void handlePointCloudModeChanged(const lfs::core::events::ui::PointCloudModeChanged& event);
        [[nodiscard]] static int clampGridPlane(int plane);
        [[nodiscard]] op::DepthWindowModeSnapshot depthWindowSnapshotLocked(ViewId view) const;
        void applyDepthWindowProjectionLocked(ViewId view, const DepthWindowState& state);
        void applyDepthWindowModeTransitionLocked(SplitViewMode previous_mode,
                                                  SplitViewMode new_mode, ViewId view = kNoView);

        // Core components
        std::unique_ptr<lfs::rendering::RenderingEngine> engine_;
        FrameRateTracker frame_rates_;
        FrameRates gui_frame_rates_;
        bool fps_idle_frame_ = false;

        RenderTargetRegistry render_targets_;
        RenderTargetId preview_render_target_ = render_targets_.allocate();
        std::optional<std::string> prepareImportRenderCheck(const RenderContext& context, const std::function<void()>& prepare_viewport);
        void noteImportRenderFrame(uint64_t scene_generation, std::string error = {});
        bool import_render_check_ = false;
        bool import_render_preparing_ = false;
        uint64_t import_render_generation_ = 0;
        unsigned import_render_frames_ = 0;
        std::optional<std::string> import_render_result_;
        [[nodiscard]] float trainingRefreshIntervalSec(const ViewRenderState& view) const;
        std::unique_ptr<SceneRenderer> scene_renderer_;
        std::unique_ptr<PointSceneRenderer> point_scene_renderer_;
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
        // Cached SH0→RGB derivation for the point-cloud path. Refreshed only when
        // the source sh0_raw() pointer/size changes so the renderer's per-tensor
        // upload cache stays warm across frames.
        void invalidatePointCloudData();
        lfs::core::Tensor point_cloud_colors_cache_;
        const void* point_cloud_colors_cache_key_ = nullptr;
        std::size_t point_cloud_colors_cache_size_ = 0;
        std::uint64_t point_cloud_colors_cache_revision_ = 0;
        std::atomic<std::uint64_t> point_cloud_data_revision_{0};
        std::atomic<std::uint64_t> point_cloud_preview_selection_revision_{0};
        // Advances the revisions above: only a settings change leaves the data as it was.
        void notePointCloudContent(DirtyMask flags, FrameReason reason);
        // `standalone` is the scene point cloud, or null when splats draw as points.
        [[nodiscard]] std::uint64_t pointCloudContentRevision(
            const lfs::rendering::PointCloudRenderRequest& request, const core::PointCloud* standalone) const;
        GraphicsContext* last_graphics_context_ = nullptr;
        std::atomic<bool> vksplat_terminal_release_pending_{false};
        ViewportFrameLifecycleService::ModelSource renderer_model_source_ = ViewportFrameLifecycleService::ModelSource::Scene;

        std::chrono::steady_clock::time_point vksplat_idle_since_{};
        bool vksplat_scratch_released_ = false;
        // The arena pressure query takes the CUDA driver lock, so idle passes reuse its result.
        static constexpr auto ARENA_PRESSURE_CHECK_INTERVAL = std::chrono::milliseconds(250);
        std::chrono::steady_clock::time_point last_arena_pressure_check_{};
        bool last_arena_under_pressure_ = false;
        static constexpr std::uint64_t SPLIT_LEFT_GENERATION_BIT = 1ULL << 63;
        const lfs::core::Scene* gt_camera_index_scene_ = nullptr;
        std::uint64_t gt_camera_index_generation_ = 0;
        std::vector<std::shared_ptr<lfs::core::Camera>> gt_camera_index_cameras_;
        std::unordered_map<int, std::size_t> gt_camera_index_by_uid_;
        ViewId gt_comparison_cuda_owner_ = kNoView;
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
        std::vector<ViewId> ledger_views_;
        struct GTComparisonImageCacheEntry {
            uint64_t cache_epoch = 0;
            uint64_t calibration_revision = 0;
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
        struct GTComparisonFullSourceSlot {
            ViewId owner = kNoView;
            GTComparisonImageStatus status = GTComparisonImageStatus::Loading;
            detail::GTComparisonSourceKey source_key;
            uint64_t generation = 0;
            std::shared_ptr<lfs::core::Tensor> cpu_source;
            std::string error;
            std::chrono::steady_clock::time_point failure_time{};
        };
        using GTComparisonActualSizeState = lfs::vis::GTComparisonActualSizeState;
        static bool gtRequestMatches(const GTComparisonPreviewRequest& lhs,
                                     const GTComparisonPreviewRequest& rhs);
        static bool gtCacheEntryMatches(const GTComparisonImageCacheEntry& entry,
                                        const GTComparisonPreviewRequest& request);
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
        std::optional<GTComparisonPreviewRequest> pending_gt_comparison_image_request_;
        std::optional<GTComparisonFullSourceRequest> pending_gt_comparison_full_source_request_;
        std::optional<GTComparisonWorkerRequest> active_gt_comparison_worker_request_;
        bool active_gt_comparison_image_is_prefetch_ = false;
        std::deque<GTComparisonPreviewRequest> prefetch_gt_comparison_image_requests_;
        uint64_t gt_comparison_cache_epoch_ = 0;
        std::optional<GTComparisonPreviewRequest> displayed_gt_comparison_request_;
        uint64_t gt_comparison_preview_request_generation_ = 0;
        uint64_t gt_comparison_full_source_generation_ = 0;
        std::optional<GTComparisonFullSourceSlot> gt_comparison_full_source_slot_;
        std::condition_variable_any gt_comparison_image_cv_;
        std::jthread gt_comparison_image_worker_;
        // User shaders are device state: one program set serves every view.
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
        // `picked_ring` is the exact ring query's result, null when none was asked for.
        [[nodiscard]] static SelectionCandidateMask selectionCandidateMask(core::Tensor mask, bool filtered,
                                                                           const std::uint32_t* picked_ring);
        [[nodiscard]] std::pair<bool, SplitViewMode> selectionIsolationSettings() const;
        [[nodiscard]] bool applySelectionIsolation(SceneManager& scene_manager, SceneRenderState& state,
                                                   bool enabled, SplitViewMode split_mode);
        void applyTemporalPoseToSceneState(SceneManager* scene_manager, SceneRenderState& scene_state);
        // Follows the trainer's learned sky. True when that changed the background mode.
        bool syncLearnedSkybox(const SceneManager* scene_manager);
        std::array<RenderTargetId, 2> vr_render_targets_{};

        CameraInteractionService camera_interaction_service_;

        RenderSettings activeSettingsLocked() const;
        void storeActiveSettingsLocked(const RenderSettings& settings);

        // Settings
        // Writes a view's settings. A change of haze settings normally restarts the drift of the air.
        [[nodiscard]] bool applyViewSettings(ViewId view, const RenderSettings& settings, DirtyMask dirty_flags,
                                             SceneUpscalerPresetUpdate preset_update, bool preserve_atmosphere_phase);
        ViewSource& view_source_;
        SceneRenderSettings settings_;
        std::shared_ptr<const std::filesystem::path> environment_map_path_ =
            std::make_shared<const std::filesystem::path>(settings_.environment_map_path);
        std::shared_ptr<const lfs::core::SkyboxSHSnapshot> learned_skybox_;
        bool learned_skybox_visible_ = true;
        const void* learned_skybox_trainer_ = nullptr;
        const void* auto_enabled_skybox_trainer_ = nullptr;
        bool skybox_auto_enabled_on_open_ = false;
        bool project_environment_mode_explicit_ = false;
        mutable std::mutex settings_mutex_;
        // Serializes release commit/undo/publication with mode transitions.
        // Acquire transition before settings; never while holding settings/history locks.
        // Release settings before pushing history. updateSettings releases settings,
        // acquires transition, then rechecks the mode. Equal-mode writes bypass this
        // nonrecursive lock for latch-release reentrancy.
        mutable std::mutex camera_metrics_mutex_;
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

        GizmoState gizmo_state_;
        bool gaussian_selection_visible_ = true;
        bool exact_surface_picking_ = false;
        [[nodiscard]] std::optional<ViewerPanelInfo> resolveViewerPanelCore(
            ViewId view,
            const Viewport& primary_viewport,
            const glm::vec2& viewport_pos,
            const glm::vec2& viewport_size,
            std::optional<glm::vec2> screen_point,
            std::optional<SplitViewPanelId> panel_override) const;
        [[nodiscard]] lfs::rendering::DepthSample sampleDepthAtPixel(
            ViewId view,
            glm::ivec2 pixel,
            glm::ivec2 source_size,
            std::optional<SplitViewPanelId> panel,
            bool nonblocking,
            bool require_exact_depth) const;

        lfs::event::ScopedHandler event_handlers_;

        friend struct SplitOutputLifetimeTestAccess;
        friend class DepthFilterContract_BoxUsesTheDatasetCameraOnScreenInAGTComparison_Test;
        friend class RenderingManagerEventsTest_SceneClearedResetsFrustumLoaderSyncCache_Test;
        friend class RenderingManagerActualSizeStateTest_PublishesOnlyAtCommitAndRetainsAcrossResourceInvalidation_Test;
        friend class RenderingManagerActualSizeCacheTest_RetainsReadySourceAcrossTogglesAndClearsOnContextChanges_Test;
        friend class RenderingManagerActualSizeCacheTest_RetryAndCancellationPreserveOnlyCurrentWork_Test;
        friend class RenderingManagerActualSizeFailureTest_KeyedCooldownRetainsFallbackAndAllowsRelevantChanges_Test;
        friend class RenderingManagerActualSizeFailureTest_PinholeUploadFailureRetriesAndReusesCache_Test;
        friend class RenderingManagerGTComparisonGenerationTest_SplitLeftGenerationRemainsMonotonicAcrossInvalidations_Test;
        friend class RenderingManagerGTComparisonReviewTest;
        friend class SequencerFrameDemandTest_ObjectTransportKeepsTemporalSourcesIndependent_Test;
        friend class SceneManager;
        friend class AlignDepthIntegrationTest;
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
