/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/scene.hpp"
#include "core/uuid.hpp"
#include "gui/object_transport.hpp"
#include <unordered_map>

#include "gui/film_strip_renderer.hpp"
#include "gui/keyframe_scene_sync.hpp"
#include "gui/line_renderer.hpp"
#include "gui/panel_layout.hpp"
#include "gui/sequencer_ui_state.hpp"
#include "gui/sequencer_viewport_edit_mode.hpp"
#include "gui/ui_context.hpp"
#include "gui/vulkan_ui_texture.hpp"
#include "io/loader.hpp"
#include "sequencer/rml_sequencer_panel.hpp"
#include "sequencer/sequencer_controller.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <core/error.hpp>
#include <core/export.hpp>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

class Viewport;

namespace lfs::vis::gui {
    class RmlSequencerOverlay;
    class SequencerExportWorkflowTest;
} // namespace lfs::vis::gui

namespace lfs::vis {
    class SequencerFrameDemandTest_ApplyCurrentViewRecordsHistory_Test;
    class VisualizerImpl;
    class SequencerPreviewLayoutTest;
    class SequencerFrameIntegrityTest;
    class SequencerFrameDemandTest_PropagatesPlaybackStreamAndPreviewDemand_Test;
    class SequencerFrameDemandTest_ObjectTransportKeepsTemporalSourcesIndependent_Test;
    class SequencerFrameDemandTest_NumberedPlyDropsUseTheSharedSequenceImporter_Test;
    class SequencerFrameDemandTest_ReportsFrameFailureUntilSuccessfulRetry_Test;

    class SequencerFrameDemandTest_ExportUsesExactFrameAndRestoresPlayback_Test;
    class SequencerFrameDemandTest_CameraFollowSettlesAfterPlaybackStops_Test;
    class SequencerPanelClockTest_PreservesIdleTimeForGestures_Test;

    namespace gui {

        class LFS_VIS_API SequencerUIManager {
        public:
            SequencerUIManager(VisualizerImpl* viewer, panels::SequencerUIState& ui_state,
                               gui::RmlUIManager* rml_manager);
            ~SequencerUIManager();

            void setupEvents();
            void addKeyframeFromView(const Viewport& source, std::optional<float> time = {});
            bool captureKeyframeFromView(const Viewport& source);
            bool updateSelectedKeyframeFromView(const Viewport& source);
            bool deselectKeyframe();
            [[nodiscard]] bool isTimelineGestureActive() const { return panel_->isTimelineGestureActive(); }
            bool removeSelectedKeyframe();
            bool selectAdjacentKeyframe(int direction, Viewport* target = nullptr);
            void render(const UIContext& ctx, const ViewportLayout& viewport,
                        float panel_x, float panel_y, float panel_width, float panel_height,
                        const PanelInputState& panel_input);
            void setSequencerEnabled(bool enabled);
            void reloadRmlResources();

            void destroyGraphicsResources();
            void tickPlaybackBeforeSceneRender();
            [[nodiscard]] bool scrubToTime(float time, bool update_camera);
            // False means the exact frame is still streaming; never export a fallback.
            [[nodiscard]] lfs::Result<bool> preparePlySequenceExportFrame(size_t frame);
            void finishPlySequenceExport();
            [[nodiscard]] static std::optional<std::filesystem::path> datasetCaptureManifest(const std::filesystem::path& directory);
            [[nodiscard]] static bool couldBeNumberedPlyDrop(const std::vector<std::filesystem::path>& paths);
            [[nodiscard]] static PlyDropProbe detectDroppedPlySequences(
                const std::vector<std::filesystem::path>& paths);
            lfs::Result<void> loadPlySequenceFrames(std::filesystem::path directory,
                                                    std::vector<std::filesystem::path> paths,
                                                    float fps, bool numbered_order);
            lfs::Result<void> loadPlySequenceFromDirectory(
                const std::filesystem::path& directory, float fps = 0.0f, bool numbered_order = false);

            [[nodiscard]] SequencerController& controller() { return controller_; }
            [[nodiscard]] const SequencerController& controller() const { return controller_; }
            void syncKeyframesToSceneGraph() { scene_sync_->syncToSceneGraph(); }
            void setFloating(bool floating);
            [[nodiscard]] bool blocksPointer(double x, double y) const;
            [[nodiscard]] bool blocksKeyboard() const;
            [[nodiscard]] bool needsAnimationFrame(bool ui_visible = true) const;
            [[nodiscard]] float preferredFloatingHeight() const;
            [[nodiscard]] std::optional<PlySourceTransport> selectedPlySourceTransport() const;
            [[nodiscard]] std::optional<PlySourceTransport> plySourceTransport(const core::Uuid& uuid) const;
            [[nodiscard]] std::optional<PlySourceTransport> applyPlySourceTransport(const core::Uuid& uuid, const PlySourceTransportCommand& command);
            [[nodiscard]] uint64_t sourceTransportRevision() const { return source_transport_revision_; }
            // Serialized active PLY sequence status, used by MCP playback and scrub.
            [[nodiscard]] std::string plyPlayerStatusJson() const;
            [[nodiscard]] float timelineZoom() const;
            [[nodiscard]] float timelinePan() const;
            void setTimelineView(float zoom, float pan);

        private:
            friend class SequencerExportWorkflowTest;
            friend class lfs::vis::SequencerFrameDemandTest_ApplyCurrentViewRecordsHistory_Test;
            friend class lfs::vis::SequencerPreviewLayoutTest;
            friend class lfs::vis::SequencerFrameIntegrityTest;
            friend class lfs::vis::SequencerFrameDemandTest_PropagatesPlaybackStreamAndPreviewDemand_Test;
            friend class lfs::vis::SequencerFrameDemandTest_ObjectTransportKeepsTemporalSourcesIndependent_Test;
            friend class lfs::vis::SequencerFrameDemandTest_NumberedPlyDropsUseTheSharedSequenceImporter_Test;
            friend class lfs::vis::SequencerFrameDemandTest_ReportsFrameFailureUntilSuccessfulRetry_Test;

            friend class lfs::vis::SequencerFrameDemandTest_ExportUsesExactFrameAndRestoresPlayback_Test;
            friend class lfs::vis::SequencerFrameDemandTest_CameraFollowSettlesAfterPlaybackStops_Test;
            friend class lfs::vis::SequencerPanelClockTest_PreservesIdleTimeForGestures_Test;
            void renderSequencerPanel(const UIContext& ctx, const ViewportLayout& viewport,
                                      float panel_x, float panel_y, float panel_width,
                                      float panel_height, const PanelInputState& panel_input);
            void renderCameraPath(const ViewportLayout& viewport);
            void renderKeyframeGizmo(const UIContext& ctx, const ViewportLayout& viewport);
            void handleOverlayActions();
            void showExportSettings();
            void showCameraAspectSettings();
            void setCameraAspect(int width, int height);
            void showTransportContextMenu(const TransportContextMenuRequest& request);
            void recordKeyframeAddition(std::optional<sequencer::Keyframe> before,
                                        sequencer::KeyframeId id, float duration_before);
            bool updateKeyframeFromView(sequencer::KeyframeId id, const sequencer::CameraState& view_state);
            void applyPlySequenceFrame();
            void synchronizeTemporalCapturePreview();
            void applyTemporalCaptureFrame();
            [[nodiscard]] std::optional<size_t> requestedPlySequenceFrame() const {
                if (export_ply_frame_)
                    return export_ply_frame_;
                const auto& clock = plyPlaybackClock();
                if (&clock == &controller_)
                    return controller_.currentPlySequenceFrameIndex();
                return controller_.plySequenceFrameIndex(clock.playhead(), source_previews_.at(controller_.plySequence()->node_uuid).fps);
            }
            [[nodiscard]] const SequencerController& plyPlaybackClock() const;
            std::optional<size_t> export_ply_frame_;
            void startPlySequenceStreaming(std::vector<std::filesystem::path> paths,
                                           lfs::io::SplatTensorAllocator allocator);
            void stopPlySequenceStreaming();
            void plySequenceStreamWorker(uint64_t generation);
            void drainPlySequenceStream();
            void requestPlySequenceFrame(size_t frame_index, bool priority);
            void requestPlySequenceWindow(size_t frame_index);
            void prunePlySequenceRequests(size_t frame_index);
            bool evictPlySequenceFrames(size_t keep_frame_index, const core::Scene::PerNodeSelectionSlices& selection);
            [[nodiscard]] std::optional<size_t> selectPlySequenceDisplayFrame(size_t requested_frame) const;
            [[nodiscard]] bool isPlySequenceFrameInWindow(size_t frame_index, size_t center_frame, size_t frame_count) const;
            [[nodiscard]] bool isPlySequenceFrameInWindow(size_t frame_index,
                                                          size_t center_frame,
                                                          size_t frame_count,
                                                          bool loop) const;
            [[nodiscard]] size_t plySequenceFrameDistance(size_t lhs, size_t rhs, size_t frame_count) const;
            [[nodiscard]] bool plySequenceStreamHasWork() const;
            float advancePanelClock();
            float advancePlaybackClock();
            [[nodiscard]] float playbackDelta(float delta_time) const;
            void advancePlayback(float delta_time);
            [[nodiscard]] bool applyCurrentTimelineCamera();
            void applyPlaybackCameraFollow();
            void renderKeyframeEditOverlay(const ViewportLayout& viewport);
            void initPipPreview();
            void renderKeyframePreview(const UIContext& ctx);
            [[nodiscard]] bool wantsKeyframePreview() const;
            [[nodiscard]] glm::vec2 pipPreviewPosition(const ViewportLayout& viewport,
                                                       float scaled_width, float scaled_height) const;
            void syncPipPreviewWindow(const ViewportLayout& viewport);

            struct PipPreviewKey {
                std::optional<sequencer::KeyframeId> selected_id;
                uint64_t timeline_revision = 0;
                float playhead = 0.0f; // the time shown, also a selected keyframe's
                uint64_t custom_effect_generation = 0;
                glm::vec3 position{0.0f};
                glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
                float focal_length_mm = 0.0f;
                bool equirectangular = false;
                bool orthographic = false;
                float ortho_scale = 1.0f;
                int width = 0;
                int height = 0;

                bool operator==(const PipPreviewKey&) const = default;
            };

            [[nodiscard]] PipPreviewKey currentPipPreviewKey() const;
            void beginViewportKeyframeEdit(size_t keyframe_index);
            void endViewportKeyframeEdit();
            [[nodiscard]] sequencer::CameraState currentViewportCameraState() const;
            void restoreViewportCameraState(const sequencer::CameraState& state) const;

            VisualizerImpl* viewer_;
            panels::SequencerUIState& ui_state_;
            SequencerController controller_;
            std::shared_ptr<void> history_lifetime_ = std::make_shared<int>(0);
            std::unique_ptr<RmlSequencerPanel> panel_;
            std::unique_ptr<gui::RmlSequencerOverlay> overlay_;
            std::unique_ptr<KeyframeSceneSync> scene_sync_;
            LineRenderer line_renderer_;
            FilmStripRenderer film_strip_;

            SequencerViewportEditMode viewport_edit_mode_ = SequencerViewportEditMode::None;
            bool keyframe_gizmo_active_ = false;
            bool edit_entered_mouse_down_ = false;

            lfs::vis::PanelInputState panel_input_{};
            std::chrono::steady_clock::time_point last_panel_frame_time_ = std::chrono::steady_clock::now();
            std::optional<std::chrono::steady_clock::time_point> last_playback_tick_time_;
            std::optional<std::uint64_t> temporal_camera_generation_;
            std::optional<std::uint64_t> temporal_scene_generation_;
            std::optional<std::uint32_t> temporal_selection_generation_;
            std::optional<std::pair<double, double>> temporal_playback_range_;
            std::optional<core::Uuid> temporal_target_;
            std::unordered_map<core::Uuid, double> temporal_positions_;
            struct SourcePreview {
                SequencerController clock;
                float fps = DEFAULT_SEQUENCE_FPS;
                bool reverse = false;
                bool owns_playhead = false;
            };
            std::unordered_map<core::Uuid, SourcePreview> source_previews_;
            std::optional<float> last_timeline_playhead_;
            std::optional<std::chrono::steady_clock::time_point> object_tick_;
            uint64_t source_transport_revision_ = 0;
            void tickObjectPlayback();
            void yieldSourceToTimeline(const core::Uuid& uuid);
            void synchronizeTimelinePlayback();
            [[nodiscard]] bool objectTransportLocked() const;
            bool has_visible_temporal_splats_ = false;
            std::vector<double> temporal_frame_seconds_;
            core::NodeId temporal_fallback_camera_group_ = core::NULL_NODE;
            std::unordered_map<core::NodeId, std::unordered_map<double, int>> temporal_group_frame_cameras_;
            int last_temporal_camera_ = -1;
            float last_panel_delta_time_ = 0.0f;
            float panel_elapsed_time_ = 0.0f;
            bool playback_ticked_before_scene_ = false;

            static constexpr float PREVIEW_TARGET_FPS = 30.0f;
            VulkanUiTexture pip_texture_;
            bool pip_initialized_ = false;
            std::optional<PipPreviewKey> pip_last_key_;
            // Rml reload / GPU reset are not encoded in model state.
            bool pip_needs_update_ = true;
            int pip_render_width_ = 320;
            int pip_render_height_ = 180;
            bool last_equirectangular_ = false;
            std::optional<size_t> last_ply_sequence_frame_;
            std::vector<size_t> loaded_ply_sequence_frames_;

            enum class PlyStreamFrameState : uint8_t {
                Empty,
                Queued,
                Loading,
                Resident,
                Failed
            };

            struct PlyStreamResult {
                uint64_t generation = 0;
                size_t frame_index = 0;
                std::unique_ptr<lfs::core::SplatData> model;
                std::string error;
                double load_ms = 0.0;
                bool cache_hit = false;
                bool cache_miss = false;
                bool cache_written = false;
                bool cache_write_failed = false;
                bool cancelled = false;
            };

            static constexpr size_t MAX_STREAM_RESIDENT_FRAMES = 64;
            static constexpr size_t STREAM_PREFETCH_AHEAD = 48;
            static constexpr size_t STREAM_PREFETCH_BEHIND = 12;

            mutable std::mutex ply_stream_mutex_;
            std::condition_variable ply_stream_cv_;
            std::thread ply_stream_thread_;
            std::atomic<bool> ply_stream_stop_{false};
            std::atomic<uint64_t> ply_stream_generation_{0};
            std::atomic<size_t> ply_stream_target_frame_{0};
            std::atomic<bool> ply_stream_target_loop_{false};
            std::atomic<bool> ply_stream_target_reverse_{false};
            std::vector<std::filesystem::path> ply_stream_paths_;
            lfs::io::SplatTensorAllocator ply_stream_allocator_;
            std::vector<PlyStreamFrameState> ply_stream_states_;
            // Retain failures while retries are queued or loading; successful loads clear them.
            std::unordered_set<size_t> ply_stream_failed_frames_;
            std::deque<size_t> ply_stream_requests_;
            std::deque<PlyStreamResult> ply_stream_completed_;
            bool ply_stream_inflight_ = false;
            size_t ply_stream_inflight_frame_ = 0;
            double ply_stream_last_load_ms_ = 0.0;
            size_t ply_stream_failed_count_ = 0;
            size_t ply_stream_miss_count_ = 0;
            size_t ply_stream_fallback_count_ = 0;
            size_t ply_stream_eviction_count_ = 0;
            size_t ply_stream_stale_request_drop_count_ = 0;
            size_t ply_stream_cache_hit_count_ = 0;
            size_t ply_stream_cache_miss_count_ = 0;
            size_t ply_stream_cache_write_count_ = 0;
            size_t ply_stream_cache_write_fail_count_ = 0;
            std::chrono::steady_clock::time_point pip_last_render_time_ = std::chrono::steady_clock::now();
            std::optional<sequencer::Keyframe> viewport_keyframe_edit_snapshot_;
            struct KeyframeNavigationBoundary {
                sequencer::KeyframeId id;
                int direction;
                float playhead;
                uint64_t timeline_revision;
                uint64_t selection_revision;
            };
            std::optional<KeyframeNavigationBoundary> keyframe_navigation_boundary_;
        };

    } // namespace gui
} // namespace lfs::vis
