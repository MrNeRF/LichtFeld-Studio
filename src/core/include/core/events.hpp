/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "core/error_envelope.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/extracted_frame.hpp"
#include "core/side_dock.hpp"
#include "core/temporal_splat_row.hpp"
#include "core/uuid.hpp"
#include "geometry/bounding_box.hpp"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <glm/glm.hpp>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

class Viewport;

namespace lfs::core {

    // Forward declarations
    class Scene;

    // Export format enum
    enum class ExportFormat { PLY = 0,
                              SOG = 1,
                              SPZ = 2,
                              HTML_VIEWER = 3,
                              USD = 4,
                              NUREC_USDZ = 5,
                              RAD = 6,
                              COLMAP = 7,
                              SSOG = 8,
                              GALLERY_SCENE = 9,
                              GALLERY_SOG = 10,
                              GALLERY_SSOG = 11,
                              GALLERY_SPZ = 12, // Internal local-node staging for gallery bundles.
                              GLB = 13,
                              TRIGSBIN = 14,
                              ASOG = 15,
                              SCHEMATIC = 16,
                              COUNT = 17 }; // Keep last; the scene exporter registry must cover every format.

// Event macro using shared event bridge (solves singleton duplication between exe and Python module)
#define EVENT(Name, ...)                                   \
    struct Name {                                          \
        using event_id = Name;                             \
        __VA_ARGS__                                        \
                                                           \
        void emit() const { ::lfs::event::emit(*this); }   \
                                                           \
        static auto when(auto&& handler) {                 \
            return ::lfs::event::when<Name>(               \
                std::forward<decltype(handler)>(handler)); \
        }                                                  \
    }

    namespace events {

        // ============================================================================
        // Commands - User actions that request something to happen
        // ============================================================================
        namespace cmd {
            EVENT(StartTraining, );
            EVENT(PauseTraining, );
            EVENT(ResumeTraining, );
            EVENT(StopTraining, );
            EVENT(ResetTraining, );
            // LoadFile::user_batch records a UI drop (one or more files), not
            // a file count. Confirmation continuations retain this provenance.
            EVENT(LoadFile, std::filesystem::path path; bool is_dataset; std::filesystem::path output_path = {}; std::filesystem::path init_path = {}; std::vector<std::filesystem::path> add_splat_paths = {}; std::vector<bool> add_splat_freeze = {}; float freeze_lr_scale = 0.0f; bool exclude_frozen_add_splats_from_export = false; std::string centralize_dataset = {}; std::optional<int> max_width = {}; std::optional<int> min_track_length = {}; bool apply_auto_crop = false; bool stop_training = false; bool discard_changes = false; bool replace = false; std::vector<std::filesystem::path> paths = {}; bool user_batch = false; std::string images_folder = {}; bool temporal_capture = false; float ply_sequence_fps = 0.0f; std::vector<std::filesystem::path> ply_sequence_leftovers = {}; bool preserve_view = false;);
            EVENT(PrepareGalleryProject, std::filesystem::path source_path; std::filesystem::path destination; ExportFormat payload_format = ExportFormat::GALLERY_SOG; std::string expected_commit_uuid; int sog_version = 3;);
            EVENT(CreateSplatFromPhoto, std::filesystem::path path;);
            EVENT(LoadGalleryScene, std::vector<std::filesystem::path> paths; std::vector<std::string> names; std::vector<glm::mat4> transforms; std::vector<int> sh_degrees; std::string group_name; bool hidden = false;);
            EVENT(LoadCheckpointForTraining, std::filesystem::path checkpoint_path; std::filesystem::path dataset_path; std::filesystem::path output_path;);
            EVENT(ImportColmapCameras, std::filesystem::path sparse_path;);
            EVENT(LoadConfigFile, std::filesystem::path path;);
            EVENT(ShowNewProjectDialog, std::filesystem::path source_path;);
            EVENT(ChooseVideoDropAction, std::filesystem::path path; std::vector<std::filesystem::path> paths = {};);
            EVENT(ShowVideoExtractor, std::filesystem::path video_path; std::vector<std::filesystem::path> video_paths = {};);
            EVENT(OpenSlamCapture, std::filesystem::path path; bool auto_start = false; std::vector<std::filesystem::path> paths = {}; std::filesystem::path calibration_path = {}; std::vector<std::filesystem::path> mask_paths = {};);
            EVENT(ShowResumeCheckpointPopup, std::filesystem::path checkpoint_path;);
            EVENT(NewProject, bool discard_changes = false; bool stop_training = false;);
            EVENT(ProjectSave, bool regenerate_preview = true;);
            EVENT(ProjectSaveAs, std::filesystem::path path; bool fresh_training_start = false;);
            EVENT(ProjectCreate, std::filesystem::path path; bool discard_changes = false; bool stop_training = false; bool allow_existing_destination_replacement = false;);
            EVENT(ProjectOpen, std::filesystem::path path; bool discard_changes = false; bool stop_training = false; bool keep_asset_manager_open = false;);
            EVENT(ProjectCompact, bool clean = false;
                  bool cancel_clean = false;
                  std::filesystem::path destination;
                  std::string expected_commit;
                  std::function<void(const std::string&)> on_started;);
            EVENT(ProjectEmbedDataset, );
            EVENT(ShowProjectSwitchConfirmation, bool new_project = false; std::filesystem::path path; bool keep_asset_manager_open = false; std::filesystem::path create_path = {}; bool allow_existing_destination_replacement = false; bool stop_training = false;);
            EVENT(ShowLoadFileConfirmation, std::vector<std::filesystem::path> paths; bool is_dataset = false; bool replace = false; bool user_batch = false; std::function<void(bool)> continue_load = {};);
            EVENT(ShowStopTrainingConfirmation, bool new_project = false; std::filesystem::path path; bool discard_changes = false; bool keep_asset_manager_open = false; std::filesystem::path create_path = {}; bool allow_existing_destination_replacement = false;);
            EVENT(SetReopenLastProject, bool enabled;);
            EVENT(SetAutoSaveOnClose, bool enabled;);
            EVENT(SetEmbedDatasetByDefault, bool enabled;);
            EVENT(SetProjectAutosaveInterval, std::uint64_t seconds;);
            EVENT(RequestExit, );
            EVENT(ShowExitConfirmation,
                  bool training_in_progress = false;);
            EVENT(SaveAndExit, );
            EVENT(SaveAsAndExit, );
            EVENT(StopSaveAndExit, );
            EVENT(CancelExit, );
            EVENT(ForceExit, bool discard_autosave = false;);
            EVENT(SwitchToEditMode, );
            EVENT(ResetCamera, );
            EVENT(SetVrActive, bool active;);
            EVENT(RecenterVr, );
            EVENT(DetectVr, );                 // look again for a headset connected after startup
            EVENT(SnapTurnVr, int direction;); // -1 left, +1 right
            EVENT(SetVrPreferences, bool enabled; float resolution_scale; float scene_units_per_meter; float move_speed; bool show_hands; bool persist;);
            EVENT(ShowWindow, std::string window_name; bool show;);
            EVENT(ExecuteConsole, std::string command;);
            inline constexpr int kDefaultCameraViewIndex = -1;
            inline constexpr int kRawCameraViewIndex = -2;
            EVENT(GoToCamView, int cam_id; int view_index = kDefaultCameraViewIndex;);
            EVENT(OpenCameraPreview, int cam_id; int view_index = kDefaultCameraViewIndex;);
            EVENT(OpenImagePreview, std::vector<std::filesystem::path> paths; std::filesystem::path weights;
                  std::vector<ExtractedFrame> frames{}; std::filesystem::path video{};
                  std::filesystem::path output{}; Uuid run{};);
            EVENT(PrepareTrainingFromScene, );
            EVENT(AddPLY, std::filesystem::path path; std::string name;);
            EVENT(RemovePLY, std::string name; bool keep_children = false;);
            EVENT(RenamePLY, std::string old_name; std::string new_name;);
            EVENT(SetPLYVisibility, std::string name; bool visible;);
            EVENT(RemoveNodeById, int32_t node_id; bool keep_children = false;);
            EVENT(RenameNodeById, int32_t node_id; std::string new_name;);
            EVENT(SetNodeVisibilityById, int32_t node_id; bool visible;);
            EVENT(ReparentNode, std::string node_name; std::string new_parent_name;);                   // Empty parent = root
            EVENT(ReparentNodeById, int32_t node_id; int32_t new_parent_id;);                           // -1 parent = root
            EVENT(MoveNodeById, int32_t node_id; int32_t new_parent_id; int32_t index;);                // -1 parent = root, -1 index = append
            EVENT(MoveNodesById, std::vector<int32_t> node_ids; int32_t new_parent_id; int32_t index;); // -1 parent = root
            EVENT(GroupNodesById, std::vector<int32_t> node_ids;);
            EVENT(UngroupNodeById, int32_t node_id;);
            EVENT(AddGroup, std::string name; std::string parent_name;);     // Create empty group node
            EVENT(AddGroupByParentId, std::string name; int32_t parent_id;); // -1 parent = root
            EVENT(DuplicateNode, std::string name;);                         // Duplicate node (and children if group)
            EVENT(DuplicateNodeById, int32_t node_id;);                      // Duplicate node (and children if group)
            EVENT(MergeGroup, std::string name;);                            // Merge group children into a single model
            EVENT(MergeGroupById, int32_t node_id;);                         // Merge group children into a single model
            EVENT(SetNodeLocked, std::string name; bool locked;);            // Lock/unlock node for editing
            EVENT(CropPLY, lfs::geometry::BoundingBox crop_box; bool inverse; int32_t target_node_id = -1;);
            EVENT(CropPLYEllipsoid, glm::mat4 world_transform; glm::vec3 radii; bool inverse; int32_t target_node_id = -1;);
            // world_transform maps the polygon's local frame to data world space.
            EVENT(CropPLYPolygon, glm::mat4 world_transform; std::vector<glm::vec2> vertices; float half_depth; bool inverse; int32_t target_node_id = -1;);
            EVENT(ApplyCropBox, );
            EVENT(ApplyEllipsoid, );
            EVENT(ApplyCropPolygon, );
            EVENT(AddCropBox, std::string node_name;);       // Add cropbox to splat node
            EVENT(AddCropEllipsoid, std::string node_name;); // Add ellipsoid to splat node
            EVENT(ResetCropBox, );                           // Reset selected cropbox
            EVENT(ResetEllipsoid, );                         // Reset selected ellipsoid
            EVENT(FitCropBoxToScene, bool use_percentile;);
            EVENT(FitEllipsoidToScene, bool use_percentile;);
            EVENT(ToggleCropInverse, );
            EVENT(CyclePLY, );
            EVENT(CycleSelectionVisualization, );
            EVENT(ToggleSplitView, );
            EVENT(ToggleGTComparison, );
            EVENT(Undo, );
            EVENT(Redo, );
            EVENT(DeleteSelected, ); // Delete selected Gaussians (soft delete)
            EVENT(InvertSelection, );
            EVENT(DeselectAll, );
            EVENT(SelectAll, );
            EVENT(CopySelection, );
            EVENT(CutSelection, );
            EVENT(PasteSelection, );
            EVENT(SelectBrush, float x; float y; float radius; int camera_index; std::string mode;);
            EVENT(SelectRect, float x0; float y0; float x1; float y1; int camera_index; std::string mode;);
            EVENT(SelectPolygon, std::vector<glm::vec2> points; int camera_index; std::string mode;);
            EVENT(SelectLasso, std::vector<glm::vec2> points; int camera_index; std::string mode;);
            EVENT(SelectRing, float x; float y; int camera_index; std::string mode;);
            EVENT(SelectByDescription, std::string description; int camera_index;);
            EVENT(ApplySelectionMask, std::vector<uint8_t> mask;);
            // Sequencer
            // Empty time places the keyframe at the playhead. An explicit time is the
            // only way to author a keyframe past the current clip duration, because
            // seeking there first is clamped to that duration.
            EVENT(SequencerAddKeyframe, std::optional<float> time;);
            EVENT(SequencerUpdateKeyframe, ); // Update selected keyframe to current camera
            EVENT(SequencerPlayPause, );
            // Empty path opens the save dialog; a path set by a script exports straight
            // to it, since a modal dialog cannot be answered from an automation client.
            EVENT(SequencerExportVideo, int width; int height; int framerate; int crf; std::string path = {}; bool include_provenance = true; std::string reconstruction_backend_id = "native"; std::string reconstruction_preset_id = "native"; std::string reconstruction_fallback = "abort"; std::string codec = "h264"; std::string image_sequence_format = {}; bool transparent_images = false; std::string filename_pattern = "frame_%06d"; int first_frame_number = 0; bool overwrite_images = false; int framerate_denominator = 1; int camera_width = 0; int camera_height = 0; int framing = 0; bool image_sequence_metadata_sidecars = false;);
            EVENT(SequencerGoToKeyframe, size_t keyframe_index;);
            EVENT(SequencerSelectKeyframe, size_t keyframe_index;);
            EVENT(SequencerDeleteKeyframe, size_t keyframe_index;);
            EVENT(SequencerSetKeyframeEasing, size_t keyframe_index; int easing_type;);
            EVENT(SequencerLoadPlySequence, std::string directory; float fps;);
        } // namespace cmd

        // ============================================================================
        // Tools - Tool system events
        // ============================================================================
        namespace tools {
            EVENT(ToolEnabled, std::string tool_name;);
            EVENT(ToolDisabled, std::string tool_name;);
            EVENT(CropBoxSettingsChanged, bool show_box; bool use_box;);
            EVENT(AxesSettingsChanged, bool show_axes;);
            EVENT(TranslationGizmoSettingsChanged, bool enabled; float scale;);
            EVENT(SetToolbarTool, int tool_mode;);
            EVENT(SetSelectionSubMode, int selection_mode;);
            EVENT(ExecuteMirror, int axis;); // 0=X, 1=Y, 2=Z
            EVENT(CancelActiveOperator, );   // Cancel and revert current operator
        } // namespace tools

        // ============================================================================
        // State - Notifications about what has happened (broadcasts)
        // ============================================================================
        namespace state {
            // Training state
            EVENT(TrainingStarted, int total_iterations;);
            EVENT(TrainingProgress, int iteration; float loss; int num_gaussians; bool is_refining = false; std::optional<TemporalFrameSample> temporal = {};);
            EVENT(TrainingPaused, int iteration;);
            EVENT(TrainingResumed, int iteration;);
            EVENT(TrainingStartRejected, std::string error; std::optional<core::WireError> error_info;);
            EVENT(TrainingCompleted, int iteration; float final_loss; float elapsed_seconds; bool success; bool user_stopped; std::optional<std::string> error; bool resource_exhausted = false; std::optional<core::WireError> error_info; bool suppress_notification = false; std::string error_message_key{}; bool project_save_failed = false;);
            EVENT(TrainingStopped, int iteration; bool user_requested;);

            // Scene state
            EVENT(SceneLoaded,
                  Scene* scene;
                  std::filesystem::path path;
                  enum class Type{PLY, Dataset, SOG, SPZ, RAD, Checkpoint} type;
                  size_t num_gaussians;
                  int checkpoint_iteration = 0;);
            EVENT(SceneCleared, bool from_history = false;);
            EVENT(SceneReplacing, const Scene* scene;);
            EVENT(CombinedModelBuildReady, const Scene* scene;);
            EVENT(ModelUpdated, int iteration; size_t num_gaussians;);
            EVENT(SceneChanged, uint32_t mutation_flags = 0; bool document_changed = true;);
            EVENT(SelectionChanged, bool has_selection; int count;);
            // node_type stores core::NodeType as int.
            EVENT(PLYAdded, std::string name; Uuid uuid; size_t node_gaussians; size_t total_gaussians; bool is_visible; std::string parent_name; bool is_group; int node_type; bool from_history = false;);
            EVENT(PLYRemoved, std::string name; Uuid uuid; bool children_kept = false; std::string parent_of_removed; bool from_history = false;);
            EVENT(NodeReparented, std::string name; std::string old_parent; std::string new_parent; bool from_history = false;);

            // Data loading
            EVENT(DatasetLoadStarted, std::filesystem::path path;);
            EVENT(DatasetLoadProgress, std::filesystem::path path; float progress; std::string step;);
            EVENT(DatasetLoadCompleted,
                  std::filesystem::path path;
                  bool success;
                  std::optional<std::string> error;
                  size_t num_images;
                  size_t num_points;
                  bool preserve_view = false;);
            EVENT(ConfigLoadFailed, std::filesystem::path path; std::string error;);
            EVENT(FileDropFailed, std::vector<std::string> files; std::string error;);
            EVENT(SplatBatchLoadFailed, std::vector<std::pair<std::filesystem::path, std::string>> failures; size_t loaded_count;);
            EVENT(CombinedModelBuildFailed, std::string error; uint64_t generation;);
            EVENT(SplatFileLoadFailed, std::filesystem::path path; std::string error;);

            // Evaluation
            EVENT(EvaluationStarted, int iteration; size_t num_images;);
            EVENT(EvaluationProgress, int iteration; size_t current; size_t total;);
            EVENT(EvaluationCompleted,
                  int iteration;
                  float psnr;
                  float ssim;
                  std::optional<float> lpips;
                  float elapsed_time;
                  int num_gaussians;);

            // System state
            EVENT(EditorScriptStarted, std::filesystem::path path; size_t code_chars;);
            EVENT(EditorScriptCompleted,
                  std::filesystem::path path;
                  size_t code_chars;
                  size_t output_chars;
                  bool success;
                  bool interrupted;);
            EVENT(ExportCompleted, std::filesystem::path path; ExportFormat format;);
            EVENT(DiskSpaceSaveFailed,
                  int iteration;
                  std::filesystem::path path;
                  std::string error;
                  size_t required_bytes;
                  size_t available_bytes;
                  bool is_disk_space_error;
                  bool is_project_save = false;);
            EVENT(MemoryUsage,
                  size_t gpu_used;
                  size_t gpu_total;
                  float gpu_percent;
                  size_t ram_used;
                  size_t ram_total;
                  float ram_percent;);
            EVENT(FrameRendered, float render_ms; float fps; int num_gaussians;);
            EVENT(KeyframeListChanged, size_t count;);
            EVENT(VramPressure,
                  std::string domain;
                  size_t requested_bytes;
                  size_t freed_bytes;
                  bool recovered;);

            EVENT(ExportFailed, std::string error; bool cancelled = false; std::optional<core::WireError> error_info = {};);
            EVENT(VideoExportCompleted, std::filesystem::path path; int total_frames;);
            EVENT(VideoExportFailed, std::string error;);
            EVENT(Mesh2SplatCompleted, std::string source_name; std::string node_name; size_t num_gaussians;);
            EVENT(Mesh2SplatFailed, std::string error;);

            // CUDA version check
            EVENT(CudaVersionUnsupported, int major; int minor; int min_major; int min_minor;);
            EVENT(CudaUnavailable, std::string message;);
        } // namespace state

        // ============================================================================
        // UI - User interface updates
        // ============================================================================
        namespace ui {
            EVENT(FileDropReceived, ); // Emitted when files are dropped onto the window
            EVENT(WindowResized, int width; int height;);
            EVENT(WindowResizeInteraction, bool active;);
            EVENT(CameraMove, glm::mat3 rotation; glm::vec3 translation;);
            EVENT(SpeedChanged, float current_speed; float max_speed;);
            EVENT(ZoomSpeedChanged, float zoom_speed; float max_zoom_speed;);
            EVENT(RenderSettingsChanged,
                  std::optional<int> sh_degree;
                  std::optional<float> focal_length_mm;
                  std::optional<float> scaling_modifier;
                  std::optional<bool> antialiasing;
                  std::optional<glm::vec3> background_color;
                  std::optional<bool> equirectangular;);
            EVENT(RenderModeChanged, std::string old_mode; std::string new_mode;);
            EVENT(PointCloudModeChanged, bool enabled; float voxel_size;);
            EVENT(AppearanceModelLoaded, bool has_controller;);
            EVENT(GridSettingsChanged,
                  bool enabled;
                  int plane;
                  float opacity;);
            EVENT(NodeSelected,
                  std::string path;
                  std::string type;
                  std::unordered_map<std::string, std::string> metadata;);
            EVENT(NodeDeselected, );
            EVENT(CropBoxChanged,
                  glm::vec3 min_bounds;
                  glm::vec3 max_bounds;
                  bool enabled;);
            EVENT(CropBoxVisibilityChanged, bool visible;);
            EVENT(EllipsoidChanged,
                  glm::vec3 radii;
                  bool enabled;);
            EVENT(EllipsoidVisibilityChanged, bool visible;);
            EVENT(ConsoleResult, std::string command; std::string result;);
            EVENT(SplitPositionChanged, float position;);
            EVENT(FocusTrainingPanel, );
            EVENT(ToggleUI, );
            EVENT(ToggleSideDock, SideDock side;);
            EVENT(ToggleBottomDockCorner, SideDock side;);
            EVENT(RevealPanel, std::string id;);
            EVENT(ToggleFullscreen, );
            EVENT(ToggleVramHud, );
            EVENT(TogglePerfHudExpanded, );
            EVENT(OpenPerfHudLedger, );
        } // namespace ui

        // ============================================================================
        // Internal - System coordination events (minimal)
        // ============================================================================
        namespace internal {
            EVENT(TrainerReady, );
            EVENT(TrainingReadyToStart, );
            // Startup plugin registration is terminal. Project GUIL state
            // must not touch PanelRegistry before this concrete boundary.
            EVENT(GuiPanelsReady, std::uint64_t registration_revision;);
            EVENT(WindowFocusLost, );
            EVENT(DisplayScaleChanged, float scale;);
            EVENT(UiScaleChangeRequested, float scale;); // 0 = auto (from OS)
        } // namespace internal
    } // namespace events

    // ============================================================================
    // Convenience functions
    // ============================================================================
    template <::lfs::event::Event E>
    inline void emit(const E& event) {
        event.emit();
    }

    template <::lfs::event::Event E>
    inline auto when(auto&& handler) {
        return E::when(std::forward<decltype(handler)>(handler));
    }

} // namespace lfs::core
