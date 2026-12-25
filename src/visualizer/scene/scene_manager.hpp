/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "core/temporal_export_options.hpp"

#include "core/error.hpp"
#include "core/event_bridge/scoped_handler.hpp"
#include "core/events.hpp"
#include "core/export.hpp"
#include "core/parameters.hpp"
#include "core/scene.hpp"
#include "core/services.hpp"
#include "core/splat_data_mirror.hpp"
#include "core/tensor_image.hpp"
#include "geometry/bounding_box.hpp"
#include "io/camera_mask_resolver.hpp"
#include "io/formats/colmap.hpp"
#include "io/loader.hpp"
#include "io/sidecar_discovery.hpp"
#include "scene/scene_render_state.hpp"
#include "scene/selection_state.hpp"
#include "scene/splat_tile_streamer.hpp"
#include "selection/selection_service.hpp"
#include "visualizer/core/parameter_manager.hpp"
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <glm/vec2.hpp>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace lfs::training {
    class PPISP;
    class PPISPControllerPool;
} // namespace lfs::training

namespace lfs::vis {

    class AppearanceTensorModel;
    class ModifierManager;

    namespace op {
        class SceneSnapshot;
        struct CameraMaskAssetSnapshot;
    } // namespace op

    struct PreparedTrainingReset;

    class LFS_VIS_API SceneManager {
    public:
        // Content type - what's loaded, not execution state
        enum class ContentType {
            Empty,
            SplatFiles, // Changed from PLYFiles to be more generic
            Dataset
        };

        SceneManager();
        ~SceneManager();

        // Delete copy operations
        SceneManager(const SceneManager&) = delete;
        SceneManager& operator=(const SceneManager&) = delete;

        // Content queries - direct, no events
        ContentType getContentType() const {
            std::lock_guard<std::mutex> lock(state_mutex_);
            return content_type_;
        }
        bool isEmpty() const {
            std::lock_guard<std::mutex> lock(state_mutex_);
            return content_type_ == ContentType::Empty && !scene_.hasNodes();
        }

        [[nodiscard]] bool canClearScene() const;
        [[nodiscard]] bool hasVisibleTemporalSplats() const;
        [[nodiscard]] bool hasVisiblePointCloud() const;
        [[nodiscard]] bool hasVisibleSplatModelForRendering() const;
        [[nodiscard]] std::string temporalSplatExportError(core::ExportFormat format, std::span<const std::string> node_names, const core::TemporalExportOptions& temporal = {}) const;
        [[nodiscard]] bool isTemporalSplatExportBlocked(core::ExportFormat format, std::span<const std::string> node_names, const core::TemporalExportOptions& temporal = {}) const;
        [[nodiscard]] bool canApplyCropToNode(core::NodeId id) const;

        bool hasDataset() const {
            std::lock_guard<std::mutex> lock(state_mutex_);
            return content_type_ == ContentType::Dataset;
        }

        // Path accessors
        std::filesystem::path getDatasetPath() const {
            std::lock_guard<std::mutex> lock(state_mutex_);
            return dataset_path_;
        }

        struct ColmapExportSource {
            std::filesystem::path folder;
            bool from_scene = false;
            bool binary = true;
            std::shared_ptr<const core::PointCloud> original_points;
        };

        [[nodiscard]] std::optional<ColmapExportSource> getColmapExportSource() const;
        struct ColmapExportSnapshot {
            std::vector<io::ColmapCameraWriteData> cameras;
            std::shared_ptr<const core::PointCloud> point_cloud;
            glm::mat4 point_cloud_transform{1.0f};
        };
        [[nodiscard]] ColmapExportSnapshot captureColmapExportSnapshot(
            std::shared_ptr<const core::PointCloud> original_points = {}) const;

        std::filesystem::path getColmapSparsePath() const {
            std::lock_guard<std::mutex> lock(state_mutex_);
            return colmap_sparse_path_;
        }

        std::filesystem::path getPPISPPath() const {
            std::lock_guard<std::mutex> lock(state_mutex_);
            return ppisp_path_;
        }
        [[nodiscard]] std::optional<std::filesystem::path> getPlyPath(core::NodeId id) const;
        [[nodiscard]] std::optional<std::filesystem::path> getPlyPath(std::string name) const;
        [[nodiscard]] std::optional<std::filesystem::path> getPlyPath(const core::Uuid& uuid) const;
        void setPlyPath(core::NodeId id, const std::filesystem::path& path);
        void setPlyPath(std::string name, const std::filesystem::path& path);
        void setPlyPath(const core::Uuid& uuid, const std::filesystem::path& path);
        void clearPlyPath(core::NodeId id);
        void clearPlyPath(const core::Uuid& uuid);
        void setDatasetPath(const std::filesystem::path& path, bool colmap_from_scene = false);

        // Scene access
        core::Scene& getScene() { return scene_; }
        const core::Scene& getScene() const { return scene_; }
        ModifierManager& modifierManager() { return *modifier_manager_; }
        const ModifierManager& modifierManager() const { return *modifier_manager_; }
        void setModifierSelectionPreview(const core::Uuid& node_uuid,
                                         std::optional<core::Tensor> selection);

        // Service accessors (via service locator)
        TrainerManager* getTrainerManager() { return services().trainerOrNull(); }
        const TrainerManager* getTrainerManager() const { return services().trainerOrNull(); }
        void setCameraMaskSnapshotCallback(std::function<std::shared_ptr<op::CameraMaskAssetSnapshot>(const core::Uuid&)> callback) {
            camera_mask_snapshot_callback_ = std::move(callback);
        }
        [[nodiscard]] std::shared_ptr<op::CameraMaskAssetSnapshot> retainCameraMaskAsset(const core::Uuid& uuid) const {
            return camera_mask_snapshot_callback_ ? camera_mask_snapshot_callback_(uuid) : nullptr;
        }
        RenderingManager* getRenderingManager() { return services().renderingOrNull(); }

        void changeContentType(const ContentType& type);

        // Operations - Generic splat file loading
        void loadSplatFile(const std::filesystem::path& path);
        [[nodiscard]] std::expected<lfs::io::LoadResult, std::string> stageSplatFile(
            const std::filesystem::path& path,
            lfs::io::ProgressCallback progress = {},
            lfs::io::CancelCallback cancel_requested = {}, bool preserve_raw = false, std::string* user_error = nullptr);
        [[nodiscard]] std::string attachLoadedSplatFile(const std::filesystem::path& path,
                                                        const std::string& name_hint,
                                                        bool is_visible,
                                                        lfs::io::LoadResult load_result,
                                                        bool replace_scene,
                                                        bool defer_import_license = false, core::Uuid* imported_uuid = nullptr, uint32_t* import_selection_generation = nullptr, bool internal_import = false, bool defer_mip_sync = false);
        [[nodiscard]] std::string attachLoadedSplatNode(const std::filesystem::path& path,
                                                        const std::string& name_hint,
                                                        bool is_visible,
                                                        lfs::io::LoadResult load_result,
                                                        bool preserve_raw = false,
                                                        core::NodeId parent = core::NULL_NODE,
                                                        bool defer_import_license = false, core::Uuid* imported_uuid = nullptr, uint32_t* import_selection_generation = nullptr, bool defer_mip_sync = false);
        // A camera that view-dependent tile selection serves, with its actual projection.
        struct TileStreamCamera {
            glm::mat4 view{1.0f};
            glm::mat4 projection{1.0f}; // perspective or orthographic; unused when equirectangular
            float viewport_height = 0.0f;
            float vfov_radians = 0.0f;
            bool orthographic = false;
            float ortho_scale = 0.0f; // orthographic: pixels per world unit
            bool equirectangular = false;
            // Other views draw the same model: when they are visible, culling to this
            // camera's frustum would leave them without the tiles they look at.
            bool cull = true;
        };
        // Refines view-dependent (3D Tiles) nodes for the camera; main thread.
        void updateTileStreams(const TileStreamCamera& camera, const std::function<void()>& wake);
        [[nodiscard]] SplatTileStreamSettings& tileStreamSettings() { return tile_stream_settings_; }
        // Streams `source` into the splat node `node`; its model then holds only the drawn tiles.
        void attachTileStream(const core::Uuid& node, std::shared_ptr<const io::SplatTileSource> source,
                              std::filesystem::path path);
        [[nodiscard]] bool isTileStreamNode(const core::Uuid& uuid) const { return tile_streamers_.contains(uuid); }
        // Tileset file of a streamed node, which projects reference instead of embedding.
        [[nodiscard]] std::optional<std::filesystem::path> tileStreamPath(const core::Uuid& uuid) const;
        // Statistics of the first streamed node, if any.
        [[nodiscard]] std::optional<SplatTileStreamStats> tileStreamStats() const;
        // "stream" when a tileset streams, "flat" when one loaded fully, or nullopt.
        [[nodiscard]] std::optional<std::string> tileMode() const;
        // Splat-level selection and edits work on scene-wide indices, which a visible
        // streamed model shifts on every swap; returns why they are blocked.
        [[nodiscard]] std::optional<std::string> streamedSplatEditBlock() const;
        // Records a node whose tileset was small enough to load flat (no streaming).
        void recordFlatTileNode(const core::Uuid& uuid) { flat_tile_nodes_.insert(uuid); }
        void setImportLicenseCallback(std::function<void(const std::optional<std::vector<uint8_t>>&)> callback) {
            import_license_callback_ = std::move(callback);
        }
        std::string addSplatFile(const std::filesystem::path& path, const std::string& name = "", bool is_visible = true);
        // Adds the skybox an import brought along as a hidden "<scan>_env" node beside its scan.
        // The scan is already in the scene, so a failure is only logged.
        void addEnvironmentNode(const core::Uuid& scan, std::shared_ptr<core::SplatData> environment);
        std::string addGeneratedSplatNode(std::unique_ptr<core::SplatData> model,
                                          const std::string& source_name,
                                          const std::string& desired_name,
                                          bool select_new_node = true,
                                          const std::string& history_label = "Add Simplified Splat",
                                          std::optional<glm::mat4> initial_transform = std::nullopt);
        size_t consolidateNodeModels();

        [[nodiscard]] std::expected<void, std::string> canRemoveNode(core::NodeId id) const;
        [[nodiscard]] std::expected<void, std::string> removePLYWithResult(std::string name, bool keep_children = false);
        using BatchNodeRemovalResult = std::expected<void, std::string>;
        [[nodiscard]] BatchNodeRemovalResult removeNodesWithResult(const std::vector<std::string>& names,
                                                                   bool keep_children = false);
        [[nodiscard]] BatchNodeRemovalResult removeNodesByIdsWithResult(const std::vector<core::NodeId>& ids,
                                                                        bool keep_children = false);
        using DisabledCameraRemovalResult = lfs::Result<size_t>;
        [[nodiscard]] DisabledCameraRemovalResult removeDisabledCamerasWithResult(core::NodeId camera_group_id);
        enum class CameraTrainingCommitOutcome : uint8_t {
            Changed,
            NoChange,
        };
        using CameraTrainingCommitResult = lfs::Result<CameraTrainingCommitOutcome>;
        [[nodiscard]] CameraTrainingCommitResult setCameraTrainingEnabledWithHistory(
            core::NodeId camera_id, bool enabled);
        [[nodiscard]] CameraTrainingCommitResult setCameraGroupTrainingSelectionWithHistory(
            core::NodeId camera_group_id,
            const std::unordered_set<core::NodeId>& enabled_camera_ids);
        [[nodiscard]] CameraTrainingCommitResult setCameraTrainingFlagsWithHistory(
            std::span<const core::Scene::CameraTrainingFlag> flags);
        [[nodiscard]] CameraTrainingCommitResult restoreCameraTrainingFlagsFromHistory(
            std::span<const core::Scene::CameraTrainingFlag> flags,
            const ParameterManager::StepScheduleState* expected_schedule = nullptr,
            const ParameterManager::StepScheduleState* target_schedule = nullptr,
            const ParameterManager::StepScheduleEligibility* target_eligibility = nullptr);
        size_t publishLiveCameraCount();
        void removePLY(std::string name, bool keep_children = false);
        void setPLYVisibility(std::string name, bool visible);
        [[nodiscard]] std::expected<void, std::string> removeNodeWithResult(core::NodeId id, bool keep_children = false);
        void removeNode(core::NodeId id, bool keep_children = false);
        [[nodiscard]] bool discardFailedImport(const core::Uuid& uuid);
        void setNodeVisibility(core::NodeId id, bool visible);
        void setNodeVisibilityTransient(core::NodeId id, bool visible);

        // Node selection
        void selectNode(const std::string& name);
        void selectNode(core::NodeId id, uint32_t* import_selection_generation = nullptr);
        void selectNodes(const std::vector<std::string>& names);
        void selectNodesById(const std::vector<core::NodeId>& ids);
        void addToSelection(const std::string& name);
        void addToSelection(core::NodeId id);
        void removeFromSelection(const std::string& name);
        void removeFromSelection(core::NodeId id);
        void clearSelection();
        [[nodiscard]] std::string getSelectedNodeName() const;
        [[nodiscard]] std::vector<std::string> getSelectedNodeNames() const;
        [[nodiscard]] std::vector<core::NodeId> getSelectedNodeIds() const;
        [[nodiscard]] bool hasSelectedNode() const;
        [[nodiscard]] core::NodeType getSelectedNodeType() const;
        [[nodiscard]] std::vector<bool> getSelectedNodeMask() const;
        [[nodiscard]] int getSelectedCameraUid() const;
        [[nodiscard]] const SelectionState& selectionState() const { return selection_; }
        void invalidateNodeSelectionMask();

        // Optional axial clip interval along the camera forward direction so ray picking
        // matches the frame's configured near/far clip planes.
        struct RayClipBounds {
            glm::vec3 camera_position{0.0f};
            glm::vec3 camera_forward{0.0f, 0.0f, -1.0f};
            float near_clip = -std::numeric_limits<float>::infinity();
            float far_clip = std::numeric_limits<float>::infinity();
        };

        // Node picking
        [[nodiscard]] std::string pickNodeByRay(
            const glm::vec3& ray_origin, const glm::vec3& ray_dir,
            const std::optional<RayPickScope>& scope = std::nullopt,
            const std::optional<RayClipBounds>& clip_bounds = std::nullopt) const;
        [[nodiscard]] std::optional<glm::vec3> pickMeshPointByRay(
            const glm::vec3& ray_origin, const glm::vec3& ray_dir,
            bool allow_uncached_download = true,
            const std::optional<RayPickScope>& scope = std::nullopt,
            const std::optional<RayClipBounds>& clip_bounds = std::nullopt) const;
        [[nodiscard]] bool computeVisibleMeshWorldBounds(
            glm::vec3& out_min, glm::vec3& out_max,
            bool allow_uncached_download = true,
            const std::optional<RayPickScope>& scope = std::nullopt) const;
        [[nodiscard]] std::vector<std::string> pickNodesInScreenRect(
            const glm::vec2& rect_min, const glm::vec2& rect_max,
            const glm::mat4& view, const glm::mat4& proj,
            const glm::ivec2& viewport_size) const;

        // Node transforms
        bool setNodeTransform(const std::string& name, const glm::mat4& transform);
        glm::mat4 getNodeTransform(const std::string& name) const;

        // Full transform for selected node (includes rotation and scale)
        void setSelectedNodeTransform(const glm::mat4& transform);
        glm::mat4 getSelectedNodeTransform() const; // Returns local transform

        // Multi-selection support
        [[nodiscard]] glm::vec3 getSelectionCenter() const;
        [[nodiscard]] glm::vec3 getSelectionWorldCenter() const;
        [[nodiscard]] glm::vec3 getSelectionVisualizerWorldCenter() const;

        // Cropbox operations for selected node
        core::NodeId getSelectedNodeCropBoxId() const;
        core::NodeId getActiveSelectionCropBoxId() const;
        void syncCropBoxToRenderSettings();

        // Ellipsoid operations for selected node
        core::NodeId getSelectedNodeEllipsoidId() const;
        core::NodeId getActiveSelectionEllipsoidId() const;

        // The selected crop polygon, or the one attached to the selected splat.
        core::NodeId getSelectedNodeCropPolygonId() const;
        core::NodeId getActiveSelectionCropPolygonId() const;

        // The current scene and trainer stay intact until the replacement is built.
        std::expected<void, std::string> loadDataset(const std::filesystem::path& path,
                                                     lfs::core::param::TrainingParameters& params,
                                                     const core::CameraSplitByIdentity* split = nullptr, PreparedTrainingReset* reset = nullptr);

        // Import COLMAP cameras only (no images required)
        // Loads cameras from sparse folder and displays frustums without needing image files
        void loadColmapCamerasOnly(const std::filesystem::path& sparse_path);

        void prepareTrainingFromScene();

        // Rescans dataset mask folders for cameras missing masks
        // and synchronizes scene camera node mirrors.
        size_t refreshDatasetSidecars();

        // Summarizes the per-camera mask target groups in the currently loaded dataset.
        [[nodiscard]] std::vector<lfs::io::DatasetCameraGroup> getDatasetCameraGroups() const;

        // Names the physical camera of each image: its folder when the images lie in several
        // folders, else its camera id.
        [[nodiscard]] std::vector<std::string> cameraGroupKeys(
            std::span<const std::shared_ptr<core::Camera>> cameras) const;

        // Atomically validates and reconciles dataset-level static per-camera masks (--camera-mask)
        // on the live scene cameras, ParameterManager, and automatic MaskMode state.
        lfs::Status setDatasetCameraMasks(
            std::vector<lfs::core::param::CameraMaskSpec> specs,
            bool tolerate_invalid_specs = false);

        [[nodiscard]] std::vector<lfs::core::param::CameraMaskSpec> getDatasetCameraMasks() const;

        // Undo and redo repeat what the recorded edit did to the mask list, so masks added or
        // removed since then stay as they are.
        void replayDatasetCameraMaskEdit(
            const std::vector<lfs::core::param::CameraMaskSpec>& from,
            const std::vector<lfs::core::param::CameraMaskSpec>& to);

        // Atomically validates and reconciles live scene camera masks for an incoming config file
        // import before ParameterManager commits the imported training configuration.
        lfs::Status reconcileCameraMasksForConfigImport(
            const std::vector<lfs::core::param::CameraMaskSpec>& specs,
            const std::string& images_folder,
            bool tolerate_invalid_specs = false);

        // Reconciles automatic MaskMode across strategy roles after committing a config file import.
        void reconcileAutoMaskModeAfterConfigImport() const;

        // Apply pre-loaded dataset to scene (for async loading)
        // The LoadResult comes from background thread, scene modification happens on main thread
        // The current scene and trainer stay intact until the replacement is built.
        std::expected<void, std::string> applyLoadedDataset(
            const std::filesystem::path& path,
            lfs::core::param::TrainingParameters& params,
            lfs::io::LoadResult&& load_result,
            bool* storage_adopted = nullptr, const core::CameraSplitByIdentity* split = nullptr, PreparedTrainingReset* reset = nullptr);

        struct PreparedTrainingCheckpoint {
            std::unique_ptr<core::Scene> scene;
            std::shared_ptr<lfs::training::Trainer> trainer;
            lfs::core::param::TrainingParameters params;
            int iteration = 0;
            size_t num_gaussians = 0;
        };
        static PreparedTrainingCheckpoint prepareTrainingCheckpoint(
            std::unique_ptr<core::Scene> stage, const std::filesystem::path& path,
            const lfs::core::param::TrainingParameters& overrides, std::stop_token stop);
        lfs::core::param::TrainingParameters loadCheckpointForTraining(
            const std::filesystem::path& path, const lfs::core::param::TrainingParameters& overrides);
        void commitTrainingCheckpoint(const std::filesystem::path& path, PreparedTrainingCheckpoint prepared);

    private:
        static PreparedTrainingCheckpoint restoreTrainingCheckpoint(
            const std::filesystem::path& path, const lfs::core::param::TrainingParameters& overrides,
            const std::function<core::Scene&()>& acquire_scene, bool staged, std::stop_token stop = {});
        void installTrainingCheckpoint(const std::filesystem::path& path, PreparedTrainingCheckpoint& prepared);

    public:
        [[nodiscard]] bool clear(bool internal_import = false);
        [[nodiscard]] bool hasTemporalCapture() const;
        [[nodiscard]] bool canDetachTrainingMotion() const;
        void switchToEditMode(); // Keep trained model, discard dataset
        void syncLearnedSkyboxNode();
        void showDatasetPointCloud();
        [[nodiscard]] bool learnedSkyboxVisible() const;

        // For rendering - gets appropriate model
        const lfs::core::SplatData* getModelForRendering() const;

        // Build complete render state from scene graph
        // This is the single source of truth for all rendering data.
        // metadata_only skips combined-model concatenation and per-gaussian
        // transform/selection aggregates; the two caches are distinct.
        SceneRenderState buildRenderState(SceneRenderStateOptions options = {}) const;

        struct PointCloudRenderCacheStats {
            size_t merge_builds = 0;
            size_t cache_hits = 0;
            double merge_build_seconds = 0;
            size_t device_bytes_moved = 0;
            size_t append_device_bytes = 0;
            size_t pose_device_bytes = 0;
            size_t visibility_device_bytes = 0;
            size_t deletion_rebuild_bytes = 0;
        };
        [[nodiscard]] PointCloudRenderCacheStats pointCloudRenderCacheStats() const;

        // Direct info queries
        struct SceneInfo {
            bool has_model = false;
            size_t num_gaussians = 0;
            size_t num_nodes = 0;
            std::string source_type;
            std::filesystem::path source_path;
        };

        SceneInfo getSceneInfo() const;

        bool renamePLY(std::string old_name, const std::string& new_name);
        bool renameNode(core::NodeId id, const std::string& new_name);
        bool reparentNode(std::string node_name, std::string new_parent_name);
        bool reparentNode(core::NodeId node_id, core::NodeId new_parent_id);
        bool moveNode(core::NodeId node_id, core::NodeId new_parent_id, int index);
        bool moveNodes(const std::vector<core::NodeId>& node_ids, core::NodeId new_parent_id, int index);
        bool groupNodes(const std::vector<core::NodeId>& node_ids);
        bool ungroupNode(core::NodeId node_id);
        std::string addGroupNode(const std::string& name, const std::string& parent_name = "");
        std::string addGroupNode(const std::string& name, core::NodeId parent_id);
        std::string addPlySequenceNode(const std::string& name, const std::string& parent_name = "", size_t frame_count = 0);

        // Allocator that backs splat tensors with renderer-visible storage (the
        // form the rasterizer can bind zero-copy). Returns an empty allocator when interop
        // is unavailable. The PLY-sequence streaming player uses this on the main thread to
        // upload background-decoded frames into render-ready storage.
        [[nodiscard]] lfs::io::SplatTensorAllocator makeExternalSplatAllocator() const;

        std::string duplicateNodeTree(core::NodeId id);
        std::string duplicateNodeTree(std::string name);
        std::string mergeGroupNode(core::NodeId group_id);
        std::string mergeGroupNode(std::string name);

        // Permanently remove soft-deleted gaussians from all nodes
        size_t applyDeleted();

        // Clipboard - node-level copy/paste
        bool copySelectedNodes();
        std::vector<std::string> pasteNodes();
        [[nodiscard]] bool hasClipboard() const;

        // Gaussian-level copy/paste (for selection tools)
        bool copySelectedGaussians();
        bool cutSelectedGaussians();
        std::vector<std::string> pasteGaussians();
        [[nodiscard]] bool hasGaussianClipboard() const;

        /// Mirror selected gaussians along specified axis
        bool executeMirror(lfs::core::MirrorAxis axis);

        [[nodiscard]] std::expected<void, std::string> softDeleteSelectedGaussians();
        [[nodiscard]] std::expected<void, std::string> deleteSelectedGaussiansWithHistory();
        void deleteSelectedGaussians();
        void invertSelection();
        void deselectAllGaussians();
        void selectAllGaussians();
        void copySelectionToClipboard();
        void pasteSelectionFromClipboard();
        [[nodiscard]] SelectionResult selectBrush(float x, float y, float radius, const std::string& mode,
                                                  int camera_index = -1);
        [[nodiscard]] SelectionResult selectRect(float x0, float y0, float x1, float y1, const std::string& mode,
                                                 int camera_index = -1);
        [[nodiscard]] SelectionResult selectPolygon(const std::vector<glm::vec2>& points, const std::string& mode,
                                                    int camera_index = -1);
        [[nodiscard]] SelectionResult selectLasso(const std::vector<glm::vec2>& points, const std::string& mode,
                                                  int camera_index = -1);
        [[nodiscard]] SelectionResult selectRing(float x, float y, const std::string& mode, int camera_index = -1);
        [[nodiscard]] SelectionResult applySelectionMask(const std::vector<uint8_t>& mask);
        [[nodiscard]] SelectionResult applySelectionMask(const lfs::core::Tensor& mask);
        [[nodiscard]] SelectionResult previewSelectionMask(const lfs::core::Tensor& mask);
        void commitSelectionPreview();
        void cancelSelectionPreview();

        void initSelectionService();
        [[nodiscard]] SelectionService* getSelectionService() { return selection_service_.get(); }
        void completePendingSelectionCounts() const;
        // True while removeNodeImpl clears an emptied scene that will be pushed onto undo history.
        [[nodiscard]] bool isUndoableSceneClearInProgress() const { return undoable_scene_clear_in_progress_; }

        void setAppearanceModel(std::unique_ptr<AppearanceTensorModel> model);
#if LFS_BUILD_TRAINER
        void setAppearanceModel(std::unique_ptr<lfs::training::PPISP> ppisp);
        void setAppearanceModel(std::unique_ptr<lfs::training::PPISP> ppisp,
                                std::unique_ptr<lfs::training::PPISPControllerPool> controller,
                                bool training_viewport = false);
        [[nodiscard]] lfs::training::PPISP* getAppearancePPISP() { return appearance_ppisp_.get(); }
        [[nodiscard]] lfs::training::PPISPControllerPool* getAppearanceControllerPool() { return appearance_controller_pool_.get(); }
        [[nodiscard]] bool appearanceUsesTrainingViewport() const { return appearance_training_viewport_; }
#endif
        void clearAppearanceModel();
        [[nodiscard]] const AppearanceTensorModel* getAppearanceTensorModel() const { return appearance_tensor_model_.get(); }
        [[nodiscard]] bool hasAppearanceModel() const {
#if LFS_BUILD_TRAINER
            if (appearance_ppisp_)
                return true;
#endif
            return appearance_tensor_model_ != nullptr;
        }

        // Drop the GUI's borrowed scene-image tensor and drain the GPU so no
        // in-flight Vulkan work references model tensors that are about to be
        // freed. Must run before releasing splat models, especially when their
        // tensors are backed by renderer-visible storage.
        void drainGpuForTensorRelease();

    private:
        [[nodiscard]] std::pair<std::filesystem::path, std::filesystem::path> cameraMaskLookupRoots() const;
        void commitDatasetCameraMasks(std::vector<lfs::core::param::CameraMaskSpec> specs);
        void setDatasetCameraMasksAfterCameraEdit(std::vector<lfs::core::param::CameraMaskSpec> specs);
        void pruneMasksOfRemovedCameras();
        [[nodiscard]] std::pair<std::string, float> closestNodeRayHit(
            const glm::vec3& ray_origin, const glm::vec3& ray_dir, bool mesh_only,
            bool allow_uncached_download = true,
            const std::optional<RayPickScope>& scope = std::nullopt,
            const std::optional<RayClipBounds>& clip_bounds = std::nullopt) const;
        enum class HistoryMode : uint8_t {
            Record,
            RecordFull,
            RecordPreserveIds,
            Skip,
        };

        std::unique_ptr<ModifierManager> modifier_manager_;

        struct GaussianDeletionSlice {
            std::string node_name;
            size_t begin = 0;
            size_t end = 0;
        };

        struct GaussianDeletionPlan {
            lfs::core::Tensor selection_mask;
            bool consolidated = false;
            bool any_visible_node = false;
            std::vector<GaussianDeletionSlice> partial_slices;
            std::vector<std::string> removed_node_names;
        };

        void forgetTileStreams();

        struct PreparedDataset;
        [[nodiscard]] bool replaceScene(bool trainer_already_cleared = false, bool internal_import = false,
                                        PreparedDataset* replacement = nullptr);
        enum class TrainingRemovalImpact {
            None,
            TrainingModel,
            ActiveTrainingCamera,
        };

        [[nodiscard]] TrainingRemovalImpact classifyTrainingRemovalImpact(core::NodeId id) const;
        [[nodiscard]] std::expected<void, std::string> validateNodeRemoval(core::NodeId id,
                                                                           TrainingRemovalImpact impact) const;
        [[nodiscard]] std::expected<void, std::string> removeNodeImpl(core::NodeId id,
                                                                      bool keep_children,
                                                                      HistoryMode history_mode);
        [[nodiscard]] std::expected<void, std::string> removeNodeImpl(core::NodeId id,
                                                                      bool keep_children,
                                                                      HistoryMode history_mode,
                                                                      TrainingRemovalImpact impact, bool internal_import = false);
        void setupEventHandlers();
        [[nodiscard]] CameraTrainingCommitResult commitCameraTrainingFlags(
            std::span<const core::Scene::CameraTrainingFlag> flags,
            bool prepare_schedule, bool record_history);
        void finalizeDatasetSceneLoad(const std::filesystem::path& dataset_path,
                                      const std::filesystem::path& scene_path,
                                      lfs::core::events::state::SceneLoaded::Type type,
                                      size_t num_gaussians,
                                      int checkpoint_iteration = 0,
                                      bool colmap_from_scene = false);
        void syncDatasetCameraFrustumsToRenderSettings();
        void syncCropToolRenderSettings(const core::SceneNode* node);
        void loadPPISPCompanion(const std::filesystem::path& ppisp_path);
        void handleCropActivePly(const lfs::geometry::BoundingBox& crop_box, bool inverse, core::NodeId target_node_id = core::NULL_NODE);
        void handleCropByEllipsoid(const glm::mat4& world_transform, const glm::vec3& radii, bool inverse, core::NodeId target_node_id = core::NULL_NODE);
        void handleCropByPolygon(const glm::mat4& world_transform, const core::CropPolygonData& polygon, core::NodeId target_node_id);
        void cropPointCloudByPolygon(core::NodeId node_id, const glm::mat4& world_transform,
                                     const core::CropPolygonData& polygon, core::NodeId source_volume_id);
        void handleRenamePly(const lfs::core::events::cmd::RenamePLY& event);
        void handleAddCropBox(std::string node_name);
        void handleAddCropBox(core::NodeId node_id);
        void handleAddCropEllipsoid(std::string node_name);
        void handleAddCropEllipsoid(core::NodeId node_id);
        void handleResetCropBox();
        void handleResetEllipsoid();
        void updateCropBoxToFitScene(bool use_percentile);
        void updateEllipsoidToFitScene(bool use_percentile);
        void scheduleConsolidatedCompaction();
        [[nodiscard]] std::expected<GaussianDeletionPlan, std::string> buildSelectedGaussianDeletionPlan();
        [[nodiscard]] std::expected<void, std::string> applySelectedGaussianDeletionPlan(const GaussianDeletionPlan& plan);
        [[nodiscard]] bool hasEvaluatedSplatEditConflict() const;

        core::Scene scene_;
        // Lock ordering: state_mutex_ before selection_.mutex() when both needed
        mutable std::mutex state_mutex_;
        bool undoable_scene_clear_in_progress_ = false;

        ContentType content_type_ = ContentType::Empty;
        // Durable splat identity to source path. Display-name adapters above
        // resolve to UUID at the API boundary.
        std::unordered_map<core::Uuid, std::filesystem::path> splat_paths_;
        // Erasing a streamer retires it without waiting for its workers.
        std::unordered_map<core::Uuid, SplatTileStreamer::Handle> tile_streamers_;
        std::unordered_map<core::Uuid, std::filesystem::path> tile_stream_paths_;
        // Model each streamer last installed; any other model means the node was replaced.
        std::unordered_map<core::Uuid, const core::SplatData*> tile_stream_models_;
        std::unordered_set<core::Uuid> flat_tile_nodes_; // tilesets small enough to load flat
        SplatTileStreamSettings tile_stream_settings_;
        std::filesystem::path dataset_path_;
        std::optional<ColmapExportSource> colmap_export_source_;
        std::filesystem::path colmap_sparse_path_;
        std::filesystem::path ppisp_path_;

        // Cache for parameters
        std::optional<lfs::core::param::TrainingParameters> cached_params_;

        // Snapshot of an in-memory dataset (such as a zero-copy SLAM handoff whose staging
        // directory contains extracted images/masks without disk COLMAP sparse files) so
        // Reset Training can cleanly rebuild the initial scene and trainer without disk reload.
        struct InMemoryCameraSnapshot {
            lfs::core::Tensor R;
            lfs::core::Tensor T;
            float focal_x = 0.0f;
            float focal_y = 0.0f;
            float center_x = 0.0f;
            float center_y = 0.0f;
            lfs::core::Tensor radial_distortion;
            lfs::core::Tensor tangential_distortion;
            lfs::core::CameraModelType camera_model_type = lfs::core::CameraModelType::PINHOLE;
            std::string image_name;
            std::filesystem::path image_path;
            std::filesystem::path mask_path;
            std::vector<std::filesystem::path> extra_mask_paths;
            int camera_width = 0;
            int camera_height = 0;
            int uid = 0;
            int camera_id = 0;
            std::filesystem::path depth_path;
            std::filesystem::path normal_path;
            bool has_alpha = false;
            bool has_image = true;
            std::optional<double> capture_seconds;
            bool undistort_precomputed = false;
            bool undistort_prepared = false;
            lfs::core::UndistortParams undistort_params{};
        };
        struct InMemoryDatasetBackup {
            std::filesystem::path staging_root;
            std::vector<InMemoryCameraSnapshot> cameras;
            std::shared_ptr<lfs::core::PointCloud> point_cloud;
            lfs::core::Tensor scene_center;
            std::optional<lfs::io::ImportGeoreference> georeference;
            bool images_have_alpha = false;
            std::string loader_used;
        };
        std::optional<InMemoryDatasetBackup> in_memory_dataset_backup_;

        struct CameraGroupsCache {
            std::uint64_t camera_list_generation = 0;
            size_t camera_count = 0;
            std::filesystem::path norm_root;
            std::filesystem::path norm_images;
            std::vector<lfs::io::DatasetCameraGroup> groups;
            bool valid = false;
        };
        mutable CameraGroupsCache cached_camera_groups_;

        SelectionState selection_;

        // Clipboard for copy/paste (supports multi-selection)
        struct ClipboardEntry {
            std::unique_ptr<lfs::core::SplatData> data;
            std::shared_ptr<lfs::core::MeshData> mesh;
            glm::mat4 transform{1.0f};
            struct HierarchyNode {
                std::string name;
                core::NodeType type = core::NodeType::SPLAT;
                glm::mat4 local_transform{1.0f};
                bool visible = true;
                bool locked = false;
                bool point_cloud_source = false;
                std::unique_ptr<lfs::core::SplatData> data;
                std::shared_ptr<lfs::core::MeshData> mesh;
                std::shared_ptr<const core::CollisionVolume> collision{};
                std::unique_ptr<core::CropBoxData> cropbox;
                std::unique_ptr<core::EllipsoidData> ellipsoid;
                std::vector<HierarchyNode> children;
            };
            std::optional<HierarchyNode> hierarchy;
        };
        std::vector<ClipboardEntry> clipboard_;
        int clipboard_counter_ = 0;
        enum class ClipboardKind {
            None,
            Nodes,
            Gaussians,
        };
        ClipboardKind clipboard_kind_ = ClipboardKind::None;

        ClipboardEntry::HierarchyNode copyNodeHierarchy(const core::SceneNode* node);
        void pasteNodeHierarchy(const ClipboardEntry::HierarchyNode& src, core::NodeId parent_id);

        std::unique_ptr<AppearanceTensorModel> appearance_tensor_model_;
#if LFS_BUILD_TRAINER
        bool appearance_training_viewport_ = false;
        std::unique_ptr<lfs::training::PPISP> appearance_ppisp_;
        std::unique_ptr<lfs::training::PPISPControllerPool> appearance_controller_pool_;
#endif

        void beginSelectionPreview();

        // Selection service (GPU-based rect/polygon/brush selection)
        std::unique_ptr<SelectionService> selection_service_;
        std::unique_ptr<op::SceneSnapshot> selection_preview_snapshot_;
        std::optional<core::Scene::SelectionStateSnapshot> selection_preview_before_;
        std::mutex consolidated_compaction_mutex_;
        std::jthread consolidated_compaction_thread_;
        std::function<void(const std::optional<std::vector<uint8_t>>&)> import_license_callback_;
        std::function<std::shared_ptr<op::CameraMaskAssetSnapshot>(const core::Uuid&)> camera_mask_snapshot_callback_;
        bool consolidated_compaction_running_ = false;
        bool consolidated_compaction_pending_ = false;

        [[nodiscard]] bool shouldUseCombinedModelForDataset() const;
        [[nodiscard]] bool usesCombinedModelForRendering() const;
        [[nodiscard]] const core::SceneNode* temporalTrainingModelNode() const;
        mutable std::optional<std::uint64_t> visible_temporal_generation_;
        mutable bool visible_temporal_model_ = false;

        struct MergedPointCloudCachePart {
            core::Uuid node_uuid;
            std::shared_ptr<const core::PointCloud> source;
            core::Tensor means;
            core::Tensor colors;
            uint64_t revision = 0;
            const void* means_ptr = nullptr;
            const void* colors_ptr = nullptr;
            core::TensorShape means_shape;
            core::TensorShape colors_shape;
            core::DataType means_dtype = core::DataType::Float32;
            core::DataType colors_dtype = core::DataType::Float32;
            glm::mat4 world_transform{1.0f};
            size_t offset = 0;
            size_t count = 0;
            bool visible = false;
        };
        struct MergedPointCloudCache {
            std::vector<MergedPointCloudCachePart> parts;
            std::shared_ptr<core::PointCloud> merged;
            core::Tensor means_storage;
            core::Tensor colors_storage;
            core::Tensor transform_indices_storage;
            std::shared_ptr<core::Tensor> transform_indices;
            std::vector<glm::mat4> transforms;
            std::vector<bool> visibility;
            std::vector<std::pair<size_t, size_t>> dirty_ranges;
            uint64_t revision = 0;
            bool force_full_upload = false;
            size_t logical_points = 0;
            size_t data_capacity = 0;
            void reset() {
                parts.clear();
                merged.reset();
                means_storage = {};
                colors_storage = {};
                transform_indices_storage = {};
                transform_indices.reset();
                transforms.clear();
                visibility.clear();
                dirty_ranges.clear();
                revision = 0;
                force_full_upload = false;
                logical_points = 0;
                data_capacity = 0;
            }
        };
        mutable MergedPointCloudCache merged_point_cloud_cache_;
        mutable PointCloudRenderCacheStats point_cloud_render_cache_stats_;

        mutable std::shared_ptr<const SceneRenderState> cached_render_state_;
        mutable std::uint64_t cached_render_scene_generation_ = 0;
        mutable std::uint64_t cached_render_selection_generation_ = 0;
        mutable std::uint64_t cached_render_gaussian_selection_generation_ = 0;
        mutable std::uint64_t cached_render_scene_generation_local_ = 0;
        mutable std::optional<double> cached_render_temporal_camera_frame_;
        mutable const lfs::core::SplatData* cached_render_model_ = nullptr;
        mutable ContentType cached_render_content_type_ = ContentType::Empty;
        mutable bool cached_render_metadata_only_ = false;
        mutable std::mutex modifier_preview_mutex_;
        core::Uuid modifier_preview_node_;
        std::optional<core::Tensor> modifier_preview_selection_;
        std::uint64_t modifier_preview_generation_ = 0;
        mutable std::uint64_t cached_render_modifier_preview_generation_ = 0;
        lfs::io::MaskDiscoveryCache mask_discovery_cache_;
        mutable bool cached_render_use_combined_ = false;
        const void* last_skybox_sync_trainer_ = nullptr;
        std::uint64_t last_skybox_sync_revision_ = 0;

        lfs::event::ScopedHandler event_handlers_;
    };

} // namespace lfs::vis
