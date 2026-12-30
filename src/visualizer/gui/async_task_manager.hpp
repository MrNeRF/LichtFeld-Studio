/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "core/temporal_export_options.hpp"

#include <condition_variable>
#include <cstdint>

#include "core/collision.hpp"
#include "core/error.hpp"
#include "core/events.hpp"
#include "core/export.hpp"
#include "core/job_registry.hpp"
#include "core/mesh2splat.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/scene.hpp"
#include "core/splat_simplify.hpp"
#include "core/uuid.hpp"
#include "gui/gallery_scene_publication.hpp"
#include "io/collision_mesh.hpp"
#include "io/loader.hpp"
#include "io/video/video_export_options.hpp"
#include "preprocessing/preprocess.hpp"
#include "scene/external_preview.hpp"
#include "training/training_cropbox_mask.hpp"
#include "visualizer/apriltag_calibration.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <expected>
#include <filesystem>
#include <functional>
#include <future>
#include <glm/glm.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace lfs::core {
    class SplatData;
    struct MeshData;
} // namespace lfs::core

namespace lfs::vis {
    class VisualizerImpl;
    class McpSceneExportTest;
    class VisualizerImplResetTest_ImportWorkerFailureSettlesFailed_Test;

    namespace gui {

        class CollisionJobsTest;
        struct VideoExportEnvironmentState;
        struct VideoExportMeshRendererState;
        class AssistedMasking;

        struct SceneExportOptions {
            bool rad_flip_y = false;
            bool rad_streamable = true;
            int spz_version = 4;
            int sog_version = 3;
            bool include_provenance = true;
            int lod_levels = 4;
            float lod_ratio = 0.5f;
            int chunk_count_k = 512;
            float chunk_extent = 16.0f;
            int chunk_min_k = 8;
            int kmeans_iterations = 10;
            lfs::core::TemporalExportOptions temporal{};
            bool export_stored_sh = false;
        };

        class LFS_VIS_API AsyncTaskManager {
        public:
            explicit AsyncTaskManager(VisualizerImpl* viewer);
            ~AsyncTaskManager();

            void shutdown();
            AssistedMasking& assistedMasking() { return *assisted_masking_; }
            enum class ModelCacheAction { Download,
                                          Verify,
                                          Remove };
            struct ModelCacheEntry {
                preprocessing::ModelDescriptor descriptor;
                preprocessing::ModelCacheState cache;
                std::string status, message, error, error_code;
                bool running = false, canceling = false, show_progress = false;
                float progress = 0;
                bool can_download = false, can_verify = false, can_remove = false;
            };
            [[nodiscard]] std::vector<ModelCacheEntry> modelCacheEntries() const;
            [[nodiscard]] std::string_view modelCacheActionName() const;
            bool startModelCache(preprocessing::CachedModel model, ModelCacheAction action);
            void cancelModelCache(uint64_t expected_job = 0);
            [[nodiscard]] std::optional<JobSnapshot> modelCacheJob() const { return jobs_.peek(model_cache_job_); }
            [[nodiscard]] preprocessing::CachedModel modelCacheModel() const { return model_cache_model_; }
            [[nodiscard]] ModelCacheAction modelCacheAction() const { return model_cache_action_; }
            bool uploadExternalPreview(std::shared_ptr<ExternalPreviewUpdate> update);
            void cancelExternalPreviewUpload();
            void removeExternalPreview(const core::Uuid& uuid);

            void setupEvents();
            void startCollision(core::CollisionSettings settings);
            void startCollisionExport(core::Uuid uuid, const std::filesystem::path& path,
                                      const std::optional<core::CollisionMeshSettings>& low_poly = {});
            // Adds the low-poly mesh of a collider to the scene, replacing its previous preview, and hides
            // the collider, whose voxels would cover it.
            void startCollisionMeshPreview(core::Uuid uuid, core::CollisionMeshSettings settings);
            // Triangles in the latest low-poly mesh of this collider with these settings, or 0.
            [[nodiscard]] uint64_t collisionMeshTriangles(core::Uuid uuid, const core::CollisionMeshSettings& settings) const;
            void cancelCollision();
            [[nodiscard]] bool collisionWorkerActive() const;
            void dropSceneReplacement();
            bool deferSceneReplacement(std::move_only_function<void()> replacement);
            [[nodiscard]] bool deferUntilSceneReplacement(std::move_only_function<void()> action);
            [[nodiscard]] bool sceneReplacementRequired() const { return collision_worker_.valid() || collision_replacement_; }
            [[nodiscard]] bool sceneReplacementPending() const { return bool(collision_replacement_); }
            [[nodiscard]] std::optional<JobSnapshot> collisionJob() const { return jobs_.peek(collision_job_); }
            [[nodiscard]] float collisionResolvedSize() const;
            [[nodiscard]] core::CollisionSettings collisionGenerationSettings() const { return collision_settings_; }
            void pollImportCompletion();
            [[nodiscard]] bool hasPendingMainThreadCompletions() const;

            struct AprilTagScanRequest {
                JobHandle job;
                std::shared_future<AprilTagSceneApplyResult> completion;
            };
            [[nodiscard]] std::expected<AprilTagScanRequest, std::string> startAprilTagScan(AprilTagSceneScaleOptions options,
                                                                                            std::vector<geometry::apriltag::TagDistanceConstraint> constraints = {},
                                                                                            std::vector<std::string> targets = {},
                                                                                            bool solve_scale = false, bool apply_to_scene = false);
            void cancelAprilTagScan();
            void shutdownAprilTagScan();
            void pollAprilTagScanCompletion();
            [[nodiscard]] std::optional<JobSnapshot> aprilTagScanStatus() const { return jobs_.peek(apriltag_state_.job); }
            [[nodiscard]] const AprilTagSceneApplyResult& aprilTagScanResult() const { return apriltag_state_.result; }

            // Export
            using ExportCompletion = std::move_only_function<void(std::string)>;
            lfs::Status performExport(lfs::core::ExportFormat format, const std::filesystem::path& path,
                                      const std::vector<std::string>& node_names, int sh_degree,
                                      const SceneExportOptions& options = {}, ExportCompletion completion = {});
            lfs::Status performMcpExport(lfs::core::ExportFormat format, const std::filesystem::path& path,
                                         const std::vector<std::string>& node_names, int sh_degree,
                                         const SceneExportOptions& options, ExportCompletion completion);
            void shutdownExport();
            [[nodiscard]] bool isExporting() const {
                return jobs_.anyRunning(JobType::Export);
            }
            [[nodiscard]] float getExportProgress() const {
                return jobProgress(export_state_.job);
            }
            [[nodiscard]] std::string getExportStage() const {
                return jobStage(export_state_.job);
            }
            [[nodiscard]] std::string getExportOutcome() const {
                return jobOutcome(export_state_.job);
            }
            [[nodiscard]] std::string getExportError() const {
                return jobError(export_state_.job);
            }
            [[nodiscard]] std::filesystem::path getExportPath() const {
                std::lock_guard lock(export_state_.mutex);
                return export_state_.path;
            }
            [[nodiscard]] lfs::core::ExportFormat getExportFormat() const {
                std::lock_guard lock(export_state_.mutex);
                return export_state_.format;
            }
            [[nodiscard]] std::string getExportCommitUuid() const {
                std::lock_guard lock(export_state_.mutex);
                return export_state_.commit_uuid;
            }
            void startGalleryProjectExport(const GalleryProjectExportRequest& request);
            void cancelExport();
            bool beginDragExport(lfs::core::ExportFormat format, std::function<void()> cancel);
            std::function<void()> dragExportWorkerStart() const;
            void reportDragExport(float progress, std::string stage = {});
            void finishDragExport(bool cancelled, std::string error = {});
            [[nodiscard]] bool isDragExport() const { return bool(drag_export_cancel_); }

            // Import
            [[nodiscard]] bool isImporting() const {
                return jobs_.anyRunning(JobType::Import);
            }
            [[nodiscard]] bool isImportCompletionShowing() const { return import_state_.show_completion.load(); }
            [[nodiscard]] float getImportProgress() const {
                return jobProgress(import_state_.job);
            }
            [[nodiscard]] std::string getImportStage() const {
                return jobStage(import_state_.job);
            }
            [[nodiscard]] std::string getImportOutcome() const {
                return jobOutcome(import_state_.job);
            }
            [[nodiscard]] std::string getImportDatasetType() const {
                std::lock_guard lock(import_state_.mutex);
                return import_state_.dataset_type;
            }
            [[nodiscard]] std::string getImportPath() const {
                std::lock_guard lock(import_state_.mutex);
                return lfs::core::path_to_utf8(import_state_.path.filename());
            }
            [[nodiscard]] bool getImportSuccess() const {
                std::lock_guard lock(import_state_.mutex);
                return import_state_.success;
            }
            [[nodiscard]] std::string getImportError() const {
                return jobError(import_state_.job);
            }
            [[nodiscard]] size_t getImportNumImages() const {
                std::lock_guard lock(import_state_.mutex);
                return import_state_.num_images;
            }
            void setImportNumImages(size_t num_images);
            [[nodiscard]] size_t getImportNumPoints() const {
                std::lock_guard lock(import_state_.mutex);
                return import_state_.num_points;
            }
            [[nodiscard]] float getImportSecondsSinceCompletion() const {
                if (!import_state_.show_completion.load())
                    return 0.0f;
                std::lock_guard lock(import_state_.mutex);
                auto elapsed = std::chrono::steady_clock::now() - import_state_.completion_time;
                return std::chrono::duration<float>(elapsed).count();
            }
            void dismissImport();
            void cancelImport(bool wait_for_worker = true);
            [[nodiscard]] bool canCancelGalleryImport() const;
            bool requestGalleryImportCancel();
            [[nodiscard]] bool canCancelDatasetImport() const;
            bool requestDatasetImportCancel();
            bool queueSynchronizedColmapImport(const std::filesystem::path& path,
                                               lfs::core::param::TrainingParameters params);

            [[nodiscard]] bool startSplatLoad(
                std::vector<std::filesystem::path> paths,
                bool replace_first,
                std::vector<std::string> name_hints = {},
                std::vector<bool> visibility = {},
                std::optional<core::events::cmd::LoadGalleryScene> gallery = std::nullopt, bool import_batch = false);

            // Video export
            [[nodiscard]] bool isExportingVideo() const {
                return jobs_.anyRunning(JobType::VideoExport);
            }
            [[nodiscard]] float getVideoExportProgress() const {
                return jobProgress(video_export_state_.job);
            }
            [[nodiscard]] int getVideoExportCurrentFrame() const { return video_export_state_.current_frame.load(); }
            [[nodiscard]] int getVideoExportTotalFrames() const { return video_export_state_.total_frames.load(); }
            [[nodiscard]] std::string getVideoExportStage() const {
                return jobStage(video_export_state_.job);
            }
            [[nodiscard]] std::string getVideoExportOutcome() const {
                return jobOutcome(video_export_state_.job);
            }
            [[nodiscard]] std::string getVideoExportError() const {
                return jobError(video_export_state_.job);
            }
            [[nodiscard]] std::filesystem::path getVideoExportPath() const {
                std::lock_guard lock(video_export_state_.mutex);
                return video_export_state_.path;
            }
            void cancelVideoExport();

            // Mesh to Splat conversion
            void startMesh2Splat(std::shared_ptr<lfs::core::MeshData> mesh,
                                 const std::string& source_name,
                                 const lfs::core::Mesh2SplatOptions& options);
            void pollMesh2SplatCompletion();
            [[nodiscard]] bool isMesh2SplatActive() const {
                return jobs_.anyRunning(JobType::Mesh2Splat);
            }
            [[nodiscard]] float getMesh2SplatProgress() const {
                return jobProgress(mesh2splat_state_.job);
            }
            [[nodiscard]] std::string getMesh2SplatStage() const {
                return jobStage(mesh2splat_state_.job);
            }
            [[nodiscard]] std::string getMesh2SplatOutcome() const {
                return jobOutcome(mesh2splat_state_.job);
            }
            [[nodiscard]] std::string getMesh2SplatError() const {
                return jobError(mesh2splat_state_.job);
            }
            [[nodiscard]] std::string getMesh2SplatSourceName() const {
                std::lock_guard lock(mesh2splat_state_.mutex);
                return mesh2splat_state_.source_name;
            }

            // Splat simplification
            [[nodiscard]] static lfs::Result<const core::SceneNode*> simplifySource(
                const core::Scene& scene, const std::string& source_name);
            [[nodiscard]] lfs::Result<std::vector<std::shared_ptr<core::Camera>>> sparseViews(
                const core::Scene& scene, const core::SceneNode& source, const core::SplatSimplifyOptions& options) const;
            [[nodiscard]] bool activeSimplificationUsesViews() const {
                return isSplatSimplifyActive() && splat_simplify_state_.uses_views.load();
            }
            void startSplatSimplify(const std::string& source_name,
                                    const lfs::core::SplatSimplifyOptions& options);
            [[nodiscard]] std::optional<JobSnapshot> splatSimplifyJob() const { return jobs_.peek(splat_simplify_state_.job); }
            void pollSplatSimplifyCompletion();
            [[nodiscard]] bool isSplatSimplifyActive() const {
                return jobs_.anyRunning(JobType::SplatSimplify);
            }
            [[nodiscard]] float getSplatSimplifyProgress() const {
                return jobProgress(splat_simplify_state_.job);
            }
            [[nodiscard]] std::string getSplatSimplifyStage() const {
                return jobStage(splat_simplify_state_.job);
            }
            [[nodiscard]] std::string getSplatSimplifyError() const {
                return jobError(splat_simplify_state_.job);
            }
            void cancelSplatSimplify();

            enum class CameraSelectionOperation : uint8_t {
                EnableAll,
                DisableAll,
                Invert,
                Random,
                EveryN,
                Distinct,
                CropBoxVisibility,
                Blurry,
            };
            struct CameraSelectionOptions {
                CameraSelectionOperation operation = CameraSelectionOperation::Random;
                float percentage = 25.0F;
                int every_n = 2;
                float overlap = 65.0F;
                float coverage = 40.0F;
                double sharpness_threshold = 10.0;
                core::NodeId camera_group_id = core::NULL_NODE;
                core::NodeId cropbox_id = core::NULL_NODE;
            };
            [[nodiscard]] std::expected<JobHandle, lfs::Error> startCameraSelection(CameraSelectionOptions options);
            void pollCameraSelectionCompletion();
            void cancelCameraSelection();
            [[nodiscard]] std::optional<JobSnapshot> cameraSelectionStatus() const { return jobs_.peek(camera_selection_state_.job); }
            [[nodiscard]] bool activeCameraSelectionMutatesTrainingMask() const;

        private:
            bool startExternalPreviewWorker(std::shared_ptr<ExternalPreviewUpdate> update);
            std::optional<std::jthread> external_preview_thread_;
            std::atomic_bool external_preview_uploading_{false};
            std::shared_ptr<ExternalPreviewUpdate> external_preview_update_;
            std::mutex external_preview_retirement_mutex_;
            std::vector<std::shared_ptr<ExternalPreviewUpdate>> external_preview_retired_;
            friend class CollisionJobsTest;
            friend class lfs::vis::McpSceneExportTest;
            bool import_cancel_pending_ = false;
            bool importWorkersFinished() const;
            friend class lfs::vis::VisualizerImplResetTest_ImportWorkerFailureSettlesFailed_Test;
            struct ExportSplatSource {
                const lfs::core::SplatData* data = nullptr;
                glm::mat4 transform{1.0f};
                // The training model with "Crop to ROI at end" on: exported cropped to its crop box.
                std::optional<lfs::training::TrainingCropBoxGeometry> crop;
                std::unique_ptr<lfs::core::SplatData> snapshot;
            };

            lfs::Status startAsyncExport(lfs::core::ExportFormat format, const std::filesystem::path& path,
                                         std::vector<ExportSplatSource> splats,
                                         int sh_degree,
                                         bool borrow_single_identity,
                                         std::shared_mutex* model_mutex,
                                         core::ProvenanceStamp provenance, std::optional<glm::vec3> background_color,
                                         const SceneExportOptions& options, ExportCompletion completion);
            void startColmapExport(const std::filesystem::path& path);
            void startGalleryPublicationExport(GalleryScenePublishRequest publication,
                                               std::optional<GalleryProjectExportRequest> source = std::nullopt);
            void startGallerySceneExport(const std::filesystem::path& path, core::ExportFormat format, int sog_version = 3);
            bool startAsyncImport(const std::filesystem::path& path,
                                  const lfs::core::param::TrainingParameters& params,
                                  bool replace_on_commit = false, bool preserve_view = false,
                                  const lfs::core::param::ExplicitTrainingOverrides& command_line = {});
            struct SplatLoadRequest {
                std::filesystem::path path;
                std::string name_hint;
                bool is_visible = true;
                bool replace_scene = false;
                glm::mat4 transform{1.0f};
                int active_sh_degree = -1;
            };
            struct SplatLoadCompletion {
                SplatLoadRequest request;
                std::optional<lfs::io::LoadResult> result;
                std::string error;
                std::chrono::milliseconds stage_elapsed{};
            };
            struct SplatLoadState {
                JobHandle job;
                bool replace_first = false;
                std::optional<core::events::cmd::LoadGalleryScene> gallery;
                uint64_t scene_generation = 0;
                std::optional<core::Uuid> gallery_group_uuid;
                std::atomic<bool> worker_complete{false};
                mutable std::mutex mutex;
                std::condition_variable_any completion_consumed;
                bool attachment_pending = false;
                std::vector<std::pair<std::filesystem::path, std::string>> failures;
                std::deque<SplatLoadCompletion> completions;
                std::vector<SplatLoadRequest> requests;
                size_t loaded_count = 0;
                size_t failed_count = 0;
                // Attached nodes; the completion overlay counts those still in the scene.
                std::vector<core::Uuid> imported_nodes;
                bool consolidation_pending = false;
                std::optional<SplatLoadRequest> pending_render_request;
                core::Uuid pending_render_node;
                std::shared_ptr<core::SplatData> pending_environment; // joins the scene once its scan is accepted
                std::vector<core::Uuid> previous_selection;
                uint32_t attachment_selection_generation = 0;
                bool validate_batch = false;
                std::atomic<bool> batch_stopped{false};
                std::string batch_stop_reason;
                std::optional<std::jthread> thread;
            };
            SplatLoadState splat_load_state_;
            uint64_t gallery_scene_epoch_ = 0;
            void checkAsyncSplatLoadCompletion();
            bool discardPendingImport(const core::Uuid& uuid);
            void checkAsyncImportCompletion();
            void applyLoadedDataToScene();
            void applyAutoCropToLoadedScene();
            void startVideoExport(const std::filesystem::path& path,
                                  const io::video::VideoExportOptions& options);
            void resetVideoExportEnvironmentState();
            void resetVideoExportMeshRendererState();
            void cancelImportCompletionDismiss();
            void scheduleImportCompletionDismiss();
            void publishExportFailureState(lfs::core::ExportFormat format,
                                           const std::filesystem::path& path,
                                           std::string error);
            void publishExportState();
            void publishImportOverlayState();
            void publishVideoExportOverlayState();
            void publishMesh2SplatState();
            void publishSplatSimplifyState();
            void publishCameraSelectionState();
            [[nodiscard]] float
            jobProgress(JobHandle handle) const;
            [[nodiscard]] std::string
            jobStage(JobHandle handle) const;
            [[nodiscard]] std::string
            jobError(JobHandle handle) const;
            [[nodiscard]] std::string
            jobOutcome(JobHandle handle) const;
            [[nodiscard]] bool
            beginJob(JobHandle& handle, JobType type,
                     std::string stage);
            bool settlePendingJob(JobHandle handle);
            void settlePendingJobs();
            void settleAprilTagScan() noexcept;

            VisualizerImpl* viewer_;
            struct AprilTagScanState {
                JobHandle job;
                AprilTagSceneSnapshot snapshot;
                AprilTagSceneScaleReport report;
                AprilTagSceneApplyResult result;
                std::optional<std::promise<AprilTagSceneApplyResult>> completion;
                std::vector<std::string> targets;
                bool apply_to_scene = false;
                std::optional<std::jthread> thread;
            };
            AprilTagScanState apriltag_state_;

            JobRegistry& jobs_;
            JobHandle model_cache_job_;
            preprocessing::CachedModel model_cache_model_ = preprocessing::CachedModel::Sam2;
            ModelCacheAction model_cache_action_ = ModelCacheAction::Download;
            std::optional<std::jthread> model_cache_thread_;
            std::unique_ptr<AssistedMasking> assisted_masking_;
            JobHandle collision_job_;
            std::future<void> collision_worker_;
            std::stop_source collision_stop_;
            std::move_only_function<bool()> collision_replacement_;
            std::shared_ptr<const core::CollisionVolume> collision_result_;
            uint64_t collision_epoch_ = 0;
            bool polling_collision_ = false;
            std::optional<core::Scene::CollisionSourceIdentity> collision_source_;
            core::CollisionSettings collision_settings_;
            std::atomic<float> collision_resolved_size_{0};
            // The latest low-poly mesh, so that exporting a preview does not build it again. Holding the
            // volume keeps its address from being reused. Only the viewer thread uses it.
            struct CollisionMeshCache {
                std::shared_ptr<const core::CollisionVolume> volume;
                core::CollisionMeshSettings settings;
                std::shared_ptr<const io::CollisionMesh> mesh;
            };
            struct CollisionMeshPreview {
                core::Uuid collider;
                std::string name;
                glm::mat4 transform{1}; // Used only if the collider is gone by the time the mesh is ready.
                CollisionMeshCache built;
                std::shared_ptr<core::MeshData> mesh;
            };
            CollisionMeshCache collision_mesh_;
            std::optional<CollisionMeshPreview> collision_preview_;
            // Preview nodes and their colliders. Undo can bring back an earlier one, so all are kept.
            std::unordered_map<core::Uuid, core::Uuid> collision_previews_;
            [[nodiscard]] std::shared_ptr<const io::CollisionMesh> cachedCollisionMesh(
                const std::shared_ptr<const core::CollisionVolume>& volume, const core::CollisionMeshSettings& settings) const;
            [[nodiscard]] std::vector<core::NodeId> replaceableCollisionPreviews(const core::Uuid& collider) const;
            void installCollisionPreview();
            void pollCollision();
            void launchCollision(std::function<bool(std::stop_token, const core::ProgressCallback&)> work);

            struct ExportState {
                std::string commit_uuid;
                JobHandle job;
                lfs::core::ExportFormat format{lfs::core::ExportFormat::PLY};
                std::filesystem::path path;
                mutable std::mutex mutex;
                std::optional<std::jthread> thread;
            };
            ExportState export_state_;
            std::function<void()> drag_export_cancel_;

            struct VideoExportState {
                JobHandle job;
                std::atomic<int> current_frame{0};
                std::atomic<int> total_frames{0};
                std::filesystem::path path;
                mutable std::mutex mutex;
                std::optional<std::jthread> thread;
            };
            VideoExportState video_export_state_;
            std::unique_ptr<VideoExportEnvironmentState> video_export_environment_state_;
            std::unique_ptr<VideoExportMeshRendererState> video_export_mesh_renderer_state_;

            struct ImportState {
                JobHandle job;
                std::atomic<bool> show_completion{false};
                std::atomic<bool> load_complete{false};
                mutable std::mutex mutex;
                std::filesystem::path path;
                std::string dataset_type;
                size_t num_images{0};
                size_t num_points{0};
                bool success{false};
                bool is_mesh{false};
                bool replace_on_commit{false};
                std::atomic<bool> apply_auto_crop{false};
                bool preserve_view = false;
                std::atomic<std::uint64_t> completion_generation{0};
                std::chrono::steady_clock::time_point completion_time;
                std::optional<lfs::io::LoadResult> load_result;
                lfs::core::param::TrainingParameters params;
                std::optional<std::jthread> thread;
                std::optional<std::jthread> completion_dismiss_thread;
            };
            ImportState import_state_;

            struct Mesh2SplatState {
                JobHandle job;
                std::atomic<bool> pending{false};
                mutable std::mutex mutex;
                std::string source_name;
                std::shared_ptr<lfs::core::MeshData> pending_mesh;
                lfs::core::Mesh2SplatOptions pending_options;
                std::unique_ptr<lfs::core::SplatData> result;
            };
            Mesh2SplatState mesh2splat_state_;

            void executeMesh2SplatOnGraphicsThread();
            void applyMesh2SplatResult();

            struct SplatSimplifyState {
                std::atomic<bool> uses_views{false};
                JobHandle job;
                std::atomic<bool> completed{false};
                mutable std::mutex mutex;
                std::string source_name;
                core::Uuid source_uuid;
                uint64_t scene_epoch = 0;
                std::string output_name;
                std::unique_ptr<lfs::core::SplatData> result;
                std::future<void> worker;
            };
            SplatSimplifyState splat_simplify_state_;
            uint64_t splat_simplify_scene_epoch_ = 0;

            struct CameraSelectionState {
                enum class Completion {
                    Idle,
                    Apply,
                    Settle,
                };
                struct CameraRecord {
                    core::Uuid uuid;
                    bool has_image = true;
                    bool training_enabled = false;
                };
                struct CameraGeometry {
                    glm::vec3 center{0.0f};
                    glm::vec3 forward{0.0f, 0.0f, 1.0f};
                    float fov = 0.0f;
                    float focal_x = 0.0f;
                    float focal_y = 0.0f;
                    float center_x = 0.0f;
                    float center_y = 0.0f;
                    float width = 0.0f;
                    float height = 0.0f;
                    core::CameraModelType model = core::CameraModelType::PINHOLE;
                    glm::mat4 world_to_camera{1.0f};
                    bool pose_valid = false;
                };
                struct SelectionSnapshot {
                    uint64_t document_epoch = 0;
                    CameraSelectionOperation operation = CameraSelectionOperation::Random;
                    core::Uuid camera_group_uuid;
                    core::Uuid cropbox_uuid;
                    bool has_cropbox = false;
                    std::vector<glm::vec3> cropbox_points;
                    glm::mat4 cropbox_world_to_local{1.0F};
                    glm::vec3 cropbox_min{0.0F};
                    glm::vec3 cropbox_max{0.0F};
                    std::vector<CameraRecord> records;
                    std::vector<std::filesystem::path> image_paths;
                    std::vector<CameraGeometry> geometries;
                    // EveryN only: the camera each record belongs to.
                    std::vector<std::string> camera_keys;
                };
                struct SharpnessStamp {
                    std::uintmax_t size;
                    std::filesystem::file_time_type modified;
                    bool operator==(const SharpnessStamp&) const = default;
                };
                struct SharpnessEntry {
                    std::filesystem::path image_path;
                    SharpnessStamp stamp;
                    double score;
                };
                // Accessed by one selection worker at a time, and reset at job start after join.
                std::unordered_map<core::Uuid, SharpnessEntry> sharpness_scores;
                uint64_t sharpness_epoch = 0;
                JobHandle job;
                std::atomic<Completion> completion{Completion::Idle};
                mutable std::mutex mutex;
                std::shared_ptr<const SelectionSnapshot> snapshot;
                std::vector<size_t> selected_indices;
                std::optional<std::jthread> thread;
            };
            CameraSelectionState camera_selection_state_;
            [[nodiscard]] static constexpr bool cameraSelectionSelectsNodes(
                const CameraSelectionOperation operation) noexcept {
                return operation == CameraSelectionOperation::Blurry;
            }
            [[nodiscard]] static CameraSelectionState::CameraGeometry snapshotCameraSelectionGeometry(
                const core::Scene& scene, const core::SceneNode& node);
            [[nodiscard]] static bool sameCameraSelectionGeometry(
                const CameraSelectionState::CameraGeometry& first,
                const CameraSelectionState::CameraGeometry& second);
        };

    } // namespace gui
} // namespace lfs::vis
