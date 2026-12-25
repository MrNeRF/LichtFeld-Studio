/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/nn/weight_file.hpp"
#include "io/project_chapters.hpp"
#include "visualizer/gpu_progress.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::core {
    class Scene;
    class Tensor;
} // namespace lfs::core

namespace lfs::core::param {
    struct TrainingParameters;
}

namespace lfs::vis {
    class SceneManager;
    class RenderingManager;
    struct ExportImageRequest;

    enum class GraphicsBackend {
        Vulkan,
    };

    enum class ProjectSwitchDisposition {
        RequireClean,
        DiscardChanges,
    };

    enum class ProjectOpenOutcome {
        Opened,
        RecoveryPromptPending,
        // The destination is validated; collision completion will resume the switch.
        Deferred,
    };

    enum class RuntimeServicePhase : std::uint8_t {
        Disabled,
        Starting,
        Running,
        Stopping,
        Failed,
    };

    enum class RuntimeServiceErrorKind : std::uint8_t {
        None,
        InvalidPort,
        BindFailed,
        RuntimeFailure,
    };

    struct RuntimeServiceStatus {
        bool enabled = false;
        bool running = false;
        RuntimeServicePhase phase = RuntimeServicePhase::Disabled;
        bool network_exposed = false;
        int port = 0;
        std::uint64_t request_count = 0;
        std::uint64_t success_count = 0;
        std::uint64_t error_count = 0;
        std::vector<std::string> endpoints;
        bool request_logging = false;
        std::string log_file;
        std::string error;
        RuntimeServiceErrorKind error_kind = RuntimeServiceErrorKind::None;
        std::string error_address;
        int error_port = 0;
    };

    struct RuntimeServiceControls {
        std::function<bool()> toggle_mcp_enabled;
        std::function<bool()> toggle_mcp_binding;
        std::optional<int> mcp_port_override;
    };

    LFS_VIS_API void setRuntimeServiceControls(RuntimeServiceControls controls);
    LFS_VIS_API bool toggleMcpRuntimeEnabled();
    LFS_VIS_API bool toggleMcpRuntimeBinding();
    // Port from the command line; it wins over the saved preference for this session.
    [[nodiscard]] LFS_VIS_API std::optional<int> mcpPortOverride();
    [[nodiscard]] LFS_VIS_API std::uint64_t runtimeServiceRevision();

    struct LFS_VIS_API ProjectPayloadInfo {
        std::string chapter;
        std::string node_uuid;
        std::string hydration_state;
    };

    struct LFS_VIS_API ProjectRecentInfo {
        std::string project_uuid;
        std::filesystem::path last_known_path;
    };

    struct LFS_VIS_API ProjectMenuInfo {
        bool reopen_last_project = true;
        bool auto_save_on_close = false;
        bool embed_dataset_by_default = false;
        std::uint64_t autosave_interval_seconds = 5 * 60;
        std::vector<ProjectRecentInfo> recent_projects;
    };

    struct LFS_VIS_API ProjectWritePoll {
        bool running = false;
        std::uint64_t generation = 0;
        std::optional<std::filesystem::path> path;
        std::string error;
        std::optional<lfs::ErrorCode> error_code;
    };

    // The Training panel's pending parameters and the loaded dataset's
    // folder: This is what lfs::io::project::write_training_project needs to write
    // an untrained copy of the session as .licht
    struct LFS_VIS_API ProjectTrainingSource {
        lfs::io::project::ParameterManagerSnapshot parameters;
        std::filesystem::path dataset_root;
        // Set when the trainer starts from an init file, as a save records it.
        std::optional<lfs::io::project::TrainingProjectInitialization> initialization;
    };

    // Lightweight snapshot for persistent application chrome. Unlike
    // ProjectInfo, this deliberately avoids payload and storage inspection so
    // it is safe to refresh while the window is interactive.
    struct LFS_VIS_API ProjectDisplayInfo {
        std::optional<std::filesystem::path> path;
        std::optional<std::string> title;
        bool dirty = false;

        friend bool operator==(const ProjectDisplayInfo&, const ProjectDisplayInfo&) = default;
    };

    struct LFS_VIS_API ProjectInfo {
        std::optional<std::filesystem::path> path;
        std::string project_uuid;
        std::string license_identifier;
        std::uint64_t generation = 0;
        bool dirty = false;
        bool session_dirty = false;
        std::vector<std::string> dirty_chapters;
        std::string hydration_state = "empty";
        std::vector<ProjectPayloadInfo> payloads;
        bool contains_embedded_secrets = false;
        bool reopen_last_project = true;
        bool auto_save_on_close = false;
        bool embed_dataset_by_default = false;
        bool dataset_external_available = false;
        bool dataset_embedding_supported = true;
        bool embedded_dataset_complete = false;
        std::uint64_t embedded_dataset_entries = 0;
        std::uint64_t autosave_interval_seconds =
            5 * 60;
        std::uint64_t autosave_dirty_epoch_threshold =
            20;
        bool project_write_running = false;
        std::string project_write_stage;
        float project_write_progress = 0.0F;
        std::string project_write_error;
        std::optional<lfs::ErrorCode> project_write_error_code;
        std::uint64_t autosave_sequence = 0;
        bool recovery_session = false;
        bool compaction_suggested = false;
        std::uint64_t physical_bytes = 0;
        std::uint64_t estimated_live_bytes = 0;
        std::uint64_t dead_bytes = 0;
        double dead_ratio = 0.0;
        std::string hydration_error;
        std::vector<ProjectRecentInfo> recent_projects;
    };

    struct LFS_VIS_API ViewerOptions {
        std::string title = "LichtFeld Studio";
        int width = 1280;
        int height = 720;
        bool antialiasing = false;
        bool show_startup_overlay = true;
        bool safe_mode = false;
        std::function<RuntimeServiceStatus()> mcp_status_provider;
        bool gut = false;
        GraphicsBackend graphics_backend = GraphicsBackend::Vulkan;
        int monitor_x = 0; // Monitor hint for window placement
        int monitor_y = 0;
        int monitor_width = 0;
        int monitor_height = 0;
        std::optional<std::filesystem::path> startup_project;
        // Embedders and tests may isolate lifecycle settings from the
        // platform user-config directory.
        std::optional<std::filesystem::path>
            project_lifecycle_settings_path;
        struct DeferredStartup {
            enum class GpuStatus { Pending,
                                   Ready,
                                   Failed };
            std::function<void()> prepare_gpu;
            std::function<GpuStatus()> gpu_status;
            // Polled on the UI thread while the GPU is prepared; nullopt when
            // there is no measurable work (warm cache, native builds).
            std::function<std::optional<GpuProgress>()> gpu_progress;
            std::function<void()> cancel_gpu;
            std::function<void(bool)> on_finished;
            bool defer_first_training_preview = false;
            bool block_input_during_gpu_preparation = true;
        };
        std::optional<DeferredStartup> deferred_startup;
    };

    class LFS_VIS_API Visualizer {
    public:
        struct WorkItem {
            std::function<void()> run;
            std::function<void()> cancel;
        };

        static std::unique_ptr<Visualizer> create(const ViewerOptions& options = {});

        virtual void run() = 0;
        [[nodiscard]] virtual std::string lastStartupError() const { return {}; }
        virtual void setParameters(const lfs::core::param::TrainingParameters& params) = 0;
        virtual std::expected<void, std::string> loadPLY(const std::filesystem::path& path) = 0;
        virtual std::expected<void, std::string> addSplatFile(const std::filesystem::path& path) = 0;
        virtual std::expected<void, std::string> loadDataset(const std::filesystem::path& path) = 0;
        virtual std::expected<void, std::string> loadCheckpointForTraining(const std::filesystem::path& path) = 0;
        virtual void consolidateModels() = 0;
        [[nodiscard]] virtual std::expected<void, std::string> clearScene() = 0;
        virtual core::Scene& getScene() = 0;
        virtual SceneManager* getSceneManager() = 0;
        virtual RenderingManager* getRenderingManager() = 0;

        virtual bool postWork(WorkItem work) = 0;
        // Viewer-thread capture. An empty result means the composited path is ineligible.
        virtual std::shared_ptr<core::Tensor> captureOffscreenViewport(const ExportImageRequest&, int) { return {}; }
        // Drain viewer-owned work while an explicit project operation waits
        // for a worker. Normal frames drain this queue from update().
        virtual bool pumpPostedWorkForProjectWrite() { return false; }
        [[nodiscard]] virtual bool isOnViewerThread() const { return false; }
        [[nodiscard]] virtual bool acceptsPostedWork() const { return true; }
        virtual void setShutdownRequestedCallback(std::function<void()> callback) = 0;
        virtual void set_evaluation_weights_preparer(
            std::function<std::optional<core::nn::WeightFile>(bool allow_download)> preparer) {
            static_cast<void>(preparer);
        }
        virtual std::expected<void, std::string> startTraining() = 0;
        [[nodiscard]] virtual std::optional<int>
        trainingStartOverwriteConflict() {
            return std::nullopt;
        }
        virtual lfs::Result<void>
        projectSave(bool regenerate_preview = true) = 0;
        virtual lfs::Result<void>
        projectSaveAs(const std::filesystem::path& path,
                      bool regenerate_preview = true) = 0;
        virtual lfs::Result<void>
        projectCreateAt(
            const std::filesystem::path& path,
            ProjectSwitchDisposition disposition =
                ProjectSwitchDisposition::RequireClean,
            bool allow_existing_destination_replacement = false) = 0;
        virtual lfs::Result<ProjectOpenOutcome>
        projectOpen(
            const std::filesystem::path& path,
            ProjectSwitchDisposition disposition =
                ProjectSwitchDisposition::RequireClean) = 0;
        virtual lfs::Result<void>
        projectCompact() = 0;
        virtual lfs::Result<void>
        projectEmbedDataset() {
            return {};
        }
        virtual lfs::Result<bool>
        projectIsDirty() = 0;
        virtual lfs::Result<bool>
        projectHasPath() = 0;
        virtual lfs::Result<bool>
        projectIsBlank() {
            return false;
        }
        virtual lfs::Result<ProjectInfo>
        projectGetInfo() = 0;
        virtual void projectMarkSessionChapterCommitted(std::string_view chapter) {
            static_cast<void>(chapter);
        }
        [[nodiscard]] virtual bool projectSessionRestoreInProgress() const {
            return false;
        }
        virtual ProjectDisplayInfo projectGetDisplayInfo() { return {}; }
        virtual lfs::Result<std::optional<lfs::io::project::ProjectLicense>>
        projectGetLicense() = 0;
        virtual lfs::Result<void>
        projectSetLicense(const lfs::io::project::ProjectLicense& license) = 0;
        virtual lfs::Result<void>
        projectClearLicense() = 0;
        virtual lfs::Result<void>
        projectSetPreview(
            std::span<const std::byte> png_bytes,
            const std::filesystem::path& expected_path = {},
            std::string expected_project_uuid = {}) {
            static_cast<void>(png_bytes);
            static_cast<void>(expected_path);
            static_cast<void>(expected_project_uuid);
            return {};
        }
        virtual lfs::Result<ProjectWritePoll>
        projectPollWrite() {
            return ProjectWritePoll{};
        }
        virtual lfs::Result<void> applyCameraMask(const lfs::core::Uuid&, const std::filesystem::path&, std::shared_ptr<const std::vector<std::byte>>, int, int) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Unsupported,
                .domain = lfs::ErrorDomain::App,
                .user_message = "This viewer cannot apply image masks.",
                .detection = LFS_SOURCE_SITE_CURRENT()}));
        }
        virtual lfs::Result<ProjectTrainingSource>
        projectTrainingSource() {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Unsupported,
                .domain = lfs::ErrorDomain::App,
                .user_message = "This viewer cannot write training projects.",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        // True when the last ProjectSave or ProjectSaveAs command
        // started a write. A cancelled save dialog returns false.
        [[nodiscard]] virtual bool consumeProjectSaveStarted() {
            return false;
        }
        // True only when the last ProjectCreate command bound a new project.
        // Confirmation prompts and deferred stop/create are not success.
        [[nodiscard]] virtual bool consumeProjectCreateSucceeded() {
            return false;
        }
        // True while a stop-then-create is queued and has not bound yet.
        [[nodiscard]] virtual bool projectCreatePending() const {
            return false;
        }
        [[nodiscard]] virtual bool projectOpenPending() const {
            return false;
        }
        virtual void projectWaitWrite() {}
        virtual lfs::Result<ProjectMenuInfo>
        projectGetMenuInfo() {
            auto info = projectGetInfo();
            if (!info) {
                return std::move(info).error();
            }
            return ProjectMenuInfo{
                .reopen_last_project =
                    info->reopen_last_project,
                .auto_save_on_close =
                    info->auto_save_on_close,
                .embed_dataset_by_default =
                    info->embed_dataset_by_default,
                .autosave_interval_seconds =
                    info->autosave_interval_seconds,
                .recent_projects =
                    std::move(
                        info->recent_projects),
            };
        }
        virtual lfs::Result<void>
        projectClearRecentFiles() {
            return {};
        }
        virtual lfs::Result<void>
        projectRemoveRecentFile(
            const std::filesystem::path&) {
            return {};
        }

        [[nodiscard]] virtual bool loadFileWipeWouldNeedConfirmation(
            bool is_dataset,
            bool replace,
            bool discard_changes) {
            (void)is_dataset;
            (void)replace;
            (void)discard_changes;
            return false;
        }

        struct ProjectTrainingSessionState {
            bool available = false;
            int iteration = 0;
            int max_iterations = 0;
            std::string strategy;
            bool completed = false;
            bool hydrated = false;
            bool restoring = false;
            std::string error;
        };

        [[nodiscard]] virtual ProjectTrainingSessionState
        projectTrainingSessionState() const {
            return {};
        }
        virtual lfs::Result<void>
        restoreProjectTrainingSession(bool then_start = false) {
            (void)then_start;
            return {};
        }

        virtual ~Visualizer() = default;
    };

} // namespace lfs::vis
