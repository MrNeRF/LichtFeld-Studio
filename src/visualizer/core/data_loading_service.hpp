/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/events.hpp"
#include "core/export.hpp"
#include "core/parameters.hpp"
#include "core/scene.hpp"
#include "sequencer/sequencer_controller.hpp"
#include <deque>
#include <expected>
#include <filesystem>
#include <future>
#include <optional>
#include <string>
#include <vector>

namespace lfs::vis {
    class SceneManager;
    class VisualizerImpl;
} // namespace lfs::vis

namespace lfs::vis {

    class LFS_VIS_API DataLoadingService {
    public:
        explicit DataLoadingService(SceneManager* scene_manager);
        ~DataLoadingService();

        void setViewer(VisualizerImpl* viewer) { viewer_ = viewer; }

        // Set parameters for dataset loading
        void setParameters(const lfs::core::param::TrainingParameters& params) { params_ = params; }
        const lfs::core::param::TrainingParameters& getParameters() const { return params_; }

        void processPendingImports();
        bool hasPendingImports() const { return !pending_imports_.empty() || sequence_probe_command_.has_value(); }
        void cancelPendingImports() {
            pending_imports_.clear();
            sequence_probe_command_.reset();
            ++sequence_choice_generation_;
        }
        void rejectPendingImports(const std::string& reason);

        // Loading operations
        std::expected<void, std::string> loadPLY(const std::filesystem::path& path);
        std::expected<void, std::string> loadSOG(const std::filesystem::path& path);
        std::expected<void, std::string> loadSplatFile(const std::filesystem::path& path);
        std::expected<void, std::string> loadSplatFiles(
            const std::vector<std::filesystem::path>& paths);
        std::expected<void, std::string> loadDataset(const std::filesystem::path& path,
                                                     const lfs::core::CameraSplitByIdentity* split = nullptr);
        std::expected<void, std::string> loadCheckpointForTraining(
            const std::filesystem::path& checkpoint_path,
            const std::filesystem::path& dataset_path = {},
            const std::filesystem::path& output_path = {});
        void startStartupCheckpoint(const std::filesystem::path& checkpoint_path);
        std::optional<lfs::Status> pollStartupCheckpoint(bool session_empty);
        void cancelStartupCheckpoint();
        void discardStartupCheckpoint();
        void addSplatFileToScene(const std::filesystem::path& path);
        [[nodiscard]] bool clearScene();

    private:
        struct StartupCheckpoint;
        std::unique_ptr<StartupCheckpoint> startup_checkpoint_;
        void setupEventHandlers();
        void handleLoadFileCommand(const lfs::core::events::cmd::LoadFile& cmd);
        void startLoadFileCommand(const lfs::core::events::cmd::LoadFile& cmd);
        void finishLoadFileCommand(const lfs::core::events::cmd::LoadFile& cmd);
        void offerPlyDropChoice(lfs::core::events::cmd::LoadFile command, PlyDropProbe probe, bool folder);
        void handleLoadCheckpointForTrainingCommand(
            const std::filesystem::path& checkpoint_path,
            const std::filesystem::path& dataset_path,
            const std::filesystem::path& output_path);
        void addPLYToScene(const std::filesystem::path& path);
        void addSOGToScene(const std::filesystem::path& path);

        // Helper to determine file type
        bool isSOGFile(const std::filesystem::path& path) const;
        bool isPLYFile(const std::filesystem::path& path) const;
        bool isCheckpointFile(const std::filesystem::path& path) const;

        std::deque<lfs::core::events::cmd::LoadFile> pending_imports_;
        std::future<PlyDropProbe> sequence_probe_;
        uint64_t sequence_choice_generation_ = 0;
        std::optional<lfs::core::events::cmd::LoadFile> sequence_probe_command_;
        bool sequence_probe_folder_ = false;
        SceneManager* scene_manager_;
        VisualizerImpl* viewer_ = nullptr;
        lfs::core::param::TrainingParameters params_;
    };

} // namespace lfs::vis
