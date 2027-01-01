/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/data_loading_service.hpp"
#include "core/checkpoint_format.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/parameter_manager.hpp"
#include "core/path_utils.hpp"
#include "core/services.hpp"
#include "gui/error_surface_types.hpp"
#include "gui/gui_manager.hpp"
#include "gui/rml_modal_overlay.hpp"
#include "io/splat_path.hpp"
#include "io/video/video_extensions.hpp"
#include "scene/scene_manager.hpp"
#include "visualizer_impl.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <format>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>

namespace lfs::vis {
    namespace {
        std::filesystem::path displayParentPath(const std::filesystem::path& path) {
            const auto parent = path.parent_path();
            if (!parent.empty()) {
                return parent;
            }

            std::error_code ec;
            const auto absolute = std::filesystem::absolute(path, ec);
            if (!ec) {
                return absolute.parent_path();
            }

            return {};
        }
        std::optional<float> readDropFps(const core::ModalResult& result) {
            const auto fps = result.form_values.find("fps");
            if (fps == result.form_values.end())
                return std::nullopt;
            const auto parsed = parsePlySequenceFps(fps->second);
            return parsed && *parsed >= MIN_SEQUENCE_FPS && *parsed <= MAX_SEQUENCE_FPS
                       ? parsed
                       : std::nullopt;
        }

        std::optional<size_t> readDropGroup(const core::ModalResult& result) {
            const auto group = result.form_values.find("group");
            if (group == result.form_values.end())
                return std::nullopt;
            size_t index = 0;
            const auto& value = group->second;
            const auto end = value.data() + value.size();
            const auto converted = std::from_chars(value.data(), end, index);
            return converted.ec == std::errc{} && converted.ptr == end ? std::optional{index} : std::nullopt;
        }
    } // namespace

    struct DataLoadingService::StartupCheckpoint {
        std::filesystem::path path;
        JobHandle handle;
        std::optional<SceneManager::PreparedTrainingCheckpoint> prepared;
        std::jthread worker;
    };

    DataLoadingService::DataLoadingService(SceneManager* scene_manager)
        : scene_manager_(scene_manager) {
        setupEventHandlers();
    }

    DataLoadingService::~DataLoadingService() {
        discardStartupCheckpoint();
    }

    void DataLoadingService::setupEventHandlers() {
        using namespace lfs::core::events;

        // Listen for file load commands
        cmd::LoadFile::when([this](const auto& cmd) {
            handleLoadFileCommand(cmd);
        });

        // Listen for checkpoint load for training commands
        cmd::LoadCheckpointForTraining::when([this](const auto& cmd) {
            handleLoadCheckpointForTrainingCommand(cmd.checkpoint_path, cmd.dataset_path, cmd.output_path);
        });
    }

    void DataLoadingService::handleLoadFileCommand(
        const lfs::core::events::cmd::LoadFile& cmd) {
        // user_batch marks UI-drop origin, including single files and their
        // confirmation continuations. API requests retain busy rejection.
        // New drops wait for the backlog and modal, even between imports. A
        // confirmed drop resumes ahead of later arrivals once the loader is idle.
        if (cmd.user_batch && !cmd.is_dataset && !isCheckpointFile(cmd.path) && viewer_ && viewer_->getGuiManager() &&
            (sequence_probe_.valid() || viewer_->getGuiManager()->asyncTasks().isImporting() ||
             (!cmd.discard_changes &&
              (!pending_imports_.empty() ||
               (viewer_->getGuiManager()->modalOverlay() &&
                (viewer_->getGuiManager()->modalOverlay()->isOpen() ||
                 viewer_->getGuiManager()->modalOverlay()->hasPendingRequest())))))) {
            pending_imports_.push_back(cmd);
            return;
        }
        startLoadFileCommand(cmd);
    }

    void DataLoadingService::startLoadFileCommand(
        const lfs::core::events::cmd::LoadFile& command) {
        // A confirmed ordinary import already resolved the drop choice.
        if (viewer_ && viewer_->getGuiManager() && command.user_batch && !command.is_dataset &&
            !command.discard_changes && command.ply_sequence_fps == 0.0f && !isCheckpointFile(command.path)) {
            auto paths = command.paths.empty() ? std::vector<std::filesystem::path>{command.path} : command.paths;
            const bool folder = paths.size() == 1 && lfs::core::native_fs::is_directory(paths.front());
            const bool existing_splat_folder = folder &&
                                               (lfs::core::native_fs::exists(paths.front() / "lod-meta.json") ||
                                                (lfs::core::native_fs::exists(paths.front() / "meta.json") &&
                                                 lfs::core::native_fs::exists(paths.front() / "means_l.webp")) ||
                                                lfs::io::is_lcc2_path(paths.front()));
            if (!existing_splat_folder && (folder || gui::SequencerUIManager::couldBeNumberedPlyDrop(paths))) {
                sequence_probe_ = std::async(std::launch::async, [paths = std::move(paths)] {
                    return gui::SequencerUIManager::detectDroppedPlySequences(paths);
                });
                sequence_probe_command_ = command;
                sequence_probe_folder_ = folder;
                return;
            }
        }
        finishLoadFileCommand(command);
    }

    void DataLoadingService::offerPlyDropChoice(core::events::cmd::LoadFile command, PlyDropProbe probe,
                                                const bool folder) {
        auto* const gui = viewer_->getGuiManager();
        if (probe.groups.empty()) {
            if (!folder) {
                finishLoadFileCommand(command);

            } else {
                core::events::state::FileDropFailed{
                    .files = {core::path_to_utf8(command.path)},
                    .error = LOCF("file_drop.supported_formats_detail", io::video::supported_video_extensions_display())}
                    .emit();
            }
            return;
        }

        const auto first_valid = std::ranges::find_if(probe.groups, [](const auto& group) { return !group.duplicate; });
        const auto selected = static_cast<size_t>(std::distance(probe.groups.begin(), first_valid));
        const auto initial_fps = first_valid != probe.groups.end() ? first_valid->fps.value_or(DEFAULT_SEQUENCE_FPS)
                                                                   : DEFAULT_SEQUENCE_FPS;
        const std::string sequence_label = LOC("sequencer.import_as_sequence");
        const std::string single_label = LOC("sequencer.import_single_splat");
        const std::string separate_label = LOC("sequencer.import_separate_splats");
        const std::string cancel_label = LOC("common.cancel");
        const std::string modal_key = "ply-sequence-import";
        const bool single_file = !folder && command.paths.size() <= 1;
        const bool has_separate = probe.separate.size() > 1;
        const auto buttons = [=](bool valid) {
            return std::vector<core::ModalButtonSpec>{
                {sequence_label, "primary", !valid},
                {single_label, "secondary", !single_file},
                {separate_label, "secondary", !has_separate},
                {cancel_label, "secondary"}};
        };

        std::string body = R"(<div class="project-form"><label class="modal-field">)";
        body += std::format(R"(<span class="modal-field-label">{}</span><select name="group">)",
                            gui::escapeRmlText(LOC("sequencer.import_group")));
        for (size_t index = 0; index < probe.groups.size(); ++index) {
            const auto& candidate = probe.groups[index];
            auto label = LOCF("sequencer.import_group_frames",
                              core::path_to_utf8(candidate.frames.front().filename()), candidate.frames.size());
            if (candidate.duplicate)
                label.append(" - ").append(LOC("sequencer.import_duplicate_frames"));
            if (candidate.gap)
                label.append(" - ").append(LOC("sequencer.import_missing_frames"));
            body += std::format(R"(<option value="{}"{}>{}</option>)", index,
                                index == selected ? R"( selected="selected")" : "",
                                gui::escapeRmlText(label));
        }
        body += std::format(
            R"(</select></label><label class="modal-field"><span class="modal-field-label">{}</span><input type="text" name="fps" step="1" min="1" value="{}" /></label></div>)",
            gui::escapeRmlText(LOC("sequencer.ply_fps")), initial_fps);

        const auto generation = sequence_choice_generation_;
        core::ModalRequest modal;
        modal.key = modal_key;
        modal.title = LOC("sequencer.load_ply_sequence");
        modal.body_rml = std::move(body);
        modal.buttons = buttons(first_valid != probe.groups.end());
        modal.submit_button_label = single_file ? single_label : sequence_label;
        modal.width_dp = 600;
        std::vector<std::optional<float>> group_fps;
        for (const auto& group : probe.groups)
            group_fps.push_back(group.duplicate ? std::nullopt : std::optional{group.fps.value_or(DEFAULT_SEQUENCE_FPS)});
        modal.on_change = [gui, modal_key, buttons, group_fps = std::move(group_fps)](const core::ModalResult& result) {
            const auto index = readDropGroup(result);
            const auto valid_group = index && *index < group_fps.size() && group_fps[*index].has_value();
            auto fps = readDropFps(result);
            if (valid_group && result.changed_field == "group") {
                fps = group_fps[*index];
                gui->modalOverlay()->setFormValues(modal_key, {{"fps", std::format("{}", *fps)}});
            }
            gui->modalOverlay()->updateForm(modal_key, std::nullopt, buttons(valid_group && fps.has_value()));
        };
        modal.on_result = [this, generation, command = std::move(command), probe = std::move(probe),
                           sequence_label, single_label, separate_label, folder, single_file](const core::ModalResult& result) mutable {
            if (generation != sequence_choice_generation_)
                return;
            if (single_file && result.button_label == single_label) {
                command.paths.clear();
            } else if (result.button_label == separate_label && probe.separate.size() > 1) {
                command.paths = std::move(probe.separate);
                command.path = command.paths.front();
            } else if (result.button_label == sequence_label) {
                const auto index = readDropGroup(result);
                const auto fps = readDropFps(result);
                if (!fps || !index || *index >= probe.groups.size() || probe.groups[*index].duplicate)
                    return;
                if (!folder) {
                    std::set<std::filesystem::path> grouped;
                    for (const auto& group : probe.groups)
                        grouped.insert(group.frames.begin(), group.frames.end());
                    for (auto& path : probe.separate) {
                        if (!grouped.contains(path))
                            command.ply_sequence_leftovers.push_back(std::move(path));
                    }
                }
                command.paths = std::move(probe.groups[*index].frames);
                command.path = command.paths.front();
                command.ply_sequence_fps = *fps;
                command.replace = true;
            } else {
                return;
            }
            finishLoadFileCommand(command);
        };
        gui->enqueueModal(std::move(modal));
    }

    void DataLoadingService::finishLoadFileCommand(const core::events::cmd::LoadFile& cmd) {
        auto* const gui = viewer_ ? viewer_->getGuiManager() : nullptr;
        if (cmd.ply_sequence_fps > 0.0f && (!viewer_ || !viewer_->getGuiManager())) {
            core::events::state::SplatFileLoadFailed{.path = cmd.path, .error = LOC("runtime.video_gui_manager_unavailable")}.emit();
            return;
        }
        if (cmd.is_dataset) {
            return; // Handled async by GuiManager
        }
        if (viewer_ && viewer_->preflightLoadFileWipe(cmd)) {
            return;
        }
        if (viewer_ && viewer_->deferLoadFileForTraining(cmd)) {
            return;
        }

        bool project_hydrating = false;
        if (viewer_) {
            const auto project_info = viewer_->projectGetInfo();
            project_hydrating = project_info &&
                                project_info->hydration_state ==
                                    "hydrating";
        }
        const bool additive_during_hydration =
            project_hydrating &&
            scene_manager_->getContentType() !=
                SceneManager::ContentType::Dataset;

        // Checkpoint files get special handling - redirect to training resume flow
        if (isCheckpointFile(cmd.path)) {
            handleLoadCheckpointForTrainingCommand(cmd.path, {}, {});
            return;
        }

        // An additive load during hydration joins the project being opened; an
        // explicit replacement still clears it.
        const bool replace_scene =
            viewer_ ? ((cmd.replace || !additive_during_hydration) &&
                       viewer_->loadFileWouldReplaceScene(false, cmd.replace))
                    : (cmd.replace ||
                       scene_manager_->getContentType() ==
                           SceneManager::ContentType::Dataset);
        if (replace_scene) {
            if (!scene_manager_->canClearScene()) {
                lfs::core::events::state::FileDropFailed{
                    .files = {lfs::core::path_to_utf8(cmd.path)},
                    .error = LOC("file_drop.blocked_during_training")}
                    .emit();
                return;
            }
            if (viewer_) {
                // The confirmed UI-drop head replaces the scene, but later drops
                // still belong to its queue. Explicit API/project clears retain
                // their normal cancellation behavior.
                auto queued_drops = cmd.user_batch ? std::move(pending_imports_)
                                                   : decltype(pending_imports_){};
                const bool reset = viewer_->resetUntitledSessionForReplaceLoad();
                if (cmd.user_batch)
                    pending_imports_ = std::move(queued_drops);
                if (!reset)
                    return;
            }
        }

        if (cmd.ply_sequence_fps > 0.0f) {
            const auto directory = displayParentPath(cmd.path);
            const auto loaded = gui->sequencerUI().loadPlySequenceFrames(directory, cmd.paths, cmd.ply_sequence_fps, true);
            if (!loaded) {
                core::events::state::SplatFileLoadFailed{
                    .path = cmd.path,
                    .error = std::string(loaded.error().user_message())}
                    .emit();
                return;
            }
            if (!cmd.ply_sequence_leftovers.empty())
                finishLoadFileCommand(core::events::cmd::LoadFile{
                    .path = cmd.ply_sequence_leftovers.front(),
                    .is_dataset = false,
                    .paths = cmd.ply_sequence_leftovers,
                    .user_batch = true});
            return;
        }

        try {
            const auto paths = cmd.paths.empty()
                                   ? std::vector<std::filesystem::path>{cmd.path}
                                   : cmd.paths;
            // The first successful file binds the application scene. Subsequent
            // files in this batch and later queued batches append to it.
            const bool replace_first =
                cmd.replace ||
                (!additive_during_hydration &&
                 scene_manager_->getContentType() !=
                     SceneManager::ContentType::SplatFiles);
            if (!viewer_ || !viewer_->getGuiManager() ||
                !viewer_->getGuiManager()->asyncTasks().startSplatLoad(paths, replace_first, {}, {}, std::nullopt, cmd.user_batch && paths.size() > 1)) {
                throw std::runtime_error("Import already in progress");
            }
        } catch (const std::exception& e) {
            LOG_ERROR("Failed to load {}: {}", lfs::core::path_to_utf8(cmd.path), e.what());
            lfs::core::events::state::SplatFileLoadFailed{.path = cmd.path, .error = e.what()}.emit();
        }
    }

    void DataLoadingService::processPendingImports() {
        if (pending_imports_.empty() && !sequence_probe_.valid())
            return;
        auto* const gui = viewer_ ? viewer_->getGuiManager() : nullptr;
        const bool can_advance = gui && !gui->asyncTasks().isImporting() &&
                                 (!gui->modalOverlay() || (!gui->modalOverlay()->isOpen() &&
                                                           !gui->modalOverlay()->hasPendingRequest()));
        if (sequence_probe_.valid()) {
            if ((sequence_probe_command_ && !can_advance) ||
                sequence_probe_.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                return;

            auto command = std::exchange(sequence_probe_command_, std::nullopt);
            try {
                auto sequences = sequence_probe_.get();
                if (command)
                    offerPlyDropChoice(*command, std::move(sequences), sequence_probe_folder_);
            } catch (const std::exception& error) {
                LOG_ERROR("PLY sequence import failed: {}", error.what());
                if (command)
                    lfs::core::events::state::SplatFileLoadFailed{.path = command->path, .error = error.what()}.emit();
            }
            if (command)
                return;
        }
        // A confirmation may defer the head request without starting an import.
        // Do not drain later drops through that modal or in the same poll.
        if (!pending_imports_.empty() && can_advance) {
            auto command = std::move(pending_imports_.front());
            pending_imports_.pop_front();
            startLoadFileCommand(command);
        }
    }

    void DataLoadingService::rejectPendingImports(const std::string& reason) {
        ++sequence_choice_generation_;
        auto rejected = std::move(pending_imports_);
        pending_imports_.clear();
        if (auto probe = std::exchange(sequence_probe_command_, std::nullopt))
            rejected.push_front(std::move(*probe));
        for (const auto& command : rejected) {
            const auto report = [&](const std::filesystem::path& path) {
                lfs::core::events::state::SplatFileLoadFailed{.path = path, .error = reason}.emit();
            };
            if (command.paths.empty())
                report(command.path);
            else
                for (const auto& path : command.paths)
                    report(path);
        }
    }

    void DataLoadingService::handleLoadCheckpointForTrainingCommand(
        const std::filesystem::path& checkpoint_path,
        const std::filesystem::path& dataset_path,
        const std::filesystem::path& output_path) {
        LOG_INFO("Loading checkpoint for training: {}", lfs::core::path_to_utf8(checkpoint_path));
        if (viewer_ && !viewer_->resetUntitledSessionForReplaceLoad()) {
            return;
        }
        if (auto result = loadCheckpointForTraining(checkpoint_path, dataset_path, output_path); !result) {
            LOG_ERROR("Failed to load checkpoint for training: {}", result.error());
            lfs::core::events::state::SplatFileLoadFailed{
                .path = checkpoint_path,
                .error = result.error()}
                .emit();
        }
    }

    bool DataLoadingService::isSOGFile(const std::filesystem::path& path) const {
        // Check for .sog extension
        auto ext = lfs::core::path_to_utf8(path.extension());
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".sog") {
            return true;
        }

        // Check for SOG directory (with meta.json and WebP files)
        if (lfs::core::native_fs::is_directory(path)) {
            if (lfs::core::native_fs::exists(path / "meta.json")) {
                // Check for SOG-specific files
                if (lfs::core::native_fs::exists(path / "means_l.webp") ||
                    lfs::core::native_fs::exists(path / "means_u.webp") ||
                    lfs::core::native_fs::exists(path / "quats.webp") ||
                    lfs::core::native_fs::exists(path / "scales.webp") ||
                    lfs::core::native_fs::exists(path / "sh0.webp")) {
                    return true;
                }
            }
        }

        // Check if it's a meta.json file that's part of a SOG dataset
        if (path.filename() == "meta.json") {
            auto parent = path.parent_path();
            if (lfs::core::native_fs::exists(parent / "means_l.webp") ||
                lfs::core::native_fs::exists(parent / "means_u.webp") ||
                lfs::core::native_fs::exists(parent / "quats.webp") ||
                lfs::core::native_fs::exists(parent / "scales.webp") ||
                lfs::core::native_fs::exists(parent / "sh0.webp")) {
                return true;
            }
        }

        return false;
    }

    bool DataLoadingService::isPLYFile(const std::filesystem::path& path) const {
        auto ext = lfs::core::path_to_utf8(path.extension());
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        return ext == ".ply";
    }

    bool DataLoadingService::isCheckpointFile(const std::filesystem::path& path) const {
        auto ext = lfs::core::path_to_utf8(path.extension());
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        return ext == ".resume";
    }

    std::expected<void, std::string> DataLoadingService::loadPLY(const std::filesystem::path& path) {
        LOG_TIMER("LoadPLY");

        try {
            LOG_INFO("Loading PLY file: {}", lfs::core::path_to_utf8(path));

            // Load through scene manager
            if (!viewer_ || !viewer_->getGuiManager() ||
                !viewer_->getGuiManager()->asyncTasks().startSplatLoad({path}, true)) {
                throw std::runtime_error("Import already in progress");
            }

            LOG_INFO("Queued PLY for loading: {} (from: {})",
                     lfs::core::path_to_utf8(path.filename()),
                     lfs::core::path_to_utf8(displayParentPath(path)));

            return {};
        } catch (const std::exception& e) {
            std::string error_msg = std::format("Failed to load PLY: {}", e.what());
            LOG_ERROR("{} (Path: {})", error_msg, lfs::core::path_to_utf8(path));
            return std::unexpected(error_msg);
        }
    }

    std::expected<void, std::string> DataLoadingService::loadSOG(const std::filesystem::path& path) {
        LOG_TIMER("LoadSOG");

        try {
            LOG_INFO("Loading SOG file: {}", lfs::core::path_to_utf8(path));

            // Load through scene manager
            if (!viewer_ || !viewer_->getGuiManager() ||
                !viewer_->getGuiManager()->asyncTasks().startSplatLoad({path}, true)) {
                throw std::runtime_error("Import already in progress");
            }

            LOG_INFO("Queued SOG for loading: {} (from: {})",
                     lfs::core::path_to_utf8(path.filename()),
                     lfs::core::path_to_utf8(displayParentPath(path)));

            return {};
        } catch (const std::exception& e) {
            std::string error_msg = std::format("Failed to load SOG: {}", e.what());
            LOG_ERROR("{} (Path: {})", error_msg, lfs::core::path_to_utf8(path));
            return std::unexpected(error_msg);
        }
    }

    std::expected<void, std::string> DataLoadingService::loadSplatFile(const std::filesystem::path& path) {
        LOG_TIMER("LoadSplatFile");

        try {
            // Determine file type
            if (lfs::io::is_ssog_path(path) || isSOGFile(path)) {
                return loadSOG(path);
            } else if (isPLYFile(path)) {
                return loadPLY(path);
            } else {
                // Let the scene manager figure it out with the generic loader
                LOG_INFO("Loading splat file: {}", lfs::core::path_to_utf8(path));
                if (!viewer_ || !viewer_->getGuiManager() ||
                    !viewer_->getGuiManager()->asyncTasks().startSplatLoad({path}, true)) {
                    throw std::runtime_error("Import already in progress");
                }

                LOG_INFO("Queued splat file for loading: {}", lfs::core::path_to_utf8(path.filename()));
                return {};
            }
        } catch (const std::exception& e) {
            std::string error_msg = std::format("Failed to load splat file: {}", e.what());
            LOG_ERROR("{} (Path: {})", error_msg, lfs::core::path_to_utf8(path));
            return std::unexpected(error_msg);
        }
    }

    std::expected<void, std::string>
    DataLoadingService::loadSplatFiles(const std::vector<std::filesystem::path>& paths) {
        if (paths.empty()) {
            return std::unexpected("No splat files were provided");
        }

        if (!viewer_ || !viewer_->getGuiManager() ||
            !viewer_->getGuiManager()->asyncTasks().startSplatLoad(paths, true)) {
            return std::unexpected("Import already in progress");
        }

        LOG_INFO("Queued {} splat files for asynchronous loading", paths.size());
        return {};
    }

    void DataLoadingService::addPLYToScene(const std::filesystem::path& path) {
        LOG_TIMER_TRACE("AddPLYToScene");

        try {
            LOG_DEBUG("Adding PLY to scene: {}", lfs::core::path_to_utf8(path));

            // Extract name from path
            std::string name = lfs::io::splat_import_name(path);
            LOG_TRACE("Extracted PLY name: {}", name);

            // Add through scene manager
            if (!viewer_ || !viewer_->getGuiManager() ||
                !viewer_->getGuiManager()->asyncTasks().startSplatLoad({path}, false, {name})) {
                throw std::runtime_error("Import already in progress");
            }

            LOG_INFO("Queued PLY '{}' for loading", name);

        } catch (const std::exception& e) {
            std::string error_msg = std::format("Failed to add PLY: {}", e.what());
            LOG_ERROR("{} (Path: {})", error_msg, lfs::core::path_to_utf8(path));
            throw std::runtime_error(error_msg);
        }
    }

    void DataLoadingService::addSOGToScene(const std::filesystem::path& path) {
        LOG_TIMER_TRACE("AddSOGToScene");

        try {
            LOG_DEBUG("Adding SOG to scene: {}", lfs::core::path_to_utf8(path));

            // Extract name from path
            std::string name = lfs::io::splat_import_name(path);
            LOG_TRACE("Extracted SOG name: {}", name);

            // Add through the shared asynchronous loader.
            if (!viewer_ || !viewer_->getGuiManager() ||
                !viewer_->getGuiManager()->asyncTasks().startSplatLoad({path}, false, {name})) {
                throw std::runtime_error("Import already in progress");
            }

            LOG_INFO("Queued SOG '{}' for loading", name);

        } catch (const std::exception& e) {
            std::string error_msg = std::format("Failed to add SOG: {}", e.what());
            LOG_ERROR("{} (Path: {})", error_msg, lfs::core::path_to_utf8(path));
            throw std::runtime_error(error_msg);
        }
    }

    void DataLoadingService::addSplatFileToScene(const std::filesystem::path& path) {
        if (lfs::io::is_ssog_path(path) || isSOGFile(path)) {
            addSOGToScene(path);
        } else if (isPLYFile(path)) {
            addPLYToScene(path);
        } else {
            // Generic add
            std::string name = lfs::io::splat_import_name(path);
            if (!viewer_ || !viewer_->getGuiManager() ||
                !viewer_->getGuiManager()->asyncTasks().startSplatLoad({path}, false, {name})) {
                throw std::runtime_error("Import already in progress");
            }
        }
    }

    std::expected<void, std::string> DataLoadingService::loadDataset(const std::filesystem::path& path,
                                                                     const lfs::core::CameraSplitByIdentity* const split) {
        LOG_TIMER("LoadDataset");

        LOG_INFO("Loading dataset from: {}", lfs::core::path_to_utf8(path));

        // Validate parameters
        if (params_.dataset.data_path.empty() && path.empty()) {
            LOG_ERROR("No dataset path specified");
            return std::unexpected("No dataset path specified");
        }

        // Load through scene manager (it emits DatasetLoadCompleted event on success/failure)
        LOG_DEBUG("Passing dataset to scene manager with parameters");
        return scene_manager_->loadDataset(path, params_, split);
    }

    bool DataLoadingService::clearScene() {
        try {
            LOG_DEBUG("Clearing scene");
            if (!scene_manager_->clear()) {
                LOG_WARN("Scene clear request was rejected");
                return false;
            }
            LOG_INFO("Scene cleared");
            return true;
        } catch (const std::exception& e) {
            LOG_ERROR("Failed to clear scene: {}", e.what());
            throw std::runtime_error(std::format("Failed to clear scene: {}", e.what()));
        }
    }

    std::expected<void, std::string> DataLoadingService::loadCheckpointForTraining(
        const std::filesystem::path& checkpoint_path,
        const std::filesystem::path& dataset_path,
        const std::filesystem::path& output_path) {
        LOG_TIMER("LoadCheckpointForTraining");
        if (!scene_manager_->canClearScene())
            return std::unexpected("Cannot replace the scene until training has stopped.");
        try {
            lfs::core::param::TrainingParameters overrides;
            overrides.dataset.data_path = dataset_path;
            overrides.dataset.output_path = output_path;
            overrides.no_download = params_.no_download;
            overrides.overrides = params_.overrides;
            params_ = scene_manager_->loadCheckpointForTraining(checkpoint_path, overrides);
            return {};
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Checkpoint load failed: {}", e.what()));
        }
    }

    void DataLoadingService::startStartupCheckpoint(const std::filesystem::path& path) {
        if (!viewer_ || startup_checkpoint_)
            throw std::logic_error("Startup checkpoint restore is unavailable");

        lfs::core::param::TrainingParameters overrides;
        overrides.dataset.data_path = params_.dataset.data_path;
        overrides.dataset.output_path = params_.dataset.output_path;
        overrides.no_download = params_.no_download;
        overrides.overrides = params_.overrides;
        auto stage = core::Scene::createRestoreStage(scene_manager_->getScene());
        auto job = std::make_unique<StartupCheckpoint>();
        job->path = path;
        auto& jobs = viewer_->jobs();
        const auto handle = jobs.init(JobType::StartupCheckpointRestore);
        if (!handle)
            throw std::logic_error("Startup checkpoint restore is already active");
        job->handle = *handle;

        try {
            job->worker = std::jthread(
                [job = job.get(), viewer = viewer_, overrides = std::move(overrides),
                 stage = std::move(stage)](const std::stop_token stop) mutable {
                    auto& jobs = viewer->jobs();
                    jobs.work(job->handle);
                    std::string error;
                    try {
                        job->prepared.emplace(SceneManager::prepareTrainingCheckpoint(
                            std::move(stage), job->path, overrides, stop));
                    } catch (const std::exception& e) {
                        error = e.what();
                        LOG_DEBUG("Startup checkpoint restore stopped: {}", error);
                    } catch (...) {
                        error = "Unknown startup checkpoint restore failure";
                        LOG_ERROR("{}", error);
                    }
                    // Store the result before the registry publishes CompletionPending.
                    jobs.finishWork(job->handle, stop.stop_requested(), std::move(error));
                    WindowManager::wakeEventLoop();
                });
        } catch (const std::exception& e) {
            jobs.failed(job->handle, e.what());
            jobs.free(job->handle);
            LOG_ERROR("Could not start checkpoint restore: {}", e.what());
            throw;
        }
        startup_checkpoint_ = std::move(job);
    }

    std::optional<lfs::Status> DataLoadingService::pollStartupCheckpoint(const bool session_empty) {
        if (!startup_checkpoint_)
            return std::nullopt;
        auto& jobs = viewer_->jobs();
        const auto state = jobs.update(startup_checkpoint_->handle);
        if (!state || state->status != JobStatus::CompletionPending)
            return std::nullopt;

        auto job = std::move(startup_checkpoint_);
        job->worker.join();
        const auto fail = [&](const lfs::ErrorCode code, const std::string& detail) {
            jobs.failed(job->handle, detail);
            jobs.free(job->handle);
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = code,
                .detail = detail,
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        };

        if (state->worker_canceled) {
            jobs.canceled(job->handle);
            jobs.free(job->handle);
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Cancelled,
                .detail = "Startup checkpoint restore canceled",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        if (!job->prepared)
            return fail(lfs::ErrorCode::Internal, state->error);
        if (!session_empty)
            return fail(lfs::ErrorCode::FailedPrecondition, "Project changed before the startup checkpoint was ready");

        try {
            auto effective = job->prepared->params;
            scene_manager_->commitTrainingCheckpoint(job->path, std::move(*job->prepared));
            params_ = std::move(effective);
            jobs.completed(job->handle);
            jobs.free(job->handle);
            return lfs::Status{};
        } catch (const std::exception& e) {
            LOG_ERROR("Could not commit startup checkpoint: {}", e.what());
            return fail(lfs::ErrorCode::Internal, e.what());
        }
    }

    void DataLoadingService::cancelStartupCheckpoint() {
        if (!startup_checkpoint_)
            return;
        viewer_->jobs().requestCancel(startup_checkpoint_->handle);
        startup_checkpoint_->worker.request_stop();
    }

    void DataLoadingService::discardStartupCheckpoint() {
        if (!startup_checkpoint_)
            return;
        auto job = std::move(startup_checkpoint_);
        auto& jobs = viewer_->jobs();
        jobs.requestCancel(job->handle);
        job->worker.request_stop();
        job->worker.join();
        jobs.canceled(job->handle);
        jobs.free(job->handle);
    }

} // namespace lfs::vis
